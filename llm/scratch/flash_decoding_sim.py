"""Flash-Decoding 的两段归约模拟（纯 numpy，不需要 vllm / torch）。


公式
----
段内（第 i 段只看到自己那一段 KV）：

    s_i = q K_i^T / sqrt(d),  m_i = max(s_i),  l_i = sum(exp(s_i - m_i))
    O_i = exp(s_i - m_i)^T V_i

跨段归约（与在线 softmax 的单步更新同构）：

    m = max_i m_i
    l = sum_i l_i * exp(m_i - m)
    O = sum_i O_i * exp(m_i - m)
    Attn = O / l

分页取数（block_size = B，逻辑 Token t）：

    phys(t) = block_table[t // B] * B + (t % B)

查表次数与算术强度：

    n_lookup = ceil(T / B)
    intensity = (4 T d) FLOP / (4 T d) byte = 1 FLOP/byte

复杂度
------
段内 attention：O((T/S)^2 d)（朴素实现，仅用于校验）；reduce：O(S d)。
并行工作单元：n_batch x n_head x S。

常见写错的地方
--------------
1. 归约时直接 sum(O_i) / sum(l_i)：漏掉 exp(m_i - m) 这个权重。各段最大值不同，
   不重新加权的输出与稠密结果对不上。
2. 用全局最大 logit 的假设去写段内代码：段内根本看不到别的段，(m_i, l_i) 只能是局部的。
3. split 数大于 Token 数：要产生空段。空段的 m_i = -inf 会让 exp 出 nan，
   所以段的边界必须先做去重。
4. 把 split-K 当成近似：它和在线 softmax 一样是精确的，差别只在浮点累加顺序。
"""

from __future__ import annotations

import math

import numpy as np

from .common import harden_console


# ---------------------------------------------------------------- 基准实现
def _pow(x: np.ndarray | float, base: float) -> np.ndarray:
    """base**x。写成 exp(x·ln base)，换底数只需改一个参数。"""
    return np.exp(np.asarray(x, dtype=np.float64) * np.log(base))


def softmax_from_scores(
    s: np.ndarray, v: np.ndarray, base: float = math.e
) -> np.ndarray:
    """给定 logits 直接算加权和：把平移不变性单独拎出来测。"""
    w = _pow(s - s.max(), base)
    return (w @ v) / w.sum()


def dense_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, base: float = math.e
) -> np.ndarray:
    """稠密注意力：q [d]，k/v [T, d]，返回 [d]。这是所有变体的数值基准。"""
    return softmax_from_scores(k @ q / np.sqrt(q.shape[0]), v, base)


# ---------------------------------------------------------------- 段状态
def segment_state(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, base: float = math.e
) -> tuple[float, float, np.ndarray]:
    """算一段的 (m, l, O)。只看得到传入的这一段 KV。"""
    s = k @ q / np.sqrt(q.shape[0])
    m = float(s.max())
    w = _pow(s - m, base)
    return m, float(w.sum()), w @ v


def combine(
    s1: tuple[float, float, np.ndarray],
    s2: tuple[float, float, np.ndarray],
    base: float = math.e,
) -> tuple[float, float, np.ndarray]:
    """两段合并算子，结合律就落在这个函数上。"""
    m = max(s1[0], s2[0])
    w1 = float(_pow(s1[0] - m, base))
    w2 = float(_pow(s2[0] - m, base))
    return m, s1[1] * w1 + s2[1] * w2, s1[2] * w1 + s2[2] * w2


def merge_states(
    states: list[tuple[float, float, np.ndarray]], base: float = math.e
) -> np.ndarray:
    """把多个 (m_i, l_i, O_i) 折成一个输出向量。"""
    acc = states[0]
    for s in states[1:]:
        acc = combine(acc, s, base)
    return acc[2] / acc[1]


def uniform_bounds(T: int, splits: int) -> list[tuple[int, int]]:
    """把 [0, T) 均分成至多 splits 段；段数超过 Token 数时自动去重。"""
    cuts = np.linspace(0, T, splits + 1).astype(int)
    return [(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]


def splitk_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, splits: int, base: float = math.e
) -> np.ndarray:
    """两段式：先并行算 S 个段状态，再归约。"""
    states = [
        segment_state(q, k[a:b], v[a:b], base) for a, b in uniform_bounds(len(k), splits)
    ]
    return merge_states(states, base)


# ---------------------------------------------------------------- 分页取数
def paged_gather(
    k_pool: np.ndarray,
    v_pool: np.ndarray,
    block_table: list[int],
    num_tokens: int,
) -> tuple[np.ndarray, np.ndarray]:
    """按块表把逻辑序的 K/V 取回来：[num_blocks, B, d] -> [num_tokens, d]。"""
    B = k_pool.shape[1]
    k = np.concatenate([k_pool[blk] for blk in block_table], axis=0)[:num_tokens]
    v = np.concatenate([v_pool[blk] for blk in block_table], axis=0)[:num_tokens]
    return k, v


# ---------------------------------------------------------------- 定量判据
def lookup_count(T: int, block_size: int) -> int:
    """分页 attention 内层循环的查表次数：按块算，不按 Token 算。"""
    return -(-T // block_size)


def arithmetic_intensity(T: int, d: int) -> float:
    """decode attention 的算术强度（FLOP/byte，bf16 下 KV 每元素 2 字节）。"""
    flops = 4 * T * d                      # 2 次 MAC（分数 + 加权），每次 2 FLOP
    nbytes = 2 * T * d * 2                 # K 与 V 各 T*d 个元素，每元素 2 字节
    return flops / nbytes


def suggested_splits(n_sm: int, n_batch: int, n_head: int) -> int:
    """让工作单元数接近 SM 数所需的最小切分段数。"""
    return max(1, -(-n_sm // (n_batch * n_head)))


# ---------------------------------------------------------------- 自检
def main() -> None:
    harden_console()
    rng = np.random.default_rng(0)
    T, d = 1024, 16
    q = rng.standard_normal(d)
    k = rng.standard_normal((T, d))
    v = rng.standard_normal((T, d))
    ref = dense_attention(q, k, v)

    # 1) 单段 split-K 必须退化成稠密版：验证归约公式本身
    one = splitk_attention(q, k, v, splits=1)
    err1 = float(np.abs(one - ref).max())
    assert err1 < 1e-12, err1
    print(f"[1] 单段 vs 稠密：最大误差={err1:.1e}")

    # 2) 多段（整除与非整除）都精确等价，说明 split 不引入近似
    errs = {}
    for S in (2, 8, 17):
        out = splitk_attention(q, k, v, splits=S)
        errs[S] = float(np.abs(out - ref).max())
        assert errs[S] < 1e-12, (S, errs[S])
    print("[2] 分段 2/8/17 误差 = " + " ".join(f"{e:.1e}" for e in errs.values()))

    # 3) 归约顺序无关：乱序合并结果一致（并行写入顺序不确定，必须无关）
    bounds = uniform_bounds(T, 8)
    states = [segment_state(q, k[a:b], v[a:b]) for a, b in bounds]
    shuffled = [states[i] for i in (5, 0, 7, 2, 6, 1, 4, 3)]
    err3 = float(np.abs(merge_states(shuffled) - merge_states(states)).max())
    assert err3 < 1e-12, err3
    print(f"[3] 乱序归约 vs 顺序归约：最大误差={err3:.1e}")

    # 4) 段数超过 Token 数时自动降段，且不产生空段（空段会算出 -inf 的 m）
    assert len(uniform_bounds(4, 16)) == 4, uniform_bounds(4, 16)
    tiny = splitk_attention(q, k[:4], v[:4], splits=16)
    err4 = float(np.abs(tiny - dense_attention(q, k[:4], v[:4])).max())
    assert err4 < 1e-12, err4
    print(f"[4] 4 Token 切 16 段 -> 实际 {len(uniform_bounds(4, 16))} 段，误差={err4:.1e}")

    # 5) 分页取数后 attention 不变：块表乱序也不影响数值
    B, num_blocks = 16, 256
    nb = (T + B - 1) // B
    block_table = [int(x) for x in rng.permutation(num_blocks)[:nb]]
    k_pool = np.zeros((num_blocks, B, d))
    v_pool = np.zeros((num_blocks, B, d))
    for j, blk in enumerate(block_table):
        lo, hi = j * B, min(T, (j + 1) * B)
        k_pool[blk, : hi - lo] = k[lo:hi]
        v_pool[blk, : hi - lo] = v[lo:hi]
    gk, gv = paged_gather(k_pool, v_pool, block_table, T)
    assert np.allclose(gk, k) and np.allclose(gv, v)
    err5 = float(np.abs(dense_attention(q, gk, gv) - ref).max())
    assert err5 < 1e-12, err5
    print(f"[5] 分页取数（块表乱序 {block_table[:3]}...）误差={err5:.1e}")

    # 6) 查表次数随 B 变化：这是块大小影响 decode 速度的物理机制
    n16, n128 = lookup_count(32768, 16), lookup_count(32768, 128)
    assert n16 == 2048 and n128 == 256
    print(f"[6] T=32768 查表次数：B=16 -> {n16} 次，B=128 -> {n128} 次")

    # 7) decode attention 的算术强度恒为 1 FLOP/byte，与 T、d 无关
    intens = [arithmetic_intensity(T0, d0) for T0, d0 in ((32768, 128), (4096, 64))]
    assert all(abs(x - 1.0) < 1e-12 for x in intens)
    print(f"[7] 算术强度 = {intens[0]:.2f} FLOP/byte（A100 平衡点约 156，差两个数量级）")

    # 8) 并行单元数：切段是为了把 SM 填满
    s1 = suggested_splits(108, 1, 16)
    s32 = suggested_splits(108, 32, 16)
    assert s1 == 7 and s32 == 1, (s1, s32)
    u16 = 1 * 16
    print(f"[8] 108 SM / 16 head：batch=1 不切段只有 {u16} 个单元，S={s1} -> {u16 * s1} 个；"
          f"batch=32 时 S={s32} 已是 {32 * 16 * s32} 个")

    # 9) 换底数：base=2 的 split-K 与 base=2 的稠密版同样一致
    #    说明起作用的不是 e 这个常数，而是「指数函数是同态」这个结构
    q_sharp = q * 3.0                          # 放大 logits，让不同底数的差异显现
    ref2 = dense_attention(q_sharp, k, v, base=2.0)
    err9 = float(np.abs(splitk_attention(q_sharp, k, v, 8, base=2.0) - ref2).max())
    assert err9 < 1e-12, err9
    gap = float(np.abs(ref2 - dense_attention(q_sharp, k, v)).max())
    assert gap > 0.1, gap                      # 底数变了温度就变，结果本就该不同
    print(f"[9] base=2 的 8 段 vs 稠密：误差={err9:.1e}")
    print(f"    与 base=e 相差 {gap:.2f}：温度确实变了，一致性没变")

    # 10) 平移不变性：指数版精确不变，线性归一化版立刻崩
    shift = 100.0
    s_raw = k @ q / np.sqrt(d)
    d_shift = float(
        np.abs(softmax_from_scores(s_raw + shift, v) - softmax_from_scores(s_raw, v)).max()
    )
    assert d_shift < 1e-12, d_shift
    lin = s_raw - s_raw.min() + 1.0            # 分母仍是求和，但每项不是指数
    w0 = lin / lin.sum()
    w1 = (lin + shift) / (lin + shift).sum()
    ratio0 = float(w0.max() / w0.min())
    ratio1 = float(w1.max() / w1.min())
    assert ratio0 > 3.0, ratio0                # 原本的权重分布有明显的相对差异
    assert ratio1 < 1.1, ratio1                # 平移后被压成均匀分布
    print(f"[10] 平移 {shift:.0f} 个 logit：指数版输出误差={d_shift:.1e}")
    print(f"     线性归一化版权重极差 {ratio0:.1f} -> {ratio1:.3f}：平移直接改变了分布")

    # 11) 结合律：与分组方式无关（(a⊕b)⊕c == a⊕(b⊕c)）
    st = [segment_state(q, k[a:b], v[a:b]) for a, b in uniform_bounds(T, 3)]
    left = combine(combine(st[0], st[1]), st[2])
    right = combine(st[0], combine(st[1], st[2]))
    err11 = max(
        abs(left[0] - right[0]),
        abs(left[1] - right[1]),
        float(np.abs(left[2] - right[2]).max()),
    )
    assert err11 < 1e-12, err11
    print(f"[11] (a⊕b)⊕c vs a⊕(b⊕c)：误差={err11:.1e}")

    # 12) 缩放 == 换底数：softmax(βz) 与 softmax_{e^β}(z) 是同一个函数
    #     这条把两件事分开：「分布变了」是目标换了，「仍然是精确归约」是算法没换
    beta = 0.2
    ref_scale = dense_attention(q_sharp * beta, k, v)                   # 高温：在 logits 上乘 β
    ref_base = dense_attention(q_sharp, k, v, base=math.exp(beta))      # 换底数：应是同一个函数
    err12 = float(np.abs(ref_scale - ref_base).max())
    assert err12 < 1e-12, err12
    split12 = float(np.abs(splitk_attention(q_sharp * beta, k, v, 4) - ref_scale).max())
    assert split12 < 1e-12, split12
    flat = float(np.abs(ref_scale - dense_attention(q_sharp, k, v)).max())
    assert flat > 0.1, flat                    # β<1 是高温，分布确实变平了
    print(f"[12] β={beta} 缩放 vs 底数 e^β：误差={err12:.1e}（同一个函数）")
    print(f"     与 β=1 相差 {flat:.2f}（高温变平），该函数下 4 段归约误差={split12:.1e}")

    print("全部断言通过：单段退化 / 多段精确 / 归约顺序无关 / 空段去重 / "
          "分页等价 / 查表次数 / 算术强度 / 段数判据 / 换底数 / 平移不变 / 结合律 / 缩放即换底数")


if __name__ == "__main__":
    main()