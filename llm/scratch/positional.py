"""位置编码：正余弦 / 可学习 / RoPE / ALiBi。

运行自检：
"""

from __future__ import annotations

import numpy as np

from .common import harden_console

__all__ = [
    "build_sinusoidal",
    "LearnedPositionalEmbedding",
    "rope_frequencies",
    "rotate_half",
    "apply_rope",
    "rope_relative_property",
    "alibi_slopes",
    "alibi_bias",
]


# ---------------------------------------------------------------- 正余弦（原始）
def build_sinusoidal(max_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """Transformer 原始论文的固定位置编码，返回 [max_len, d_model]。

        PE(pos, 2i)   = sin(pos / 10000^(2i/d))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d))

    第 i 对维度的角频率是 omega_i = 10000^(-2i/d)，
    相邻维度的频率按几何级数递减，最慢的维度波长约 2*pi*10000。
    """
    if d_model % 2 != 0:
        raise ValueError("d_model 必须是偶数")
    pos = np.arange(max_len)[:, None]                    # [T, 1]
    idx = np.arange(0, d_model, 2)[None, :]              # [1, d/2]
    omega = 1.0 / (base ** (idx / d_model))              # [1, d/2]
    angles = pos * omega                                 # [T, d/2]
    pe = np.zeros((max_len, d_model), dtype=np.float64)
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles)
    return pe


# ---------------------------------------------------------------- 可学习
class LearnedPositionalEmbedding:
    """一张 [max_len, d_model] 的可训练表，直接加到词向量上。

    GPT-1/2 用的是这种。缺点：没法外推到训练时没见过的长度。
    """

    def __init__(self, max_len: int, d_model: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.table = rng.normal(0.0, 0.02, (max_len, d_model))
        self.max_len = max_len

    def __call__(self, x: np.ndarray, offset: int = 0) -> np.ndarray:
        """x: [B, T, d]；offset 用于 KV Cache 增量推理时的绝对位置。"""
        t = x.shape[1]
        end = offset + t
        if end > self.max_len:
            raise IndexError(
                f"序列长度 {end} 超出位置表上限 {self.max_len}（无法外推）"
            )
        return x + self.table[offset:end]


# ---------------------------------------------------------------- RoPE
# ── 公式 ──────────────────────────────────────────────────────────
#   θ_i = base^(−2i/d_head),  i = 0,1,…,d_head/2−1
#   位置 p 的旋转角为 p·θ_i（每个二维子空间一对 cos/sin）。
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 O(max_len × d_head)，显存也是。**一次建表、全局复用**，
#   所以推理时它不进热路径（这一点与 KV Cache 完全不同）。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 用 i/d_head 而不是 2i/d_head（差一个因子 2，等价于换 base）。
#   ② base 取太小（如 100）→ 高频维度转得太快，长距离全是“圈”。
#   ③ 长上下文扩展时要重建表（线性插值 / NTK / YaRN 都是改这张表）。
def rope_frequencies(d_head: int, max_len: int, base: float = 10000.0):
    """预计算 RoPE 的 cos / sin 表，形状都是 [max_len, d_head // 2]。

    第 i 对的角频率 theta_i = base^(-2i/d_head)，
    位置 pos 的旋转角是 pos * theta_i。
    """
    if d_head % 2 != 0:
        raise ValueError("d_head 必须是偶数")
    i = np.arange(0, d_head, 2)
    theta = 1.0 / (base ** (i / d_head))                 # [d/2]
    pos = np.arange(max_len)[:, None]                    # [T, 1]
    angles = pos * theta                                 # [T, d/2]
    return np.cos(angles), np.sin(angles)


# ── 公式 ──────────────────────────────────────────────────────────
#   rotate_half([x₁, x₂]) = [−x₂, x₁]
#   配合 apply_rope 的 x·cos + rotate_half(x)·sin 就实现了分块旋转：
#     [x₁cos − x₂sin,  x₂cos + x₁sin] = R(θ)·[x₁, x₂]
#   数学来源：完整的多对旋转是分块对角矩阵 R_Θ = diag(R(θ₁), …, R(θ_{d_h/2}))；
#   这里用 Hadamard 展开代替“构造 d×d 矩阵再乘”，把 2d_h² 降到约 3d_h
#   （d_h=128 时 32768 → 384，约 85 倍），详见
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 O(n)，但要多分配一份同尺寸数组（推理时这是一次额外的显存读写）。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 符号反了（写成 [x₂, −x₁]）→ 变成逆时针旋转，与 cos 表不匹配。
#      表现为“能跑、loss 也降”，但位置信息完全错位。
#   ② 后半段不是取负，而是直接复制（等于没旋转）。
def rotate_half(x: np.ndarray) -> np.ndarray:
    """把后一半取负挪到前面：[x1, x2] -> [-x2, x1]。

    这样 rotate_half(x)*sin + x*cos 正好等于分块旋转矩阵乘 x。
    """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([-x2, x1], axis=-1)


# ── 公式 ──────────────────────────────────────────────────────────
#   RoPE(x, p) = x ⊙ cos(pθ) + rotate_half(x) ⊙ sin(pθ)
#   其中 cos/sin 要先在最后一维上“复制一份”（cos = [c, c]）。
#   复数视角：把第 i 对维度看成一个复数，位置 p 就是乘 e^(i p θ_i)；
#   两个位置的内积只剩 (p − q)，这才是“只编码相对位置”的全部原因。
#   推导见
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 O(B·n_h·T·d_h)，是注意力的前置开销（与 QKᵀ 同量级但常数小得多）。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① cos/sin 没有复制成 d_head 维（维度对不上或广播错位）。
#   ② 在 KV Cache 场景下先写缓存后旋转：存进去的是未旋转的 k，
#      后续 Decode 步就会用到错误的历史 —— 必须**旋转后再写入缓存**。
def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """给 q 或 k 施加旋转位置编码。

    x   : [B, n_heads, T, d_head]
    cos : [T, d_head//2]（会被复制成 [T, d_head] 以匹配分块旋转）
    """
    cos = np.concatenate([cos, cos], axis=-1)[None, None]
    sin = np.concatenate([sin, sin], axis=-1)[None, None]
    return x * cos + rotate_half(x) * sin


def rope_relative_property(d_head: int = 8, base: float = 10000.0) -> float:
    """数值验证 RoPE 的核心性质：<R(a)q, R(b)k> 只依赖 (a - b)。

    返回 (a-b) 变化引起的最大偏差，正常应接近机器精度。
    """
    rng = np.random.default_rng(0)
    q = rng.normal(size=(d_head,))
    k = rng.normal(size=(d_head,))
    cos_t, sin_t = rope_frequencies(d_head, 64, base)

    def rot(vec, pos):
        return apply_rope(vec[None, None, None, :],
                          cos_t[pos:pos + 1], sin_t[pos:pos + 1])[0, 0, 0]

    ref = rot(q, 5) @ rot(k, 2)          # 相对距离 3
    dev = 0.0
    for a, b in [(10, 7), (30, 27), (60, 57)]:
        dev = max(dev, abs(rot(q, a) @ rot(k, b) - ref))
    return dev


# ---------------------------------------------------------------- ALiBi
def alibi_slopes(n_heads: int) -> np.ndarray:
    """几何级数的斜率：2^(-8/n), 2^(-16/n), ...（每个头一个）。"""
    ratio = 2.0 ** (-8.0 / n_heads)
    return np.array([ratio ** i for i in range(n_heads)])


def alibi_bias(n_heads: int, q_len: int, kv_len: int | None = None) -> np.ndarray:
    """ALiBi 的加性偏置，形状 [n_heads, q_len, kv_len]。

    偏置 = -slope_h * 距离，距离越远惩罚越大，且不需要位置嵌入。
    """
    kv_len = kv_len or q_len
    i = np.arange(q_len)[:, None] + (kv_len - q_len)
    j = np.arange(kv_len)[None, :]
    dist = np.clip(i - j, 0, None)                       # 未来位置交给因果掩码
    return -alibi_slopes(n_heads)[:, None, None] * dist[None, :, :]


def _selftest() -> None:
    harden_console()
    # 正余弦：形状与取值范围
    pe = build_sinusoidal(50, 16)
    assert pe.shape == (50, 16)
    assert np.all(np.abs(pe) <= 1.0 + 1e-12)
    # 低频维度（最后一对）变化缓慢
    assert abs(pe[0, -2] - pe[1, -2]) < abs(pe[0, 0] - pe[1, 0])

    # 可学习表：偏移正确、越界报错
    lp = LearnedPositionalEmbedding(8, 4)
    x = np.zeros((2, 3, 4))
    assert np.allclose(lp(x, offset=5), lp.table[5:8])
    try:
        lp(x, offset=6)
    except IndexError:
        pass
    else:
        raise AssertionError("越界应该抛 IndexError")

    # RoPE：模长不变（纯旋转）
    cos_t, sin_t = rope_frequencies(16, 32)
    q = np.random.default_rng(1).normal(size=(2, 4, 32, 16))
    q_rot = apply_rope(q, cos_t, sin_t)
    assert np.allclose(np.linalg.norm(q, axis=-1), np.linalg.norm(q_rot, axis=-1))

    # RoPE：位置 0 不旋转
    assert np.allclose(apply_rope(q[:, :, :1, :], cos_t[:1], sin_t[:1]),
                       q[:, :, :1, :])

    # RoPE：内积只依赖相对距离
    dev = rope_relative_property()
    assert dev < 1e-12, f"相对性被破坏，偏差 {dev}"

    # RoPE：相对距离不同 → 内积不同（说明它真的编码了位置）
    def _rot(vec, pos):
        return apply_rope(vec[None, None, None, :],
                          cos_t[pos:pos + 1], sin_t[pos:pos + 1])[0, 0, 0]

    qv = np.random.default_rng(3).normal(size=(16,))
    kv = np.random.default_rng(4).normal(size=(16,))
    d_near = float(_rot(qv, 5) @ _rot(kv, 4))       # 相对距离 1
    d_far = float(_rot(qv, 5) @ _rot(kv, 2))        # 相对距离 3
    assert abs(d_near - d_far) > 1e-6

    # ALiBi：距离越远偏置越负，diag 为 0
    b = alibi_bias(4, 5)
    assert b.shape == (4, 5, 5)
    assert np.allclose(np.diagonal(b, axis1=1, axis2=2), 0.0)
    assert b[0, 4, 0] < b[0, 4, 3] <= 0.0

    print("positional.py 自检通过：正余弦 / 可学习 / RoPE / ALiBi ✓")


if __name__ == "__main__":
    _selftest()
