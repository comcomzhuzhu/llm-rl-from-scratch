"""解码策略：贪心 / Beam Search / Temperature / Top-K / Top-P / Min-P，以及 DPO 损失。

运行自检：
"""

from __future__ import annotations

import numpy as np

from .common import harden_console, log_softmax, sigmoid, softmax

__all__ = [
    "greedy",
    "temperature_softmax",
    "apply_repetition_penalty",
    "top_k_filter",
    "top_p_filter",
    "min_p_filter",
    "sample",
    "beam_search",
    "sequence_logprob",
    "dpo_loss",
]


# ---------------------------------------------------------------- 基础算子
def greedy(logits: np.ndarray) -> int:
    """每步取最大概率的 Token。"""
    return int(np.argmax(logits))


# ── 公式 ──────────────────────────────────────────────────────────
#   p_i = exp(z_i / T) / Σ_j exp(z_j / T)
#   H(p) 随 T 单调递增：T→0 熵→0（one-hot，等价贪心）；T→∞ 熵→ln V（均匀）
# ── 复杂度 ────────────────────────────────────────────────────────
#   O(V) 时间与 O(V) 显存，每生成一个 Token 调一次。
#   V=150K 时这一步的 0.3M FLOP 相比 2N=14G 完全可以忽略 —— 采样从来不是瓶颈。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 对概率除以 T 而不是对 logits 除：除以概率不是温度采样，数学上不等价。
#   ② 先进 softmax 再除 T：p^(1/T) 忘了归一化，和为 1 直接破坏。
#   ③ 允许 T=0 然后等除零 —— 确定性必须走 argmax 分支（这里直接报错是对的）。
#   ④ 以为温度会改变 Token 排序：不会，T>0 时排序完全不变，只改变峰度。
def temperature_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """把 logits 除以温度再 softmax。

    temperature -> 0 时退化为 one-hot（等价贪心）；
    temperature 越大分布越平，越随机。
    注意温度作用在 **logits** 上，且不改变 Token 的相对排序。
    """
    if temperature <= 0:
        raise ValueError("temperature 必须 > 0；确定性请用 greedy")
    return softmax(np.asarray(logits, dtype=np.float64) / temperature)


def apply_repetition_penalty(logits: np.ndarray, prev_ids, penalty: float = 1.0,
                             frequency_penalty: float = 0.0,
                             presence_penalty: float = 0.0) -> np.ndarray:
    """三种重复抑制，全部作用在 logits 上（不是概率）。"""
    z = np.asarray(logits, dtype=np.float64).copy()
    if not prev_ids:
        return z
    ids, counts = np.unique(np.asarray(list(prev_ids), dtype=np.int64),
                            return_counts=True)

    if penalty != 1.0:
        # 正 logit 除以 penalty，负 logit 乘以 penalty —— 都让该 Token 更"不受欢迎"
        z[ids] = np.where(z[ids] > 0, z[ids] / penalty, z[ids] * penalty)
    if frequency_penalty:
        z[ids] -= frequency_penalty * counts
    if presence_penalty:
        z[ids] -= presence_penalty
    return z


# ── 公式 ──────────────────────────────────────────────────────────
#   保留概率排名前 k 的项，其余置 0；之后需重新归一化（在 sample() 里做）
# ── 复杂度 ────────────────────────────────────────────────────────
#   O(V log V)（全排序）；工业实现用部分选择 heap，降到 O(V log k)。
#   相对 2N 的模型计算仍是噪声级别。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 以为 k 越大越保守：k 越大**越随机**（保留集变大），k=1 才是贪心。
#   ② 阈值用 np.sort(probs)[-k] 但取 >=：概率并列时会多留几个，不影响正确性；
#      但若改成 > 则可能不足 k 个（全相等时只剩 0 个）。
#   ③ 截断后忘记归一化：剩下概率和 < 1，逆变换采样会随机落在尾部空隙里。
#   ④ 把 top-k 和 top-p 的顺序搞反：先 top-k 会预先封顶保留数量，
#      top-p 的自适应特性就失效了。
def top_k_filter(probs: np.ndarray, k: int) -> np.ndarray:
    """只保留概率最高的 k 个，其余置 0（不做归一化）。"""
    if k is None or k <= 0 or k >= probs.size:
        return probs
    thr = np.sort(probs)[-k]
    return np.where(probs >= thr, probs, 0.0)


# ── 公式 ──────────────────────────────────────────────────────────
#   取最小的集合 S（按概率降序）：Σ_{i∈S} p_i ≥ p
#   |S| 是自适应的：分布尖时 |S|=1，分布平时 |S| 可以很大
# ── 复杂度 ────────────────────────────────────────────────────────
#   O(V log V)：一次排序 + 一次 cumsum。比 top-k 多一次 cumsum，开销可忽略。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 用 cumsum 后取 <= p 的位置：会提前停一格，保留集合少一个。
#      必须 searchsorted(cum, p) 再 +1（至少也要包含跨过 p 的那一项）。
#   ② 忘了 +1：当 cum[0] 已经 >= p 时 searchsorted 返回 0，再加 1 才是 1 个。
#   ③ 先归一化再截断：顺序反了，与先截断再归一化结果不同（后者才是标准）。
#   ④ p=1.0 时仍走排序：直接返回原概率，省一次 O(V log V)（本实现的早退）。
def top_p_filter(probs: np.ndarray, p: float) -> np.ndarray:
    """Nucleus：按概率降序累加到 >= p 为止，保留这个核心集合。

    与 top-k 不同，保留的 Token 数量是**自适应**的。
    """
    if p is None or p >= 1.0:
        return probs
    order = np.argsort(-probs)
    cum = np.cumsum(probs[order])
    # searchsorted 找到第一个 >= p 的位置；+1 保证至少保留 1 个
    keep_n = int(np.searchsorted(cum, p)) + 1
    mask = np.zeros_like(probs)
    mask[order[:keep_n]] = probs[order[:keep_n]]
    return mask


# ── 公式 ──────────────────────────────────────────────────────────
#   保留 { i : p_i ≥ p_min · max_j p_j }
#   阈值随最大概率缩放 → “模型越自信，砍得越狠”，这是它优于 top-p 的地方
# ── 复杂度 ────────────────────────────────────────────────────────
#   O(V)：一次 max + 一次比较，是四种截断里最便宜的（无需排序）。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 用绝对阈值（p_i ≥ min_p）而不乘 max：在不同温度下行为完全失控。
#   ② 在 logits 上做 min-p：必须先 softmax 成概率，因为缩放基准是概率。
#   ③ 与 top-p 同时开启时以为会取交集“更保守”：实际上先 top-p 再 min-p 可能
#      把 top-p 保留的头部也砍到只剩 1 个（min_p 太小时又几乎不生效）。
#   ④ min_p=0 时返回原数组 —— 若误传 None 会抛 TypeError（已做了早退）。
def min_p_filter(probs: np.ndarray, min_p: float) -> np.ndarray:
    """保留所有概率 >= min_p * max(prob) 的 Token。

    阈值随最大概率缩放：模型越确定，保留得越少。
    """
    if min_p is None or min_p <= 0:
        return probs
    return np.where(probs >= min_p * probs.max(), probs, 0.0)


# ---------------------------------------------------------------- 完整采样
# ── 公式 ──────────────────────────────────────────────────────────
#   逆变换采样：r ~ U(0,1)，取最小的 i 使 Σ_{j≤i} p_j > r
#   （离散分布 CDF 反函数；单次 O(V)，比“按概率重复随机”的 O(V) 无优势
#     但无精度损失，是标准做法）
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 O(V log V)（排序来自 top-p）+ O(V)（cumsum + searchsorted），
#   显存 O(V)。整个生成循环里每步都要调一次。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 先截断再调温度：被截掉的 Token 永远回不来，低温+低 top-p 会直接退化成
#      贪心且无法恢复 —— 顺序必须是 惩罚 → 温度 → 过滤 → 归一化。
#   ② 截断后不重新归一化：Σp < 1，而 r ~ U(0,1) 会经常落在 (Σp, 1) 的尾部，
#      searchsorted 返回 V，索引越界（本实现的 min(idx, size-1) 是兜底）。
#   ③ 用 np.random.choice(V, p=p)：每次都要验证 p 和为 1，浮点误差会抛
#      “probabilities do not sum to 1”，而且比 cumsum 慢一个数量级。
#   ④ 忘了 rng 可注入：不可复现的采样让调试变成碰运气（本实现强制传入）。
def sample(logits: np.ndarray, temperature: float = 1.0, top_k: int = 0,
           top_p: float = 1.0, min_p: float = 0.0,
           repetition_penalty: float = 1.0, frequency_penalty: float = 0.0,
           presence_penalty: float = 0.0, prev_ids=(),
           rng: np.random.Generator | None = None) -> int:
    """完整管线：惩罚 → 温度 → softmax → top-k → top-p → min-p → 归一化 → 采样。

    顺序不能随意调换：如果先截断再调温度，被截掉的 Token 永远回不来。
    """
    rng = rng or np.random.default_rng()

    z = apply_repetition_penalty(logits, prev_ids, repetition_penalty,
                                 frequency_penalty, presence_penalty)
    p = temperature_softmax(z, temperature)
    p = top_k_filter(p, top_k)
    p = top_p_filter(p, top_p)
    p = min_p_filter(p, min_p)

    total = p.sum()
    if total <= 0:                                   # 兜底：全部被截掉
        return greedy(logits)
    p = p / total

    r = rng.random()
    idx = int(np.searchsorted(np.cumsum(p), r))
    return min(idx, p.size - 1)                       # 浮点累积可能略小于 1


# ---------------------------------------------------------------- Beam Search
# ── 公式 ──────────────────────────────────────────────────────────
#   score(x_{1:T}) = Σ_t log p(x_t | x_{<t}) / T^α     （α 为长度归一化）
#   每步在 k×k 个候选里按归一化分数保留 top-k 条路径。
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间：前向次数 = k × T（对比贪心的 T）→ k 倍算力；
#   显存：每个 beam 都需要独立 KV Cache → k 倍缓存。
#   这就是 beam search 在 LLM 推理里几乎不用的原因：k=4 就是 4 倍成本换小幅度提升。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 不做长度归一化：Σlog p 随长度单调下降，搜索系统性偏向**短**序列。
#   ② 归一化用了累积 logprob 除当前长度，但排序后又用原始 score 去比 finished：
#      两套分数混用会导致最终选错（本实现在 finished 里也除了长度）。
#   ③ 所有 beam 共享同一份 KV Cache：必须每 beam 一份，否则上下文互相污染
#      （本实现简化成不缓存，所以 step_fn 需要根据 prefix 重算）。
#   ④ 命中 EOS 就立刻停止整次搜索：应只把该 beam 移入 finished，其余继续。
#   ⑤ 忘了检查 EOS 后是否该停止（max_len 到了也必须返回）。
def beam_search(step_fn, k: int = 4, max_len: int = 32,
                eos_id: int | None = None, length_alpha: float = 0.6):
    """束搜索（简化版：不管理 KV Cache，只看算法骨架）。

    step_fn(state, prefix) -> (logprobs [V], new_state)
        state 由调用方定义，可以是 None、KV Cache 句柄等。
    k           : beam width
    length_alpha: 长度归一化指数（0 不归一化，0.6 是常用值）
    """
    beams = [(0.0, (), None)]          # (累积 logprob, 已生成 Token, state)
    finished = []

    for _ in range(max_len):
        cands = []
        for score, toks, st in beams:
            logp, st2 = step_fn(st, toks)
            top = np.argsort(-logp)[:k]              # 只看 top-k 个 Token
            for tid in top:
                cands.append((score + float(logp[tid]), toks + (int(tid),), st2))

        # 长度归一化：不除以长度的话，搜索会系统性偏好短序列
        cands.sort(key=lambda c: -c[0] / max(len(c[1]), 1) ** length_alpha)

        beams = []
        for score, toks, st in cands:
            if eos_id is not None and toks and toks[-1] == eos_id:
                finished.append((score / len(toks) ** length_alpha, toks))
            elif len(beams) < k:
                beams.append((score, toks, st))
        if not beams:
            break

    if finished:
        return list(max(finished, key=lambda c: c[0])[1])
    return list(max(beams, key=lambda b: b[0])[1])


# ---------------------------------------------------------------- DPO
def sequence_logprob(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """整条序列的对数概率之和。

    logits: [B, T, V]，labels: [B, T]（通常已经 shift 过一位）
    """
    logp = log_softmax(logits, axis=-1)
    tok = np.take_along_axis(logp, labels[..., None], axis=-1)[..., 0]
    return tok.sum(axis=-1)


# ── 公式 ──────────────────────────────────────────────────────────
#   r̂(x, y) = β · log( π_θ(y|x) / π_ref(y|x) )        # 隐式奖励
#   L_DPO = − log σ( r̂(y_w) − r̂(y_l) )               # Bradley-Terry 配对损失
#   梯度方向：提高 chosen 的相对对数概率，压低 rejected 的相对对数概率；
#   参考模型项 (log π_ref) 就是这个约束的“锚点”。
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 O(B·T)：需要四个已算好的序列 logprob（policy/ref × chosen/rejected），
#   反向还要穿过 policy 模型 → 显存约为 SFT 的 2 倍（含参考模型）。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① β 设得太大：约束落空，等价 SFT；太小：模型偷改软标签，reward hacking。
#      典型 0.1，Qwen 等常用 0.01~0.1。
#   ② 计算 logprob 时忘了 shift 一位（labels 应与 logits 错开），会得到
#      “预测自己”的平凡解，loss 直接崩到 0。
#   ③ sigmoid 没加 eps：margin 很负时 log(0) = -inf，一个错误样本就能炸掉整步。
#   ④ 把 acc 当 loss 用：(margin > 0) 是不可导的，只用于监控。
#   ⑤ 与参考模型完全一致时 loss 应精确等于 ln 2（自检就在查这个哨兵值）。
def dpo_loss(policy_w, policy_l, ref_w, ref_l, beta: float = 0.1):
    """DPO 损失：把偏好对齐变成 pairwise 分类。

    隐式奖励 r_hat = beta * (log pi_theta - log pi_ref)，
    损失 = -log sigmoid(r_hat(chosen) - r_hat(rejected))。
    """
    margin = beta * ((policy_w - ref_w) - (policy_l - ref_l))
    loss = -np.log(sigmoid(margin) + 1e-8).mean()
    acc = float((margin > 0).mean())
    return float(loss), acc


# ---------------------------------------------------------------- 自检
def _selftest() -> None:
    harden_console()
    logits = np.array([3.0, 2.0, 1.0, 0.5, 0.0])
    rng = np.random.default_rng(0)

    # 贪心 = 概率最大的那个
    assert greedy(logits) == 0

    # 温度：不改变排序，只改变分布尖锐度
    p_hot = temperature_softmax(logits, 2.0)
    p_cold = temperature_softmax(logits, 0.5)
    assert np.argmax(p_hot) == np.argmax(p_cold) == 0
    assert p_cold[0] > p_hot[0]                       # 低温更尖
    assert np.isclose(p_hot.sum(), 1.0) and np.isclose(p_cold.sum(), 1.0)

    # top-k：只留 k 个非零（注意：截断本身不归一化，归一化在 sample() 里做）
    pk = top_k_filter(softmax(logits), 2)
    assert np.count_nonzero(pk) == 2
    assert pk.sum() < 1.0

    # top-p：自适应保留数量
    peaky = softmax(np.array([10.0, 0.0, 0.0, 0.0]))
    flat = softmax(np.array([1.0, 1.0, 1.0, 1.0]))
    assert np.count_nonzero(top_p_filter(peaky, 0.9)) == 1     # 分布尖 → 只留 1 个
    assert np.count_nonzero(top_p_filter(flat, 0.9)) > 1       # 分布平 → 留多个

    # min-p：模型越确定，砍得越狠
    assert np.count_nonzero(min_p_filter(peaky, 0.05)) == 1
    assert np.count_nonzero(min_p_filter(flat, 0.05)) == 4

    # 重复惩罚：已出现过的 Token 分数被压低
    z = apply_repetition_penalty(logits, [0], penalty=2.0)
    assert z[0] < logits[0]
    z2 = apply_repetition_penalty(np.array([-1.0, 2.0]), [0], penalty=2.0)
    assert z2[0] < -1.0                               # 负 logit 变得更负

    # 采样：低温度下几乎总是选到 argmax
    picks = [sample(logits, temperature=0.05, rng=rng) for _ in range(50)]
    assert picks.count(0) >= 48

    # 采样频率应与理论概率吻合（4000 次抽样）
    probs = softmax(logits)
    draws = [sample(np.log(probs), temperature=1.0, rng=rng) for _ in range(4000)]
    freq = np.bincount(draws, minlength=len(probs)) / len(draws)
    assert np.max(np.abs(freq - probs)) < 0.04, "采样频率偏离理论概率太多"

    # Beam Search：用一个确定性的"每步 argmax 最优"玩具环境
    def step_fn(state, toks):
        # 目标序列是 [1, 2, 3]，越匹配的 Token 分越高
        want = [1, 2, 3][len(toks)] if len(toks) < 3 else 0
        logp = np.full(5, -5.0)
        logp[want] = -0.1
        logp[(want + 1) % 5] = -0.2
        return logp, state

    best = beam_search(step_fn, k=3, max_len=3)
    assert best == [1, 2, 3], f"Beam 没找到最优路径：{best}"

    # DPO 损失：chosen 相对参考提升、rejected 相对参考下降 → 正确偏好对
    l_good, acc_good = dpo_loss(np.array([-1.0]), np.array([-2.0]),
                                np.array([-2.0]), np.array([-1.0]))
    l_bad, acc_bad = dpo_loss(np.array([-2.0]), np.array([-1.0]),
                              np.array([-1.0]), np.array([-2.0]))
    assert l_good < l_bad and acc_good == 1.0 and acc_bad == 0.0
    print(f"  DPO: 正确偏好对 loss={l_good:.3f} acc={acc_good}, "
          f"反向 loss={l_bad:.3f} acc={acc_bad}")

    # 与参考模型一致时 margin 为 0，loss = ln 2
    l0, _ = dpo_loss(np.array([-2.0]), np.array([-3.0]),
                     np.array([-2.0]), np.array([-3.0]))
    assert abs(l0 - np.log(2)) < 1e-6

    print("sampling.py 自检通过：贪心 / Beam / 温度 / Top-K / Top-P / Min-P / DPO ✓")


if __name__ == "__main__":
    _selftest()
