"""数值基础工具：数值稳定的 softmax / log-softmax / 因果掩码。

整个 code/ 目录只依赖 numpy。

运行自检：
"""

from __future__ import annotations

import sys

import numpy as np

__all__ = [
    "logsumexp",
    "softmax",
    "log_softmax",
    "sigmoid",
    "causal_mask",
    "causal_mask_offset",
    "sliding_window_mask",
    "harden_console",
]


def harden_console() -> None:
    """让 print 在 Windows GBK 控制台下也不会崩。

    控制台编码不是 UTF-8 时，打印 ✓、emoji 之类会抛 UnicodeEncodeError，
    直接打断自检的最后一行。这里保留原编码（中文才不变乱码），
    只把编码不了的字符替换成 '?'。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


# ── 公式 ──────────────────────────────────────────────────────────
#   LSE(x) = m + ln Σ exp(x_i − m),   m = max_i x_i
#   对外等价于 ln Σ exp(x_i)，但对任意大的 x 都不溢出。
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 O(n)，额外显存 O(1)（只多一个 max 和一个 sum）。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 直接 np.log(np.exp(x).sum())：x 有 89 就 inf（fp32），有 710 就 inf（fp64）。
#   ② 忘了处理全 -inf 行：max = -inf 时 x - m 得 nan。
#      这里把 m 换成 0 并忽略 log(0) 的警告，让调用方能拿到 -inf。
def logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """数值稳定的 log(sum(exp(x)))。

    直接算 log(sum(exp(x))) 在 x 很大时会溢出（exp(1000) = inf），
    所以先减去最大值，再在最后加回来。
    """
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)          # 全 -inf 的行不产生 nan
    with np.errstate(divide="ignore"):            # 全 -inf 行的 log(0) 是有意为之
        out = np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)) + m
    return out if keepdims else np.squeeze(out, axis=axis)


# ── 公式 ──────────────────────────────────────────────────────────
#   softmax(z)_i = exp(z_i − m) / Σ_j exp(z_j − m),   m = max_j z_j
#   平移不变性：softmax(z + c) == softmax(z)，这是能减 max 的前提。
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 O(n)（3 遍：max / exp / sum）；显存 O(n)。
#   词表 V=150K 时，一次 softmax 要过 150K 个元素 —— 解码时它其实不可忽略。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 忘记减 max；② 在 padding 位置算 softmax 却没 mask（分母被污染）。
#   ③ 以为 softmax 输出可以当 log 概率直接相加（要用 log_softmax）。
def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """标准 softmax，先减最大值防溢出。"""
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """log(softmax(x))，直接用 x - logsumexp(x) 更稳定。

    注意不要写成 np.log(softmax(x))：概率很小时 log(0) = -inf。
    """
    x = np.asarray(x, dtype=np.float64)
    return x - logsumexp(x, axis=axis, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """sigmoid，先 clip 防 exp 溢出。"""
    x = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


# ── 公式 ──────────────────────────────────────────────────────────
#   M[i, j] = 0      若 j ≤ (kv_len − q_len) + i     （q 的第 i 行能看到）
#            -inf   否则
#   其中 q 的绝对位置从 kv_len − q_len 开始（前面的是 KV Cache）。
# ── 复杂度 ────────────────────────────────────────────────────────
#   显存 O(q_len × kv_len)。这就是 Decode 时它退化为 1×T 的原因。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 用 q_len 当偏移量（写成 j ≤ i），缓存场景下会看到“未来”的 Token。
#   ② 用 0/1 掩码但忘了转换；③ 用 -1e9 而不是 -inf 时要注意与已有的加性 bias 叠加。
def causal_mask_offset(q_len: int, kv_len: int) -> np.ndarray:
    """带 KV Cache 偏移的因果掩码。

    q 对应绝对位置 [kv_len - q_len, kv_len)，
    q 的第 i 行只能看 kv 的 [0, kv_len - q_len + i] 列。

    返回 [q_len, kv_len]：可见为 0.0，不可见为 -inf。
    """
    i = np.arange(q_len)[:, None] + (kv_len - q_len)
    j = np.arange(kv_len)[None, :]
    return np.where(j <= i, 0.0, -np.inf)


def causal_mask(seq_len: int) -> np.ndarray:
    """标准下三角因果掩码，返回 [seq_len, seq_len]。"""
    return causal_mask_offset(seq_len, seq_len)


def sliding_window_mask(seq_len: int, window: int) -> np.ndarray:
    """滑窗因果掩码：每个位置只能看最近 window 个位置（含自己）。"""
    i = np.arange(seq_len)[:, None]
    j = np.arange(seq_len)[None, :]
    return np.where((j <= i) & (j > i - window), 0.0, -np.inf)


def _selftest() -> None:
    harden_console()

    # 极端值也不能出 nan / inf
    x = np.array([1000.0, 1001.0, 999.0])
    assert np.all(np.isfinite(softmax(x))), "softmax 溢出"
    assert np.isclose(softmax(x).sum(), 1.0)

    # 与手写的朴素版本一致
    p = softmax(x)
    assert np.allclose(np.log(p), log_softmax(x))

    # softmax 保持单调：最大的 logit 得到最大的概率
    assert np.argmax(p) == np.argmax(x)

    # logsumexp 对全 -inf 的行返回 -inf（而不是 nan），调用方好兜底
    assert logsumexp(np.array([-np.inf, -np.inf])) == -np.inf

    # sigmoid 不溢出
    assert np.isclose(sigmoid(0.0), 0.5)
    assert sigmoid(1e6) == 1.0 and sigmoid(-1e6) < 1e-20

    # 因果掩码形状与可见性
    mm = causal_mask(4)
    assert mm.shape == (4, 4)
    assert np.allclose(mm[np.tril_indices(4)], 0.0)
    assert np.all(np.isneginf(mm[np.triu_indices(4, k=1)]))

    # Decode 一步：q_len=1, kv_len=5 → 只能看全部 5 个位置
    m1 = causal_mask_offset(1, 5)
    assert m1.shape == (1, 5) and np.all(m1 == 0.0)

    # Prefill 3 步、已有 2 个缓存位置 → 可见性逐行增长
    m2 = causal_mask_offset(3, 5)
    assert [int((row == 0).sum()) for row in m2] == [3, 4, 5]

    # 滑窗
    mw = sliding_window_mask(6, 2)
    assert np.allclose(mw[5][[4, 5]], 0.0) and np.isneginf(mw[5][3])

    print("common.py 自检通过：logsumexp / softmax / log_softmax / 掩码 ✓")


if __name__ == "__main__":
    _selftest()
