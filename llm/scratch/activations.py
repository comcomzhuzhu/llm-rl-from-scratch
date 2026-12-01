"""激活函数：ReLU / GELU / SiLU(Swish) / GLU / SwiGLU。

运行自检：
"""

from __future__ import annotations

import math

import numpy as np

from .common import harden_console

__all__ = ["relu", "gelu", "gelu_exact", "silu", "swish",
           "glu", "swiglu", "softplus"]


def relu(x: np.ndarray) -> np.ndarray:
    """ReLU：max(0, x)。在 0 点不可导，负数区梯度恒为 0（可能"神经元死亡"）。"""
    return np.maximum(x, 0.0)


# ── 公式 ──────────────────────────────────────────────────────────
#   GELU(x) ≈ 0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))
#   精确形式：GELU(x) = x·Φ(x)，Φ 为标准正态 CDF。
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 O(n)，但包含 exp/tanh 等超越函数 —— 在 FFN 里它是纯 memory-bound，
#   所以实际耗时≈读一遍 d_ff 长度的向量。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 把 tanh 近似和精确版混用做对比测试（两者最大差 ~1e-3，不会 toclose）。
#   ② 误以为 GELU 能避免“神经元死亡”（它只是小负值有微小梯度，大负值同样死）。
def gelu(x: np.ndarray) -> np.ndarray:
    """GELU 的 tanh 近似（BERT / 多数实现默认用这个）。

        GELU(x) ≈ 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
    """
    x = np.asarray(x, dtype=np.float64)
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x ** 3)))


def gelu_exact(x: np.ndarray) -> np.ndarray:
    """GELU 的精确形式：x * Phi(x)，Phi 是标准正态 CDF。"""
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def softplus(x: np.ndarray) -> np.ndarray:
    """softplus(x) = log(1 + e^x)，写成 np.logaddexp 更稳定。"""
    return np.logaddexp(0.0, np.asarray(x, dtype=np.float64))


# ── 公式 ──────────────────────────────────────────────────────────
#   SiLU(x) = Swish(x) = x·σ(x)，导数 σ(x) + x·σ(x)(1−σ(x))
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 O(n)，一次 sigmoid（比 GELU 的 tanh 略便宜）。
#   现代 LLM 的 FFN 选它，主要是因为它与“门控”乘起来就是 SwiGLU。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 写成 x*sigmoid(−x)（符号反了，变成 x·(1−σ(x))）。
#   ② 与 Swish-β 混淆：一般 β=1；扫 β 是研究性超参，不是默认做法。
def silu(x: np.ndarray) -> np.ndarray:
    """SiLU(x) = x * sigmoid(x)，也叫 Swish（beta=1）。"""
    x = np.asarray(x, dtype=np.float64)
    return x / (1.0 + np.exp(-np.clip(x, -60, 60)))


# Swish 就是带 beta 参数的 SiLU：beta=1 时完全等价
swish = silu


def glu(x: np.ndarray, w_gate: np.ndarray, w_value: np.ndarray,
        act=silu) -> np.ndarray:
    """GLU 家族的一般形式：act(x W_gate) ⊙ (x W_value)。

    激活只作用于门控分支，然后与值分支**逐元素相乘**。
    """
    return act(x @ w_gate.T) * (x @ w_value.T)


# ── 公式 ──────────────────────────────────────────────────────────
#   GLU(x) = σ(x W_gate) ⊙ (x W_value)
#   SwiGLU = SiLU(x W_gate) ⊙ (x W_up)   ← 把 σ 换成 SiLU 就是 SwiGLU
# ── 复杂度 ────────────────────────────────────────────────────────
#   三个矩阵（gate/up/down）而不是两个 → 同样参数量下 d_ff 要乘 2/3，
#   即 d_ff = 8d/3 才能与标准 FFN 的 4d 持平（见 ffn.py 的验算）。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 写成加法而不是逐元素乘（门控的“门”语义就没了）。
#   ② 只给 gate 分支做激活，up 分支也做了（多一次激活，且语义不同）。
#   ③ d_ff 照旧用 4d → 参数量直接多 50%，显存/算力预算全错。
def swiglu(x: np.ndarray, w_gate: np.ndarray, w_up: np.ndarray) -> np.ndarray:
    """SwiGLU 的"门控部分"：SiLU(x W_gate) ⊙ (x W_up)。

    完整的 FFN 还要再右乘 W_down（见 ffn.py）。
    """
    return silu(x @ w_gate.T) * (x @ w_up.T)


def _selftest() -> None:
    harden_console()
    x = np.array([-3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0])

    # ReLU：负半轴为 0
    assert np.allclose(relu(x), np.maximum(x, 0.0))

    # GELU 两种实现几乎一致；且在 x<0 处不像 ReLU 那样完全归零
    assert np.max(np.abs(gelu(x) - gelu_exact(x))) < 1e-3
    assert gelu(np.array([-0.5]))[0] < 0 < gelu(np.array([0.5]))[0]

    # SiLU：同样在负半轴有非零（小）输出
    assert silu(np.array([-1.0]))[0] < 0 < silu(np.array([1.0]))[0]

    # 数值不溢出
    big = np.array([-1e4, 1e4])
    assert np.all(np.isfinite(silu(big)))
    assert np.all(np.isfinite(softplus(big)))

    # softplus 是 softplus(x) 的导数性质的近似：x 很大时 ≈ x
    assert abs(softplus(np.array([50.0]))[0] - 50.0) < 1e-9

    # SwiGLU：形状与逐元素门控
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 5, 8))
    wg = rng.normal(0, 0.1, (16, 8))
    wu = rng.normal(0, 0.1, (16, 8))
    out = swiglu(x, wg, wu)
    assert out.shape == (2, 5, 16)
    assert np.allclose(out, silu(x @ wg.T) * (x @ wu.T))

    # 门控的关键性质：值分支为 0 时输出全 0（相乘而不是相加）
    assert np.allclose(swiglu(x, wg, np.zeros_like(wu)), 0.0)

    # GLU 用不同激活函数时结果不同，说明 act 是可插拔的
    wv = rng.normal(0, 0.1, (16, 8))
    assert not np.allclose(glu(x, wg, wv, act=silu), glu(x, wg, wv, act=relu))

    print("activations.py 自检通过：ReLU / GELU / SiLU / GLU / SwiGLU ✓")


if __name__ == "__main__":
    _selftest()
