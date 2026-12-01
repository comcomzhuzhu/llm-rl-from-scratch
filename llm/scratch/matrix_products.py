"""矩阵乘法家族：7 种乘法的可运行对照 + RoPE 两种实现的等价验证。

整个 code/ 目录只依赖 numpy。

运行自检：
"""

from __future__ import annotations

import numpy as np

from .common import harden_console
from .positional import apply_rope, rope_frequencies, rotate_half

__all__ = [
    "inner",
    "outer",
    "gemm",
    "hadamard",
    "frobenius_inner",
    "rope_by_matmul",
    "rope_by_hadamard",
]


# ── 公式 ──────────────────────────────────────────────────────────
#   <a, b> = aᵀb = Σ_i a_i b_i          （1D 输入）
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 O(k)，无额外显存。是 GPU 上的归约（reduction），不是 GEMM。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 用 np.dot 处理 2D 输入 —— 那已经是矩阵乘，不是内积。
#   ② 想批量算而丢了前面的维度：用 (a*b).sum(-1) 而不是 a @ b。
def inner(a: np.ndarray, b: np.ndarray) -> float:
    """内积（点积）：[k] · [k] -> 标量。"""
    return float(np.dot(a, b))


# ── 公式 ──────────────────────────────────────────────────────────
#   (a bᵀ)_{ij} = a_i b_j              （形状 [m] · [n] -> [m, n]）
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间/显存 O(mn)。结果秩恒为 1：每行都只是 b 的倍数。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 以为外积能"混合信息"——它连一列与另一列都不相通。
#   ② 用 np.tile 手工拼 —— 直接用 [:, None] * [None, :] 广播即可。
def outer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """外积：秩 1 矩阵，SVD（W = Σ σ u vᵀ）的原子操作。"""
    return np.outer(a, b)


# ── 公式 ──────────────────────────────────────────────────────────
#   (AB)_{ij} = Σ_p A_{ip} B_{pj}      （形状 [m,k] · [k,n] -> [m,n]）
#   FLOPs = 2mnk
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 2mnk，显存 mn + 输入。唯一被 Tensor Core 优化到极致的乘法。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 用 * 当 @（同形时能跑，数值完全不对）。
#   ② 忘了 .T：nn.Linear 的权重是 [out, in]，正确是 x @ W.T。
def gemm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """矩阵乘（批量语义：@ 只作用在最后两维，前面的维度按广播配对）。"""
    return a @ b


# ── 公式 ──────────────────────────────────────────────────────────
#   (A ⊙ B)_{ij} = A_{ij} B_{ij}      （同形，或可广播）
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 mn，但**带宽受限**：读两份、写一份，没有数据复用。
#   这就是 RoPE 比"构造旋转矩阵再乘"快约 85 倍的原因（2d² -> 3d）。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 以为它是矩阵乘；② 形状不可广播时直接报错，别靠广播"碰巧对上"。
def hadamard(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """逐元素乘：不相邻的元素永远不相见，因此不能混合任何信息。"""
    return a * b


# ── 公式 ──────────────────────────────────────────────────────────
#   <A, B>_F = tr(AᵀB) = Σ_ij A_ij B_ij   （= 摊平后的普通内积）
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 mn，显存 O(1)（一次性归约）。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 与谱范数 σ_max 混淆（后者要 SVD，代价高得多）。
#   ② LoRA 里用 ||ΔW||_F 比较不同 r —— 先确认量纲一致。
def frobenius_inner(a: np.ndarray, b: np.ndarray) -> float:
    """Frobenius 内积：矩阵空间的"普通内积"，等于把两者摊平后点乘。"""
    return float(np.sum(a * b))


# ── 公式 ──────────────────────────────────────────────────────────
#   out = R_Θ · x，其中 R_Θ = diag(R(θ_1), …, R(θ_{d/2}))
#   第 j 对维度：out_j     = x_j·cos − x_{j+h}·sin
#                out_{j+h} = x_j·sin + x_{j+h}·cos
# ── 复杂度 ────────────────────────────────────────────────────────
#   构造 R 需要 O(T·d²) 显存与 2d² FLOPs/token —— **仅用于验证定义**，
#   生产实现必须用下面的 hadamard 版（3d FLOPs/token）。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 配对方式搞错（这里用"前后半配对"，与 positional.rotate_half 一致）。
#   ② 把 R 建成 [d, d] 后忘了对每个位置 t 取自己的一行 cos/sin。
def rope_by_matmul(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """用**完整旋转矩阵**做 RoPE（O(d²)，只作为定义参照）。

    x   : [B, n_heads, T, d]
    cos : [T, d//2]；sin 同形
    """
    t, d = x.shape[-2], x.shape[-1]
    half = d // 2
    r = np.zeros((t, d, d), dtype=x.dtype)
    idx = np.arange(half)
    r[:, idx, idx] = cos
    r[:, idx, idx + half] = -sin
    r[:, idx + half, idx] = sin
    r[:, idx + half, idx + half] = cos
    # 注意索引顺序 tji：R 的行下标是“输出维度”，所以 x 的 i 要缩并 R 的最后一维
    return np.einsum("...ti,tji->...tj", x, r)


# ── 公式 ──────────────────────────────────────────────────────────
#   RoPE(x) = x ⊙ cos + rotate_half(x) ⊙ sin
#   与 rope_by_matmul 数学等价，但只有 2 次 Hadamard + 1 次加法。
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 3d FLOPs/token，额外显存 d（rotate_half 的临时数组）。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① cos 没复制成 d 维（rotate_half 后是 [x1, x2]，需要 [c, c]）；
#   ② 符号写成逆旋转 —— 能跑、loss 也降，但位置语义全错。
def rope_by_hadamard(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """用 Hadamard 展开做 RoPE（O(d)，生产实现采用）。"""
    return apply_rope(x, cos, sin)


def _selftest() -> None:
    harden_console()
    rng = np.random.default_rng(0)

    # ① 内积的三种写法一致
    a, b = rng.normal(size=8), rng.normal(size=8)
    assert np.isclose(inner(a, b), (a * b).sum())
    assert np.isclose(inner(a, b), a @ b)

    # ② 外积秩恒为 1（SVD 只留一项就能精确重建）
    o = outer(a, b)
    assert o.shape == (8, 8)
    assert np.linalg.matrix_rank(o) == 1
    u, s, vt = np.linalg.svd(o)
    assert np.allclose(s[1:], 0.0, atol=1e-12)
    assert np.allclose(o, s[0] * np.outer(u[:, 0], vt[0]))

    # ③ GEMM 与 einsum、与朴素三重循环一致
    m, k, n = 2, 3, 4
    A, B = rng.normal(size=(m, k)), rng.normal(size=(k, n))
    naive = np.array([[sum(A[i, p] * B[p, j] for p in range(k)) for j in range(n)]
                      for i in range(m)])
    assert np.allclose(gemm(A, B), naive)
    assert np.allclose(np.einsum("ik,kj->ij", A, B), naive)

    # ④ Hadamard 与 GEMM 是两回事（同形方阵才能"都能跑"，结果必不相同）
    S = rng.normal(size=(4, 4))
    assert not np.allclose(hadamard(S, S), gemm(S, S))
    assert np.allclose(hadamard(S, S), S ** 2)              # 同形时就是平方

    # ⑤ 批量语义：@ 只作用最后两维，前面维度按广播配对
    q = rng.normal(size=(2, 3, 5, 4))
    kk = rng.normal(size=(2, 3, 4, 6))
    assert (q @ kk).shape == (2, 3, 5, 6)
    assert np.allclose((q @ kk)[0, 0], q[0, 0] @ kk[0, 0])

    # ⑥ Frobenius 内积 = 摊平点积 = tr(AᵀB)
    P, Q = rng.normal(size=(3, 5)), rng.normal(size=(3, 5))
    assert np.isclose(frobenius_inner(P, Q), (P.ravel() @ Q.ravel()))
    assert np.isclose(frobenius_inner(P, Q), np.trace(P.T @ Q))

    # ⑦ RoPE：完整旋转矩阵版 == Hadamard 展开版（数学等价）
    d_head, t = 8, 4
    cos, sin = rope_frequencies(d_head, 32)
    x = rng.normal(size=(2, 3, t, d_head))
    by_matmul = rope_by_matmul(x, cos[:t], sin[:t])
    by_hadamard = rope_by_hadamard(x, cos[:t], sin[:t])
    assert by_matmul.shape == x.shape
    assert np.allclose(by_matmul, by_hadamard, atol=1e-12)
    dev = float(np.abs(by_matmul - by_hadamard).max())

    # ⑧ RoPE 是纯旋转：模长不变；位置 0 不旋转
    assert np.allclose(np.linalg.norm(x, axis=-1), np.linalg.norm(by_hadamard, axis=-1))
    assert np.allclose(rope_by_hadamard(x[:, :, :1], cos[:1], sin[:1]), x[:, :, :1])

    # ⑨ rotate_half 就是把后一半取负挪到前面
    v = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.allclose(rotate_half(v), [-3.0, -4.0, 1.0, 2.0])

    print(f"RoPE 两种实现最大偏差：{dev:.2e}"
          "（两者用同一批 cos/sin，本例逐位相同；换 float32 会出现 1e-7 级差异）")
    big = 128
    print(f"d_h={big}：旋转矩阵 2d²={2 * big ** 2} FLOPs | "
          f"Hadamard 展开 3d={3 * big} FLOPs | 比值 {2 * big ** 2 / (3 * big):.0f}x")
    print("matrix_products.py 自检通过：内积 / 外积 / GEMM / Hadamard / "
          "Frobenius / bmm / RoPE 两版等价 ✓")


if __name__ == "__main__":
    _selftest()
