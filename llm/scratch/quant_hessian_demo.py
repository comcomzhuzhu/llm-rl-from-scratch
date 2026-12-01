"""GPTQ 的「补偿多少」从哪来：二阶信息（输入二阶矩）决定误差往哪搬。


公式
----
一个 Linear 层：W 形状 [m, n]（dim0 = 输出通道 m 个，dim1 = 输入通道 n 个），
校准激活 X 形状 [n, p]（p 个 Token）。量化的目标只有输出误差：

    L(What) = ||(W - What) X||_F^2 = sum_r  e_r^T S e_r
    S = X X^T / p  (n x n)          e_r = What[r, :] - W[r, :]

j 是刚被量化的输入通道，e_j = What[:, j] - W[:, j] 是那一整段的误差：

    补偿量      Delta_k = e_j * [S^-1]_{jk} / [S^-1]_{jj}      (k > j)
    残差        dL_j    = ||e_j||^2 / [S^-1]_{jj}
                        = ||e_j||^2 * Var(x_j | x_{!=j})
    系数身份    [S^-1]_{jk} / [S^-1]_{jj} = -beta_k
                （beta = x_j 对其它通道做最小二乘回归的系数）

第二条的等号是 Schur 补：1/[S^-1]_{jj} = S_jj - S_{j,!} S_{!!}^-1 S_{!j}。
所以「补偿」= 一次多元最小二乘回归，「伤害」= 回归残差方差，两者同源。

复杂度
------
求逆 / Cholesky：O(n^3)；逐通道补偿：每通道 O(n^2)，整层 O(n^3)；
显存：S 与 S^-1 各 n^2 个数。Qwen3-0.6B 最大 n = 3072（down_proj），
fp16 下一个 S 占 3072^2 * 2 B = 18.9 MB。
本文件直接求逆以保持可读，真实实现用 Cholesky 因子逐通道更新（等价）。

常见写错的地方
--------------
1. 把 S 当成 W 的函数：S 只由校准激活决定，与 W 的数值无关。所以 GPTQ
   不需要反向传播、不需要梯度，一次校准前向就够了。
2. 用对角 S 做补偿：S 对角意味着 S^-1 也对角，补偿系数恒为 0，
   GPTQ 精确退化为 RTN（本文件有断言）。
3. 符号写反：补偿量与 (w_j - w^_j) 同号、与 e_j = w^_j - w_j 反号。
   写反不会报错，只会让误差从 0.36 倍变成 1.64 倍 —— 比不补偿还差。
4. 以为样本少会让 S 奇异：p 远大于 n，S 满秩；病态来自通道共线
   （rho -> 1 时 [S^-1]_{jj} -> 0），必须加 damp = lambda * mean(diag S) * I 截断。

运行
----
"""

from __future__ import annotations

import unicodedata

import numpy as np

from .common import harden_console


# ---------------------------------------------------------------- 量化原语
def sym_quant(w: np.ndarray, bits: int = 4) -> tuple[np.ndarray, float]:
    """对称均匀量化：w^ = s * round(w / s)，s = max|w| / (2^(b-1) - 1)。

    这里对一整条 dim1 切片（m 个数）共用一个 scale，即论文的 per-channel
    scale（按输入通道切）。真实 GPTQ 再按 group=128 细分以压小 s，
    那一步只影响单次误差的大小，不影响补偿系数的推导。
    """
    w = np.asarray(w, dtype=np.float64)
    qmax = 2 ** (bits - 1) - 1
    s = float(np.abs(w).max()) / qmax
    if s == 0.0:
        return np.zeros_like(w), 0.0
    return np.round(w / s) * s, s


def activation_hessian(X: np.ndarray) -> np.ndarray:
    """S = X X^T / p。X 形状 [n, p]：dim0 = 输入通道，dim1 = 校准 Token。

    除不除 p 不影响任何补偿系数（它只是损失的一个常数刻度），
    这里保留平均是为了让 S 的量级与相关系数同阶，便于断言与阅读。
    """
    X = np.asarray(X, dtype=np.float64)
    return X @ X.T / X.shape[1]


def _dampen(S: np.ndarray, damp: float) -> np.ndarray:
    """S <- S + damp * mean(diag S) * I，与 GPTQ 实现的加阻尼方式一致。"""
    S = np.array(S, dtype=np.float64, copy=True)
    if damp > 0.0:
        S[np.diag_indices_from(S)] += damp * float(np.mean(np.diag(S)))
    return S


# ---------------------------------------------------------------- 三条读数
# ── 公式 ──────────────────────────────────────────────────────────
#   energy_j   = S_jj                    边际二阶矩（这个通道的输入有多响）
#   cond_var_j = 1 / [S^-1]_{jj}         Schur 补 = Var(x_j | x_{!=j})
#   coef[j,k]  = -[S^-1]_{jk}/[S^-1]_{jj} = beta_k（最小二乘回归系数）
# ── 复杂度 ────────────────────────────────────────────────────────
#   一次求逆 O(n^3)，之后每个通道三次 O(n) 查表；n=3072 时逆本身约 1e10 flops。
# ── 常见写错 ──────────────────────────────────────────────────────
#   把 cond_var 写成 S_jj：那等于假设通道互不相关，系数全 0、退化成 RTN。
def second_order_metrics(S: np.ndarray) -> dict[str, np.ndarray]:
    """把 S 翻译成三条可读的物理量。"""
    S = np.asarray(S, dtype=np.float64)
    Sinv = np.linalg.inv(S)
    diag_inv = np.diag(Sinv)
    return {
        "S": S,
        "Sinv": Sinv,
        "energy": np.diag(S),                    # 边际二阶矩
        "cond_var": 1.0 / diag_inv,              # 条件方差 = 量化伤害系数
        "coef": -Sinv / diag_inv[:, None],       # coef[j, k]：j 的误差搬给 k 的比例
    }


def ols_coef(S: np.ndarray, j: int) -> np.ndarray:
    """x_j 对其它通道的最小二乘回归系数（不含 j 自己），用正规方程直接解。

    与解析式 -[S^-1]_{jk}/[S^-1]_{jj} 是两条独立路径，用来互相校验。
    """
    idx = [k for k in range(S.shape[0]) if k != j]
    return np.linalg.solve(S[np.ix_(idx, idx)], S[idx, j])


# ---------------------------------------------------------------- 单通道
def compensate_single(S: np.ndarray, e: np.ndarray, j: int,
                      damp: float = 0.0) -> tuple[np.ndarray, float]:
    """只量化了通道 j（误差 e = What[:, j] - W[:, j]），把误差搬给 k > j。

    返回 (误差矩阵 E, 理论残差)。E 形状 [m, n]，只填 j 与 j 之后。
    """
    S = _dampen(S, damp)
    Sinv = np.linalg.inv(S)
    m, n = e.shape[0], S.shape[0]
    E = np.zeros((m, n))
    E[:, j] = e
    E[:, j + 1:] = np.outer(e, Sinv[j, j + 1:] / Sinv[j, j])
    return E, float(e @ e) / Sinv[j, j]


def out_error(W: np.ndarray, Wq: np.ndarray, S: np.ndarray) -> float:
    """输出误差 L = sum_r e_r^T S e_r（e = W^ - W）。"""
    E = np.asarray(Wq, dtype=np.float64) - np.asarray(W, dtype=np.float64)
    return float(np.einsum("ri,ij,rj->", E, S, E))


# ---------------------------------------------------------------- 完整 GPTQ
# ── 公式 ──────────────────────────────────────────────────────────
#   逐通道 j：quant -> 记录 e = W[:,j] - What[:,j]
#              -> W[:, k] -= e * [G]_{jk}/[G]_{jj}     (k > j)
#              -> G[!] -= G[!j] G[j!] / G_jj           (Schur 补递推)
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 O(n^3 + m n^2)：逆/递推是 n^3，改写权重是 m n^2；
#   显存 O(n^2 + m n)：G 一份 n^2，权重 m n。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 每步重新求逆：结果对，但 O(n^4)，3072 维要跑几小时；
#   ② 忘记在 act_order 之后把通道逆置换回来，量化值会错位到别的输入通道。
def gptq_quantize(W: np.ndarray, S: np.ndarray, bits: int = 4,
                  damp: float = 0.01, act_order: bool = True) -> np.ndarray:
    """完整 GPTQ：逐输入通道量化 + 按 S^-1 的一行把误差搬给未量化通道。

    act_order 与 AutoGPTQ 一致：按 diag(S) 从大到小重排处理顺序，
    让条件方差大的敏感通道最早拿到后续通道去承接误差。
    """
    W = np.asarray(W, dtype=np.float64)
    m, n = W.shape
    Sd = _dampen(S, damp)
    perm = np.argsort(-np.diag(Sd)) if act_order else np.arange(n)
    Wp = W[:, perm].copy()
    G = np.linalg.inv(Sd[np.ix_(perm, perm)])
    Q = np.zeros_like(Wp)

    for j in range(n):
        q, _ = sym_quant(Wp[:, j], bits)
        Q[:, j] = q
        if j + 1 == n:
            break
        err = Wp[:, j] - q                                   # 符号与论文一致
        row = G[j, j + 1:].copy()
        Wp[:, j + 1:] -= np.outer(err, row / G[j, j])         # 补偿
        G[j + 1:, j + 1:] -= np.outer(G[j + 1:, j], row) / G[j, j]   # Schur 补

    out = np.zeros_like(Q)
    out[:, perm] = Q
    return out


# ---------------------------------------------------------------- 成本账
LAYERS = 28
# (名字, n = 输入通道, m = 输出通道)，Qwen3-0.6B：d=1024, d_ff=3072,
# n_h=16, n_kv=8, head_dim=128
QWEN3_LINEARS = [
    ("q_proj", 1024, 2048),
    ("k_proj", 1024, 1024),
    ("v_proj", 1024, 1024),
    ("o_proj", 2048, 1024),
    ("gate_proj", 1024, 3072),
    ("up_proj", 1024, 3072),
    ("down_proj", 3072, 1024),
]


def _fmt_mib(nbytes: float) -> str:
    return f"{nbytes / 2 ** 20:6.1f} MiB"


def cost_rows() -> list[list[str]]:
    """L 层重复同一个 linear，给出 S 的显存与三次项算力。"""
    rows = []
    for name, n, m in QWEN3_LINEARS:
        s_bytes = n * n * 2 * LAYERS                    # fp16 的 S，全层合计
        flops = n ** 3 / 3 * LAYERS                     # Cholesky 主导项
        rows.append([name, str(n), str(m), _fmt_mib(s_bytes), f"{flops / 1e9:,.0f} G"])
    return rows


def _width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def _table(head: list[str], rows: list[list[str]]) -> None:
    widths = [max(_width(h), max((_width(r[i]) for r in rows), default=0))
              for i, h in enumerate(head)]
    print("  ".join(h + " " * (w - _width(h)) for h, w in zip(head, widths)))
    print("-".join("-" * (w + 1) for w in widths))
    for r in rows:
        print("  ".join(c + " " * (w - _width(c)) for c, w in zip(r, widths)))


# ---------------------------------------------------------------- 自检
S3 = np.array([[1.0, 0.8, 0.0],
               [0.8, 1.0, 0.0],
               [0.0, 0.0, 1.0]])
W3 = np.array([[0.81, -0.35, 0.12],
               [-0.62, 0.47, -0.90],
               [0.25, 0.73, 0.44],
               [0.98, -0.11, 0.66]])


def _selftest() -> None:
    harden_console()
    np.set_printoptions(precision=4, suppress=True)
    print("=" * 78)
    print("GPTQ 二阶信息自检：Hessian 决定「补偿多少」")
    print("=" * 78)

    # ---- 0. S 从哪来：从 p 个校准 Token 估出 X X^T / p
    X = np.random.default_rng(0).multivariate_normal(np.zeros(3), S3, size=20000).T
    S_hat = activation_hessian(X)
    assert np.allclose(S_hat, S3, atol=0.03), S_hat
    print(f"0. 2 万个校准 Token 估出 S，与真值最大偏差 "
          f"{np.abs(S_hat - S3).max():.4f} ✓")

    # ---- 1. 系数身份：-[S^-1]_{jk}/[S^-1]_{jj} 就是最小二乘回归系数
    rho = 0.8
    S2 = np.array([[1.0, rho], [rho, 1.0]])
    m2 = second_order_metrics(S2)
    c = m2["coef"][0, 1]
    beta = ols_coef(S2, 0)[0]
    assert np.isclose(c, beta) and np.isclose(c, rho), (c, beta)
    print(f"1. 补偿系数 {c:.4f} == 最小二乘回归系数 {beta:.4f} == rho {rho} ✓")

    # ---- 2. 条件方差：1/[S^-1]_{jj} = Var(x_j | x_!=j) = 1 - rho^2
    cond = m2["cond_var"][0]
    assert np.isclose(cond, 1.0 - rho ** 2), cond
    assert np.isclose(cond, S2[0, 0] - S2[0, 1] ** 2 / S2[1, 1])
    print(f"2. 条件方差 {cond:.4f} == 1 - rho^2 == Schur 补 ✓")

    # ---- 3. 单通道一次补偿：误差比精确等于 1 - rho^2
    q0, _ = sym_quant(W3[:, 0], 4)
    e0 = q0 - W3[:, 0]
    E_rtn = np.zeros_like(W3)
    E_rtn[:, 0] = e0
    E_fix, theory = compensate_single(S3, e0, 0)
    err_rtn, err_fix = out_error(W3, W3 + E_rtn, S3), out_error(W3, W3 + E_fix, S3)
    assert np.isclose(err_fix, theory, rtol=1e-12), (err_fix, theory)
    ratio = err_fix / err_rtn
    assert np.isclose(ratio, 1.0 - rho ** 2, rtol=1e-2), ratio
    print(f"3. 单通道：RTN {err_rtn:.6f} -> 补偿后 {err_fix:.6f}，"
          f"理论 {theory:.6f}，比值 {ratio:.4f} ≈ 1-rho^2={1 - rho ** 2:.2f} ✓")

    # ---- 4. 独立路径校验：每个输出通道直接解正规方程，累加应等于分块逆公式
    beta = ols_coef(S3, 0)                       # 长度 n-1，与 m 无关
    res = 0.0
    for r in range(e0.shape[0]):
        v_vec = np.concatenate(([e0[r]], -e0[r] * beta))
        res += float(v_vec @ S3 @ v_vec)
    assert np.isclose(res, theory, rtol=1e-12), (res, theory)
    print(f"4. 正规方程逐通道解出的最优残差 {res:.6f} == 分块逆公式 {theory:.6f} ✓")

    # ---- 5. 退化判据：S 对角 ⇒ GPTQ 与 RTN 逐元素相等
    S_diag = np.diag(np.diag(S3))
    q_rtn = np.stack([sym_quant(W3[:, j], 4)[0] for j in range(W3.shape[1])], axis=1)
    q_gptq_diag = gptq_quantize(W3, S_diag, damp=0.0, act_order=False)
    assert np.array_equal(q_rtn, q_gptq_diag), (q_rtn, q_gptq_diag)
    print("5. S 对角时 GPTQ 与 RTN 逐元素相等（补偿系数恒为 0）✓")

    # ---- 6. 完整流程：GPTQ 严格优于 RTN，act_order 与 damp 都参与
    err_r = out_error(W3, q_rtn, S3)
    q_g = gptq_quantize(W3, S3, damp=0.01, act_order=True)
    q_gn = gptq_quantize(W3, S3, damp=0.01, act_order=False)
    err_g, err_gn = out_error(W3, q_g, S3), out_error(W3, q_gn, S3)
    assert err_g < err_r and err_gn < err_r, (err_g, err_gn, err_r)
    print(f"6. 全通道 4bit：RTN {err_r:.6f}；GPTQ {err_g:.6f}；"
          f"GPTQ(no act_order) {err_gn:.6f} ✓")

    # ---- 7. damp 极大 ⇒ 补偿被截断 ⇒ 退回 RTN
    q_heavy = gptq_quantize(W3, S3, damp=1e6, act_order=True)
    err_heavy = out_error(W3, q_heavy, S3)
    assert np.isclose(err_heavy, err_r, rtol=1e-6), (err_heavy, err_r)
    print(f"7. damp=1e6：误差 {err_heavy:.6f} 回到 RTN {err_r:.6f} ✓")

    # ---- 8. 刻度无关：把 S 换成 2S，补偿系数不变（笔记里的 H=2XX^T 只是口径）
    coef_S = second_order_metrics(S3)["coef"]
    coef_2S = second_order_metrics(2.0 * S3)["coef"]
    assert np.allclose(coef_S, coef_2S, rtol=1e-12)
    assert not np.allclose(second_order_metrics(S3)["cond_var"],
                           second_order_metrics(2.0 * S3)["cond_var"])
    print("8. S 与 2S：补偿系数相同、损失刻度差 2 倍（口径差异只影响绝对值）✓")

    # ---- 9. act_order 只是重排 + 逆置换：换个对角顺序后必须严格等价
    S_ord = np.array([[0.6, 0.0, 0.0],
                      [0.0, 2.0, 1.2],
                      [0.0, 1.2, 1.0]])
    perm = np.argsort(-np.diag(_dampen(S_ord, 0.01)))
    assert perm.tolist() != [0, 1, 2]                  # 对角非单调，置换才有意义
    q_act = gptq_quantize(W3, S_ord, damp=0.01, act_order=True)
    q_ref = gptq_quantize(W3[:, perm], S_ord[np.ix_(perm, perm)],
                          damp=0.01, act_order=False)
    q_back = np.zeros_like(q_ref)
    q_back[:, perm] = q_ref
    assert np.allclose(q_act, q_back, atol=1e-12), (q_act, q_back)
    err_act = out_error(W3, q_act, S_ord)
    err_noact = out_error(W3, gptq_quantize(W3, S_ord, damp=0.01, act_order=False), S_ord)
    assert err_act < out_error(W3, q_rtn, S_ord)
    print(f"9. act_order perm={perm.tolist()}：与「重排矩阵 + 逆置换」逐元素相等"
          f"（最大差 {np.abs(q_act - q_back).max():.1e}）；误差 {err_act:.6f} 与"
          f"不重排 {err_noact:.6f} 相同（本例通道 0 独立，挪到末尾不改变结果）✓")

    # ---- 10. 成本账：0.6B 的三次项总量落在 0.4 TFLOP 量级
    total = sum(n ** 3 / 3 * LAYERS for _, n, _ in QWEN3_LINEARS)
    assert 3e11 < total < 5e11, total
    assert max(n for _, n, _ in QWEN3_LINEARS) == 3072
    print(f"10. Cholesky 主导项全模型 {total / 1e12:.2f} TFLOP；"
          f"最大 S 单层 {3072 ** 2 * 2 / 2 ** 20:.1f} MiB（fp16）✓")

    # ---- 表一：三条读数
    print("\n[三条读数] 同一个 S 上，三个量各自回答什么")
    met = second_order_metrics(S3)
    partner = {0: 1, 1: 0, 2: -1}
    rows = [[f"通道 {j}", f"{met['energy'][j]:6.3f}", f"{met['cond_var'][j]:6.4f}",
             f"{met['coef'][j, partner[j]] if partner[j] >= 0 else 0.0:7.4f}"]
            for j in range(3)]
    _table(["位置", "能量 S_jj", "条件方差", "承接比例"], rows)
    print("  通道 2 与其它通道无关：条件方差 = 能量 = 1，承接比例 0。")

    # ---- 表二：单通道实验
    print("\n[单通道] 只把通道 0 量化成 4bit，其余通道不动")
    _table(["做法", "输出误差", "相对 RTN"],
           [["RTN 不补偿", f"{err_rtn:.6f}", "1.0000"],
            ["按 S^-1 一行补偿", f"{err_fix:.6f}", f"{ratio:.4f}"],
            ["理论值 e2/[S^-1]00", f"{theory:.6f}", f"{1 - rho ** 2:.4f}"]])

    # ---- 表三：完整量化
    print("\n[全通道 4bit] 四条路线对比，同一份 W、同一个 S")
    _table(["做法", "输出误差", "相对 RTN"],
           [["RTN", f"{err_r:.6f}", "1.0000"],
            ["GPTQ act_order", f"{err_g:.6f}", f"{err_g / err_r:.4f}"],
            ["GPTQ no_act", f"{err_gn:.6f}", f"{err_gn / err_r:.4f}"],
            ["GPTQ damp=1e6", f"{err_heavy:.6f}", f"{err_heavy / err_r:.4f}"]])

    # ---- 表四：成本账
    print("\n[成本账] Qwen3-0.6B：28 层，S 与其三次项算力（fp16）")
    _table(["linear", "n", "m", "28 层 S 合计", "n^3/3 * 28"], cost_rows())
    print("  S 只与 n 有关，与 m 无关：同一个补偿系数可用于全部 m 个输出通道。")
    print("\nGPTQ 二阶信息自检通过：系数身份 / 条件方差 / 退化判据 / damp / 成本账 ✓")


def main() -> None:
    harden_console()
    _selftest()


if __name__ == "__main__":
    main()
