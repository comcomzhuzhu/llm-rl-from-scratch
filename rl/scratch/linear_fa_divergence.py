r"""Baird 反例：off-policy + 线性函数逼近 + 自举，半梯度 TD 发散。


设定：
  - 7 个状态，8 维特征，$\hat v_w(s)=w^\top x(s)$；
  - x(1..6) = 2·e_i（第 i 位为 2），x(7) = (1,1,1,1,1,1,1,1)；
  - 每个状态两个动作：solid 去状态 7，dashed 均匀去状态 1..6，奖励恒为 0；
  - 行为策略均匀选两个动作，目标策略恒选 solid（贪心），γ=0.99。

关键提醒：w=0 是所有奖励为 0 时的不动点，所以必须用非零初始权重才能看到发散。
本脚本用 w=(0,...,0,1,10) 作初始值，这是文献里的常用选择。

运行自检：
"""

from __future__ import annotations

import numpy as np

from .common import harden_console, set_seed

N_STATES = 7
N_FEATURES = 8
GAMMA = 0.99


def features() -> np.ndarray:
    """[7, 8] 特征矩阵。"""
    X = np.zeros((N_STATES, N_FEATURES))
    for i in range(6):
        X[i, i] = 2.0
    X[6, :] = 1.0
    return X


def init_weights() -> np.ndarray:
    """非零初始权重：w=0 是不动点，从 0 出发永远看不到发散。"""
    w = np.zeros(N_FEATURES)
    w[6] = 1.0
    w[7] = 10.0
    return w


def sample_transition(s: int, rng: np.random.Generator) -> int:
    """行为策略：solid / dashed 各 0.5；奖励恒 0。"""
    solid = rng.random() < 0.5
    return 6 if solid else int(rng.integers(6))


def semi_gradient_td(X: np.ndarray, steps: int = 5000, alpha: float = 0.01,
                     gamma: float = GAMMA, seed: int = 0,
                     w0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """半梯度 TD(0)：w <- w + α [r + γ ŵ(S') − ŵ(S)] ∇ŵ(S)。

    注意梯度项是 x(S)，目标里的 ŵ(S') 不求导 —— 这正是「半梯度」。
    返回 (最终权重, 每步的 ||w|| 轨迹)。
    """
    rng = set_seed(seed)
    w = init_weights() if w0 is None else w0.copy()
    norms = np.zeros(steps)
    for t in range(steps):
        s = int(rng.integers(N_STATES))
        s2 = sample_transition(s, rng)
        delta = gamma * (w @ X[s2]) - (w @ X[s])      # 奖励恒 0
        w = w + alpha * delta * X[s]
        norms[t] = np.linalg.norm(w)
    return w, norms


def expected_update(X: np.ndarray, w: np.ndarray, alpha: float = 0.01,
                    gamma: float = GAMMA) -> np.ndarray:
    """精确的 E[Δw]：对 7 个状态、2 个动作枚举期望（dashed 的下一状态取均值）。"""
    grad = np.zeros_like(w)
    for s in range(N_STATES):
        v_s = w @ X[s]
        v_solid = w @ X[6]                            # solid 必去状态 7
        v_dashed = np.mean([w @ X[j] for j in range(6)])  # 均匀去 1..6
        for v_next in (v_solid, v_dashed):            # 两个动作各 0.5
            grad += 0.5 * (gamma * v_next - v_s) * X[s]
    return alpha * grad / N_STATES


def _selftest() -> None:
    harden_console()
    X = features()

    # ① 特征形状与秩：7×8 且有线性相关，这是发散的结构前提
    assert X.shape == (7, 8)
    assert np.linalg.matrix_rank(X) == 7 < N_FEATURES, "特征必须线性相关（8 特征 > 7 状态）"

    # ② 精确期望 vs 蒙特卡洛估计（验证我们对更新的期望算对了）
    w_test = set_seed(3).normal(0, 0.5, N_FEATURES)
    E_analytic = expected_update(X, w_test)
    rng = set_seed(4)
    est = np.zeros(N_FEATURES)
    trials = 200_000
    for _ in range(trials):
        s = int(rng.integers(N_STATES))
        s2 = sample_transition(s, rng)
        est += (GAMMA * (w_test @ X[s2]) - (w_test @ X[s])) * X[s]
    est *= 0.01 / trials
    assert np.allclose(E_analytic, est, atol=2e-3), f"期望更新不符：\n{E_analytic}\n{est}"

    # ③ 反例主体：off-policy + 自举 + 线性 FA -> 发散
    w_div, norms_div = semi_gradient_td(X)
    n0, n_end = norms_div[0], norms_div[-1]
    assert n_end > 20 * n0, f"应当发散：初始 {n0:.2f} -> 末态 {n_end:.2f}"
    # 尾部是单调加速的（指数增长）
    tail = norms_div[-1000:]
    assert tail[-1] > 2 * tail[0], f"尾部应持续增长：{tail[0]:.2f} -> {tail[-1]:.2f}"

    # ④ 去掉自举（γ=0，奖励恒 0）就变回真梯度下降：V 收敛到 0。
    #    注意权重本身有非唯一解（V=0 的解集是 X 的零空间 span(e_6-e_7)），
    #    所以只能断言值函数收敛，不能断言 w→0。
    w_nb, norms_nb = semi_gradient_td(X, steps=20_000, gamma=0.0)
    V_nb = X @ w_nb
    assert np.max(np.abs(V_nb)) < 1e-3, f"γ=0 时值函数应收敛到 0：{V_nb}"
    assert norms_nb[-1] < 0.8 * norms_nb[0], \
        f"γ=0 时权重应有界：{norms_nb[0]:.3f} -> {norms_nb[-1]:.3f}"

    print("Baird 反例：7 状态 / 8 特征 / 奖励恒 0 / γ=0.99 / α=0.01 / 非零初值")
    print("  step        ||w||")
    for i in (0, 1000, 2000, 3000, 4000, 4999):
        print(f"  {i:>5d}   {norms_div[i]:12.2f}")
    print(f"  -> off-policy 半梯度 TD：||w|| {n0:.2f} -> {n_end:.1f}（发散）")
    print(f"  -> γ=0（去掉自举）  ：||w|| {norms_nb[0]:.2f} -> {norms_nb[-1]:.2f}，"
          f"max|V|={np.max(np.abs(V_nb)):.1e}（有界，V→0）")
    print("\nlinear_fa_divergence.py 自检通过：期望更新精确、off-policy 发散、去掉自举即收敛")


if __name__ == "__main__":
    _selftest()
