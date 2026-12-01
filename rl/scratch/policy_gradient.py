"""softmax 老虎机：策略梯度的精确值 vs REINFORCE 估计，以及基线降方差。


设定：5 臂老虎机，真实期望奖励 r 固定；策略 π_θ(a)=softmax(θ)_a。
目标 J(θ)=Σ_a π_θ(a) r(a)。

精确梯度（枚举所有臂）：
    ∂J/∂θ_i = π(i) ( r(i) − Σ_a π(a) r(a) )
REINFORCE 单样本估计（a~π）：
    ĝ_i = r(a) ( 1{a=i} − π(i) )
带基线（基线不引入偏差）：
    ĝ_i = ( r(a) − b ) ( 1{a=i} − π(i) )

运行自检：
"""

from __future__ import annotations

import numpy as np

from .common import harden_console, set_seed

K = 5
TRUE_R = np.array([1.0, 0.8, 0.5, 0.2, 0.0])


def softmax(theta: np.ndarray) -> np.ndarray:
    z = theta - theta.max()
    e = np.exp(z)
    return e / e.sum()


def exact_gradient(theta: np.ndarray, r: np.ndarray = TRUE_R) -> np.ndarray:
    """枚举所有动作算出的精确梯度 ∇_θ J。"""
    p = softmax(theta)
    return p * (r - p @ r)


def reinforce_samples(theta: np.ndarray, n: int, rng: np.random.Generator,
                      baseline: bool = False) -> np.ndarray:
    """采样 n 条 REINFORCE 估计，返回 [n, K]。

    基线取当前策略下的期望奖励 b = Σ π(a) r(a)，这是标量奖励下
    使估计方差最小的基线（与动作无关的常数都合法）。
    """
    p = softmax(theta)
    arms = rng.choice(K, size=n, p=p)
    rewards = TRUE_R[arms]
    onehot = np.zeros((n, K))
    onehot[np.arange(n), arms] = 1.0
    advantages = rewards - (p @ TRUE_R if baseline else 0.0)
    return advantages[:, None] * (onehot - p[None, :])


def _selftest() -> None:
    harden_console()
    rng = set_seed(0)

    theta = np.array([0.3, -0.2, 0.0, 0.1, -0.4])
    g_exact = exact_gradient(theta)

    # ① 精确梯度的两种算法一致：解析式 vs 枚举 E[r(a)∇logπ(a)]
    p = softmax(theta)
    g_enum = np.zeros(K)
    for a in range(K):
        grad_log = -p.copy()
        grad_log[a] += 1.0
        g_enum += p[a] * TRUE_R[a] * grad_log
    assert np.allclose(g_exact, g_enum), f"梯度定义不一致：{g_exact} vs {g_enum}"
    # 概率单纯形上的方向，分量和应为 0
    assert abs(g_exact.sum()) < 1e-12

    # ② REINFORCE（无基线）是精确梯度的无偏估计
    n = 200_000
    s_no = reinforce_samples(theta, n, rng, baseline=False)
    s_bl = reinforce_samples(theta, n, rng, baseline=True)
    assert np.allclose(s_no.mean(axis=0), g_exact, atol=0.02), \
        f"无基线估计有偏：{s_no.mean(axis=0)} vs {g_exact}"

    # ③ 加基线后仍然无偏
    assert np.allclose(s_bl.mean(axis=0), g_exact, atol=0.02), \
        f"基线引入了偏差：{s_bl.mean(axis=0)} vs {g_exact}"

    # ④ 基线降低方差（逐坐标方差之和）
    var_no = s_no.var(axis=0).sum()
    var_bl = s_bl.var(axis=0).sum()
    assert var_bl < 0.9 * var_no, f"基线没有降方差：{var_no:.4f} -> {var_bl:.4f}"

    # ⑤ 用精确梯度做上升，策略收敛到最优臂
    th = np.zeros(K)
    lr = 0.5
    for _ in range(600):
        th += lr * exact_gradient(th)
    p_star = softmax(th)
    assert int(np.argmax(p_star)) == int(np.argmax(TRUE_R)), f"没收敛到最优臂：{p_star}"
    assert p_star.max() > 0.99, f"策略未集中：{p_star}"

    print(f"真实期望奖励 r = {TRUE_R}")
    print(f"θ = {theta}")
    print("精确梯度       g =", np.round(g_exact, 6))
    print("REINFORCE 均值   =", np.round(s_no.mean(axis=0), 4), f"（{n} 样本）")
    print("带基线均值       =", np.round(s_bl.mean(axis=0), 4))
    print(f"方差（坐标和）：无基线 {var_no:.4f} / 带基线 {var_bl:.4f}"
          f"（降 {100*(1-var_bl/var_no):.1f}%）")
    print(f"梯度上升后 π* = {np.round(p_star, 4)}，最优臂 = {np.argmax(TRUE_R)}")
    print("\npolicy_gradient.py 自检通过：精确梯度一致、基线无偏且降方差、收敛到最优臂")


if __name__ == "__main__":
    _selftest()
