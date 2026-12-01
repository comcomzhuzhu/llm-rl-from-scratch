"""PPO 的裁剪替代目标：数值梯度、信任域边界与「clip ≠ KL 惩罚」。


目标（Schulman et al. 2017, arXiv:1707.06347, eq. 7）：
    L^CLIP(θ) = E_t [ min( r_t(θ) Â_t, clip(r_t(θ), 1−ε, 1+ε) Â_t ) ]
其中 r_t = π_θ(a_t|s_t) / π_{θ_old}(a_t|s_t)。

本例用一个二分类策略把 r 参数化出来：
    p = sigmoid(θ)，p_old = 0.5，r = p / p_old，dr/dθ = r(1−p)

三条要验证的事：
  ① 解析梯度 = 数值梯度（min + clip 的实现没写错）；
  ② 信任域外且方向上「不该再推」时梯度严格为 0 —— 这是 min 带来的，
     换成 max 就不会为 0；
  ③ clip 与 KL 惩罚是两种独立做法：同一点上 clip 梯度为 0，而 KL 惩罚项
     的梯度不为 0，两者不是同一条公式。

运行自检：
"""

from __future__ import annotations

import numpy as np

from .common import harden_console

EPS = 0.2
P_OLD = 0.5


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def ratio(theta: float) -> float:
    return sigmoid(theta) / P_OLD


def clip_objective(theta: float, adv: float, eps: float = EPS) -> float:
    r = ratio(theta)
    return min(r * adv, float(np.clip(r, 1 - eps, 1 + eps)) * adv)


def max_objective(theta: float, adv: float, eps: float = EPS) -> float:
    """把 min 换成 max —— 用来证明「梯度为 0」确实是 min 带来的。"""
    r = ratio(theta)
    return max(r * adv, float(np.clip(r, 1 - eps, 1 + eps)) * adv)


def kl_objective(theta: float, adv: float, beta: float, eps: float = EPS) -> float:
    """另一种做法：不加 clip，而是在目标里加 KL 惩罚。

        L^KL(θ) = r(θ) Â − β · KL(π_old ‖ π_θ)
    """
    p = sigmoid(theta)
    kl = P_OLD * np.log(P_OLD / p) + (1 - P_OLD) * np.log((1 - P_OLD) / (1 - p))
    return ratio(theta) * adv - beta * kl


def unclipped_derivative(theta: float, adv: float) -> float:
    """未裁剪的 ∂/∂θ [r Â] = Â · r(1−p)。"""
    p = sigmoid(theta)
    return adv * ratio(theta) * (1 - p)


def analytic_clip_derivative(theta: float, adv: float, eps: float = EPS) -> float:
    """裁剪目标的解析导数。

    A>0：r > 1+ε 时被截断 -> 0；否则 Â r(1−p)
    A<0：r < 1−ε 时被截断 -> 0；否则 Â r(1−p)
    """
    r = ratio(theta)
    if adv > 0 and r > 1 + eps:
        return 0.0
    if adv < 0 and r < 1 - eps:
        return 0.0
    return unclipped_derivative(theta, adv)


def numeric_grad(fn, theta: float, h: float = 1e-6) -> float:
    return (fn(theta + h) - fn(theta - h)) / (2 * h)


def _selftest() -> None:
    harden_console()

    # ① 解析梯度 = 数值梯度（覆盖 min 的三段）
    worst = 0.0
    for theta in np.linspace(-3.0, 3.0, 25):
        for adv in (-1.0, -0.3, 0.5, 2.0):
            g_num = numeric_grad(lambda t: clip_objective(t, adv), theta)
            g_ana = analytic_clip_derivative(theta, adv)
            worst = max(worst, abs(g_num - g_ana))
    assert worst < 1e-5, f"解析梯度与数值梯度不符，最大误差 {worst:.2e}"

    # ② 信任域外、方向正确的点，梯度严格为 0
    theta_up = 2.0                     # r = sigmoid(2)/0.5 ≈ 1.76 > 1.2
    theta_dn = -2.0                    # r ≈ 0.24 < 0.8
    assert ratio(theta_up) > 1 + EPS and ratio(theta_dn) < 1 - EPS
    g_up = analytic_clip_derivative(theta_up, adv=1.0)
    g_dn = analytic_clip_derivative(theta_dn, adv=-1.0)
    assert g_up == 0.0, f"A>0 且 r>1+ε 时梯度应为 0，实际 {g_up}"
    assert g_dn == 0.0, f"A<0 且 r<1−ε 时梯度应为 0，实际 {g_dn}"
    assert abs(numeric_grad(lambda t: clip_objective(t, 1.0), theta_up)) < 1e-4

    # 反例：同两个点上，换 max 梯度就不再是 0 —— 说明关键在 min
    g_max_up = numeric_grad(lambda t: max_objective(t, 1.0), theta_up)
    g_max_dn = numeric_grad(lambda t: max_objective(t, -1.0), theta_dn)
    assert g_max_up > 1e-3 and g_max_dn < -1e-3, (g_max_up, g_max_dn)

    # ③ clip 与 KL 惩罚是两种独立机制
    #    在 θ=2（clip 梯度 0）处，KL 惩罚目标的梯度不为 0
    beta = 1.0
    g_kl = numeric_grad(lambda t: kl_objective(t, 1.0, beta), theta_up)
    assert g_kl != 0.0 and abs(g_kl) > 1e-3, f"KL 目标的梯度不应为 0：{g_kl}"
    assert abs(g_kl - g_up) > 1e-2, "clip 与 KL 惩罚在同一点给出了相同梯度，需检查公式"

    # 信任域内部（r=1.1 < 1+ε）两者也不相等：KL 项按 β 拉回先验，clip 项不动
    theta_mid = 0.2
    assert 1 - EPS < ratio(theta_mid) < 1 + EPS
    g_clip_mid = analytic_clip_derivative(theta_mid, 1.0)
    g_kl_mid = numeric_grad(lambda t: kl_objective(t, 1.0, beta), theta_mid)
    assert abs(g_clip_mid - g_kl_mid) > 1e-3

    print(f"ε={EPS}, p_old={P_OLD}, r(θ)=sigmoid(θ)/p_old")
    print(f"  解析 vs 数值梯度最大误差：{worst:.2e}")
    print(f"  A>0, θ=2 (r={ratio(theta_up):.3f} > 1.2)：clip 梯度={g_up:.4f}，"
          f"max 版本={g_max_up:.4f}")
    print(f"  A<0, θ=-2 (r={ratio(theta_dn):.3f} < 0.8)：clip 梯度={g_dn:.4f}，"
          f"max 版本={g_max_dn:.4f}")
    print(f"  同一点 θ=2：KL 惩罚目标梯度={g_kl:.4f}（clip 为 0）")
    print(f"  θ=0.2（r={ratio(theta_mid):.3f}，域内）：clip 梯度={g_clip_mid:.4f}，"
          f"KL 目标梯度={g_kl_mid:.4f}")
    print("\nppo_clip.py 自检通过：梯度正确、信任域外梯度为 0、clip 与 KL 惩罚互相独立")


if __name__ == "__main__":
    _selftest()
