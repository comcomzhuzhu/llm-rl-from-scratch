"""GAE（Generalized Advantage Estimation）：递推、显式求和与两个端点。


定义：
    δ_t = R_{t+1} + γ V(S_{t+1}) − V(S_t)
    A_t = Σ_{l≥0} (γλ)^l δ_{t+l}
递推形式（实现里用的就是它）：
    A_t = δ_t + γλ A_{t+1},   A_{T-1} = δ_{T-1}

端点：
    λ=0  -> A_t = δ_t                     （单步 TD 误差）
    λ=1  -> A_t = G_t − V(S_t)            （蒙特卡洛优势）

运行自检：
"""

from __future__ import annotations

import numpy as np

from .common import harden_console, set_seed


def advantages(rewards: np.ndarray, values: np.ndarray, gamma: float, lam: float,
               last_value: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """返回 (优势 A_t, TD 误差 δ_t)。

    values 是轨迹上每个状态的价值 V(S_t)，last_value = V(S_T)（终止为 0）。
    """
    T = len(rewards)
    deltas = np.zeros(T)
    for t in range(T):
        v_next = values[t + 1] if t + 1 < T else last_value
        deltas[t] = rewards[t] + gamma * v_next - values[t]
    adv = np.zeros(T)
    acc = 0.0
    for t in reversed(range(T)):
        acc = deltas[t] + gamma * lam * acc
        adv[t] = acc
    return adv, deltas


def explicit_advantages(rewards: np.ndarray, values: np.ndarray, gamma: float,
                        lam: float, last_value: float = 0.0) -> np.ndarray:
    """按定义直接展开求和：A_t = Σ_l (γλ)^l δ_{t+l}（不用递推）。"""
    T = len(rewards)
    deltas = np.zeros(T)
    for t in range(T):
        v_next = values[t + 1] if t + 1 < T else last_value
        deltas[t] = rewards[t] + gamma * v_next - values[t]
    adv = np.zeros(T)
    for t in range(T):
        for l in range(T - t):
            adv[t] += (gamma * lam) ** l * deltas[t + l]
    return adv


def discounted_returns(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """G_t = Σ_{l≥0} γ^l R_{t+l+1}（蒙特卡洛回报）。"""
    T = len(rewards)
    G = np.zeros(T)
    acc = 0.0
    for t in reversed(range(T)):
        acc = rewards[t] + gamma * acc
        G[t] = acc
    return G


def _selftest() -> None:
    harden_console()
    rng = set_seed(0)

    T = 12
    gamma = 0.99
    rewards = rng.normal(0, 1, T)
    values = rng.normal(0, 1, T)
    last_value = 0.0

    # ① 递推 = 显式求和
    adv_rec, deltas = advantages(rewards, values, gamma, 0.95, last_value)
    adv_exp = explicit_advantages(rewards, values, gamma, 0.95, last_value)
    assert np.allclose(adv_rec, adv_exp), f"递推与展开不一致：\n{adv_rec}\n{adv_exp}"

    # ② λ=0：A_t 精确等于 TD 误差 δ_t
    adv0, _ = advantages(rewards, values, gamma, 0.0, last_value)
    assert np.allclose(adv0, deltas), "λ=0 应退化为单步 TD 误差"

    # ③ λ=1：A_t 精确等于 G_t − V(S_t)
    adv1, _ = advantages(rewards, values, gamma, 1.0, last_value)
    G = discounted_returns(rewards, gamma)
    assert np.allclose(adv1, G - values), f"λ=1 应退化为 MC 优势：\n{adv1}\n{G - values}"

    # ④ 端点之间的单调过渡：λ 越大，A 与 MC 优势的偏差越小
    gaps = [np.max(np.abs(advantages(rewards, values, gamma, lam, last_value)[0]
                          - (G - values)))
            for lam in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert all(a > b for a, b in zip(gaps, gaps[1:])), f"偏差应随 λ 单调下降：{gaps}"

    # ⑤ 与「n 步优势」的关系：A_t^{(n)} = Σ_{l<n}(γλ)^l δ_{t+l} + (γλ)^n A_{t+n}
    #    取 n 后逐点核对（这是 GAE 截断实现正确性的判据）
    n = 4
    adv095, _ = advantages(rewards, values, gamma, 0.95, last_value)
    for t in range(T - n):
        lhs = sum((gamma * 0.95) ** l * deltas[t + l] for l in range(n)) \
              + (gamma * 0.95) ** n * adv095[t + n]
        assert abs(lhs - adv095[t]) < 1e-10

    # ⑥ 边界：最后一步用 last_value 而不是越界索引
    assert abs(deltas[-1] - (rewards[-1] + gamma * last_value - values[-1])) < 1e-12

    print(f"T={T}, γ={gamma}, V(S_T)=0")
    print("δ_t        =", np.round(deltas[:5], 4), "...")
    print("A_t(λ=0)   =", np.round(adv0[:5], 4), "...")
    print("A_t(λ=0.95)=", np.round(adv095[:5], 4), "...")
    print("A_t(λ=1)   =", np.round(adv1[:5], 4), "...")
    print("G_t − V_t  =", np.round((G - values)[:5], 4), "...")
    print("λ 从 0 到 1 与 MC 优势的最大偏差：", [round(g, 4) for g in gaps])
    print("\ngae.py 自检通过：递推≡展开、λ=0 退化为 TD 误差、λ=1 退化为 MC 优势、n 步截断正确")


if __name__ == "__main__":
    _selftest()
