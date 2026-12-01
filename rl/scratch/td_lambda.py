"""19 状态随机游走上的 MC / TD(0) / n-step / TD(λ)。


环境（Sutton & Barto 例 6.2、例 7.1）：状态 1..19，两端 0 与 20 是终止状态；
从状态 10 出发，每步以 0.5 概率左右各走一格；只有走进右端 20 得 +1，
其余奖励 0，γ=1。真实值 v(s) = s/20。

运行自检：
"""

from __future__ import annotations

import numpy as np

from .common import harden_console, set_seed

N_STATES = 21          # 0..20，其中 0 与 20 是终止状态
TRUE_V = np.arange(N_STATES) / 20.0
TRUE_V[0] = TRUE_V[20] = 0.0


# ── 环境 ──────────────────────────────────────────────────────────
def run_episode(rng: np.random.Generator) -> tuple[list[int], list[float]]:
    """采样一条回合，返回 (状态序列, 奖励序列)。

    states[t] 是第 t 步的状态，rewards[t] 是离开 states[t] 得到的奖励；
    states 末尾包含终止状态 0 或 20。
    """
    s = 10
    states, rewards = [s], []
    while True:
        s = s + (1 if rng.random() < 0.5 else -1)
        states.append(s)
        rewards.append(1.0 if s == 20 else 0.0)
        if s in (0, 20):
            return states, rewards


# ── 各种估计器 ────────────────────────────────────────────────────
def mc_update(V: np.ndarray, states: list[int], rewards: list[float],
              alpha: float, gamma: float) -> None:
    """常数步长 MC：用实际回报 G_t 做增量更新。

    V(S_t) <- V(S_t) + α [G_t − V(S_t)]
    """
    G = 0.0
    for t in reversed(range(len(rewards))):
        G = gamma * G + rewards[t]
        s = states[t]
        V[s] += alpha * (G - V[s])


def td0_update(V: np.ndarray, states: list[int], rewards: list[float],
               alpha: float, gamma: float) -> None:
    """TD(0)：每一步用一步自举目标更新。

    V(S_t) <- V(S_t) + α [R_{t+1} + γ V(S_{t+1}) − V(S_t)]
    """
    for t in range(len(rewards)):
        s, s2 = states[t], states[t + 1]
        delta = rewards[t] + gamma * V[s2] - V[s]
        V[s] += alpha * delta


def n_step_update(V: np.ndarray, states: list[int], rewards: list[float],
                  alpha: float, gamma: float, n: int) -> None:
    """n-step TD：G_{t:t+n} = Σ_{i<n} γ^i R_{t+i+1} + γ^n V(S_{t+n})。"""
    T = len(rewards)
    for t in range(T):
        G, discount = 0.0, 1.0
        for i in range(n):
            if t + i >= T:
                break
            G += discount * rewards[t + i]
            discount *= gamma
        end = t + n
        if end < T:
            G += discount * V[states[end]]
        V[states[t]] += alpha * (G - V[states[t]])


def lambda_returns(V: np.ndarray, states: list[int], rewards: list[float],
                   gamma: float, lam: float) -> np.ndarray:
    """前向视图 λ-return（离线）：G^λ_t = V(S_t) + Σ_k (γλ)^{k-t} δ_k。

    等价递推：A_t = δ_t + γλ A_{t+1}，G^λ_t = V(S_t) + A_t。
    返回长度 = len(rewards) 的数组，末项即单步。
    """
    T = len(rewards)
    delta = np.array([rewards[t] + gamma * V[states[t + 1]] - V[states[t]]
                      for t in range(T)])
    A = 0.0
    G = np.zeros(T)
    for t in reversed(range(T)):
        A = delta[t] + gamma * lam * A
        G[t] = V[states[t]] + A
    return G


def lambda_return_update(V: np.ndarray, states: list[int], rewards: list[float],
                         alpha: float, gamma: float, lam: float) -> None:
    """前向视图 TD(λ)：V(S_t) <- V(S_t) + α [G^λ_t − V(S_t)]。"""
    G = lambda_returns(V, states, rewards, gamma, lam)
    for t in range(len(rewards)):
        s = states[t]
        V[s] += alpha * (G[t] - V[s])


def td_lambda_backward(V: np.ndarray, states: list[int], rewards: list[float],
                       alpha: float, gamma: float, lam: float) -> np.ndarray:
    """后向视图 TD(λ)：累积资格迹，离线更新（整条回合结束才改 V）。

    返回每个状态的累计变化量 ΔV（未乘 α），便于与 λ-return 对账：
        ΔV(s) = Σ_t δ_t · e_t(s)
    """
    e = np.zeros_like(V)
    dV = np.zeros_like(V)
    for t in range(len(rewards)):
        s, s2 = states[t], states[t + 1]
        delta = rewards[t] + gamma * V[s2] - V[s]
        e *= gamma * lam            # 迹衰减
        e[s] += 1.0                 # accumulating trace
        dV += delta * e
    return dV


# ── 自检 ──────────────────────────────────────────────────────────
def _selftest() -> None:
    harden_console()

    # ① λ-return 的代数恒等式：Σ_{t=k}^{T-1}(γλ)^{t-k} δ_t = G^λ_k − V(S_k)
    rng = set_seed(0)
    states, rewards = run_episode(rng)
    V = rng.normal(0, 1, N_STATES)
    V[0] = V[20] = 0.0
    gamma, lam = 0.95, 0.7
    G = lambda_returns(V, states, rewards, gamma, lam)
    T = len(rewards)
    delta = np.array([rewards[t] + gamma * V[states[t + 1]] - V[states[t]]
                      for t in range(T)])
    for k in range(T):
        lhs = sum((gamma * lam) ** (t - k) * delta[t] for t in range(k, T))
        assert abs(lhs - (G[k] - V[states[k]])) < 1e-10

    # ② 端点：λ=0 时 G^0_t = R_{t+1} + γV(S_{t+1})；λ=1 时 G^1_t = 蒙特卡洛回报
    G0 = lambda_returns(V, states, rewards, gamma, 0.0)
    for t in range(T):
        assert abs(G0[t] - (rewards[t] + gamma * V[states[t + 1]])) < 1e-12
    G1 = lambda_returns(V, states, rewards, gamma, 1.0)
    mc = np.zeros(T)
    acc = 0.0
    for t in reversed(range(T)):
        acc = gamma * acc + rewards[t]
        mc[t] = acc
    assert np.allclose(G1, mc)

    # ③ 后向迹（α=1，离线，累积迹）与 λ-return 等价 —— 用一条状态各不相同的
    #    合成轨迹，避免同一状态被多次更新时的叠加歧义。
    chain_states = list(range(1, 20)) + [20]          # 1,2,...,19,20
    chain_rewards = [0.0] * 19                        # 最后一步进 20 得 1
    chain_rewards[-1] = 1.0
    V0 = rng.normal(0, 1, N_STATES)
    V0[0] = V0[20] = 0.0
    Gc = lambda_returns(V0, chain_states, chain_rewards, 1.0, 0.9)
    dV = td_lambda_backward(V0, chain_states, chain_rewards, alpha=1.0, gamma=1.0, lam=0.9)
    for t, s in enumerate(chain_states[:-1]):
        assert abs((V0[s] + dV[s]) - Gc[t]) < 1e-10, f"状态 {s} 的迹更新与 λ-return 不符"

    # ④ 真实随机游走上比较各估计器的 RMSE（固定 seed，结果可复现）
    episodes = 200
    alpha = 0.1
    results = {}
    for name in ("MC", "TD(0)", "n=3", "TD(λ=0.9)"):
        V_est = np.zeros(N_STATES)
        rng = set_seed(1)
        for _ in range(episodes):
            st, rw = run_episode(rng)
            if name == "MC":
                mc_update(V_est, st, rw, alpha, 1.0)
            elif name == "TD(0)":
                td0_update(V_est, st, rw, alpha, 1.0)
            elif name == "n=3":
                n_step_update(V_est, st, rw, alpha, 1.0, 3)
            else:
                lambda_return_update(V_est, st, rw, alpha, 1.0, 0.9)
        rmse = float(np.sqrt(np.mean((V_est[1:20] - TRUE_V[1:20]) ** 2)))
        results[name] = rmse

    # 教材结论：同等样本下 TD 优于 MC（方差更小）
    assert results["TD(0)"] < results["MC"], f"TD(0) 应优于 MC：{results}"
    assert results["TD(λ=0.9)"] < results["MC"], f"TD(λ) 应优于 MC：{results}"
    assert all(r < 0.3 for r in results.values()), f"收敛太慢：{results}"

    print("19 状态随机游走，200 回合，α=0.1，γ=1（真实 v(s)=s/20）")
    for name, rmse in results.items():
        print(f"  {name:<10} RMSE = {rmse:.4f}")
    print("\ntd_lambda.py 自检通过：λ-return 恒等式、λ=0/1 端点、后向迹≡前向视图、TD 优于 MC")


if __name__ == "__main__":
    _selftest()
