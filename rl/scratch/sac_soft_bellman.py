"""最大熵 RL：软贝尔曼方程与温度 α 的作用。


软贝尔曼最优方程（Haarnoja et al. 2018, arXiv:1801.01290, eq. 5–7）：
    V(s) = α log Σ_a exp( Q(s,a) / α )
    Q(s,a) = r(s,a) + γ Σ_{s'} p(s'|s,a) V(s')
最优策略：
    π*(a|s) = exp( (Q(s,a) − V(s)) / α ) = softmax_a( Q(s,a) / α )

α 的角色（两段分别验证，注意二者不同）：
  A. Q 固定（单状态 / bandit）：α→0 收敛到 argmax，α→∞ 收敛到均匀；
  B. MDP：α→0 仍是贪心；但 α→∞ 时 Q 本身随 α 变化，目标是最大化折扣熵，
     最优策略不严格均匀（避免进入终止态、延长回合都能增加累积熵）。

运行自检：
"""

from __future__ import annotations

import numpy as np

from .common import harden_console

N_STATES = 4          # 状态 0 是终止状态
N_ACTIONS = 2
GAMMA = 0.9


def logsumexp(x: np.ndarray) -> float:
    m = np.max(x)
    return float(m + np.log(np.exp(x - m).sum()))


def boltzmann(q: np.ndarray, alpha: float) -> np.ndarray:
    """softmax(q/α)，数值稳定版。"""
    z = np.asarray(q, dtype=float) / alpha
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


def transitions():
    """确定性的小 MDP：P[s][a] = (next_state, reward, done)。"""
    return {
        0: [(0, 0.0, True), (0, 0.0, True)],
        1: [(0, 1.0, False), (2, 0.5, False)],
        2: [(0, 0.3, False), (3, 0.1, False)],
        3: [(1, 0.6, False), (0, 0.2, False)],
    }


def soft_value_iteration(alpha: float, gamma: float = GAMMA,
                         theta: float = 1e-12, max_iter: int = 100_000):
    """软值迭代：V <- α logsumexp(Q/α)，收敛后返回 (V, Q)。终止状态 V=0。"""
    P = transitions()
    V = np.zeros(N_STATES)
    for _ in range(max_iter):
        delta = 0.0
        for s in range(1, N_STATES):
            q = np.array([r + gamma * (0.0 if done else V[s2])
                          for s2, r, done in P[s]])
            v_new = alpha * logsumexp(q / alpha)
            delta = max(delta, abs(v_new - V[s]))
            V[s] = v_new
        if delta < theta:
            break
    else:
        raise RuntimeError("软值迭代未收敛")

    Q = np.zeros((N_STATES, N_ACTIONS))
    for s in range(1, N_STATES):
        for a, (s2, r, done) in enumerate(P[s]):
            Q[s, a] = r + gamma * (0.0 if done else V[s2])
    return V, Q


def entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def _selftest() -> None:
    harden_console()

    # ══ A. Q 固定：α 的两端极限 ════════════════════════════════
    q_fixed = np.array([1.0, 0.2])
    pi_low = boltzmann(q_fixed, 1e-3)
    pi_high = boltzmann(q_fixed, 1e6)
    assert pi_low[0] > 0.999, f"α→0 应趋于 argmax：{pi_low}"
    assert np.allclose(pi_high, 0.5, atol=1e-4), f"α→∞ 在 Q 固定时应趋于均匀：{pi_high}"

    q3 = np.array([1.0, 0.5, 0.0])
    ents = [entropy(boltzmann(q3, a)) for a in (1e-3, 0.5, 1.0, 10.0, 1e6)]
    assert all(x < y for x, y in zip(ents, ents[1:])), f"Q 固定时熵应随 α 单调上升：{ents}"
    assert abs(ents[-1] - np.log(3)) < 1e-3

    # ══ B. MDP：软贝尔曼方程与 α→0 贪心 ═══════════════════════
    results = {}
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        V, Q = soft_value_iteration(alpha)
        results[alpha] = (V, Q, np.stack([boltzmann(Q[s], alpha) for s in range(N_STATES)]))

    P = transitions()
    for alpha, (V, Q, pi) in results.items():
        # 软贝尔曼方程
        for s in range(1, N_STATES):
            q = np.array([r + GAMMA * (0.0 if done else V[s2]) for s2, r, done in P[s]])
            assert np.allclose(Q[s], q, atol=1e-12)
            assert abs(V[s] - alpha * logsumexp(q / alpha)) < 1e-9
        # 两种等价写法：V(s) = Σ_a π(a|s)[Q(s,a) − α log π(a|s)]
        for s in range(1, N_STATES):
            log_pi = np.log(np.maximum(pi[s], 1e-300))
            alt = float(pi[s] @ (Q[s] - alpha * log_pi))
            assert abs(alt - V[s]) < 1e-8, f"α={alpha}, s={s}: {alt} vs {V[s]}"

    pi_low_mdp = results[0.01][2]
    for s in range(1, N_STATES):
        assert pi_low_mdp[s].max() > 0.99, f"MDP 中 α→0 也应趋于贪心：{pi_low_mdp[s]}"

    # MDP 中 α→∞：趋于最大化折扣熵，不保证均匀。这里记录它确实偏离均匀，
    # 并确认偏离方向是「避开终止状态」（动作 1 能继续走下去时概率更高）。
    pi_high_mdp = results[100.0][2]
    assert float(pi_high_mdp[1].max() - pi_high_mdp[1].min()) > 0.1, \
        "MDP 中 α→∞ 的极限不应是均匀分布（本例中确实不是）"
    assert pi_high_mdp[1][1] > pi_high_mdp[1][0], "α→∞ 时应偏向能延长回合的动作"

    # 熵随 α 单调上升（MDP 内同样成立）
    mdp_ents = [entropy(results[a][2][1]) for a in (0.01, 0.1, 1.0, 10.0, 100.0)]
    assert all(x < y for x, y in zip(mdp_ents, mdp_ents[1:])), f"MDP 中熵应随 α 上升：{mdp_ents}"

    print("A. Q 固定（bandit）：q =", q3)
    print(f"   α=1e-3 -> π={np.round(boltzmann(q3, 1e-3), 4)}（贪心）")
    print(f"   α=1e6  -> π={np.round(boltzmann(q3, 1e6), 5)}（均匀，H={ents[-1]:.5f}=ln3）")

    print(f"\nB. 4 状态 MDP（0 为终止），γ={GAMMA}")
    print("  α      V(1)      V(2)    π(·|s=1)              H(π|s=1)")
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        V, Q, pi = results[alpha]
        print(f"  {alpha:<6g} {V[1]:8.4f}  {V[2]:8.4f}   "
              f"[{pi[1][0]:.4f}, {pi[1][1]:.4f}]      {entropy(pi[1]):.4f}")
    print("  -> α→0 趋于贪心；α→∞ 趋于最大化折扣熵，本例中偏向不进入终止态的动作，")
    print("     因此不是均匀分布（与 bandit 情形不同）。")
    print("\nsac_soft_bellman.py 自检通过：软贝尔曼方程、两式一致、α 两端极限、熵单调")


if __name__ == "__main__":
    _selftest()
