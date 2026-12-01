"""动态规划在 4×4 GridWorld 上的三个基本算法。


运行自检：

核对目标（Sutton & Barto 2018 例 4.1，γ=1，随机策略）：
      0  -14  -20  -22
    -14  -18  -20  -20
    -20  -20  -18  -14
    -22  -20  -14    0
"""

from __future__ import annotations

import numpy as np

from .common import GridWorld4x4, harden_console, print_grid

# 教材图 4.1 左：均匀随机策略下的状态值（γ=1）
RANDOM_POLICY_V = np.array([
    [0.0, -14.0, -20.0, -22.0],
    [-14.0, -18.0, -20.0, -20.0],
    [-20.0, -20.0, -18.0, -14.0],
    [-22.0, -20.0, -14.0, 0.0],
])


def q_from_v(env: GridWorld4x4, V: np.ndarray, gamma: float) -> np.ndarray:
    """由 V 算一步 Q：q(s,a) = Σ p (r + γ V(s'))。"""
    Q = np.zeros((env.n_states, env.n_actions))
    for s in range(env.n_states):
        for a in range(env.n_actions):
            Q[s, a] = sum(p * (r + gamma * V[s2]) for p, s2, r, _ in env.P[s][a])
    return Q


def policy_evaluation(
    env: GridWorld4x4,
    policy: np.ndarray,
    gamma: float = 1.0,
    theta: float = 1e-10,
    max_iter: int = 10_000,
) -> tuple[np.ndarray, int]:
    """迭代策略评估：反复做贝尔曼期望备份，直到 max 变化 < theta。

    v_{k+1}(s) = Σ_a π(a|s) Σ_{s',r} p(s',r|s,a) [r + γ v_k(s')]

    终止状态的值恒为 0（教材约定），不参与更新。
    返回 (V, 实际迭代次数)。
    """
    V = np.zeros(env.n_states)
    for it in range(1, max_iter + 1):
        delta = 0.0
        for s in range(env.n_states):
            if s in env.terminals:
                continue
            v_old = V[s]
            Q = np.array([sum(p * (r + gamma * V[s2]) for p, s2, r, _ in env.P[s][a])
                          for a in range(env.n_actions)])
            V[s] = float(policy[s] @ Q)
            delta = max(delta, abs(v_old - V[s]))
        if delta < theta:
            return V, it
    raise RuntimeError(f"策略评估在 {max_iter} 轮内未收敛（delta={delta:.3e}）")


def policy_improvement(env: GridWorld4x4, V: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """策略改进：对每个状态取 argmax_a q(s,a)，返回 one-hot 贪心策略。"""
    Q = q_from_v(env, V, gamma)
    policy = np.zeros((env.n_states, env.n_actions))
    policy[np.arange(env.n_states), np.argmax(Q, axis=1)] = 1.0
    return policy


def policy_iteration(
    env: GridWorld4x4, gamma: float = 1.0, theta: float = 1e-10
) -> tuple[np.ndarray, np.ndarray, int]:
    """策略迭代：评估 -> 改进 -> 再评估，直到策略不再变化。

    返回 (最优策略, 最优值函数, 外层迭代次数)。
    """
    policy = env.random_policy()
    for it in range(1, 1001):
        V, _ = policy_evaluation(env, policy, gamma=gamma, theta=theta)
        new_policy = policy_improvement(env, V, gamma=gamma)
        if np.array_equal(new_policy, policy):
            return policy, V, it
        policy = new_policy
    raise RuntimeError("策略迭代 1000 轮未稳定")


def value_iteration(
    env: GridWorld4x4, gamma: float = 1.0, theta: float = 1e-12, max_iter: int = 100_000
) -> tuple[np.ndarray, np.ndarray, int]:
    """值迭代：直接把贝尔曼最优备份作用在 V 上。

    v_{k+1}(s) = max_a Σ_{s',r} p(s',r|s,a) [r + γ v_k(s')]
    """
    V = np.zeros(env.n_states)
    for it in range(1, max_iter + 1):
        delta = 0.0
        for s in range(env.n_states):
            if s in env.terminals:
                continue
            v_old = V[s]
            V[s] = max(sum(p * (r + gamma * V[s2]) for p, s2, r, _ in env.P[s][a])
                       for a in range(env.n_actions))
            delta = max(delta, abs(v_old - V[s]))
        if delta < theta:
            return policy_improvement(env, V, gamma), V, it
    raise RuntimeError(f"值迭代在 {max_iter} 轮内未收敛")


def bellman_optimality_residual(env: GridWorld4x4, V: np.ndarray, gamma: float = 1.0) -> float:
    """max_s |v(s) - max_a q(s,a)|，最优时应为 0。"""
    residual = 0.0
    for s in range(env.n_states):
        if s in env.terminals:
            continue
        q_max = max(sum(p * (r + gamma * V[s2]) for p, s2, r, _ in env.P[s][a])
                    for a in range(env.n_actions))
        residual = max(residual, abs(V[s] - q_max))
    return residual


def _selftest() -> None:
    harden_console()
    env = GridWorld4x4()

    # ① 随机策略评估 = 教材图 4.1 左
    pi_rand = env.random_policy()
    V_rand, it_rand = policy_evaluation(env, pi_rand)
    err = np.max(np.abs(V_rand - RANDOM_POLICY_V.reshape(-1)))
    assert err < 1e-6, f"随机策略值与教材不符：max err={err}"

    # ② 策略迭代收敛
    pi_pi, V_pi, it_pi = policy_iteration(env)

    # ③ 值迭代收敛
    pi_vi, V_vi, it_vi = value_iteration(env)

    # ④ 最优值 = 到最近终止状态的负最短步数（γ=1 时的解析解）
    opt = np.array([
        [0, -1, -2, -3],
        [-1, -2, -3, -2],
        [-2, -3, -2, -1],
        [-3, -2, -1, 0],
    ], dtype=float).reshape(-1)
    assert np.allclose(V_pi, opt, atol=1e-8), f"策略迭代最优值不对：\n{V_pi.reshape(4,4)}"
    assert np.allclose(V_vi, opt, atol=1e-8), f"值迭代最优值不对：\n{V_vi.reshape(4,4)}"

    # ⑤ 两种方法给出的最优策略一致
    assert np.array_equal(pi_pi, pi_vi), "策略迭代与值迭代给出的策略不一致"

    # ⑥ 贝尔曼最优性残差
    assert bellman_optimality_residual(env, V_vi) < 1e-9

    # ⑦ 策略迭代的评估步数应逐轮下降（信息在扩散，不做严格断言）
    print("随机策略评估：")
    print_grid(V_rand)
    print(f"  -> {it_rand} 轮后 delta < 1e-10，与教材图 4.1 一致（max err={err:.2e}）")
    print("\n最优值函数 v*（=离最近终止状态的负步数）：")
    print_grid(V_vi, pi_vi)
    print(f"  -> 策略迭代 {it_pi} 轮 / 值迭代 {it_vi} 轮，二者策略一致")
    print(f"  -> 贝尔曼最优性残差 = {bellman_optimality_residual(env, V_vi):.2e}")

    print("\ndp_gridworld.py 自检通过：策略评估、策略迭代、值迭代、贝尔曼最优性残差")


if __name__ == "__main__":
    _selftest()
