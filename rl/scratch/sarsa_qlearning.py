"""Cliff Walking 上的 SARSA 与 Q-learning。


环境（Sutton & Barto 例 6.6）：4×12 网格。
  起点左下 (3,0)，终点右下 (3,11)，底行中间 10 格是悬崖。
  每走一步 -1；踩进悬崖 -100 并结束该回合（回到起点重开）。
  ε-greedy 行为策略，α=0.5，γ=1。

预期结论：
  Q-learning（off-policy，学最优）沿悬崖边上走，贪心路径回报 -13；
  SARSA（on-policy，学 ε-greedy 策略本身）绕远路，贪心路径回报约 -17。

运行自检：
"""

from __future__ import annotations

import numpy as np

from .common import harden_console, set_seed

N_ROWS, N_COLS = 4, 12
N_STATES = N_ROWS * N_COLS
N_ACTIONS = 4
START = 3 * N_COLS + 0          # (3,0)
GOAL = 3 * N_COLS + 11          # (3,11)
CLIFF = set(3 * N_COLS + c for c in range(1, 11))
DELTA = ((-1, 0), (1, 0), (0, -1), (0, 1))


def step(s: int, a: int) -> tuple[int, float, bool]:
    """返回 (下一状态, 奖励, 是否终止)。"""
    r, c = divmod(s, N_COLS)
    dr, dc = DELTA[a]
    nr = min(max(r + dr, 0), N_ROWS - 1)     # 越界视为原地（与教材实现一致）
    nc = min(max(c + dc, 0), N_COLS - 1)
    s2 = nr * N_COLS + nc
    if s2 in CLIFF:
        return START, -100.0, True
    if s2 == GOAL:
        return GOAL, -1.0, True
    return s2, -1.0, False


def epsilon_greedy(Q: np.ndarray, s: int, eps: float, rng: np.random.Generator) -> int:
    if rng.random() < eps:
        return int(rng.integers(N_ACTIONS))
    q = Q[s]
    best = np.flatnonzero(q == q.max())      # 平手随机选，避免固定偏向
    return int(rng.choice(best))


def sarsa(episodes: int = 500, alpha: float = 0.5, gamma: float = 1.0,
          eps: float = 0.1, seed: int = 0) -> np.ndarray:
    """SARSA：用同一个 ε-greedy 策略选 a 和 a'（on-policy）。"""
    rng = set_seed(seed)
    Q = np.zeros((N_STATES, N_ACTIONS))
    for _ in range(episodes):
        s = START
        a = epsilon_greedy(Q, s, eps, rng)
        while True:
            s2, r, done = step(s, a)
            a2 = epsilon_greedy(Q, s2, eps, rng) if not done else 0
            target = r if done else r + gamma * Q[s2, a2]
            Q[s, a] += alpha * (target - Q[s, a])
            if done:
                break
            s, a = s2, a2
    return Q


def q_learning(episodes: int = 500, alpha: float = 0.5, gamma: float = 1.0,
               eps: float = 0.1, seed: int = 0) -> np.ndarray:
    """Q-learning：行为策略 ε-greedy，目标是 max 的贪心值（off-policy）。"""
    rng = set_seed(seed)
    Q = np.zeros((N_STATES, N_ACTIONS))
    for _ in range(episodes):
        s = START
        while True:
            a = epsilon_greedy(Q, s, eps, rng)
            s2, r, done = step(s, a)
            target = r if done else r + gamma * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            if done:
                break
            s = s2
    return Q


def evaluate_greedy(Q: np.ndarray, max_steps: int = 100) -> tuple[float, list[int], bool]:
    """按 argmax 走一条确定性路径，返回 (累计奖励, 路径, 是否踩崖)。"""
    s, total, path = START, 0.0, [START]
    for _ in range(max_steps):
        # 平手时优先选不靠悬崖的方向：这里按动作序号的固定优先级即可
        a = int(np.argmax(Q[s]))
        s2, r, done = step(s, a)
        total += r
        path.append(s2)
        if s2 in CLIFF:
            return total, path, True
        if done:
            return total, path, False
        s = s2
    return total, path, False


def render_policy(Q: np.ndarray) -> None:
    arrow = {0: "^", 1: "v", 2: "<", 3: ">"}
    for r in range(N_ROWS):
        row = []
        for c in range(N_COLS):
            s = r * N_COLS + c
            if s == START:
                row.append("S")
            elif s == GOAL:
                row.append("G")
            elif s in CLIFF:
                row.append("~")
            else:
                row.append(arrow[int(np.argmax(Q[s]))])
        print(" ".join(row))


def _selftest() -> None:
    harden_console()

    # ① 更新式手算：单状态转移 0 --(-1)--> 终止，α=0.5，γ=1
    Q = np.zeros((3, 2))
    Q[0, 0] = 0.0
    target = -1.0 + 1.0 * 0.0          # 终止：不加自举项
    Q[0, 0] += 0.5 * (target - Q[0, 0])
    assert abs(Q[0, 0] + 0.5) < 1e-12, Q[0, 0]

    # ② 两种算法各训一次
    Q_sarsa = sarsa()
    Q_q = q_learning()

    ret_sarsa, path_sarsa, hit_sarsa = evaluate_greedy(Q_sarsa)
    ret_q, path_q, hit_q = evaluate_greedy(Q_q)

    # ③ Q-learning 学到最优：13 步，回报 -13，路径贴着悬崖上沿
    assert not hit_q, "Q-learning 的贪心策略不应踩崖"
    assert abs(ret_q + 13.0) < 1e-9, f"Q-learning 回报应为 -13，实际 {ret_q}"
    assert len(path_q) - 1 == 13, f"Q-learning 最优路径应为 13 步，实际 {len(path_q)-1}"

    # ④ SARSA 学到更安全的路径：代价更高（>-13 即回报更差），且不踩崖
    assert not hit_sarsa, "SARSA 的贪心策略不应踩崖"
    assert ret_sarsa > -13.0 or len(path_sarsa) - 1 > 13, "SARSA 应当绕远路"
    assert ret_sarsa <= -13.0, "SARSA 回报不可能优于最优值 -13"

    # ⑤ 两条路径的差异：Q-learning 的路径经过底行上方的邻崖格
    on_cliff_edge = any(s in (2 * N_COLS + c for c in range(1, 11)) for s in path_q)
    assert on_cliff_edge, "Q-learning 的路径应贴着悬崖上沿"
    off_edge = not any(s in (2 * N_COLS + c for c in range(1, 11)) for s in path_sarsa)
    assert off_edge, "SARSA 的路径应离悬崖更远"

    print("Q-learning 策略（^v<>，S 起点，G 终点，~ 悬崖）：")
    render_policy(Q_q)
    print(f"\n  Q-learning 贪心路径：{len(path_q)-1} 步，回报 {ret_q:+.0f}")
    print("SARSA 策略：")
    render_policy(Q_sarsa)
    print(f"\n  SARSA 贪心路径：{len(path_sarsa)-1} 步，回报 {ret_sarsa:+.0f}")

    print("\nsarsa_qlearning.py 自检通过：更新式手算、Q-learning 最优贴崖、SARSA 绕远安全路径")


if __name__ == "__main__":
    _selftest()
