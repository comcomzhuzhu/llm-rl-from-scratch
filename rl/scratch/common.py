"""公共基础：控制台兼容、随机种子、4×4 GridWorld 环境。

整个 code/ 目录只依赖 numpy。

运行自检：
"""

from __future__ import annotations

import sys

import numpy as np

__all__ = [
    "harden_console",
    "set_seed",
    "ACTIONS",
    "GridWorld4x4",
    "print_grid",
]


def harden_console() -> None:
    """让 print 在 Windows GBK 控制台下也不会崩。

    控制台编码不是 UTF-8 时，打印 ✓、λ 之类会抛 UnicodeEncodeError，
    直接打断自检的最后一行。这里保留原编码（中文才不变乱码），
    只把编码不了的字符替换成 '?'。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def set_seed(seed: int = 0) -> np.random.Generator:
    """返回一个独立随机数生成器。

    用 Generator 而不是全局 np.random，是为了让每个脚本的随机性
    只走自己这一条流：并行跑多个脚本时互不干扰，复现也只需带上 seed。
    """
    return np.random.default_rng(seed)


# ── 动作约定 ──────────────────────────────────────────────────────
#   0=up, 1=down, 2=left, 3=right。四个方向顺序固定，所有脚本一致，
#   这样打印出来的策略（箭头）和 Q 表的下标能对上。
ACTIONS = ("up", "down", "left", "right")
_DELTA = ((-1, 0), (1, 0), (0, -1), (0, 1))


class GridWorld4x4:
    """Sutton & Barto 例 4.1 的 4×4 网格世界。

    规则（与教材一致）：
      - 16 个格子，左上角 (0,0) 与右下角 (3,3) 是终止状态；
      - 每走一步奖励 -1，进入终止状态回合结束；
      - 四个动作确定性转移；走出边界则原地不动（不是撞墙惩罚）。

    ``P[s][a]`` 做成与教材/gym 同形的列表：``[(prob, next_state, reward, done)]``。
    这里每项只有一条转移且 prob=1，但保留概率结构，方便把 DP 代码直接
    套到随机环境上。
    """

    n_states = 16
    n_actions = 4
    terminals = (0, 15)
    step_reward = -1.0

    def __init__(self) -> None:
        self.P = self._build()

    # ── 机器 ──────────────────────────────────────────────────────
    def _build(self):
        P = [[None] * self.n_actions for _ in range(self.n_states)]
        for s in range(self.n_states):
            for a in range(self.n_actions):
                if s in self.terminals:
                    # 终止状态是吸收态：任何动作都回到自己、奖励 0、回合已结束
                    P[s][a] = [(1.0, s, 0.0, True)]
                    continue
                r, c = divmod(s, 4)
                dr, dc = _DELTA[a]
                nr, nc = r + dr, c + dc
                if not (0 <= nr < 4 and 0 <= nc < 4):
                    nr, nc = r, c          # 越界：留在原地
                s2 = nr * 4 + nc
                P[s][a] = [(1.0, s2, self.step_reward, s2 in self.terminals)]
        return P

    # ── 抽样接口（给免模型脚本用，DP 脚本不需要） ────────────────
    def reset(self) -> int:
        return 5                       # 固定从 (1,1) 出发，便于复现与对比

    def step(self, s: int, a: int):
        prob, s2, r, done = self.P[s][a][0]
        if prob != 1.0:                # 本环境确定性，抽到非 1 说明改坏了
            raise AssertionError("GridWorld4x4 只应有确定性转移")
        return s2, r, done

    # ── 用法辅助 ──────────────────────────────────────────────────
    def random_policy(self) -> np.ndarray:
        """均匀随机策略，形状 [n_states, n_actions]。"""
        return np.full((self.n_states, self.n_actions), 1.0 / self.n_actions)

    def greedy_policy(self, Q: np.ndarray) -> np.ndarray:
        """按 Q 取贪心动作，返回 one-hot 策略。"""
        policy = np.zeros_like(Q, dtype=float)
        policy[np.arange(self.n_states), np.argmax(Q, axis=1)] = 1.0
        return policy

    def expected_reward(self, s: int, a: int) -> float:
        return sum(p * r for p, _, r, _ in self.P[s][a])

    def next_distribution(self, s: int, a: int) -> dict[int, float]:
        dist: dict[int, float] = {}
        for p, s2, _, _ in self.P[s][a]:
            dist[s2] = dist.get(s2, 0.0) + p
        return dist


_ARROW = {0: "^", 1: "v", 2: "<", 3: ">"}


def print_grid(values: np.ndarray, policy: np.ndarray | None = None) -> None:
    """按 4×4 布局打印值函数（和/或策略箭头）。

    终止状态按教材习惯打印 0，并在角上标 T。
    """
    for r in range(4):
        row = []
        for c in range(4):
            s = r * 4 + c
            cell = f"{values[s]:7.2f}"
            if s in GridWorld4x4.terminals:
                cell = f"{'T':>7}"
            elif policy is not None:
                cell += _ARROW[int(np.argmax(policy[s]))]
            row.append(cell)
        print(" ".join(row))


def _selftest() -> None:
    harden_console()

    env = GridWorld4x4()
    assert env.n_states == 16 and env.n_actions == 4
    # 终止状态吸收
    for s in env.terminals:
        for a in range(4):
            prob, s2, r, done = env.P[s][a][0]
            assert (prob, s2, r, done) == (1.0, s, 0.0, True)

    # 越界原地不动：从 (0,0) 虽然终止，改用 (0,1) 向上
    s, r_, c_ = 1, 0, 1
    assert env.P[s][0][0][1] == s, "向上出界应原地不动"
    # 正常移动
    assert env.P[s][2][0][1] == 0, "(0,1) 向左到 (0,0)"
    assert env.step(s, 2)[1] == -1.0

    # 随机策略每行和为 1
    pi = env.random_policy()
    assert np.allclose(pi.sum(axis=1), 1.0)
    for s in env.terminals:
        assert np.isclose(pi[s].sum(), 1.0)

    # 贪心策略 one-hot
    Q = np.zeros((16, 4))
    Q[5, 3] = 1.0
    g = env.greedy_policy(Q)
    assert g[5, 3] == 1.0 and np.isclose(g[5].sum(), 1.0)

    # 同一个 seed 必须给出同一条随机流
    a = set_seed(7).random(5)
    b = set_seed(7).random(5)
    assert np.array_equal(a, b)

    print("common.py 自检通过：GridWorld4x4 转移、终止态、随机/贪心策略、随机种子一致性")
    print("（示例：随机策略下从状态 5 出发的 Q=0 贪心动作 -> 向右）")


if __name__ == "__main__":
    _selftest()
