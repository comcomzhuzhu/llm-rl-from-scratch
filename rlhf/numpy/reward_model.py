"""RLHF 第 2 环：奖励建模（Bradley-Terry）的最小实现。

数据是「同一 prompt 的两个回答」的偏好对；模型只学两者的分差：

    P(y_w ≻ y_l | x) = σ( r(x, y_w) − r(x, y_l) )
    L = − log σ( r_w − r_l )

为了让梯度可手推，奖励用线性打分 r(x, y) = w · φ(x, y)。

注意：标签由 σ(真实分差) 随机生成，本身就带噪声，所以排序准确率存在
贝叶斯上限（本例约 82%）。脚本把学到的模型与这个上限对照，而不是与 100% 对照。

运行：
    python -m rlhf.numpy.reward_model
"""

from __future__ import annotations

import numpy as np

from rl.scratch.common import harden_console, set_seed

DIM = 6
W_TRUE = np.array([1.2, -0.8, 0.5, 0.3, -0.4, 0.9])


def sigmoid(x: np.ndarray | float):
    return 1.0 / (1.0 + np.exp(-x))


def make_pairs(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """生成 n 组偏好对，返回 (phi_w, phi_l, 真实分差)。"""
    phis = rng.normal(0, 1, (n, 2, DIM))
    phi_w, phi_l = phis[:, 0], phis[:, 1]
    r_w, r_l = phi_w @ W_TRUE, phi_l @ W_TRUE
    p = sigmoid(r_w - r_l)
    win_w = rng.random(n) < p
    return (np.where(win_w[:, None], phi_w, phi_l),
            np.where(win_w[:, None], phi_l, phi_w),
            np.abs(r_w - r_l))


def fit(train: tuple[np.ndarray, np.ndarray], steps: int = 800, lr: float = 0.5,
        l2: float = 1e-3) -> np.ndarray:
    """逻辑回归：只看分差，所以没有截距项。"""
    phi_w, phi_l = train
    diff = phi_w - phi_l
    w = np.zeros(DIM)
    for _ in range(steps):
        margin = diff @ w
        grad = -diff.T @ sigmoid(-margin) / len(diff) + l2 * w
        w -= lr * grad
    return w


def accuracy(w: np.ndarray, pairs) -> float:
    phi_w, phi_l, _ = pairs
    return float(np.mean((phi_w - phi_l) @ w > 0))


def bayes_ceiling(gaps: np.ndarray) -> float:
    """σ 噪声标签下，任何模型都达不到的上限：mean(max(p, 1−p))。"""
    p = sigmoid(gaps)
    return float(np.mean(np.maximum(p, 1 - p)))


def main() -> None:
    harden_console()
    rng = set_seed(7)

    train_pairs = make_pairs(rng, 600)
    test_pairs = make_pairs(rng, 200)
    w = fit(train_pairs[:2])

    acc_train = accuracy(w, train_pairs)
    acc_test = accuracy(w, test_pairs)
    ceiling = bayes_ceiling(test_pairs[2])

    print("奖励模型（Bradley-Terry，线性打分）")
    print("  训练偏好对 = 600，测试偏好对 = 200")
    print(f"  训练集排序准确率 = {acc_train:.1%}")
    print(f"  测试集排序准确率 = {acc_test:.1%}（贝叶斯上限 ≈ {ceiling:.1%}）")
    print(f"  学到的 w = {np.round(w, 3)}")
    print(f"  真实 w = {W_TRUE}")

    phi_w, phi_l, true_gap = test_pairs
    pred_gap = (phi_w - phi_l) @ w
    corr = float(np.corrcoef(pred_gap, true_gap)[0, 1])
    print(f"  预测分差与真实分差的相关系数 = {corr:.3f}")

    # 平移不变性：两个回答同时加 10 分，偏好概率不变
    r_w, r_l = 1.3, -0.7
    assert np.isclose(sigmoid(r_w - r_l), sigmoid((r_w + 10) - (r_l + 10))), \
        "常数平移不应改变偏好"

    # 与理论可达上限比较：差 6 个百分点以内即认为学到了真实偏好结构
    assert acc_test > ceiling - 0.06, f"测试准确率 {acc_test:.1%} 明显低于上限 {ceiling:.1%}"
    assert corr > 0.6, "预测分差应与真实分差正相关"
    print("\n结论：RM 学的是「同一 prompt 内的相对好坏」，绝对分值没有校准含义；")
    print(f"      {acc_test:.0%} 不是 bug，而是 σ 噪声标签下约 {ceiling:.0%} 上限的必然结果。")


if __name__ == "__main__":
    main()
