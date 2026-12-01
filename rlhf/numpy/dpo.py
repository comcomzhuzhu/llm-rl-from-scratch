"""RLHF 第 4 环：DPO 的最小实现（闭式偏好优化，不需要奖励模型）。

核心恒等式（RLHF 最优策略的闭式解）：

    π*(y|x) = (1/Z(x)) · π_ref(y|x) · exp(r(x,y)/β)
    ⇒ r(x,y) = β log(π*/π_ref) + β log Z(x)

成对相减时 log Z(x) 消去，于是偏好可以直接用两个策略的对数比表示：

    L_DPO = − log σ( β[(logπ_θ(y_w)−logπ_ref(y_w)) − (logπ_θ(y_l)−logπ_ref(y_l))] )

运行：
    python -m rlhf.numpy.dpo
"""

from __future__ import annotations

import numpy as np

from rl.scratch.common import harden_console, set_seed

N_RESP = 6
BETA = 0.5


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    return z - np.log(np.exp(z - z.max()).sum())


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def build_problem(rng: np.random.Generator):
    """构造有限回答空间上的参考策略与真实奖励。"""
    log_pi_ref = log_softmax(rng.normal(0, 1, N_RESP))
    reward = rng.normal(0, 1, N_RESP)
    log_w = log_pi_ref + reward / BETA
    log_z = log_w.max() + np.log(np.exp(log_w - log_w.max()).sum())
    return log_pi_ref, reward, log_w - log_z, float(log_z)


def make_pairs(rng, reward, n: int) -> list[tuple[int, int]]:
    pairs = []
    while len(pairs) < n:
        w, l = rng.integers(0, N_RESP, 2)
        if w == l:
            continue
        if rng.random() < sigmoid(reward[w] - reward[l]):
            pairs.append((int(w), int(l)))
        else:
            pairs.append((int(l), int(w)))
    return pairs


def dpo_loss_and_grad(theta, log_pi_ref, pairs, beta=BETA):
    logp = log_softmax(theta)
    ws = np.array([w for w, _ in pairs])
    ls = np.array([l for _, l in pairs])
    margin = (logp[ws] - log_pi_ref[ws]) - (logp[ls] - log_pi_ref[ls])
    c = sigmoid(-beta * margin) * beta
    loss = -np.mean(np.log(sigmoid(beta * margin)))
    # dlogπ_i/dz_j = δ_ij − p_j，且 Σg = 0，所以梯度就是 g 本身
    g = np.zeros_like(theta)
    np.add.at(g, ws, -c)
    np.add.at(g, ls, c)
    return float(loss), g / len(pairs)


def dpo_accuracy(theta, log_pi_ref, pairs, beta=BETA) -> float:
    logp = log_softmax(theta)
    ws = np.array([w for w, _ in pairs])
    ls = np.array([l for _, l in pairs])
    margin = (logp[ws] - log_pi_ref[ws]) - (logp[ls] - log_pi_ref[ls])
    return float(np.mean(beta * margin > 0))


def main() -> None:
    harden_console()
    rng = set_seed(3)

    log_pi_ref, reward, log_pi_star, log_z = build_problem(rng)
    train = make_pairs(rng, reward, 2000)
    test = make_pairs(rng, reward, 200)
    # 偏好标签由 σ(真实分差) 采样而来，任何分类器都有贝叶斯上限；
    # DPO 在无限数据下的最优解就是 π*，所以拿 π* 的准确率当参照。
    ceiling = float(np.mean([max(sigmoid(reward[w] - reward[l]),
                                 1 - sigmoid(reward[w] - reward[l]))
                             for w, l in test]))

    # 验证闭式解：β log(π*/π_ref) + β log Z 精确还原真实奖励
    implicit = BETA * (log_pi_star - log_pi_ref) + BETA * log_z
    err = float(np.max(np.abs(implicit - reward)))
    assert err < 1e-12, f"闭式解还原失败：{err}"
    print("① 闭式解检验")
    print(f"   β log(π*/π_ref) + β logZ 与真实奖励的最大误差 = {err:.2e}")
    print(f"   成对相减后 Z 消去：r0−r1 = {reward[0]-reward[1]:+.6f}")

    # 训练：从均匀策略出发
    theta = np.zeros(N_RESP)
    acc_before = dpo_accuracy(theta, log_pi_ref, test)
    loss0, _ = dpo_loss_and_grad(theta, log_pi_ref, train)
    for _ in range(3000):
        loss, grad = dpo_loss_and_grad(theta, log_pi_ref, train)
        theta -= 0.5 * grad
    loss1, _ = dpo_loss_and_grad(theta, log_pi_ref, train)
    acc_after = dpo_accuracy(theta, log_pi_ref, test)

    print("\n② 训练")
    print(f"   训练偏好对 = 2000，梯度步数 = 3000")
    print(f"   损失：{loss0:.4f} → {loss1:.4f}")
    print(f"   测试偏好准确率：{acc_before:.1%} → {acc_after:.1%}（贝叶斯上限 ≈ {ceiling:.1%}）")

    # 隐式奖励与真实奖励的秩相关（只差常数，所以看排序）
    imp = BETA * (log_softmax(theta) - log_pi_ref)
    rank = np.argsort(np.argsort(imp))
    true_rank = np.argsort(np.argsort(reward))
    print(f"   隐式奖励排序 = {rank.tolist()}")
    print(f"   真实奖励排序 = {true_rank.tolist()}")

    assert acc_after > acc_before + 0.05, "DPO 应明显提升偏好准确率"
    assert acc_after >= ceiling - 0.05, \
        f"偏好准确率 {acc_after:.1%} 明显低于可达上限 {ceiling:.1%}"
    assert loss1 < loss0, "DPO 损失应下降"
    print("\nDPO 自检通过：闭式解、Z 消去、梯度、偏好准确率提升")


if __name__ == "__main__":
    main()
