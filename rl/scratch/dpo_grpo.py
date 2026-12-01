"""DPO 的闭式解与 Z 消去、GRPO 的组内归一化、RLOO 的留一法基线。


三组结论：
  ① DPO：由 RLHF 最优策略的闭式解
         π*(y|x) = (1/Z(x)) π_ref(y|x) exp(r(x,y)/β)
     反解出 r(x,y) = β log(π*/π_ref) + β log Z(x)，
     成对相减时 Z(x) 消去 —— 这才是不需要奖励模型的原因。
  ② GRPO：Â_i = (r_i − mean(r)) / std(r) 对「平移 + 正缩放」不变；
     去掉的是 value 网络，不是这个归一化。
  ③ RLOO：Â_i = r_i − mean_{j≠i}(r_j)。基线不含自己，与 r_i 独立；
     含自己的组均值会把梯度整体缩小 (K−1)/K 倍。

运行自检：
"""

from __future__ import annotations

import numpy as np

from .common import harden_console, set_seed


# ── 通用小工具 ────────────────────────────────────────────────────
def log_softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return z - (z.max() + np.log(np.exp(z - z.max()).sum()))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


# ── ① DPO ────────────────────────────────────────────────────────
def dpo_reference_setup(beta: float = 0.5, n: int = 5, seed: int = 0):
    """构造一个有限回答空间：参考策略 π_ref 与真实奖励 r。"""
    rng = set_seed(seed)
    ref_logits = rng.normal(0, 1, n)
    log_pi_ref = log_softmax(ref_logits)
    reward = rng.normal(0, 1, n)
    # 闭式最优策略：π* ∝ π_ref · exp(r/β)，即 logπ* = logπ_ref + r/β − log Z
    log_w = log_pi_ref + reward / beta
    log_Z = log_w.max() + np.log(np.exp(log_w - log_w.max()).sum())
    log_pi_star = log_w - log_Z
    return log_pi_ref, reward, log_pi_star, log_Z


def dpo_loss(z: np.ndarray, log_pi_ref: np.ndarray, w: int, l: int, beta: float) -> float:
    """−log σ( β [ (logπ_θ(y_w) − logπ_ref(y_w)) − (logπ_θ(y_l) − logπ_ref(y_l)) ] )"""
    log_pi = log_softmax(z)
    margin = (log_pi[w] - log_pi_ref[w]) - (log_pi[l] - log_pi_ref[l])
    return -np.log(sigmoid(beta * margin))


# ── ② GRPO ───────────────────────────────────────────────────────
def grpo_advantage(rewards: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return (rewards - rewards.mean()) / (rewards.std() + eps)


# ── ③ RLOO ───────────────────────────────────────────────────────
def rloo_advantage(rewards: np.ndarray) -> np.ndarray:
    k = len(rewards)
    total = rewards.sum()
    return rewards - (total - rewards) / (k - 1)


def expected_surrogate_gradient(policy: np.ndarray, reward: np.ndarray,
                                baseline: str, k: int) -> np.ndarray:
    """对 K 个 iid 采样枚举所有 K 元组，算出 E[Σ_i Â_i ∇logπ(a_i)]。"""
    n = len(policy)
    grad = np.zeros(n)
    for tup in np.ndindex(*([n] * k)):
        prob = 1.0
        for a in tup:
            prob *= policy[a]
        if prob == 0.0:
            continue
        r = reward[list(tup)]
        if baseline == "rloo":
            adv = rloo_advantage(r)
        elif baseline == "self":
            adv = r - r.mean()
        elif baseline == "none":
            adv = r
        else:
            raise ValueError(baseline)
        for i, a in enumerate(tup):
            score = -policy.copy()
            score[a] += 1.0                 # ∇_z log π(a) = e_a − π
            grad += prob * adv[i] * score
    return grad


def _selftest() -> None:
    harden_console()

    # ══ ① DPO ════════════════════════════════════════════════════
    beta = 0.5
    log_pi_ref, reward, log_pi_star, log_Z = dpo_reference_setup(beta)

    # 闭式解代入隐式奖励：β log(π*/π_ref) + β log Z 应精确还原 r
    implicit = beta * (log_pi_star - log_pi_ref) + beta * log_Z
    assert np.allclose(implicit, reward, atol=1e-12), f"隐式奖励还原失败：{implicit} vs {reward}"

    # 成对相减：Z 消去，只看两个回答的对数比之差
    pairs = [(0, 1), (2, 3), (4, 0), (1, 4)]
    for w, l in pairs:
        diff_full = implicit[w] - implicit[l]
        diff_noZ = beta * ((log_pi_star[w] - log_pi_ref[w]) - (log_pi_star[l] - log_pi_ref[l]))
        assert abs(diff_full - diff_noZ) < 1e-12, "Z 未消去"
        assert abs(diff_noZ - (reward[w] - reward[l])) < 1e-12

    # DPO 梯度的解析式：∇_z L = −β σ(−βΔ)(e_w − e_l)，用数值梯度核对
    z0 = log_pi_ref + 0.3 * np.sin(np.arange(5))
    w, l = 0, 1
    g_ana = np.zeros(5)
    marg = (log_softmax(z0)[w] - log_pi_ref[w]) - (log_softmax(z0)[l] - log_pi_ref[l])
    g_ana[w] = -beta * sigmoid(-beta * marg)
    g_ana[l] = +beta * sigmoid(-beta * marg)
    h = 1e-6
    g_num = np.array([(dpo_loss(z0 + h * np.eye(5)[i], log_pi_ref, w, l, beta)
                       - dpo_loss(z0 - h * np.eye(5)[i], log_pi_ref, w, l, beta)) / (2 * h)
                      for i in range(5)])
    assert np.allclose(g_ana, g_num, atol=1e-7), f"DPO 梯度不符：\n{g_ana}\n{g_num}"

    # π_θ = π* 时（取真实奖励更高者为 w）的损失应低于 π_θ = π_ref（Δ=0，损失 = log 2）
    wp, lp = int(np.argmax(reward)), int(np.argmin(reward))
    loss_star = dpo_loss(log_pi_star, log_pi_ref, wp, lp, beta)
    loss_ref = dpo_loss(log_pi_ref, log_pi_ref, wp, lp, beta)
    assert loss_star < loss_ref and abs(loss_ref - np.log(2)) < 1e-12

    # ══ ② GRPO ═══════════════════════════════════════════════════
    r = np.array([1.0, 0.5, 0.0, 2.0, -1.0])
    a1 = grpo_advantage(r)
    a2 = grpo_advantage(3.0 * r + 7.0)          # 平移 + 正缩放
    a3 = grpo_advantage(0.01 * grpo_advantage(r))
    assert np.allclose(a1, a2, atol=1e-6), f"GRPO 优势不具备平移/缩放不变性：{a1} vs {a2}"
    assert np.allclose(a1, a3, atol=1e-6), "GRPO 优势不是幂等的"
    assert abs(a1.mean()) < 1e-12, f"组内优势和应为 0：{a1.mean()}"
    assert abs(a1.std() - 1.0) < 1e-8, f"组内标准化后方差应为 1：{a1.std()}"
    # 奖励全相同时标准差为 0 —— 需跳过或加 eps
    flat = np.array([2.0, 2.0, 2.0])
    assert np.allclose(grpo_advantage(flat), 0.0)

    # ══ ③ RLOO ═══════════════════════════════════════════════════
    k = 3
    a_rloo = rloo_advantage(r)
    assert abs(a_rloo.sum()) < 1e-12, "留一法优势也是零和的"

    # 精确枚举：每样本产生的期望替代梯度
    policy = np.array([0.5, 0.3, 0.2])
    reward3 = np.array([1.0, 0.0, -1.0])
    grad_true = np.zeros(3)
    for a in range(3):
        score = -policy.copy()
        score[a] += 1.0
        grad_true += policy[a] * (reward3[a] - policy @ reward3) * score

    g_rloo = expected_surrogate_gradient(policy, reward3, "rloo", k)
    g_self = expected_surrogate_gradient(policy, reward3, "self", k)
    g_none = expected_surrogate_gradient(policy, reward3, "none", k)

    # RLOO：每个样本无偏 -> 合计 = K × 单样本梯度
    assert np.allclose(g_rloo, k * grad_true, atol=1e-12), \
        f"RLOO 应无偏：\n{g_rloo}\n{k*grad_true}"
    # 含自己的组均值：合计 = (K−1) × 单样本梯度（整体缩小 (K−1)/K）
    assert np.allclose(g_self, (k - 1) * grad_true, atol=1e-12), \
        f"含自身基线的偏差不是 (K−1)/K：\n{g_self}\n{(k-1)*grad_true}"
    # 无基线：K × 单样本梯度（方差更大，但无偏）
    assert np.allclose(g_none, k * grad_true, atol=1e-12)

    print(f"① DPO（β={beta}，5 个候选回答）")
    print("   隐式奖励 β log(π*/π_ref)+β logZ 与真实 r 的最大误差：",
          f"{np.max(np.abs(implicit - reward)):.2e}")
    print(f"   成对差 (r0−r1) = {reward[0]-reward[1]:+.6f}，"
          f"Z 消去后 = {beta*((log_pi_star[0]-log_pi_ref[0])-(log_pi_star[1]-log_pi_ref[1])):+.6f}")
    print(f"   DPO 梯度解析 vs 数值最大误差：{np.max(np.abs(g_ana - g_num)):.2e}")
    print(f"   损失：π_θ=π* 时 {loss_star:.4f} < π_θ=π_ref 时 {loss_ref:.4f}")

    print("\n② GRPO：r =", r)
    print("   Â =", np.round(a1, 4), f"（mean={a1.mean():.1e}, std={a1.std():.6f}）")
    print("   3r+7 的 Â 与 r 的 Â 最大差：", f"{np.max(np.abs(a1-a2)):.2e}")

    print(f"\n③ RLOO（K={k}）：r = {r}")
    print("   留一法 Â =", np.round(a_rloo, 4), f"（和={a_rloo.sum():.1e}）")
    print("   精确枚举的期望梯度（单样本尺度）：")
    print(f"     真实梯度       {np.round(grad_true, 6)}")
    print(f"     RLOO / K       {np.round(g_rloo / k, 6)}")
    print(f"     含自身均值 / K  {np.round(g_self / k, 6)}  -> 偏差因子 (K−1)/K = {(k-1)/k:.2f}")
    print("\ndpo_grpo.py 自检通过：DPO 闭式解与 Z 消去、梯度正确、GRPO 归一化不变性、RLOO 无偏")


if __name__ == "__main__":
    _selftest()
