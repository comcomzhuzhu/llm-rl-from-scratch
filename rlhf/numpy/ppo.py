"""RLHF 第 3 环：PPO（裁剪 + 自适应 KL + 熵奖励）的最小实现。

任务是一个上下文赌博机（contextual bandit）：4 种 prompt，每种 4 个候选回答，
奖励带噪声。PPO 用「旧策略采样 → 优势 → 比值裁剪 → KL 约束」更新策略。

    Â = r − V(s)                              （单步任务，GAE 退化为一步 TD 误差）
    L = − min(ρÂ, clip(ρ,1−ε,1+ε)Â) + β·KL(π_old‖π) − c·H(π)

稳定性来自三处标准做法（不是调参）：
  1. 优势在批内归一化，使梯度尺度与奖励量纲无关；
  2. 自适应学习率：KL 超过目标值就缩小步长，低于目标就放大（PPO 的 KL 控制器）；
  3. 熵奖励：softmax 策略在确定性边界上梯度会消失，熵项保证早期探索，
     否则一次噪声采样就可能把策略锁死在次优动作上。

运行：
    python -m rlhf.numpy.ppo
"""

from __future__ import annotations

import numpy as np

from rl.scratch.common import harden_console, set_seed

N_CTX, N_ACT = 4, 4
R_MEAN = np.array([
    [4.0, 0.0, -2.0, 1.0],
    [-1.0, 3.0, 0.0, 2.0],
    [0.0, -2.0, 5.0, 1.0],
    [2.0, 1.0, 0.0, 4.0],
])
BEST = R_MEAN.max(axis=1)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def log_softmax_rows(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def sample(rng, logits, batch):
    p = softmax(logits)
    ctx = rng.integers(0, N_CTX, batch)
    act = np.array([rng.choice(N_ACT, p=p[c]) for c in ctx])
    return ctx, act


def true_return(logits: np.ndarray) -> float:
    """策略在真实奖励均值下的期望回报（不含噪声）。"""
    return float(np.sum(softmax(logits) * R_MEAN) / N_CTX)


def ppo_step(logits, ctx, act, adv, old_logp, old_pi, lr,
             clip=0.2, kl_beta=0.02, ent_coef=0.05):
    """一次裁剪目标 + KL 惩罚 + 熵奖励的参数更新，返回 (参数, 裁剪比例, KL)。"""
    logp_all = log_softmax_rows(logits)
    p = np.exp(logp_all)
    logp = logp_all[ctx, act]
    log_ratio = np.clip(logp - old_logp, -8.0, 8.0)   # 夹住指数，避免数值爆炸
    ratio = np.exp(log_ratio)
    unclip = ratio * adv
    clipped = np.clip(ratio, 1 - clip, 1 + clip) * adv
    active = unclip <= clipped          # min 选中未裁剪分支时才有梯度

    coef = -adv * ratio * active        # d(−min)/dlogπ
    grad = np.zeros_like(logits)
    np.add.at(grad, ctx, coef[:, None] * (np.eye(N_ACT)[act] - p[ctx]))
    grad /= len(ctx)

    grad += kl_beta * (p - old_pi) / N_CTX            # KL(π_old‖π)
    h = -np.sum(p * logp_all, axis=1, keepdims=True)   # 每个 context 的熵
    grad += -ent_coef * (p * (h - logp_all)) / N_CTX   # −c·H(π)

    kl = float(np.sum(old_pi * (np.log(old_pi + 1e-12) - logp_all)) / N_CTX)
    return logits - lr * grad, float(np.mean(~active)), kl


def main() -> None:
    harden_console()
    rng = set_seed(11)

    logits = np.zeros((N_CTX, N_ACT))
    value = np.zeros(N_CTX)             # 表格基线 V(s)
    lr, target_kl = 0.05, 0.01          # 自适应 KL 控制器的初值与目标
    print("PPO（上下文赌博机，4 个 prompt × 4 个回答）")
    print(f"  最优策略的期望回报 = {BEST.mean():.3f}")
    print(f"  初始策略的期望回报 = {true_return(logits):.3f}")

    clip_frac, kl = 0.0, 0.0
    for it in range(201):
        ctx, act = sample(rng, logits, 512)
        reward = R_MEAN[ctx, act] + rng.normal(0, 1.0, len(ctx))
        adv = reward - value[ctx]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)   # 优势归一化
        old_pi = softmax(logits.copy())
        old_logp = log_softmax_rows(logits)[ctx, act]

        for _ in range(4):              # 同一批数据做 4 个 epoch
            logits, clip_frac, kl = ppo_step(logits, ctx, act, adv, old_logp, old_pi, lr)

        if kl > 1.5 * target_kl:        # PPO 的自适应 KL 控制器
            lr = max(lr / 1.5, 1e-4)
        elif kl < target_kl / 1.5:
            lr = min(lr * 1.5, 0.2)

        # 基线按 context 取批内均值再滑动更新；不能直接 np.add.at(value, ctx, ...)：
        # 重复下标会把同一份 (r − V) 累加 100 多次，V 会来回过冲并爆掉。
        counts = np.bincount(ctx, minlength=N_CTX)
        means = np.bincount(ctx, weights=reward, minlength=N_CTX) / np.maximum(counts, 1)
        value += 0.1 * (means - value)

        if it % 50 == 0:
            print(f"  iter {it:3d} | 期望回报 {true_return(logits):6.3f} | "
                  f"裁剪比例 {clip_frac:4.1%} | KL={kl:.4f} | lr={lr:.4f}")

    final = true_return(logits)
    gap = 1 - final / BEST.mean()
    print(f"\n最终期望回报 = {final:.3f}（与最优差 {gap:.1%}）")
    print("学到的贪心动作（每个 prompt） =",
          np.argmax(softmax(logits), axis=1).tolist())
    print(f"最佳动作 = {np.argmax(R_MEAN, axis=1).tolist()}")
    assert gap < 0.10, f"PPO 应收敛到接近最优，实际差 {gap:.1%}"
    print("PPO 自检通过：裁剪目标、优势归一化、自适应 KL、熵奖励、策略收敛")


if __name__ == "__main__":
    main()
