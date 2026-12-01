"""RLHF 第 5 环：GRPO / RLVR 的最小实现（组相对策略优化 + 可验证奖励）。

任务：算术题 "a + b ="，模型输出一个数字（0~9）。奖励是 exact-match，
不需要奖励模型；同一道题采样 G 条回答，组内标准化得到优势：

    Â_i = (r_i − mean(r)) / (std(r) + ε)
    L = − min(ρÂ, clip(ρ,1±ε)Â) + β·KL(π_θ‖π_ref)

组内奖励全相同（std=0）时该组没有信号，直接跳过 —— 这是最常见的坑。

运行：
    python -m rlhf.numpy.grpo
"""

from __future__ import annotations

import numpy as np

from rl.scratch.common import harden_console, set_seed

PROMPTS = [(a, b) for a in range(1, 5) for b in range(1, 5)]   # 16 道题
N_PROMPT, N_DIGIT = len(PROMPTS), 10
G = 8                    # 每题采样几条
BETA_KL = 0.02
CLIP = 0.2


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def sample_group(rng, logits, idx):
    """对每道题采样 G 个数字，返回 (题号, 动作, 旧 logp, 旧策略)。"""
    p = softmax(logits)
    ctx = np.repeat(idx, G)
    act = np.array([rng.choice(N_DIGIT, p=p[c]) for c in ctx])
    old_logp = log_softmax(logits)[ctx, act]
    return ctx, act, old_logp, p.copy()


def group_advantage(reward: np.ndarray, ctx: np.ndarray) -> np.ndarray:
    adv = np.zeros_like(reward)
    for c in np.unique(ctx):
        m = ctx == c
        r = reward[m]
        std = r.std()
        adv[m] = 0.0 if std < 1e-8 else (r - r.mean()) / (std + 1e-8)
    return adv


def grpo_step(logits, ref_logits, ctx, act, adv, old_logp, old_pi, lr,
              ent_coef=0.01):
    logp_all = log_softmax(logits)
    p = np.exp(logp_all)
    ratio = np.exp(np.clip(logp_all[ctx, act] - old_logp, -8, 8))
    unclip = ratio * adv
    clipped = np.clip(ratio, 1 - CLIP, 1 + CLIP) * adv
    active = unclip <= clipped
    coef = -adv * ratio * active

    grad = np.zeros_like(logits)
    np.add.at(grad, ctx, coef[:, None] * (np.eye(N_DIGIT)[act] - p[ctx]))
    grad /= len(ctx)

    p_ref = softmax(ref_logits)
    grad += BETA_KL * (p - p_ref) / N_PROMPT          # KL(π_θ‖π_ref)
    h = -np.sum(p * logp_all, axis=1, keepdims=True)
    grad += -ent_coef * (p * (h - logp_all)) / N_PROMPT
    return logits - lr * grad


def accuracy(logits) -> float:
    greedy = np.argmax(logits, axis=1)
    return float(np.mean([greedy[i] == PROMPTS[i][0] + PROMPTS[i][1]
                          for i in range(N_PROMPT)]))


def main() -> None:
    harden_console()
    rng = set_seed(5)

    logits = np.zeros((N_PROMPT, N_DIGIT))
    ref_logits = np.zeros_like(logits)
    print("GRPO / RLVR（算术题 exact-match 奖励）")
    print(f"  题数 = {N_PROMPT}，每题采样 G = {G}，初始贪心准确率 = {accuracy(logits):.1%}")

    for it in range(301):
        idx = rng.integers(0, N_PROMPT, 8)            # 每步 8 道题
        ctx, act, old_logp, old_pi = sample_group(rng, logits, idx)
        answer = np.array([PROMPTS[c][0] + PROMPTS[c][1] for c in ctx])
        reward = (act == answer).astype(float)
        adv = group_advantage(reward, ctx)

        for _ in range(2):
            logits = grpo_step(logits, ref_logits, ctx, act, adv, old_logp, old_pi, 0.2)

        if it % 50 == 0:
            print(f"  iter {it:3d} | 采样准确率 {reward.mean():5.1%} | "
                  f"贪心准确率 {accuracy(logits):5.1%} | 零优势样本 {np.mean(adv == 0):4.1%}")

    final = accuracy(logits)
    print(f"\n最终贪心准确率 = {final:.1%}")
    print("每道题学到的答案 =", np.argmax(logits, axis=1).tolist())
    print("真实答案         =", [a + b for a, b in PROMPTS])
    assert final > 0.9, f"GRPO 应学出算术规则，实际 {final:.1%}"
    print("GRPO 自检通过：组内归一化、零方差跳过、KL 约束、可验证奖励收敛")


if __name__ == "__main__":
    main()
