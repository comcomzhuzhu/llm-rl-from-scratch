"""RLHF 第 1 环：SFT 的最小可运行实现（numpy，无需框架）。

模型故意做得很小：用「指令的两个上下文词 + 前两个 Token」的 one-hot 拼接做特征，
线性 softmax 预测下一个 Token。梯度可以手推，注意力全部放在 **loss mask** 上：

    L = − Σ_t m_t · log π(y_t | y_<t)
    m_t = 1 只当 t 位于回答段；prompt 段不产生损失

运行：
    python -m rlhf.numpy.sft
"""

from __future__ import annotations

import numpy as np

from rl.scratch.common import harden_console

# 玩具词表：0=BOS 1=USER 2=SEP 3=EOS，4~7 是回答里的动作词
VOCAB = ["<bos>", "<user>", "<sep>", "<eos>", "up", "down", "left", "right"]
BOS, USER, SEP, EOS = 0, 1, 2, 3

# 四条指令：prompt 固定，回答不同；训练目标是学会「看到 SEP 后该接什么」
SAMPLES = [
    ([BOS, USER, 4, 5, SEP], [6, 7, EOS]),
    ([BOS, USER, 5, 6, SEP], [4, 4, EOS]),
    ([BOS, USER, 6, 7, SEP], [5, 5, EOS]),
    ([BOS, USER, 4, 7, SEP], [6, 6, EOS]),
]


def features(ctx: int, ctx2: int, prev2: int, prev1: int) -> np.ndarray:
    """指令的两个上下文词 + 两个前序 Token，四段 one-hot，长度 4V。"""
    x = np.zeros(4 * len(VOCAB))
    x[ctx] = 1.0
    x[len(VOCAB) + ctx2] = 1.0
    x[2 * len(VOCAB) + prev2] = 1.0
    x[3 * len(VOCAB) + prev1] = 1.0
    return x


def build_dataset(mask_prompt: bool) -> tuple[np.ndarray, np.ndarray]:
    """返回 (X, y)；mask_prompt=False 时把 prompt 段也当监督信号。"""
    X, y = [], []
    for prompt, answer in SAMPLES:
        seq = prompt + answer
        ctx, ctx2 = prompt[2], prompt[3]
        for t in range(1, len(seq)):
            if mask_prompt and t < len(prompt):
                continue
            X.append(features(ctx, ctx2, seq[t - 2] if t >= 2 else BOS, seq[t - 1]))
            y.append(seq[t])
    return np.array(X), np.array(y)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train(X: np.ndarray, y: np.ndarray, steps: int = 4000, lr: float = 0.6) -> np.ndarray:
    """线性 softmax + 交叉熵，解析梯度（批量梯度下降）。"""
    V, N = len(VOCAB), len(X)
    W = np.zeros((4 * V, V))
    Y = np.eye(V)[y]
    for _ in range(steps):
        P = softmax(X @ W)
        W -= lr * (X.T @ (P - Y) / N)
    return W


def evaluate(W: np.ndarray) -> tuple[float, float]:
    """返回 (回答段准确率, prompt 段准确率)；用于展示 mask 的作用。"""
    correct = {"answer": 0, "prompt": 0}
    total = {"answer": 0, "prompt": 0}
    for prompt, answer in SAMPLES:
        seq = prompt + answer
        ctx, ctx2 = prompt[2], prompt[3]
        for t in range(1, len(seq)):
            x = features(ctx, ctx2, seq[t - 2] if t >= 2 else BOS, seq[t - 1])
            pred = int(np.argmax(x @ W))
            key = "answer" if t >= len(prompt) else "prompt"
            total[key] += 1
            correct[key] += int(pred == seq[t])
    return correct["answer"] / total["answer"], correct["prompt"] / total["prompt"]


def main() -> None:
    harden_console()

    X, y = build_dataset(mask_prompt=True)
    W = train(X, y)
    acc_answer, acc_prompt = evaluate(W)
    loss = -np.mean(np.log(softmax(X @ W)[np.arange(len(y)), y]))

    print("SFT（只对回答段计损失）")
    print(f"  监督样本数 = {len(y)}（prompt 段被 mask 掉）")
    print(f"  训练损失   = {loss:.4f}")
    print(f"  回答段准确率 = {acc_answer:.1%}")
    print(f"  prompt 段准确率 = {acc_prompt:.1%}（不监督，本来就不该看）")

    X2, y2 = build_dataset(mask_prompt=False)
    W2 = train(X2, y2)
    acc_a2, acc_p2 = evaluate(W2)
    print("\n对照（prompt 段一起训练）")
    print(f"  样本数 = {len(y2)}")
    print(f"  回答段准确率 = {acc_a2:.1%}，prompt 段准确率 = {acc_p2:.1%}")

    assert acc_answer == 1.0, f"回答段应完全学会，实际 {acc_answer:.1%}"
    assert len(y) < len(y2), "mask 后样本数应更少"
    print("\n结论：mask 不是省算力，而是告诉模型「哪些 Token 才是我要你学的分布」。")


if __name__ == "__main__":
    main()
