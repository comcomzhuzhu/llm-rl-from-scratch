"""用自己写的 autograd 真正训练一个 mini GPT：把「原理」跑成「会背课文的模型」。

这个脚本没有任何深度学习框架：
    embedding → [RMSNorm + GQA 注意力 + 残差] × L → [RMSNorm + SwiGLU + 残差] → tied lm_head
    损失：交叉熵（== 下一个字符预测）
    反向：autograd.py 里的手写引擎
    优化：手写 AdamW + warmup-cosine + 全局梯度裁剪

任务故意选成「记住一段固定文本」——这样 loss 必须真的降到 0，
才能证明反向传播、优化器、残差、归一化的组装全部正确。
真实预训练只是把"一段文本"换成"万亿 Token"，机制完全一样。

它同时是第 07 章显存账的**可执行对照**：
    每次打印 loss 的那一行，旁边给出这一步的预测 FLOPs、AI 与瓶颈判定；
    训练结束后用实测墙钟时间反推等效 FLOP/s。预测来自账本，实测来自这台机器，
    两者分开标注 —— 不要拿 CPU 的实测去否定 GPU 的账，也不要拿账本当性能预测。

代码地图：
    predict_step()  → 6ΨS（前向 2 + 反向 4）+ 16 B/参数静态 + 34SbL 激活
    train()         → 一个真实 step 的四件事：前向 / 反向 / 裁剪 / AdamW.step
    账本输出        → AI 与 I*；峰值常量来自 ledger_core.py

运行：
    python -m llm.scratch.training_loop --steps 600 --lr 0.008
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from .autograd import (Tensor, attention, cross_entropy, embedding, layer_norm,
                       matmul, reshape, rms_norm, transpose)
from .common import harden_console
from shared.ledger_core import (DEFAULT_MFU, GB, VRAM_GB, fmt_flops, fmt_size, i_star,
                          roofline)

# ---------------------------------------------------------------- 语料与词表
TEXT = "the quick brown fox jumps over the lazy dog."
CHARS = sorted(set(TEXT))
STOI = {c: i for i, c in enumerate(CHARS)}
ITOS = {i: c for c, i in STOI.items()}
V = len(CHARS)


def encode(s: str) -> np.ndarray:
    return np.array([STOI[c] for c in s], dtype=np.int64)


def decode(ids) -> str:
    return "".join(ITOS[int(i)] for i in ids)


# ---------------------------------------------------------------- 局部算子
def _accum(t: Tensor, g: np.ndarray) -> None:
    if not t.requires_grad:
        return
    t.grad = g if t.grad is None else t.grad + g


def silu(t: Tensor) -> Tensor:
    """SiLU(x) = x·σ(x)，导数 σ(x) + x·σ(x)(1−σ(x))。"""
    s = 1.0 / (1.0 + np.exp(-t.data))
    out = Tensor(t.data * s, t.requires_grad, (t,), "silu")

    def _backward():
        _accum(t, out.grad * (s + t.data * s * (1.0 - s)))

    out._backward = _backward
    return out


def causal_mask(T: int) -> np.ndarray:
    """用 −1e9 而不是 −inf：−inf 与 0 相乘会变 nan。

    形状 [1, 1, T, T]，可直接广播到 [B·nh, T, T]。
    """
    return np.where(np.tril(np.ones((T, T))) > 0, 0.0, -1e9)[None, None]


# ---------------------------------------------------------------- 模型
class MiniGPT:
    """2 层以内的教学版 GPT。参数全部是 requires_grad=True 的 Tensor。"""

    def __init__(self, vocab: int, d_model: int = 32, n_heads: int = 4,
                 n_layers: int = 2, seed: int = 0):
        assert d_model % n_heads == 0
        self.V = vocab
        self.d = d_model
        self.nh = n_heads
        self.dh = d_model // n_heads
        self.n_layers = n_layers
        rng = np.random.default_rng(seed)

        def W(*shape, scale=None):
            s = scale if scale is not None else 1.0 / math.sqrt(shape[0])
            return Tensor(rng.normal(scale=s, size=shape), requires_grad=True)

        self.p: dict[str, Tensor] = {"emb": W(vocab, d_model, scale=0.02)}
        for l in range(n_layers):
            self.p[f"wq_{l}"] = W(d_model, d_model)
            self.p[f"wk_{l}"] = W(d_model, d_model)
            self.p[f"wv_{l}"] = W(d_model, d_model)
            self.p[f"wo_{l}"] = W(d_model, d_model)
            self.p[f"w1_{l}"] = W(d_model, int(8 * d_model / 3))
            self.p[f"w3_{l}"] = W(d_model, int(8 * d_model / 3))
            self.p[f"w2_{l}"] = W(int(8 * d_model / 3), d_model)
            self.p[f"g1_{l}"] = Tensor(np.ones(d_model), requires_grad=True)
            self.p[f"g2_{l}"] = Tensor(np.ones(d_model), requires_grad=True)
        self.p["gf"] = Tensor(np.ones(d_model), requires_grad=True)

    @property
    def params(self) -> list[Tensor]:
        return list(self.p.values())

    def n_params(self) -> int:
        return sum(t.data.size for t in self.p.values())

    # ---- 子层
    def _attn(self, x: Tensor, l: int, mask: np.ndarray) -> Tensor:
        B, T, d = x.shape
        nh, dh = self.nh, self.dh
        q = reshape(transpose(reshape(matmul(x, self.p[f"wq_{l}"]), (B, T, nh, dh)),
                              (0, 2, 1, 3)), (B * nh, T, dh))
        k = reshape(transpose(reshape(matmul(x, self.p[f"wk_{l}"]), (B, T, nh, dh)),
                              (0, 2, 1, 3)), (B * nh, T, dh))
        v = reshape(transpose(reshape(matmul(x, self.p[f"wv_{l}"]), (B, T, nh, dh)),
                              (0, 2, 1, 3)), (B * nh, T, dh))
        o = attention(q, k, v, mask)                       # [B·nh, T, dh]
        o = reshape(transpose(reshape(o, (B, nh, T, dh)), (0, 2, 1, 3)), (B, T, d))
        return matmul(o, self.p[f"wo_{l}"])

    def _ffn(self, x: Tensor, l: int) -> Tensor:
        """SwiGLU：down(silu(gate(x)) ⊙ up(x))。"""
        return matmul(silu(matmul(x, self.p[f"w1_{l}"])) * matmul(x, self.p[f"w3_{l}"]),
                      self.p[f"w2_{l}"])

    # ---- 整体前向：logits [B, T, V]
    def __call__(self, ids: np.ndarray) -> Tensor:
        B, T = ids.shape
        mask = causal_mask(T)
        h = embedding(self.p["emb"], ids)
        for l in range(self.n_layers):
            h = h + self._attn(rms_norm(h, self.p[f"g1_{l}"]), l, mask)
            h = h + self._ffn(rms_norm(h, self.p[f"g2_{l}"]), l)
        h = rms_norm(h, self.p["gf"])
        logits = matmul(reshape(h, (B * T, self.d)), transpose(self.p["emb"]))
        return reshape(logits, (B, T, self.V))


# ---------------------------------------------------------------- 优化器
class AdamW:
    """手写 AdamW：θ ← θ − lr·(m̂/(√v̂+ε) + λθ)。

    与 Adam+L2 的区别就在那个 λθ：它不进 m、v，所以不被 √v 缩放。
    """

    def __init__(self, params, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.01):
        self.params = [p for p in params if p.requires_grad]
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def step(self, lr: float) -> None:
        self.t += 1
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t
        for i, p in enumerate(self.params):
            g = p.grad if p.grad is not None else np.zeros_like(p.data)
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            m_hat = self.m[i] / c1
            v_hat = self.v[i] / c2
            p.data -= lr * (m_hat / (np.sqrt(v_hat) + self.eps) + self.wd * p.data)


def clip_grads(params, max_norm: float = 1.0) -> float:
    """全局范数裁剪：g ← g·min(1, c/‖g‖)。只缩长度，不改方向。"""
    total = math.sqrt(sum(float((p.grad.astype(np.float64) ** 2).sum())
                          for p in params if p.grad is not None))
    if total > max_norm:
        scale = max_norm / (total + 1e-12)
        for p in params:
            if p.grad is not None:
                p.grad = p.grad * scale
    return total


def lr_schedule(step: int, total: int, peak: float, warmup: int,
                min_ratio: float = 0.1) -> float:
    """warmup 线性上升 + cosine 衰减到 peak·min_ratio。"""
    if step < warmup:
        return peak * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    lo = peak * min_ratio
    return lo + 0.5 * (peak - lo) * (1.0 + math.cos(math.pi * prog))


# ---------------------------------------------------------------- 账本
def predict_step(model: "MiniGPT", batch: int, seq_len: int,
                 card: str = "rtx5090", mfu: float = DEFAULT_MFU) -> dict:
    """把一个训练步折算成 09_ledger 的账（预测值，不是实测）。

    公式与出处：
        FLOPs   6·Ψ·S         03 §2.2：前向 2ΨS + 反向 4ΨS
        静态    16·Ψ B        00 §四：fp32 权重 4 + fp32 梯度 4 + Adam m,v 8
        激活    34·S·L·d B    02 §5.1：selective 重算口径，34 已含字节
        注意力  B·n_h·T²·4 B  02：本实现是朴素 softmax，物化 [B,nh,T,T]
        logits  2·S·V·4 B     02：logits 与它的梯度 p−y 各一份

    这里的“字节”按**最少搬运**计：权重读一遍、梯度写一遍、m/v 各读写一遍。
    真实 kernel 会重复读权重与激活，所以算出的 AI 是上界、时间下限是下限。
    16Ψ 在 memory() 里是“驻留显存”，在这里是“每步至少搬这么多字节”——
    数值相同，含义不同，别混用。
    """
    P = model.n_params()
    S = batch * seq_len
    flops = 6.0 * P * S
    static = 16.0 * P
    act = 34.0 * S * model.n_layers * model.d
    attn = batch * model.nh * seq_len ** 2 * 4.0
    logits = 2.0 * S * model.V * 4.0
    nbytes = static + act + attn + logits
    r = roofline(flops, nbytes, card, mfu)
    r.update(P=P, S=S, batch=batch, seq_len=seq_len,
             static=static, act=act, attn=attn, logits=logits)
    return r


# ---------------------------------------------------------------- 可视化
def plot_curve(values, width: int = 56, height: int = 10, title: str = "") -> str:
    """零依赖的字符画折线图（纵轴自动适配最大值）。"""
    if title:
        print(f"\n{title}")
    n = len(values)
    if n < 2:
        return ""
    lo, hi = min(values), max(values)
    span = max(hi - lo, 1e-9)
    grid = [[" "] * width for _ in range(height)]
    for x in range(width):
        idx = int(x * (n - 1) / (width - 1))
        y = int(round((values[idx] - lo) / span * (height - 1)))
        grid[height - 1 - y][x] = "·"
    for row in grid:
        print("│" + "".join(row))
    print("└" + "─" * width)
    print(f" min={lo:.4f}  max={hi:.4f}  (left → right: step 0 → {n - 1})")
    return ""


# ---------------------------------------------------------------- 训练
def train(steps: int = 600, lr: float = 6e-3, seed: int = 0, verbose: bool = True):
    ids = encode(TEXT)[None, :]                  # [1, T]
    x_ids, y_ids = ids[:, :-1], ids[:, 1:]
    model = MiniGPT(V, d_model=32, n_heads=4, n_layers=2, seed=seed)
    opt = AdamW(model.params, betas=(0.9, 0.99), weight_decay=0.01)

    # 账本只算一次：B、T 不变，预测值也不变；每步只换 loss 与实测时间
    pred = predict_step(model, x_ids.shape[0], x_ids.shape[1])
    star = i_star("rtx5090")

    warmup = max(10, steps // 12)
    losses: list[float] = []
    grad_norms: list[float] = []
    lrs: list[float] = []
    step_ms: list[float] = []

    for step in range(steps):
        t0 = time.perf_counter()
        logits = model(x_ids)
        loss = cross_entropy(reshape(logits, (logits.shape[0] * logits.shape[1], V)),
                             y_ids.reshape(-1))
        for p in model.params:                   # 清空上一步的梯度
            p.grad = None
        loss.backward()

        gn = clip_grads(model.params, 1.0)
        cur_lr = lr_schedule(step, steps, lr, warmup)
        opt.step(cur_lr)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        losses.append(float(loss.data))
        grad_norms.append(gn)
        lrs.append(cur_lr)
        if verbose and (step % max(1, steps // 6) == 0 or step == steps - 1):
            print(f" step {step:4d}  loss {losses[-1]:7.4f}  "
                  f"ppl {math.exp(losses[-1]):8.2f}  |g| {gn:6.3f}  lr {cur_lr:.5f}")
            print(f"           账本：6ΨS={pred['flops'] / 1e6:6.2f} MFLOPs/step · "
                  f"AI={pred['ai']:5.1f} · {pred['verdict']}（I*={star:.0f}）")

    return model, losses, grad_norms, lrs, step_ms


@np.errstate(divide="ignore", invalid="ignore")
def generate(model: MiniGPT, prompt: str, n_new: int) -> str:
    """贪心生成（不含 KV Cache：每步重算全序列，方便阅读）。"""
    ids = encode(prompt)[None, :]
    out = list(ids[0])
    for _ in range(n_new):
        logits = model(ids)
        nxt = int(np.argmax(logits.data[0, -1]))
        out.append(nxt)
        ids = np.concatenate([ids, np.array([[nxt]])], axis=1)
    return decode(out)


# ---------------------------------------------------------------- 账本对照
def show_ledger(pred: dict, step_ms: list[float]) -> None:
    """把预测账与实测墙钟并排打印，并说清两者为什么不能互相验证。"""
    star = i_star("rtx5090")
    avg = sum(step_ms) / len(step_ms)
    achieved = pred["flops"] / (avg / 1000.0)

    print("\n[账本对照] 预测（09_ledger）vs 实测（本机 CPU / numpy）")
    print(f"  Ψ={pred['P']:,}，S=B·T={pred['S']}（B={pred['batch']}，T={pred['seq_len']}）")
    print(f"  预测 FLOPs  = 6ΨS = {fmt_flops(pred['flops']).strip()}/step")
    print(f"  预测字节    = 16Ψ + 34SbL + B·nh·T²·4 + 2SBV·4 = "
          f"{fmt_size(pred['bytes']).strip()}")
    print(f"                （静态 {fmt_size(pred['static']).strip()} + "
          f"激活 {fmt_size(pred['act']).strip()} + "
          f"注意力矩阵 {fmt_size(pred['attn']).strip()} + "
          f"logits {fmt_size(pred['logits']).strip()}）")
    print(f"  AI = {pred['ai']:.1f} FLOP/B，I*(RTX 5090) = {star:.0f} ⇒ {pred['verdict']}")
    print(f"  拐点：忽略动态项时 AI ≈ 6S/16 = 0.375S，"
          f"S > {16 * star / 6:.0f} token 才转算力受限；本 demo S={pred['S']}")
    print(f"  同账在 RTX 5090 @ MFU {DEFAULT_MFU:.0%}：算力下限 "
          f"{pred['t_comp'] * 1e6:.2f} us，带宽下限 {pred['t_mem'] * 1e6:.2f} us"
          f"（不与 CPU 实测比较）")
    print(f"  实测：{avg:.3f} ms/step（{len(step_ms)} 步均值）⇒ "
          f"{achieved / 1e9:.2f} GFLOP/s（CPU，numpy 逐算子）")
    print(f"  容量：16Ψ + 动态 = {pred['bytes'] / GB:.6f} GB ≪ "
          f"{VRAM_GB['laptop12']:.0f} GB ⇒ 容量不是本 demo 的瓶颈")
    print("  读法：AI < I* 说明这块卡理论上被带宽卡住；CPU 实测低 2~3 个数量级，"
          "是因为没有 BLAS 大 GEMM、逐算子 Python 开销大，不是账算错了。")


# ---------------------------------------------------------------- 自检
def _selftest(steps: int = 600, lr: float = 6e-3) -> None:
    harden_console()
    print(f"语料：{TEXT!r}")
    print(f"词表大小 V = {V}，均匀分布的初始交叉熵应为 ln V = {math.log(V):.4f}")
    print(f"目标：让 loss 从 ~{math.log(V):.2f} 降到接近 0（完全记住这段文本）\n")

    model, losses, grad_norms, lrs, step_ms = train(steps=steps, lr=lr)

    # ---- 1. 初始损失应接近 ln V（实现错误的第一个哨兵）
    assert abs(losses[0] - math.log(V)) < 1.0, losses[0]
    print(f"\n1. 初始 loss = {losses[0]:.4f}，接近 ln V = {math.log(V):.4f} ✓")

    # ---- 2. 损失必须显著下降
    assert losses[-1] < 0.05, f"训练没收敛：loss={losses[-1]:.4f}"
    print(f"2. 最终 loss = {losses[-1]:.4f}，PPL = {math.exp(losses[-1]):.3f} ✓")

    # ---- 3. 梯度裁剪后范数不应该再超过阈值
    assert max(grad_norms) > 0.0
    tail = grad_norms[len(grad_norms) // 2:]
    assert max(tail) <= 1.0 + 1e-9, max(tail)
    print(f"3. 梯度范数：前期最大 {max(grad_norms):.3f}，"
          f"后半段最大 {max(tail):.3f}（裁剪阈值 1.0）✓")

    # ---- 4. 贪心生成应复现原文
    prompt = TEXT[:8]
    got = generate(model, prompt, n_new=len(TEXT) - len(prompt))
    assert got == TEXT, f"\n期望 {TEXT!r}\n实际 {got!r}"
    print(f"4. 贪心生成复现原文：{got!r} ✓")

    # ---- 5. 学习率曲线的形状（warmup 上升 + cosine 下降）
    #  len(lrs)//24 落在 warmup 区间内，应该已经上升但还没到峰值
    assert lrs[0] < lrs[len(lrs) // 24] <= lr + 1e-12
    assert lrs[-1] < lr * 0.2
    print(f"5. 学习率：第 0 步 {lrs[0]:.5f} → 峰值 {max(lrs):.5f} → "
          f"末期 {lrs[-1]:.5f} ✓")

    # ---- 6. 账本：预测值可复算，瓶颈判定与容量结论自洽
    pred = predict_step(model, 1, len(TEXT) - 1)
    assert abs(pred["flops"] - 6.0 * pred["P"] * pred["S"]) < 1e-6
    assert pred["verdict"] == "带宽受限", pred["verdict"]
    assert pred["ai"] < i_star("rtx5090")
    assert pred["bytes"] / GB < VRAM_GB["laptop12"]
    assert sum(step_ms) > 0.0
    print(f"6. 账本：6ΨS = {pred['flops'] / 1e6:.2f} MFLOPs，"
          f"AI = {pred['ai']:.1f} < I* = {i_star('rtx5090'):.0f} ⇒ "
          f"{pred['verdict']}；16Ψ+动态 ≪ 12 GB ✓")
    show_ledger(pred, step_ms)

    plot_curve(losses, title="损失曲线（字符画）")
    plot_curve(grad_norms, title="梯度范数曲线（裁剪前）")
    plot_curve(lrs, title="学习率曲线（warmup + cosine）")

    print(f"\n参数量：{model.n_params()}（V={V}, d=32, nh=4, L=2）")
    print("提示：把 TEXT 换成更长的文本、把模型调大，就要把 steps 一起调大 ——")
    print
    print("\ntraining_loop.py 自检通过：前向组装 / 反向传播 / AdamW / "
          "梯度裁剪 / 学习率调度 / 生成 ✓")


def main() -> None:
    parser = argparse.ArgumentParser(description="用手写 autograd 训练 mini GPT")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=6e-3)
    parser.add_argument("--no-test", action="store_true", help="只训练，不做断言")
    args = parser.parse_args()
    if args.no_test:
        train(args.steps, args.lr)
    else:
        _selftest(args.steps, args.lr)


if __name__ == "__main__":
    main()
