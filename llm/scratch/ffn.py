"""FFN：标准两层 FFN / SwiGLU FFN / 简易 MoE。

运行自检：
"""

from __future__ import annotations

import numpy as np

from .activations import gelu, silu
from .common import harden_console, softmax

__all__ = ["StandardFFN", "SwiGLUFFN", "SimpleMoE", "ffn_param_count"]


# ── 公式 ──────────────────────────────────────────────────────────
#   y = W_down · σ(W_up · x)，d_ff = 4d，参数量 = 2·d·d_ff = 8d²
#   σ 早期是 ReLU，现代换成 GELU（GPT-2 起）。
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间：两个 GEMM，共 2·(2·d·d_ff) = 16d² FLOP/Token；
#   当 d=4096 时占 Block 全部 FLOPs 的大约 2/3（注意力只占 1/3）。
#   显存：反向要保存 up(x) 的激活，即 4d 个数 —— 这就是 4d 而非更大的原因之一。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 写成 act(x @ w_up)，漏了转置（权重存成 [d_ff, d]，必须 .T）。
#   ② 把默认 d_ff 设成 8d/3 —— 那是 SwiGLU 为对齐参数预算才用的值。
#   ③ 用 ReLU 却按 GELU 写论文，导致复现时激活分布对不上。
class StandardFFN:
    """标准两层 FFN：down(act(up(x)))。

    参数：2 * d * d_ff（两个矩阵）。
    传统 Transformer 取 d_ff = 4d。
    """

    def __init__(self, d_model: int, d_ff: int | None = None, act=gelu,
                 seed: int = 0):
        self.d_model = d_model
        self.d_ff = d_ff or 4 * d_model
        self.act = act
        rng = np.random.default_rng(seed)
        s = 1.0 / np.sqrt(d_model)
        self.w_up = rng.normal(0, s, (self.d_ff, d_model))
        self.w_down = rng.normal(0, s, (d_model, self.d_ff))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.act(x @ self.w_up.T) @ self.w_down.T

    def n_params(self) -> int:
        return self.w_up.size + self.w_down.size


# ── 公式 ──────────────────────────────────────────────────────────
#   SwiGLU(x) = W_down · ( SiLU(W_gate · x) ⊙ (W_up · x) )
#   三个矩阵 → 为把参数量对齐到标准 FFN 的 8d²，必须取
#       3·d·d_ff = 8d²  ⇒  d_ff = 8d/3 ≈ 2.67d
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间：3 个 GEMM = 24d² FLOP/Token（比标准 FFN 的 16d² 多 50%）；
#   但参数量相同 —— 这是「用更多计算换表达能力」，Llama/Qwen 都这么做。
#   显存：要同时存 gate(x) 和 up(x) 两份 8d/3 的激活。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 直接沿用 d_ff = 4d：参数量会变成标准 FFN 的 1.5 倍（3·d·4d = 12d²），
#      很多人抄配置时踩这个坑，模型莫名其妙大了 20%。
#   ② 把 gate 和 up 写反：交换后结果不同（SiLU 不对称），但两者都错得「像对的」。
#   ③ 漏掉 ⊙ 换成 +：那就退化成三个独立线性层，失去门控意义。
class SwiGLUFFN:
    """SwiGLU FFN：down(SiLU(gate(x)) * up(x))。

    三个矩阵 → 同样参数量下 d_ff 要缩到 8d/3（而不是 2d 或 4d）：
        3 * d * d_ff = 2 * d * (4d)  =>  d_ff = 8d/3
    这样才和标准 FFN 的参数预算对齐（Llama 就是按这个规则取的）。
    """

    def __init__(self, d_model: int, d_ff: int | None = None, seed: int = 0):
        self.d_model = d_model
        self.d_ff = d_ff or int(round(8 * d_model / 3))
        rng = np.random.default_rng(seed)
        s = 1.0 / np.sqrt(d_model)
        self.w_gate = rng.normal(0, s, (self.d_ff, d_model))
        self.w_up = rng.normal(0, s, (self.d_ff, d_model))
        self.w_down = rng.normal(0, s, (d_model, self.d_ff))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (silu(x @ self.w_gate.T) * (x @ self.w_up.T)) @ self.w_down.T

    def n_params(self) -> int:
        return self.w_gate.size + self.w_up.size + self.w_down.size


# ── 公式 ──────────────────────────────────────────────────────────
#   g = softmax( TopK( x·W_router ) )        # 只在选中的 k 个上重做 softmax
#   y = Σ_{i∈TopK} g_i · E_i(x)
#   总参数 = E_router + n_experts · 单专家参数
#   激活参数 = E_router + top_k · 单专家参数  （这才是算力账本上的 N）
# ── 复杂度 ────────────────────────────────────────────────────────
#   计算：只有 top_k/n_experts 的专家被真正执行 → FLOPs 约为稠密的 k/E；
#   显存：全部专家都要装进显存（MoE 省算力，不省显存）。
#   router 本身 O(E·d)，与专家相比可忽略。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 直接 softmax 全部 E 个 logits 再取 top-k：门控权重和 < 1，
#      输出被整体缩小；必须在 top-k 子集上**重新**归一化（本实现的做法）。
#   ② 用总参数去算 FLOPs 和带宽 —— 那是稠密模型的做法，MoE 必须用激活参数。
#   ③ 忘了负载均衡：不加 aux loss 时路由会塌缩到少数专家，其余专家白占显存。
#   ④ argsort 取 top-k 时 k > E 会静默返回不足 k 个，需前置校验（见构造函数）。
class SimpleMoE:
    """极简 MoE：每个 Token 路由到 top-k 个专家，按门控权重加权求和。

    专家就是普通的 SwiGLUFFN。总参数 = n_experts * 单专家参数量，
    但每个 Token 只算 k 个 → 计算量按 **激活参数** 计。

    真实实现会处理：
      · token dropping（专家容量溢出）
      · 负载均衡辅助损失 aux loss
      · 共享专家（DeepSeek 细粒度专家 + 共享专家）
    这里只保留路由的核心机制。
    """

    def __init__(self, d_model: int, n_experts: int = 8, top_k: int = 2,
                 d_ff: int | None = None, seed: int = 0):
        if not 1 <= top_k <= n_experts:
            raise ValueError("top_k 必须在 [1, n_experts] 之间")
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        rng = np.random.default_rng(seed)
        self.w_router = rng.normal(0, 0.02, (n_experts, d_model))
        self.experts = [
            SwiGLUFFN(d_model, d_ff, seed=seed + 1 + i) for i in range(n_experts)
        ]

    def route(self, x: np.ndarray):
        """返回 (专家索引 [N, k], 门控权重 [N, k])，x 为 [N, d]。"""
        logits = x @ self.w_router.T                          # [N, E]
        # top-k 选专家：取前 k 大的索引
        idx = np.argsort(-logits, axis=-1)[:, :self.top_k]    # [N, k]
        # 门控权重只在被选中的 k 个专家上重新做 softmax
        top_logits = np.take_along_axis(logits, idx, axis=-1)
        gates = softmax(top_logits, axis=-1)                  # [N, k]
        return idx, gates

    def __call__(self, x: np.ndarray) -> np.ndarray:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])                       # [N, d]
        idx, gates = self.route(flat)

        out = np.zeros_like(flat)
        for j in range(self.top_k):
            expert_ids = idx[:, j]
            for e in range(self.n_experts):
                rows = np.flatnonzero(expert_ids == e)         # 命中专家 e 的 Token
                if rows.size == 0:
                    continue
                y = self.experts[e](flat[rows])
                out[rows] += gates[rows, j:j + 1] * y
        return out.reshape(shape)

    def n_params(self) -> int:
        """总参数量（含全部专家，即使某个 Token 不用）。"""
        return self.w_router.size + sum(e.n_params() for e in self.experts)

    def n_active_params(self) -> int:
        """单个 Token 实际经过的参数量：router + 被选中的 k 个专家。"""
        return self.w_router.size + self.top_k * self.experts[0].n_params()


# ── 公式 ──────────────────────────────────────────────────────────
#   standard: 2·d·(4d)  = 8d²
#   swiglu  : 3·d·(8d/3) = 8d²      ← 两者**刻意**相等
# ── 复杂度 ────────────────────────────────────────────────────────
#   O(1)：纯闭式，不需要构造矩阵；用来快速估算 7B/70B 的规模。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 两个分支的默认 d_ff 写反（standard 用 8d/3、swiglu 用 4d），
#      结果参数量恰好都变成 8d²，测试反而通不过差异断言。
#   ② int(round(8*d/3)) 与 int(8*d/3) 混用：d=4096 时前者 10923、后者 10922，
#      差 4096 个参数；同一项目里必须统一（本项目统一用 round）。
#   ③ 忘记 embedding 与 lm_head：只估 FFN 会低估 7B 模型的 20% 左右。
def ffn_param_count(d_model: int, d_ff: int | None = None,
                    kind: str = "swiglu") -> int:
    """给定 d_model，按不同 FFN 类型估算参数量。"""
    if kind == "standard":
        d_ff = d_ff or 4 * d_model
        return 2 * d_model * d_ff
    if kind == "swiglu":
        d_ff = d_ff or int(round(8 * d_model / 3))
        return 3 * d_model * d_ff
    raise ValueError(f"未知类型 {kind}")


def _selftest() -> None:
    harden_console()
    rng = np.random.default_rng(0)
    d = 64
    x = rng.normal(size=(2, 5, d))

    # 标准 FFN
    std = StandardFFN(d, seed=1)
    assert std(x).shape == (2, 5, d)
    assert std.n_params() == 2 * d * (4 * d)

    # SwiGLU：默认 d_ff = 8d/3，参数量与标准 FFN 接近
    sw = SwiGLUFFN(d, seed=1)
    assert sw(x).shape == (2, 5, d)
    assert abs(sw.n_params() - std.n_params()) / std.n_params() < 0.02
    print(f"  d={d}: 标准 FFN {std.n_params():>7d} 参数, "
          f"SwiGLU {sw.n_params():>7d} 参数 (d_ff={sw.d_ff})")

    # FFN 占 Block 参数的比例（d=4096 的例子见 02_architecture）
    attn = 4 * d * d
    ffn = sw.n_params()
    print(f"  Block 内 FFN 占比 = {ffn / (attn + ffn):.1%}")

    # MoE：top_k=2 时每个 Token 只走两个专家
    moe = SimpleMoE(d, n_experts=8, top_k=2, seed=2)
    out = moe(x)
    assert out.shape == (2, 5, d)

    idx, gates = moe.route(x.reshape(-1, d))
    assert idx.shape == (10, 2)
    assert np.allclose(gates.sum(axis=-1), 1.0)          # 门控权重归一
    assert np.all(idx[:, 0] != idx[:, 1]), "top-2 不应选到同一个专家"

    # 总参数 vs 激活参数：MoE 的关键差异
    total = moe.n_params()
    active = moe.n_active_params()
    print(f"  MoE: 总参数 {total/1e3:.1f}K, 单 Token 激活 {active/1e3:.1f}K "
          f"({active/total:.0%})")
    assert active < total

    # top_k = n_experts 时退化为稠密
    dense = SimpleMoE(d, n_experts=4, top_k=4, seed=3)
    idx4, g4 = dense.route(x.reshape(-1, d))
    assert idx4.shape == (10, 4)
    assert np.allclose(g4.sum(axis=-1), 1.0)

    # ffn_param_count 与类实现一致
    assert ffn_param_count(d, kind="standard") == std.n_params()
    assert ffn_param_count(d, kind="swiglu") == sw.n_params()

    print("ffn.py 自检通过：FFN / SwiGLU / MoE 路由 ✓")


if __name__ == "__main__":
    _selftest()
