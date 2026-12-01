"""把一个完整 Block 组装成 mini GPT，并验证 KV Cache 增量推理的等价性。

这里没有训练，权重是随机初始化的 —— 目的只是把 02_architecture 里的
所有零件拼起来，并从数值上验证"全量前向"与"逐 Token 增量"结果一致。

运行自检：
"""

from __future__ import annotations

import numpy as np

from .attention import CausalSelfAttention, KVCache, generate_with_cache
from .common import harden_console
from .ffn import SwiGLUFFN
from .norm import rms_norm
from .positional import rope_frequencies

__all__ = ["TransformerBlock", "MiniGPT", "model_param_count"]


# ── 公式 ──────────────────────────────────────────────────────────
#   x = x + Attn( RMSNorm(x) , RoPE )          # 子层 1
#   x = x + FFN ( RMSNorm(x) )                 # 子层 2
#   子层参数量 = 4d²(注意) + 3·d·d_ff(SwiGLU) + 2d(两个 gamma)
#               ≈ 4d² + 8d² = 12d²   ← 也即“1 层 ≈ 12d²”的来历
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间：注意力 4d² + 4dT（短序列时线性项可忽略），FFN 24d²
#         → 单层 ≈ 28d² FLOP/Token，其中 FFN 占 85%。
#   显存：反向要保存两个归一化的输入、注意力概率、gate/up 激活，
#         约 12~20 个 T×d 的张量 —— 这是分块/重算的动机。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 写成 x = rms_norm(x + attn(x))，那是 Post-Norm，残差直通被归一化切断，
#      深模型必须加热身 lr 才不爆。
#   ② 两个子层共用同一个 gamma：必须分开，否则两个子层的输入尺度互相拉扯。
#   ③ 把 offset 忘记传给 RoPE：逐 Token 增量推理时位置会永远从 0 开始，
#      结果与全量前向不等价（自检 2 就是为了抓这个）。
class TransformerBlock:
    """现代主流配方：Pre-Norm + RMSNorm + GQA + RoPE + SwiGLU。"""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int,
                 d_ff: int, seed: int = 0):
        self.attn = CausalSelfAttention(d_model, n_heads, n_kv_heads, seed=seed)
        self.ffn = SwiGLUFFN(d_model, d_ff, seed=seed + 1)
        self.g1 = np.ones(d_model)          # 注意力前的 RMSNorm gamma
        self.g2 = np.ones(d_model)          # FFN 前的 RMSNorm gamma

    def __call__(self, x, cache: KVCache | None = None, layer: int = 0,
                rope=None, offset: int = 0):
        # 子层 1：注意力（Pre-Norm）
        x = x + self.attn.forward(rms_norm(x, self.g1), cache=cache,
                                  layer=layer, rope=rope, offset=offset)
        # 子层 2：FFN（Pre-Norm）
        x = x + self.ffn(rms_norm(x, self.g2))
        return x

    def n_params(self) -> int:
        a = self.attn
        return (a.w_q.size + a.w_k.size + a.w_v.size + a.w_o.size
                + self.ffn.n_params() + self.g1.size + self.g2.size)


# ── 公式 ──────────────────────────────────────────────────────────
#   logits = RMSNorm(h_L) · Eᵀ        （E 就是 token embedding，权重共享）
#   N ≈ V·d + L·12d² + d
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间：每层 28d²，共 L 层；lm_head 额外 2·d·V（V=150K、d=4096 时占 1/3）。
#   显存：参数 N 个数；KV Cache 2·L·n_kv·d_h·T·B。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 忘词权重共享（tied embedding），或用 x @ emb 而不是 x @ emb.T：
#      前者白多 V·d 个参数（150K×4096 ≈ 600M），后者形状直接不匹配。
#   ② max_len 写成训练长度：推理时超过就崩；RoPE 表需要按最大上下文开。
#   ③ RoPE 表每层重算一遍：数值一样，白白多算 L 次 O(T·d)。
#   ④ 把 n_kv_heads 默认成 1（MQA），却按 MHA 去算参数量和缓存，账本全错。
class MiniGPT:
    """Decoder-only 的最小可用实现（随机权重）。

    结构：
        token embedding（与输出层权重共享）
        → [TransformerBlock × L]
        → Final RMSNorm
        → lm_head（= embedding 的转置）
    """

    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2, d_ff: int | None = None, max_len: int = 256,
                 n_kv_heads: int | None = None, seed: int = 0):
        if d_model % n_heads != 0:
            raise ValueError("d_model 必须能被 n_heads 整除")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads or n_heads
        self.d_head = d_model // n_heads
        self.max_len = max_len

        rng = np.random.default_rng(seed)
        self.emb = rng.normal(0, 0.02, (vocab_size, d_model))
        self.blocks = [
            TransformerBlock(d_model, n_heads, self.n_kv_heads,
                             d_ff or int(round(8 * d_model / 3)), seed=seed + 10 * i)
            for i in range(n_layers)
        ]
        self.g_final = np.ones(d_model)
        # RoPE 表只需算一次，所有层共享（每层的位置编码完全相同）
        self.rope = rope_frequencies(self.d_head, max_len)

    def forward(self, ids: np.ndarray, cache: KVCache | None = None,
                offset: int = 0) -> np.ndarray:
        """ids: [B, T] → logits [B, T, V]。offset 是当前绝对位置起点。"""
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None, :]
        x = self.emb[ids]
        for i, blk in enumerate(self.blocks):
            x = blk(x, cache=cache, layer=i, rope=self.rope, offset=offset)
        x = rms_norm(x, self.g_final)
        return x @ self.emb.T                    # 权重共享的 lm_head

    def new_cache(self, batch_size: int = 1) -> KVCache:
        return KVCache(self.n_layers, self.n_kv_heads, self.d_head,
                       max_len=self.max_len, batch_size=batch_size)

    def generate(self, prompt_ids, max_new_tokens: int = 8,
                 eos_id: int | None = None):
        """带 KV Cache 的贪心生成，返回生成的 Token ID 列表（不含 prompt）。"""
        cache = self.new_cache()
        state = {"offset": 0}

        def step(chunk: np.ndarray, is_prefill: bool) -> np.ndarray:
            off = state["offset"]
            logits = self.forward(chunk, cache=cache, offset=off)
            # 所有层都写完之后，才统一推进缓存长度
            cache.advance(chunk.shape[1])
            state["offset"] = off + chunk.shape[1]
            return logits[:, -1, :]

        return generate_with_cache(step, prompt_ids, max_new_tokens, eos_id)

    def n_params(self) -> int:
        return self.emb.size + sum(b.n_params() for b in self.blocks) \
            + self.g_final.size


# ── 公式 ──────────────────────────────────────────────────────────
#   N = V·d                              # embedding（与 lm_head 共享）
#     + L·( 2d² + 2·d·n_kv·d_h        # Q/O 是全量的，K/V 用 n_kv 头
#            + 3·d·d_ff                # SwiGLU 三个矩阵
#            + 2d )                    # 两个 RMSNorm gamma
#     + d                              # final norm
# ── 复杂度 ────────────────────────────────────────────────────────
#   O(1)：纯闭式。用来判断一个配置“应该是 7B 还是 8B”，
#   误差主要来自 d_ff 取整与词表大小，典型偏差 < 2%。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① K/V 项用 d² 而不是 2·d·(n_kv·d_h)：GQA 下会高估 (n_heads/n_kv) 倍。
#   ② 漏掉 FFN 的 3 个矩阵只算 2 个（按标准 FFN 算）→ 少算 8d²/12d² ≈ 33%。
#   ③ 把 head_dim 默认成 d_model//128：只是经验值，Llama-7B 是 128，
#      但很多模型用 64/96，估大估小都会出错，最好显式传 n_heads。
#   ④ 词表按 32K 估：Qwen/Llama-3 已经是 151K/128K，embedding 占 6~8% 不容忽略。
def model_param_count(vocab_size: int, d_model: int, n_layers: int,
                      d_ff: int | None = None, n_kv_heads: int | None = None,
                      n_heads: int | None = None) -> int:
    """闭式估算：N ≈ V*d + L*(4d^2 + 3*d*d_ff) + d。

    n_kv_heads < n_heads 时 K/V 投影变小，这里按真实头数计算。
    """
    n_heads = n_heads or d_model // 128
    n_kv_heads = n_kv_heads or n_heads
    d_ff = d_ff or int(round(8 * d_model / 3))
    attn = d_model * d_model * 2 + 2 * d_model * (n_kv_heads * d_model // n_heads)
    ffn = 3 * d_model * d_ff
    return vocab_size * d_model + n_layers * (attn + ffn + 2 * d_model) + d_model


def _selftest() -> None:
    harden_console()
    rng = np.random.default_rng(0)
    V, d, h, L, T = 64, 32, 4, 2, 8
    model = MiniGPT(V, d_model=d, n_heads=h, n_layers=L, n_kv_heads=2,
                    max_len=64, seed=0)
    ids = rng.integers(0, V, size=(1, T))

    # 1) 全量前向
    full = model.forward(ids)
    assert full.shape == (1, T, V)
    print(f"  前向：ids {ids.shape} → logits {full.shape}")

    # 2) 增量前向：逐 Token 写入 Cache，逐位置比较 logits
    cache = model.new_cache()
    incr = []
    for pos in range(T):
        step_logits = model.forward(ids[:, pos:pos + 1], cache=cache, offset=pos)
        cache.advance(1)
        incr.append(step_logits)
    incr = np.concatenate(incr, axis=1)
    err = float(np.max(np.abs(full - incr)))
    print(f"  等价性：全量 vs 增量 最大误差 = {err:.2e}")
    assert err < 1e-9, "增量推理与全量前向结果不一致"

    # 3) RoPE 只编码**相对**位置：整段 prompt 平移后 logits 必须完全一致
    shifted = model.forward(ids, offset=5)
    assert np.allclose(full, shifted, atol=1e-10), \
        "RoPE 应只依赖相对位置，整段平移不应改变输出"
    print("  相对位置不变性：整段平移 5 位后 logits 完全一致 ✓")

    # 4) 生成：形状、范围、不再依赖 prompt
    out = model.generate(ids, max_new_tokens=6)
    assert len(out) == 6
    assert all(0 <= t < V for t in out)
    print(f"  生成：{out}")

    # 5) EOS 会提前停止
    early = model.generate(ids, max_new_tokens=6, eos_id=out[0])
    assert len(early) == 1, "命中 EOS 应立即停止"
    print(f"  EOS 提前停止：生成长度 {len(early)}")

    # 6) 参数量：闭式估算 vs 实际统计
    real = model.n_params()
    est = model_param_count(V, d, L, d_ff=model.blocks[0].ffn.d_ff,
                           n_kv_heads=2, n_heads=h)
    print(f"  参数量：实际 {real} vs 估算 {est}（差 {abs(real-est)/real:.1%}）")
    assert abs(real - est) / real < 0.02

    # 7) 参数量随配置变化的直觉
    for cfg in [(4096, 32, 32, 8), (4096, 32, 8, 8)]:
        dd, hh, kv, ll = cfg
        n = model_param_count(151936, dd, ll, n_kv_heads=kv, n_heads=hh)
        print(f"  d={dd} n_heads={hh} n_kv={kv} L={ll} → {n/1e6:.2f}M ≈ {n/1e9:.2f}B")

    print("transformer_block.py 自检通过：Block 组装 / KV Cache 等价性 / 生成 ✓")


if __name__ == "__main__":
    _selftest()
