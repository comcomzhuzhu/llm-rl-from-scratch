"""Attention 家族：MHA / MQA / GQA / MLA + KV Cache 增量推理。

统一约定：
    q : [B, n_heads,    Tq, d_head]
    k : [B, n_kv_heads, Tk, d_head]
    v : [B, n_kv_heads, Tk, d_head]

n_kv_heads == n_heads → MHA
n_kv_heads == 1       → MQA
1 < n_kv_heads < n_heads → GQA

运行自检：
"""

from __future__ import annotations

import numpy as np

from .common import causal_mask_offset, harden_console, softmax
from .positional import apply_rope, rope_frequencies

__all__ = [
    "repeat_kv",
    "sdpa",
    "KVCache",
    "kv_cache_bytes",
    "CausalSelfAttention",
    "MultiHeadLatentAttention",
    "generate_with_cache",
]


# ── 公式 ──────────────────────────────────────────────────────────
#   repeat_kv(x, n_rep): [B, n_kv, T, dh] → [B, n_kv·n_rep, T, dh]，n_rep = n_h / n_kv
#   语义上等于把每组 K/V “复制 n_rep 份” 给同组的 n_rep 个 Q 头。
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间/显存 O(B·n_h·T·dh)。注意：这只是**逻辑上**的复制，
#   显存里真正的 KV Cache 仍然只有 n_kv 份（否则 GQA 就白做了）。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① np.repeat(x, n_rep, axis=1) 写成 np.tile(x, (1, n_rep, 1, 1))
#      → tile 会把整个头序列拼接，分组对应关系全错（形状对但数值错）。
#   ② 在 MHA（n_rep=1）时忘了提前返回，白白多一次 copy。
def repeat_kv(x: np.ndarray, n_rep: int) -> np.ndarray:
    """把 KV 头复制 n_rep 份以匹配 Q 头数（GQA 的关键一步）。

    [B, n_kv, T, dh] -> [B, n_kv*n_rep, T, dh]

    注意必须用 np.repeat（逐元素复制），而不是 np.tile（整块平铺）。
    这里走 reshape + 广播的思路：每个 KV 头连续复制 n_rep 次。
    """
    if n_rep == 1:
        return x
    return np.repeat(x, n_rep, axis=1)


def sdpa(q, k, v, mask=None):
    """缩放点积注意力：softmax(QK^T / sqrt(d)) V。

    mask 是加性掩码（0 表示可见，-inf 表示禁止），形状广播到 [B,H,Tq,Tk]。
    """
    d_head = q.shape[-1]
    scores = (q @ np.swapaxes(k, -1, -2)) / np.sqrt(d_head)
    if mask is not None:
        scores = scores + mask
    weights = softmax(scores, axis=-1)
    return weights @ v, weights


class KVCache:
    """定长预分配的多层 KV Cache。

    长度 self.len 由调用方在所有层处理完后统一推进（advance），
    因为每层都要写到同一个位置区间上。
    """

    def __init__(self, n_layers: int, n_kv_heads: int, d_head: int,
                 max_len: int, batch_size: int = 1, dtype=np.float64):
        shape = (n_layers, batch_size, n_kv_heads, max_len, d_head)
        self.k = np.zeros(shape, dtype=dtype)
        self.v = np.zeros(shape, dtype=dtype)
        self.max_len = max_len
        self.len = 0                      # 已缓存的 Token 数

    def append(self, layer: int, k_new: np.ndarray, v_new: np.ndarray):
        """写入本层新的 K/V（位置从 self.len 起），返回完整历史。"""
        n = k_new.shape[2]
        end = self.len + n
        if end > self.max_len:
            raise RuntimeError(f"KV Cache 溢出：{end} > {self.max_len}")
        self.k[layer, :, :, self.len:end] = k_new
        self.v[layer, :, :, self.len:end] = v_new
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    def advance(self, n: int) -> None:
        self.len += n


# ── 公式 ──────────────────────────────────────────────────────────
#   KV Bytes = 2 × L × n_kv × T × d_h × bytes × B
#   系数 2 = K 和 V 各一份；n_kv = n_h → MHA，n_kv = 1 → MQA。
# ── 复杂度 ────────────────────────────────────────────────────────
#   对 T 和 B 都是**线性**，但对 L、n_kv 也线性 —— 所以这四个维度
#   任何一个翻倍，长上下文推理就多一倍显存。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 忘了乘 2（只算 K 不算 V）；② 用 n_h 而非 n_kv（GQA 模型会高估 4~8 倍）。
#   ③ 用 GB（1e9）和 GiB（1.074e9）混算，结果差 7%。
def kv_cache_bytes(n_layers: int, n_kv_heads: int, d_head: int, seq_len: int,
                   batch_size: int = 1, dtype_bytes: int = 2) -> int:
    """KV Cache 显存公式：2 * L * n_kv * T * d_head * bytes * B。"""
    return 2 * n_layers * n_kv_heads * seq_len * d_head * dtype_bytes * batch_size


# ── 公式 ──────────────────────────────────────────────────────────
#   q = RoPE(x W_Q),  k_all = [cache_k ; RoPE(x W_K)],  v_all = [cache_v ; x W_V]
#   attn = softmax(q k_allᵀ / √d_h + M) v_all
# ── 复杂度 ────────────────────────────────────────────────────────
#   Prefill（T 个 Token）：注意力 O(n_h·T²·d_h) + 投影 O(T·d²)；算力受限。
#   Decode（1 个 Token）：注意力 O(n_h·T·d_h) + 投影 O(d²)；
#   但要把整个 KV Cache 从 HBM 读一遍 → **带宽受限**。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① RoPE 在写缓存之后才应用（历史 K 就是未旋转的，位置全错）。
#   ② cache 的 len 在 forward 内部推进 → 多层写完之后位置就乱了；
#      本项目用 append() 不推进 + 外层统一 advance(n) 的写法避开这个坑。
#   ③ n_kv != n_h 时忘了 repeat_kv，或 repeat 错分组。
class CausalSelfAttention:
    """一个多头因果自注意力层，通过 n_kv_heads 切换 MHA / MQA / GQA。"""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int | None = None,
                 seed: int = 0):
        if d_model % n_heads != 0:
            raise ValueError("d_model 必须能被 n_heads 整除")
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        if n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads 必须是 n_kv_heads 的整数倍")
        self.n_rep = n_heads // self.n_kv_heads
        self.d_head = d_model // n_heads

        rng = np.random.default_rng(seed)
        scale = 0.02
        self.w_q = rng.normal(0, scale, (n_heads * self.d_head, d_model))
        self.w_k = rng.normal(0, scale, (self.n_kv_heads * self.d_head, d_model))
        self.w_v = rng.normal(0, scale, (self.n_kv_heads * self.d_head, d_model))
        self.w_o = rng.normal(0, scale, (d_model, n_heads * self.d_head))

    def _split(self, x: np.ndarray, n: int) -> np.ndarray:
        """[B, T, n*dh] -> [B, n, T, dh]"""
        b, t, _ = x.shape
        return x.reshape(b, t, n, self.d_head).transpose(0, 2, 1, 3)

    def forward(self, x, cache: KVCache | None = None, layer: int = 0,
                rope=None, offset: int = 0):
        """x: [B, T, d_model]；rope=(cos, sin) 时施加 RoPE。"""
        b, t, _ = x.shape
        q = self._split(x @ self.w_q.T, self.n_heads)
        k = self._split(x @ self.w_k.T, self.n_kv_heads)
        v = self._split(x @ self.w_v.T, self.n_kv_heads)

        # RoPE 必须在写入 Cache 之前施加：缓存的是"已经带位置信息"的 K
        if rope is not None:
            cos, sin = rope
            q = apply_rope(q, cos[offset:offset + t], sin[offset:offset + t])
            k = apply_rope(k, cos[offset:offset + t], sin[offset:offset + t])

        if cache is not None:
            k, v = cache.append(layer, k, v)

        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)
        mask = causal_mask_offset(t, k.shape[2])[None, None]
        out, _ = sdpa(q, k, v, mask)

        out = out.transpose(0, 2, 1, 3).reshape(b, t, self.d_model)
        return out @ self.w_o.T


class MultiHeadLatentAttention:
    """极简 MLA（DeepSeek-V2 风格）。

    与 MHA 的差别：
      ① Cache 存的不是每头的 K/V，而是一份低维 latent c（d_c 维）
         加上一份被所有头共享的 decoupled RoPE key；
      ② 用的时候再把 latent 上投影成多头 K/V。

    真实实现里 K 分为 nope 段（走 latent）与 rope 段（不走压缩），
    这样位置编码与内容压缩解耦。这里保留该结构，简化了分块细节。
    """

    def __init__(self, d_model: int, n_heads: int, d_c: int = 128,
                 d_rope: int = 32, seed: int = 0):
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_c = d_c
        self.d_rope = d_rope
        rng = np.random.default_rng(seed)
        s = 0.02
        self.w_q = rng.normal(0, s, (n_heads * self.d_head, d_model))
        self.w_qr = rng.normal(0, s, (n_heads * d_rope, d_model))
        self.w_dkv = rng.normal(0, s, (d_c, d_model))              # 下投影
        self.w_kr = rng.normal(0, s, (n_heads * d_rope, d_model))
        self.w_uk = rng.normal(0, s, (n_heads * self.d_head, d_c))  # 上投影 K
        self.w_uv = rng.normal(0, s, (n_heads * self.d_head, d_c))  # 上投影 V
        self.w_o = rng.normal(0, s, (d_model, n_heads * self.d_head))

    def _split(self, x: np.ndarray, n: int, d: int) -> np.ndarray:
        b, t, _ = x.shape
        return x.reshape(b, t, n, d).transpose(0, 2, 1, 3)

    def forward(self, x, cache=None, rope=None, offset: int = 0):
        b, t, _ = x.shape
        q_nope = self._split(x @ self.w_q.T, self.n_heads, self.d_head)
        q_rope = self._split(x @ self.w_qr.T, self.n_heads, self.d_rope)
        latent = x @ self.w_dkv.T                                     # [B, T, d_c]
        k_rope = self._split(x @ self.w_kr.T, self.n_heads, self.d_rope)

        if rope is not None and self.d_rope % 2 == 0:
            cos, sin = rope
            q_rope = apply_rope(q_rope, cos[offset:offset + t], sin[offset:offset + t])
            k_rope = apply_rope(k_rope, cos[offset:offset + t], sin[offset:offset + t])

        if cache is not None:
            cache = (np.concatenate([cache[0], latent], axis=1),
                     np.concatenate([cache[1], k_rope], axis=2))

        c = cache[0] if cache is not None else latent
        kr = cache[1] if cache is not None else k_rope

        tk = c.shape[1]
        k_nope = (c @ self.w_uk.T).reshape(b, tk, self.n_heads, self.d_head)
        k_nope = k_nope.transpose(0, 2, 1, 3)
        v = (c @ self.w_uv.T).reshape(b, tk, self.n_heads, self.d_head)
        v = v.transpose(0, 2, 1, 3)

        q = np.concatenate([q_nope, q_rope], axis=-1)
        k = np.concatenate([k_nope, kr], axis=-1)
        mask = causal_mask_offset(t, tk)[None, None]
        out, _ = sdpa(q, k, v, mask)          # 缩放用 sqrt(d_head + d_rope)

        out = out.transpose(0, 2, 1, 3).reshape(b, t, self.d_model)
        return out @ self.w_o.T, (c, kr)


def generate_with_cache(step_fn, prompt_ids, max_new_tokens: int = 16,
                        eos_id: int | None = None, select=None):
    """带 KV Cache 的最小生成循环。

    step_fn(chunk, is_prefill) -> logits [B, V]（只要最后一个位置）
        —— 内部自持 KV Cache，负责写入与位置推进。
    select(logits) -> [B] 新 Token，默认贪心。
    """
    select = select or (lambda lg: np.argmax(lg, axis=-1))
    ids = np.asarray(prompt_ids, dtype=np.int64)
    if ids.ndim == 1:
        ids = ids[None, :]

    logits = step_fn(ids, True)                       # Prefill
    out = [int(select(logits)[0])]
    for _ in range(max_new_tokens - 1):
        if eos_id is not None and out[-1] == eos_id:
            break
        logits = step_fn(np.array([[out[-1]]]), False)  # Decode 一步
        out.append(int(select(logits)[0]))
    return out


def _selftest() -> None:
    harden_console()
    rng = np.random.default_rng(0)
    b, t, d, h = 2, 6, 32, 4

    # ---- MHA / MQA / GQA 的形状与参数量
    for n_kv, name in [(h, "MHA"), (1, "MQA"), (h // 2, "GQA")]:
        attn = CausalSelfAttention(d, h, n_kv_heads=n_kv, seed=1)
        x = rng.normal(size=(b, t, d))
        out = attn.forward(x)
        assert out.shape == (b, t, d), f"{name} 输出形状错"
        kv_params = attn.w_k.size + attn.w_v.size
        print(f"  {name:4s} n_kv={n_kv}  KV 参数 {kv_params:5d}  输出 {out.shape}")

    # ---- 只有 KV 投影的参数随 n_kv 线性变化
    mha = CausalSelfAttention(d, h, n_kv_heads=h, seed=0)
    gqa = CausalSelfAttention(d, h, n_kv_heads=h // 2, seed=0)
    assert mha.w_o.shape == gqa.w_o.shape                     # 输出投影不变
    assert mha.w_k.size == 2 * gqa.w_k.size

    # ---- KV Cache 数学
    per_tok = kv_cache_bytes(32, 8, 128, 1, 1, 2)             # 单 Token
    assert per_tok == 2 * 32 * 8 * 128 * 2
    total = kv_cache_bytes(32, 8, 128, 4096, 1, 2)
    print(f"  KV Cache: Llama2-7B 风格 T=4096 → {total / 1024**3:.2f} GiB")
    assert abs(total / 1024**3 - 0.5) < 0.05

    # ---- 增量推理与全量前向必须等价
    attn = CausalSelfAttention(d, h, n_kv_heads=h // 2, seed=3)
    cos_t, sin_t = _rope_table(8, 16)
    rope = (cos_t, sin_t)
    x = rng.normal(size=(1, t, d))

    full = attn.forward(x, rope=rope, offset=0)               # 一次跑完整段

    cache = KVCache(1, attn.n_kv_heads, attn.d_head, max_len=64, batch_size=1)
    pieces = []
    for pos in range(t):                                      # 逐 Token 跑
        h_x = attn.forward(x[:, pos:pos + 1], cache=cache, layer=0,
                           rope=rope, offset=pos)
        cache.advance(1)
        pieces.append(h_x)
    incr = np.concatenate(pieces, axis=1)

    err = float(np.max(np.abs(full - incr)))
    print(f"  等价性检查：全量 vs 增量 最大误差 = {err:.2e}")
    assert err < 1e-10, "KV Cache 增量推理结果与全量前向不一致"

    # ---- RoPE 只编码**相对**位置：整段序列平移后输出必须完全一致
    #      （单个 Token 自注意力时旋转对 q·k 完全无影响，所以不能用单 Token 测）
    shifted = attn.forward(x, rope=rope, offset=4)
    err2 = float(np.max(np.abs(shifted - full)))
    print(f"  相对位置不变性：整段平移 4 位后 最大误差 = {err2:.2e}")
    assert err2 < 1e-10, "RoPE 应只依赖相对位置，整段平移不应改变输出"

    # ---- MLA：latent 维度远小于多头 KV 维度
    mla = MultiHeadLatentAttention(d, h, d_c=8, d_rope=4, seed=2)
    cos_r, sin_r = rope_frequencies(mla.d_rope, 16)
    o, cache_mla = mla.forward(x, rope=(cos_r, sin_r))
    assert o.shape == x.shape
    per_head_kv = h * mla.d_head * 2
    print(f"  MLA: 每层 KV 维度 {cache_mla[0].shape[-1]} + "
          f"{mla.n_heads * mla.d_rope} vs MHA {per_head_kv}")
    assert cache_mla[0].shape[-1] + mla.n_heads * mla.d_rope < per_head_kv

    print("attention.py 自检通过：MHA / MQA / GQA / MLA / KV Cache ✓")


def _rope_table(d_head: int, max_len: int):
    return rope_frequencies(d_head, max_len)


if __name__ == "__main__":
    _selftest()
