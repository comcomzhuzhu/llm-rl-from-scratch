"""推理账本：prefill / decode 的字节与 FLOPs、KV 增长、单卡容量、TTFT 与 TPOT。

与训练侧的分工：
    optimization_ledger.py  算「一步训练」的显存 / 通信 / 算力；
    training_loop.py        真跑一个训练步，把预测值和实测墙钟并排打印；
    本文件                   算「一次请求」的 prefill / decode / KV / 延迟。
    三者共用 ledger_core.py 的常量、模型规格与 Roofline 判据，不各造一套符号。

    prefill_budget() → 03 §2.3：2ΨT + 4LdT²；01 §2：权重读一遍 + KV 写
    decode_budget()  → 01 §2 / 03 §3.3：每 Token 读一遍权重，AI 随 B 上升、被 KV 封顶
    kv_growth()      → 04 §2：2·L_kv·n_kv·d_head·T·B·bytes
    capacity()       → 03 §4.1 / 04 §3 / 13 §1/§5：权重 + KV + 运行时 ≤ 0.9×标称显存
    latency()        → 08 §1：E2E = TTFT + (N_out − 1)·TPOT

混合架构（Qwen3.8-27B）的口径：
    64 层里只有 16 层 Gated Attention 产生逐 Token KV（full_attention_interval=4），
    其余 48 层是 Gated DeltaNet，只维护与序列长度无关的循环状态。
    因此 KV 必须按 `spec.attn_layers=16` 算；按 64 层算会高估 4 倍。
    线性层的固定状态按状态形状 H_v×d_k×d_v×fp32 推导，是**下界量级**，
    官方配置没有给显式容量公式，表里标注为「推导」。

运行（仓库根目录）：
    python -m llm.scratch.inference_ledger
    python -m llm.scratch.inference_ledger --card a100 --model qwen3-8b
"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace

from .common import harden_console
from shared.ledger_core import (
    DEFAULT_MFU, GB, PEAK_TFLOPS, VRAM_GB, WEIGHT_BYTES, ModelSpec,
    QWEN3_06B, QWEN3_8B, QWEN38_27B, fmt_flops, fmt_gb, fmt_lat, fmt_size,
    i_star, kv_bytes_per_token, roofline, specs_by_name, table,
)

__all__ = ["prefill_budget", "decode_budget", "kv_growth", "capacity", "latency",
           "linear_state_bytes"]


# ============================================================ 1. prefill / decode
def prefill_budget(spec: ModelSpec, prompt_len: int, batch: int = 1,
                   card: str = "rtx5090", weight_bytes: float = 2.0,
                   kv_dtype_bytes: float = 2.0, mfu: float = DEFAULT_MFU) -> dict:
    """一次 prefill 的 FLOPs 与最少字节（predict 阶段）。

    FLOPs：
        线性部分  2·Ψ·T·B             每个 Token 过一遍全部权重
        注意力    4·L_attn·d·T²·B     QK^T 与 AV 各 2·T²·d，逐层、逐序列
    字节：
        Ψ·w_bytes                     权重读一遍（所有 Token 共用，这是 prefill 的优势）
        kv_per_token·T·B              K/V 写进 cache（之后 decode 只读不重算）
    未计入：激活在 SM 内的读写、T² 注意力矩阵（FlashAttention 不落 HBM）。
    所以这是**下界**：真实耗时 ≥ 本账给出的带宽/算力下限。
    """
    tokens = prompt_len * batch
    flops = 2.0 * spec.n_params * tokens \
        + 4.0 * spec.attn_layers * spec.d * prompt_len * tokens
    kv_per_token = kv_bytes_per_token(spec, kv_dtype_bytes)
    nbytes = spec.n_params * weight_bytes + kv_per_token * tokens
    r = roofline(flops, nbytes, card, mfu)
    r.update(tokens=tokens, batch=batch, prompt_len=prompt_len,
             kv_bytes=kv_per_token * tokens, matmul_flops=2.0 * spec.n_params * tokens)
    return r


def decode_budget(spec: ModelSpec, batch: int, ctx: int,
                  card: str = "rtx5090", weight_bytes: float = 2.0,
                  kv_dtype_bytes: float = 2.0, mfu: float = DEFAULT_MFU) -> dict:
    """一个 decode step 的 FLOPs 与最少字节（每序列生成 1 个 Token）。

    FLOPs：
        线性部分  2·Ψ·B               每步都要把权重完整读一遍
        注意力    4·L_attn·d·ctx·B    QK^T 只做 1×ctx，不再有 T²
    字节：
        Ψ·w_bytes                     权重：每步一遍，batch 摊薄
        kv_per_token·(ctx+1)·B        KV：读历史 ctx 个 Token，再写当前 1 个

    把两式相除：
        AI = B·(2Ψ + 4Ld·ctx) / (2Ψ + 4L·n_kv·d_h·ctx·B)
        ctx→0 时 AI → B：与 01 §2 的「decode AI = B」一致（那边只算权重）；
        B→∞ 时 AI 封顶在 d/(n_kv·d_h) + Ψ/(2L·n_kv·d_h·ctx)。
    8B 在 ctx=2048 时封顶约 58，ctx=128K 时约 4.9 —— 都低于 I*，
    所以上下文够长时，decode 不论加多少 batch 都不会转成算力受限；
    batch 只抬吞吐。反过来说，ctx 很短（几百 Token）时封顶很高，
    超大 batch 仍可能把 decode 推到算力受限。
    """
    kv_per_token = kv_bytes_per_token(spec, kv_dtype_bytes)
    flops = 2.0 * spec.n_params * batch \
        + 4.0 * spec.attn_layers * spec.d * ctx * batch
    nbytes = spec.n_params * weight_bytes + kv_per_token * (ctx + 1) * batch
    r = roofline(flops, nbytes, card, mfu)
    r.update(batch=batch, ctx=ctx, kv_bytes=kv_per_token * (ctx + 1) * batch,
             matmul_flops=2.0 * spec.n_params * batch)
    return r


# ============================================================ 2. KV 增长
def kv_growth(spec: ModelSpec, ctxs, batch: int = 1,
              kv_dtype_bytes: float = 2.0) -> list[dict]:
    """KV 随上下文与并发线性增长。

    每 Token 字节 = 2 · L_attn · n_kv · d_head · bytes
      - 2       ：K 与 V 各一份
      - L_attn  ：混合架构只数全注意力层
      - n_kv    ：GQA 的 KV 头数（MQA=1，MHA=n_heads）
    """
    per_token = kv_bytes_per_token(spec, kv_dtype_bytes)
    return [{"ctx": c, "per_token": per_token, "per_request": per_token * c,
             "total": per_token * c * batch} for c in ctxs]


def linear_state_bytes(spec: ModelSpec) -> float:
    """混合架构里线性注意力层的固定状态（与序列长度无关）。

    推导（不是官方文档的显式公式）：
        Gated DeltaNet 的循环状态形状为 H_v × d_k × d_v；
        按 05 §3.3 的字段：H_v=48（V 头）、d_k=d_v=128、48 个线性层、
        mamba_ssm_dtype=float32（4 B）。
        未计卷积状态（核 4）与门控中间量，所以这是**下界量级**，
        只用来回答「它是不是比长上下文 KV 更大」——答案是远远不是。
    """
    if spec.linear_layers == 0:
        return 0.0
    return spec.linear_layers * 48 * 128 * 128 * 4.0


# ============================================================ 3. 单卡容量
def capacity(spec: ModelSpec, vram_gb: float, ctx: int, weight_bytes: float = 2.0,
             kv_dtype_bytes: float = 2.0, util: float = 0.90,
             runtime_gb: float = 2.0) -> dict:
    """给定显存、精度、上下文，算能开几条并发、最长能到多少上下文。

    口径与 13_inference_memory_ladder.md §1 完全一致：
        可用显存 = 0.90 × 标称（vLLM `--gpu-memory-utilization 0.90`，含权重）
        VRAM = 权重 + KV×ctx + 线性层固定状态 + 运行时（2 GB，经验值）
        并发 = floor((可用 - 权重 - 运行时) / (KV + 固定状态))
    0.90 与 2 GB 都是经验值，不是厂商保证；换平台要重标定。
    权重按**整仓参数**算：Qwen3.8-27B 的 27.78 B 含视觉塔，属于保守估计。
    4bit 的每参数字节用 WEIGHT_BYTES["int4"]=0.515625，含 group=128 的 scale
    。
    """
    avail = util * vram_gb
    weights_gb = spec.n_params * weight_bytes / GB
    fixed_gb = linear_state_bytes(spec) / GB
    free = avail - weights_gb - runtime_gb
    per_token_gb = kv_bytes_per_token(spec, kv_dtype_bytes) / GB
    per_request = per_token_gb * ctx + fixed_gb
    max_batch = max(0, math.floor(free / per_request)) if free > fixed_gb else 0
    max_ctx = max(0, math.floor((free - fixed_gb) / per_token_gb)) if free > fixed_gb else 0
    return {"avail_gb": avail, "weights_gb": weights_gb, "fixed_gb": fixed_gb,
            "free_gb": free, "per_request_gb": per_request, "max_batch": max_batch,
            "max_ctx": max_ctx, "ctx": ctx, "fits_weights": free > 0}


# ============================================================ 4. 延迟拆解
def latency(spec: ModelSpec, prompt_len: int, out_len: int, batch: int = 1,
            card: str = "rtx5090", weight_bytes: float = 2.0,
            kv_dtype_bytes: float = 2.0, mfu: float = DEFAULT_MFU,
            queue_s: float = 0.0) -> dict:
    """TTFT / TPOT / E2E，定义与 08_serving_metrics.md §1 对齐。

    TTFT  = 排队 + prefill（一次把 prompt 全部算完，产出第一个 Token）
    TPOT  = decode 一步的时间（之后每个 Token 一步；batch 内所有序列同步推进）
    E2E   = TTFT + (N_out − 1)·TPOT
    吞吐  = batch / TPOT（decode 阶段；prefill 期间不产 Token）

    上下文用「prompt 长度 + 已生成长度的中点」估算：TPOT 每步的 ctx 在增长，
    真实的服务会分桶统计；这里给的是平均值的解析估计，不是 P99。
    """
    pre = prefill_budget(spec, prompt_len, batch, card, weight_bytes,
                         kv_dtype_bytes, mfu)
    ctx_avg = prompt_len + max(0, out_len - 1) / 2.0
    dec = decode_budget(spec, batch, int(round(ctx_avg)), card, weight_bytes,
                        kv_dtype_bytes, mfu)
    ttft = queue_s + pre["t"]
    tpot = dec["t"]
    e2e = ttft + max(0, out_len - 1) * tpot
    return {"prefill": pre, "decode": dec, "queue": queue_s, "ttft": ttft,
            "tpot": tpot, "e2e": e2e, "tps": batch / tpot,
            "ctx_avg": ctx_avg, "out_len": out_len, "batch": batch}


# ============================================================ 5. 报表
def show_prefill_vs_decode(card: str = "rtx5090") -> None:
    """同一张卡、同一个模型：prefill 算力受限，decode 带宽受限。"""
    spec, prompt = QWEN3_8B, 2048
    pre = prefill_budget(spec, prompt, 1, card)
    dec = decode_budget(spec, 1, prompt, card)

    print(f"\n[一、Prefill vs Decode] {spec.name}，prompt/ctx={prompt}，B=1，bf16，{card}")
    rows = [
        ["Prefill", fmt_flops(pre["flops"]).strip(), fmt_size(pre["bytes"]).strip(),
         f"{pre['ai']:7.1f}", pre["verdict"], fmt_lat(pre["t"]),
         fmt_lat(pre["t"] / prompt)],
        ["Decode", fmt_flops(dec["flops"]).strip(), fmt_size(dec["bytes"]).strip(),
         f"{dec['ai']:7.1f}", dec["verdict"], fmt_lat(dec["t"]),
         fmt_lat(dec["t"])],
    ]
    table(["阶段", "FLOPs", "字节", "AI", "判定", "总耗时", "每 Token"], rows)

    print(f"  ⇒ Prefill 的 AI 是 Decode 的 {pre['ai'] / dec['ai']:.0f} 倍："
          f"同样读一遍 {spec.n_params / 1e9:.2f}B 权重，")
    print(f"     Prefill 摊给 {prompt} 个 Token，Decode 只摊给 1 个。")
    print(f"  ⇒ Prefill 的二次项（4LdT²）占 FLOPs 的 "
          f"{(pre['flops'] - pre['matmul_flops']) / pre['flops'] * 100:.1f}%，"
          f"T 越长注意力越贵；Decode 的二次项已经消失。")
    print(f"  ⇒ Decode 每 Token 要搬 {fmt_size(dec['bytes']).strip()}，"
          f"耗时下限 {fmt_lat(dec['t_mem'])}，算力下限 {fmt_lat(dec['t_comp'])}"
          f" ⇒ {dec['bound']}先到顶。")

    print(f"\n  Decode 的 AI 随 batch 变化（ctx={prompt}，KV 读取给 AI 封顶）：")
    rows = []
    for b in (1, 8, 64, 256):
        d = decode_budget(spec, b, prompt, card)
        rows.append([f"B={b}", fmt_gb(d["bytes"] / GB), f"{d['ai']:7.1f}",
                     d["verdict"], fmt_lat(d["t"]), f"{b / d['t']:8.0f}"])
    table(["batch", "每步字节", "AI", "判定", "步时", "tok/s"], rows)
    print(f"  读法：AI 随 B 上升，但被封顶在 d/(n_kv·d_h) + Ψ/(2L·n_kv·d_h·ctx) ≈ "
          f"{spec.d / (spec.n_kv_heads * spec.head_dim) + spec.n_params / (2 * spec.attn_layers * spec.n_kv_heads * spec.head_dim * prompt):.0f}；"
          f"ctx 越长封顶越低，所以在这个 ctx 下瓶颈仍在带宽侧。")


def show_kv_growth(card: str = "rtx5090") -> None:
    """KV 的三种增长源：上下文 T、并发 B、注意力的 KV 头数 n_kv。"""
    spec = QWEN3_8B
    per_token = kv_bytes_per_token(spec, 2.0)
    print(f"\n[二、KV 增长] {spec.name}：L_attn={spec.attn_layers}，"
          f"n_kv={spec.n_kv_heads}/{spec.n_heads}，d_head={spec.head_dim}，bf16")
    print(f"  每 Token = 2·{spec.attn_layers}·{spec.n_kv_heads}·{spec.head_dim}·2 B "
          f"= {per_token:.0f} B = {per_token / 1024:.0f} KiB")

    rows = []
    for r in kv_growth(spec, [4096, 32768, 131072, 262144], batch=1):
        rows.append([f"{r['ctx'] // 1024}K", f"{r['per_token'] / 1024:.0f} KiB",
                     fmt_gb(r["per_request"] / GB)])
    table(["上下文", "每 Token", "单请求 KV"], rows)

    print("\n  换 KV 头数（同一模型、同一上下文 128K）：")
    variants = [("MHA（32 个 KV 头）", 32), ("GQA（8 个，本模型）", 8), ("MQA（1 个）", 1)]
    rows = []
    for name, n_kv in variants:
        v = replace(spec, n_kv_heads=n_kv)
        per = kv_bytes_per_token(v, 2.0) * 131072
        rows.append([name, f"{kv_bytes_per_token(v, 2.0) / 1024:.0f} KiB",
                     fmt_gb(per / GB),
                     f"{kv_bytes_per_token(v, 2.0) / kv_bytes_per_token(spec, 2.0):5.2f}×"])
    table(["配置", "每 Token", "128K 单请求", "相对本模型"], rows)
    print("  ⇒ GQA/MQA 不是「省显存的小技巧」，是把 KV 从「∝ n_heads」改成「∝ n_kv」，"
          "直接决定长上下文能开几条。")

    # ---- 混合架构
    h = QWEN38_27B
    per_h = kv_bytes_per_token(h, 2.0)
    naive = 2.0 * h.n_layers * h.n_kv_heads * h.head_dim * 2.0
    fixed = linear_state_bytes(h)
    print(f"\n  混合架构 {h.name}：{h.n_layers} 层里只有 {h.attn_layers} 层是 Gated Attention"
          f"（其余 {h.linear_layers} 层线性注意力不存逐 Token KV）")
    print(f"  每 Token = 2·{h.attn_layers}·{h.n_kv_heads}·{h.head_dim}·2 B "
          f"= {per_h:.0f} B = {per_h / 1024:.0f} KiB"
          f"（若 64 层全注意力：{naive / 1024:.0f} KiB，高估 {naive / per_h:.1f}×）")
    print(f"  线性层固定状态 ≈ {fixed / GB:.3f} GB/序列（推导下界，不随 T 增长）")

    rows = []
    for c in (8192, 32768, 131072, 262144):
        cap = capacity(h, VRAM_GB[card], c, weight_bytes=WEIGHT_BYTES["int4"])
        rows.append([f"{c // 1024}K", fmt_gb(per_h * c / GB),
                     f"{fixed / GB:.3f} GB", f"{cap['max_batch']}"])
    table(["上下文", "KV/请求", "线性状态/请求", f"{VRAM_GB[card]:.0f}GB int4 可开条数"], rows)
    cap1 = capacity(h, VRAM_GB[card], 1, weight_bytes=WEIGHT_BYTES["int4"])
    print(f"  ⇒ {VRAM_GB[card]:.0f} GB + int4：权重 {cap1['weights_gb']:.2f} GB，"
          f"去掉开销后剩 {cap1['free_gb']:.2f} GB；B=1 最长约 {cap1['max_ctx'] / 1024:.0f}K Token。")
    print("     想稳开 256K 需要更多显存或更省 KV 的方案（fp8 KV / 分页 / 前缀复用）。")


def show_capacity() -> None:
    """单卡可行性：权重先装下，再谈并发与上下文。"""
    print(f"\n[三、单卡可行性] 可用显存 0.90×标称，运行时 2 GB")
    rows = []
    cases = [
        ("本机 12 GB", VRAM_GB["laptop12"], QWEN3_06B, 2.0, "bf16"),
        ("本机 12 GB", VRAM_GB["laptop12"], QWEN3_8B, 2.0, "bf16"),
        ("本机 12 GB", VRAM_GB["laptop12"], QWEN3_8B, 1.0, "fp8"),
        ("本机 12 GB", VRAM_GB["laptop12"], QWEN3_8B, WEIGHT_BYTES["int4"], "int4"),
        ("本机 12 GB", VRAM_GB["laptop12"], QWEN38_27B, WEIGHT_BYTES["int4"], "int4"),
        ("5090 32 GB", VRAM_GB["rtx5090"], QWEN38_27B, 1.0, "fp8"),
        ("5090 32 GB", VRAM_GB["rtx5090"], QWEN38_27B, WEIGHT_BYTES["int4"], "int4"),
        ("A100 80 GB", VRAM_GB["a100"], QWEN38_27B, 1.0, "fp8"),
    ]
    for name, vram, spec, wb, tag in cases:
        cap = capacity(spec, vram, 4096, weight_bytes=wb)
        rows.append([name, spec.name, tag, fmt_gb(cap["weights_gb"]),
                     "是" if cap["fits_weights"] else "否",
                     f"{cap['max_batch']:3d}（ctx=4K）",
                     f"{cap['max_ctx'] / 1024:4.0f}K"])
    table(["卡", "模型", "权重精度", "权重", "装得下", "最大并发", "B=1 显存上限"], rows)
    print("  ⇒ 12 GB 的硬门槛：Qwen3-8B bf16 装不下；fp8 只剩约 0.6 GB（4K 仅 1 条）；"
          "int4 才有余量。")
    print("     Qwen3.8-27B 连 int4 权重（14.32 GB）都超过 0.9×12=10.8 GB 的可用显存。")
    print("  ⇒ 容量判定顺序永远是：权重 → KV → 开销；任何一步为负，后面都不用算。")
    print("  ⇒ 最后一列是「显存算出来的上限」，未按模型原生上下文截断；"
          "超过原生长度时能不能用，取决于位置编码外推，不在本账范围。")

    print(f"\n  同一模型换上下文，并发如何塌缩（{QWEN3_8B.name}，int4，12 GB）：")
    rows = []
    for c in (2048, 4096, 8192, 16384):
        cap = capacity(QWEN3_8B, VRAM_GB["laptop12"], c, weight_bytes=WEIGHT_BYTES["int4"])
        rows.append([f"{c // 1024}K", fmt_gb(cap["per_request_gb"]), f"{cap['max_batch']}"])
    table(["上下文", "每请求 KV", "最大并发"], rows)
    print("  ⇒ 并发不是常数：上下文翻倍，能开的条数近似减半；"
          "这就是长上下文服务要先做 KV 量化的原因。")


def show_latency(card: str = "rtx5090") -> None:
    """TTFT / TPOT / E2E：与 08 §1 的定义逐项对齐。"""
    spec = QWEN3_8B
    print(f"\n[四、延迟拆解] {spec.name}，bf16，{card}，MFU={DEFAULT_MFU:.0%}，queue=0")
    print("  TTFT = 排队 + prefill；TPOT = decode 一步；E2E = TTFT + (N_out−1)·TPOT")
    rows = []
    for prompt, out_len in ((128, 256), (2048, 256), (8192, 128)):
        for b in (1, 8, 32):
            r = latency(spec, prompt, out_len, b, card)
            rows.append([f"{prompt}", f"{out_len}", f"B={b}",
                         fmt_lat(r["ttft"]), fmt_lat(r["tpot"]), fmt_lat(r["e2e"]),
                         f"{r['tps']:8.0f}"])
    table(["prompt", "输出", "batch", "TTFT", "TPOT", "E2E", "tok/s"], rows)
    print("  ⇒ batch 抬高的是吞吐（tok/s）：权重只读一遍，TPOT 基本不变；")
    print("     但 TTFT 会随 batch 线性增长 —— prefill 是算力受限的，多来几个 prompt")
    print("     就要么合批算、要么排队，高负载下先恶化的指标是 TTFT，不是 TPOT。")
    print("  ⇒ prompt 从 128 涨到 8192，TTFT 涨的是二次项 4LdT²；")
    print

    base = latency(spec, 2048, 256, 1, card)
    print(f"  例：prompt=2048、out=256、B=1 ⇒ TTFT {fmt_lat(base['ttft'])} + "
          f"255×TPOT {fmt_lat(base['tpot'])} = E2E {fmt_lat(base['e2e'])}")


# ============================================================ 6. 自检
def _selftest(card: str = "rtx5090") -> None:
    harden_console()
    print("=" * 78)
    print("推理账本 · 自检")
    print("=" * 78)

    # 1. 每 Token KV：8B 144 KiB、27B 混合 64 KiB，且混合架构正好是 64 层全注意力的 1/4
    per8 = kv_bytes_per_token(QWEN3_8B, 2.0)
    per27 = kv_bytes_per_token(QWEN38_27B, 2.0)
    naive27 = 2 * QWEN38_27B.n_layers * QWEN38_27B.n_kv_heads * QWEN38_27B.head_dim * 2
    assert per8 == 147456 and per8 / 1024 == 144
    assert per27 == 65536 and per27 / 1024 == 64
    assert abs(naive27 / per27 - 4.0) < 1e-12
    print(f"1. KV/Token：8B={per8 / 1024:.0f} KiB，27B 混合={per27 / 1024:.0f} KiB，"
          f"全 64 层会算成 {naive27 / 1024:.0f} KiB（4×）✓")

    # 2. GQA/MQA：KV 字节 ∝ n_kv，不 ∝ n_heads
    mha = replace(QWEN3_8B, n_kv_heads=QWEN3_8B.n_heads)
    mqa = replace(QWEN3_8B, n_kv_heads=1)
    assert kv_bytes_per_token(mha, 2) / per8 == 4.0
    assert per8 / kv_bytes_per_token(mqa, 2) == 8.0
    print("2. GQA(8/32) 的 KV 是 MHA 的 1/4，MQA 又是 GQA 的 1/8 ✓")

    # 3. Decode 的 AI 在短 ctx、B=1 时≈B；ctx 变长后被注意力/KV 的比值抬向
    #    d/(n_kv·d_h)，但仍远低于 I*；batch 增大时 AI 上升且有封顶
    short = decode_budget(QWEN3_8B, 1, 1, card)
    mid = decode_budget(QWEN3_8B, 1, 2048, card)
    long = decode_budget(QWEN3_8B, 1, 131072, card)
    big = decode_budget(QWEN3_8B, 256, 2048, card)
    assert abs(short["ai"] - 1.0) < 0.01, short["ai"]
    assert short["ai"] <= mid["ai"] <= long["ai"]
    assert long["ai"] < i_star(card)
    assert mid["ai"] < big["ai"] < 256 and big["verdict"] == "带宽受限"
    print(f"3. Decode AI：ctx=1 时 {short['ai']:.3f}≈B=1；ctx=2K 时 {mid['ai']:.2f}；"
          f"ctx=128K 时 {long['ai']:.2f}（权重未摊薄完，ctx→∞ 才趋近 "
          f"d/(n_kv·d_h)={QWEN3_8B.d / (QWEN3_8B.n_kv_heads * QWEN3_8B.head_dim):.0f}）；"
          f"B=256@2K 时 {big['ai']:.1f} 仍带宽受限 ✓")

    # 4. 同上下文下 prefill 算力受限、decode 带宽受限
    pre = prefill_budget(QWEN3_8B, 2048, 1, card)
    dec = decode_budget(QWEN3_8B, 1, 2048, card)
    assert pre["verdict"] == "算力受限" and dec["verdict"] == "带宽受限"
    assert pre["ai"] > i_star(card) > dec["ai"]
    assert abs(dec["t"] - dec["t_mem"]) < 1e-15      # 带宽受限时，时间就是搬运下限
    print(f"4. 同 ctx=2048：prefill AI={pre['ai']:.0f} 算力受限，"
          f"decode AI={dec['ai']:.2f} 带宽受限；decode 步时=搬运下限 ✓")

    # 5. KV 随 ctx、batch 严格线性
    a = kv_growth(QWEN3_8B, [4096])[0]["per_request"]
    b = kv_growth(QWEN3_8B, [8192])[0]["per_request"]
    c = kv_growth(QWEN3_8B, [8192], batch=4)[0]["total"]
    assert abs(b / a - 2.0) < 1e-12 and abs(c / b - 4.0) < 1e-12
    print("5. KV ∝ ctx（2×）且 ∝ batch（4×），是严格的线性账 ✓")

    # 6. 12 GB 的硬门槛：8B int4 能开并发，8B bf16 与 27B int4 都不行
    ok = capacity(QWEN3_8B, VRAM_GB["laptop12"], 4096, weight_bytes=WEIGHT_BYTES["int4"])
    bf16 = capacity(QWEN3_8B, VRAM_GB["laptop12"], 4096, weight_bytes=2.0)
    big = capacity(QWEN38_27B, VRAM_GB["laptop12"], 4096, weight_bytes=WEIGHT_BYTES["int4"])
    big32 = capacity(QWEN38_27B, VRAM_GB["rtx5090"], 8192, weight_bytes=WEIGHT_BYTES["int4"])
    assert ok["max_batch"] > 0 and not bf16["fits_weights"]
    assert not big["fits_weights"] and big32["max_batch"] > 0
    assert big32["max_ctx"] >= 150_000
    print(f"6. 12 GB：8B int4 可开 {ok['max_batch']} 条@4K；8B bf16 装不下；"
          f"27B int4 权重 {big['weights_gb']:.2f} GB 也装不下 ✓")
    print(f"   32 GB：27B int4 可开 {big32['max_batch']} 条@8K，"
          f"B=1 最长 {big32['max_ctx'] / 1024:.0f}K ✓")

    # 7. 延迟定义自洽：E2E = TTFT + (N−1)·TPOT；TTFT ≥ prefill；吞吐 = B/TPOT
    l = latency(QWEN3_8B, 2048, 256, 8, card)
    assert abs(l["e2e"] - (l["ttft"] + 255 * l["tpot"])) < 1e-12
    assert l["ttft"] >= l["prefill"]["t"]
    assert abs(l["tps"] - 8 / l["tpot"]) < 1e-12
    print(f"7. 延迟：TTFT {fmt_lat(l['ttft'])} + 255×TPOT {fmt_lat(l['tpot'])} "
          f"= E2E {fmt_lat(l['e2e'])}；吞吐 {l['tps']:.0f} tok/s ✓")

    # 8. 容量边界的一致：max_ctx 再多 1 个 Token，并发就降到 0
    edge = capacity(QWEN38_27B, VRAM_GB["rtx5090"], big32["max_ctx"] + 1,
                    weight_bytes=WEIGHT_BYTES["int4"])
    assert edge["max_batch"] == 0
    print(f"8. 容量边界自洽：ctx={big32['max_ctx'] / 1024:.0f}K 还能开 1 条，"
          f"再多 1 个 Token 就降到 0 ✓")

    print()
    show_prefill_vs_decode(card)
    show_kv_growth(card)
    show_capacity()
    show_latency(card)

    print("\n推理账本自检通过：prefill/decode 判据 / KV 增长 / 混合架构 / 单卡容量 / 延迟拆解 ✓")


def main() -> None:
    harden_console()
    parser = argparse.ArgumentParser(description="推理账本：prefill/decode/KV/容量/延迟")
    parser.add_argument("--card", default="rtx5090", choices=sorted(PEAK_TFLOPS))
    parser.add_argument("--model", default="qwen3-8b", choices=sorted(specs_by_name()),
                        help="自定义查询用的模型")
    parser.add_argument("--ctx", type=int, default=8192, help="自定义查询的上下文")
    parser.add_argument("--vram", type=float, default=VRAM_GB["laptop12"],
                        help="自定义查询的显存（GB）")
    parser.add_argument("--no-test", action="store_true", help="跳过自检，只做一次查询")
    args = parser.parse_args()

    if not args.no_test:
        _selftest(args.card)
        return

    spec = specs_by_name()[args.model]
    print(f"\n[查询] {spec.name}，ctx={args.ctx}，显存 {args.vram:.0f} GB，{args.card}")
    rows = []
    for tag, wb in (("bf16", WEIGHT_BYTES["bf16"]),
                    ("fp8", WEIGHT_BYTES["fp8"]),
                    ("int4", WEIGHT_BYTES["int4"])):
        cap = capacity(spec, args.vram, args.ctx, weight_bytes=wb)
        l = latency(spec, min(args.ctx, 2048), 128, 1, args.card, weight_bytes=wb)
        rows.append([tag, fmt_gb(cap["weights_gb"]),
                     "是" if cap["fits_weights"] else "否",
                     f"{cap['max_batch']}", f"{cap['max_ctx'] / 1024:.0f}K",
                     fmt_lat(l["ttft"]), fmt_lat(l["tpot"])])
    table(["精度", "权重", "装得下", "并发", "最长上下文", "TTFT(2K)", "TPOT"], rows)


if __name__ == "__main__":
    main()
