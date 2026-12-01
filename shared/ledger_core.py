"""记账内核：训练账本与推理账本共用的常量、模型规格与 Roofline 判据。

为什么单独一个文件：
    `optimization_ledger.py`（训练）和 `inference_ledger.py`（推理）必须用
    同一套硬件常数、同一套模型字段、同一个瓶颈判据；否则两边的数会互相打架，
    读者也无法判断“哪个数是原值、哪个数是推导”。这里只放**无副作用、可 import**
    的东西：常量、dataclass、纯函数。打印报表留在各自的入口脚本里。

口径（改动数字时先改公式卡，再改这里）：
    1. 容量/权重/带宽一律**十进制**：1 GB = 1e9 B，1 GB/s = 1e9 B/s。
       1 GiB = 2^30 B 只在“系统显示的可用显存”里出现。
    2. P 是 **bf16 稠密峰值**（FLOP/s），β 是 HBM 带宽（B/s），I* = P/β。
    3. Ψ 是**唯一参数**计数。`safetensors.total` 会把 tie 的 lm_head 再算一遍，
       所以 Qwen3-0.6B 的文件总值 0.752 B 与公式值 0.596 B 不矛盾。
    4. 模型字段原值来自厂商公开配置；本文件只做算术，不改原值。

本文件与公式卡的对应：
    参数拆分        → 每个 Block ≈ 12d²，整模型 Vd + L·12d²
    KV 每 Token     → 2·L_kv·n_kv·d_head·bytes
    Roofline 判据   → AI = FLOPs/Bytes，I* = P/β
    硬件原值        → RTX 5090 209.5 TFLOPS / 1792 GB/s；PCIe 5.0 63 GB/s
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass

# ============================================================ 单位
GB = 1e9          # 本仓算显存/权重/带宽统一用十进制 GB
GiB = 2 ** 30     # 只在“系统显示可用显存”时使用

# ============================================================ 硬件原值
# 全部是 **稠密** bf16 峰值，单位 TFLOPS；出处 10_hardware_specs §2/§5（厂商规格页）。
PEAK_TFLOPS = {
    "rtx5090": 209.5,
    "rtx4090": 165.0,
    "a100": 312.0,
    "h100": 989.0,
}
# HBM 带宽，单位 GB/s（十进制），出处同上。
HBM_BW_GBS = {
    "rtx5090": 1792.0,
    "rtx4090": 1000.0,
    "a100": 2000.0,
    "h100": 3350.0,
}
# 链路**单向**带宽，单位 GB/s；AllReduce 的 β 用它。
LINK_BW_GBS = {
    "pcie5": 63.0,
    "pcie4": 32.0,
    "nvlink4": 450.0,
}
# 标称显存容量（十进制 GB）。laptop12 是本机卡：RTX 5070 Ti Laptop 12 GB ≈ 11.2 GiB。
VRAM_GB = {
    "rtx5090": 32.0,
    "rtx4090": 24.0,
    "a100": 80.0,
    "h100": 80.0,
    "laptop12": 12.0,
}
LATENCY_US = 5.0        # 一次层内 AllReduce 的往返延迟量级（经验值，只用于给 TP 同步定尺度）
DEFAULT_MFU = 0.35      # 训练/大 GEMM 的算力利用率假设

# 每参数权重字节。4bit 不能只写 0.5：量化组的 scale 也要存。
# 13_inference_memory_ladder.md §3 的口径：group=128、scale 存 bf16 →
# 16/128 bit = 0.125 bit = 0.015625 B/参数，故 4bit = 0.5 + 0.015625 = 0.515625 B。
WEIGHT_BYTES = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5 + 0.015625,
}


# ============================================================ 模型规格
@dataclass(frozen=True)
class ModelSpec:
    """一个解码器结构的超参，字段名与 05_model_specs.md 的列头一致。

    标准 GQA + SwiGLU 的参数量：
        q_proj  d × (n_h·d_head)      k/v_proj  d × (n_kv·d_head)
        o_proj  (n_h·d_head) × d      三个 FFN  d×d_ff / d×d_ff / d_ff×d
        RMSNorm ×2：各 d 个元素
    整模型：L 层之和 + embedding（V×d）+ final norm；tie 时 lm_head 共享同一 storage。

    混合架构（如 Qwen3.8-27B：48 层线性注意力 + 16 层全注意力）**不能**套上面的
    逐层公式：线性层的投影形状不同，且参数含视觉塔。这类模型必须给
    `params_override`（官方公布的总参数），KV 只按 `kv_layers` 那几层算。
    """

    name: str
    vocab: int
    d: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    tie: bool = True
    kv_layers: int | None = None          # 真正缓存 KV 的层数；None 表示 L 层全是注意力
    params_override: int | None = None    # 官方总参数（含无法按公式拆的部分）
    source: str = ""                      # 05_model_specs.md 的行号/来源编号

    @property
    def attn_layers(self) -> int:
        """产生逐 Token KV 的层数。混合架构只数全注意力层。"""
        return self.n_layers if self.kv_layers is None else self.kv_layers

    @property
    def linear_layers(self) -> int:
        """不产生逐 Token KV 的层数（线性注意力 / 状态空间层）。"""
        return self.n_layers - self.attn_layers

    def params_per_part(self) -> dict[str, int]:
        """按部件拆参数：FFN 与 Attention 谁更大，一眼可见。

        仅对标准 GQA 结构成立；混合架构会直接报错，避免用错公式算出一个假数。
        """
        if self.params_override is not None:
            raise ValueError(
                f"{self.name} 含线性注意力/视觉塔，参数不能按 GQA+SwiGLU 公式拆分；"
                f"请用 n_params（官方总参数）"
            )
        q = self.d * self.head_dim * self.n_heads
        kv = self.d * self.head_dim * self.n_kv_heads
        o = self.head_dim * self.n_heads * self.d
        attn = self.n_layers * (q + 2 * kv + o)
        ffn = self.n_layers * 3 * self.d * self.d_ff
        norm = self.n_layers * 2 * self.d + self.d
        embed = self.vocab * self.d
        lm_head = 0 if self.tie else self.vocab * self.d
        return {"FFN": ffn, "Attention": attn, "Embedding": embed,
                "lm_head": lm_head, "Norm": norm}

    @property
    def n_params(self) -> int:
        return self.params_override if self.params_override is not None \
            else sum(self.params_per_part().values())

    def flops_per_token(self) -> dict[str, float]:
        """前向每 Token 的 FLOPs。

        lm_head 单独列出来：它每 Token 要做 2·V·d 的矩阵乘。V 远大于 d 时
        会成为小模型的第二大算力项 —— 这是“小模型 + 大词表”的特征。
        混合架构只给总数：视觉塔参数不参与每个文本 Token 的计算，
        所以用整仓 Ψ 算出的文本 FLOPs 是**上界**。
        """
        if self.params_override is not None:
            return {"整仓（上界）": 2.0 * self.n_params}
        proj = self.n_layers * 2 * (self.d * self.head_dim * self.n_heads
                                    + 2 * self.d * self.head_dim * self.n_kv_heads
                                    + self.head_dim * self.n_heads * self.d)
        ffn = self.n_layers * 2 * 3 * self.d * self.d_ff
        lm_head = 2 * self.vocab * self.d
        # embedding 是 gather（取块），不是矩阵乘；tie 时 lm_head 与它共享权重但算力占在 lm_head
        return {"FFN": ffn, "Attention": proj, "lm_head": lm_head}


# 规格原值逐行对应 05_model_specs.md；注释里只写“出处行”，不重复抄参数块。
QWEN3_06B = ModelSpec("Qwen3-0.6B", vocab=151936, d=1024, n_layers=28, n_heads=16,
                      n_kv_heads=8, head_dim=128, d_ff=3072, tie=True, source="05 §2 S1")
QWEN3_4B = ModelSpec("Qwen3-4B", vocab=151936, d=2560, n_layers=36, n_heads=32,
                     n_kv_heads=8, head_dim=128, d_ff=9728, tie=True, source="05 §2 S18")
QWEN3_8B = ModelSpec("Qwen3-8B", vocab=151936, d=4096, n_layers=36, n_heads=32,
                     n_kv_heads=8, head_dim=128, d_ff=12288, tie=False, source="05 §2 S2")
QWEN25_7B = ModelSpec("Qwen2.5-7B", vocab=152064, d=3584, n_layers=28, n_heads=28,
                      n_kv_heads=4, head_dim=128, d_ff=18944, tie=False, source="05 §2 S8")
# 64 层里只有 16 层 Gated Attention（full_attention_interval=4），其余 48 层是
# Gated DeltaNet：不产生逐 Token KV。27.78 B 含视觉塔，故参数用官方总值。
QWEN38_27B = ModelSpec("Qwen3.8-27B", vocab=248320, d=5120, n_layers=64, n_heads=24,
                       n_kv_heads=4, head_dim=256, d_ff=17408, tie=False,
                       kv_layers=16, params_override=27_780_000_000,
                       source="05 §2/§3.3 S19")


def specs_by_name() -> dict[str, ModelSpec]:
    """命令行 `--model` 的取值表。"""
    return {
        "qwen3-0.6b": QWEN3_06B,
        "qwen3-4b": QWEN3_4B,
        "qwen3-8b": QWEN3_8B,
        "qwen2.5-7b": QWEN25_7B,
        "qwen3.8-27b": QWEN38_27B,
    }


# ============================================================ Roofline
def i_star(card: str) -> float:
    """Roofline 转折点 I* = peak FLOP/s ÷ peak BW，单位 FLOP/B。"""
    return PEAK_TFLOPS[card] * 1e12 / (HBM_BW_GBS[card] * 1e9)


def bottleneck(ai: float, card: str) -> str:
    """AI > I* 算力受限，AI < I* 带宽受限。判据只看这两个量。"""
    return "算力受限" if ai > i_star(card) else "带宽受限"


def roofline(flops: float, nbytes: float, card: str,
             mfu: float = DEFAULT_MFU) -> dict:
    """给定一步的 FLOPs 与字节，返回 AI、判定与两个时间下限。

    注意两个“拐点”不一样：
        - 判定用物理里的 I* = P/β（MFU=1 时分界）；
        - 时间下限用 max(FLOPs/(P·MFU), Bytes/β)，MFU<1 时算力项被放大。
      所以 `verdict` 回答“这块卡的理论属性”，`bound` 回答“按当前 MFU 哪项先到顶”。
    """
    ai = flops / nbytes if nbytes > 0 else math.inf
    t_comp = flops / (PEAK_TFLOPS[card] * 1e12 * mfu) if flops > 0 else 0.0
    t_mem = nbytes / (HBM_BW_GBS[card] * 1e9) if nbytes > 0 else 0.0
    return {
        "flops": flops,
        "bytes": nbytes,
        "ai": ai,
        "verdict": bottleneck(ai, card),
        "t_comp": t_comp,
        "t_mem": t_mem,
        "t": max(t_comp, t_mem),
        "bound": "算力" if t_comp >= t_mem else "带宽",
    }


# ============================================================ KV Cache
def kv_bytes_per_token(spec: ModelSpec, kv_dtype_bytes: float = 2.0) -> float:
    """每个 Token 的 KV 字节：2 · L_attn · n_kv · d_head · bytes。

    L_attn 用 `attn_layers`：混合架构里线性层不存逐 Token KV，
    套 64 层会高估 4 倍。
    """
    return 2.0 * spec.attn_layers * spec.n_kv_heads * spec.head_dim * kv_dtype_bytes


def kv_bytes(spec: ModelSpec, seq_len: int, batch: int = 1,
             kv_dtype_bytes: float = 2.0) -> float:
    """一条/一批序列的 KV 总量（B）。"""
    return kv_bytes_per_token(spec, kv_dtype_bytes) * seq_len * batch


# ============================================================ 打印
def disp_width(s: str) -> int:
    """中文占两列，表格才不会错位。"""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def pad(s: str, w: int) -> str:
    return s + " " * max(0, w - disp_width(s))


def table(head: list[str], rows: list[list[str]]) -> None:
    widths = [max(disp_width(h),
                  max((disp_width(r[i]) for r in rows), default=0))
              for i, h in enumerate(head)]
    print(" | ".join(pad(c, w) for c, w in zip(head, widths)))
    print("-+-".join("-" * w for w in widths))
    for r in rows:
        print(" | ".join(pad(c, w) for c, w in zip(r, widths)))


def fmt_gb(gb: float) -> str:
    return f"{gb:6.2f} GB"


def fmt_ms(sec: float) -> str:
    return f"{sec * 1000:7.2f} ms"


def fmt_lat(sec: float) -> str:
    """时间量级跨 9 个数量级（ns 到 s），按大小选单位。"""
    if sec < 1e-6:
        return f"{sec * 1e9:7.1f} ns"
    if sec < 1e-3:
        return f"{sec * 1e6:7.1f} us"
    if sec < 1.0:
        return f"{sec * 1e3:7.2f} ms"
    return f"{sec:7.2f} s "


def fmt_size(nbytes: float) -> str:
    """十进制字节，与全仓 GB 口径一致。"""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if nbytes >= scale:
            return f"{nbytes / scale:8.3f} {unit}"
    return f"{nbytes:8.1f} B"


def fmt_flops(flops: float) -> str:
    for unit, scale in (("TFLOPs", 1e12), ("GFLOPs", 1e9), ("MFLOPs", 1e6)):
        if flops >= scale:
            return f"{flops / scale:8.2f} {unit}"
    return f"{flops:8.1f} FLOPs"
