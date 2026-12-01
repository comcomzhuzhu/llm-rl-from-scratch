"""训练优化账本：把「瓶颈 → 优化手段 → 优化了哪一步」算成可对照的数字。

目的：
    微调与分布式训练的每一种优化技术，都是在训练一步的**某一个环节**上做减法。
    本文件把这句话变成可运行的东西：
        ModelSpec  → 参数按部件拆开（FFN / Attention / Embedding，谁是最大项）
        Plan       → 一次完整「前向-反向-裁剪-step-通信」的资源账
        OPTIMIZATIONS → 每项标注：作用于哪一步 / 瓶颈类型 / 改的是哪个量 / 真实 API
    运行后直接得到「基线 vs 逐项开关 vs 推荐组合」的显存与耗时对照表；
    最后的 show_bottleneck() 用 Roofline 判据（AI 对比 I*）给每个阶段定性，
    把「算力 / 带宽 / 容量 / 通信」四类瓶颈分开，并说明 batch 与 TP 各自只能改哪一个。

结构（为什么不是一个巨型脚本）：
    ledger_core.py       → 常量、模型规格、Roofline 判据、KV 公式、表格工具
    本文件               → 训练侧账本 + 可运行 demo（保留独立入口）
    inference_ledger.py  → 推理侧账本（prefill/decode/KV/容量/延迟）
    训练与推理共用内核，避免“同一个 5090 在两边有两个峰值”这种口径分裂。

代码地图（每一步对应公式卡上的哪条公式）：
    ModelSpec.params_per_part   → 每个 Block ≈ 12d²，整模型 Vd + L·12d²
    Plan.n_trainable            → 全参 vs LoRA，只有可训参数进梯度与 Adam
    memory()                    → 16Ψ/18Ψ 静态 + selective 激活 34sbhL
    comm()                      → DP 每 rank 2(N-1)M/N，TP 每层 2 次/向
    step_time()                 → 6ND 与 MFU，时间 = max(计算, 通信) 或相加
    training_stages()           → AI 与 I* + 训练七段
    decode_rows()               → decode 带宽墙：AI ≈ B

口径：
    1. 显存/带宽统一**十进制 GB**（1e9 B）。
       旧版本按 GiB 计算却标成 GB，数值偏小 7.4%；本轮统一为 GB。
    2. 静态 18 B/参数；bf16 梯度为 16 B/参数。
       训练 6ND；激活 34sbh（selective 重算口径，34 已含字节）；AllReduce 2(N-1)M/N
    3. 激活与 workspace 是经验系数（检查点省 65%、workspace 取 15%），只用于排序，
       不要当精确值；真正的峰值必须用一个训练步实测（torch.cuda.max_memory_allocated）。
    4. 这是账本不是训练器：它回答「这样配，账会长什么样」，不执行任何算子。
    5. Roofline 判定里的耗时取 max(FLOPs/(peak·MFU), Bytes/BW)；
       MFU 取 35%、层内 AllReduce 往返延迟取 5 us，都是量级参数，
       只用于判「哪边先到顶」，不能当性能预测。

运行：
    python -m llm.scratch.optimization_ledger
    python -m llm.scratch.optimization_ledger --gpus 4 --method full --zero 2
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from typing import Callable

from .common import harden_console
from shared.ledger_core import (
    DEFAULT_MFU, GB, HBM_BW_GBS, LATENCY_US, LINK_BW_GBS, PEAK_TFLOPS, VRAM_GB,
    ModelSpec, QWEN3_06B, QWEN25_7B, bottleneck, fmt_gb, fmt_ms, i_star,
    kv_bytes_per_token, roofline, table,
)

__all__ = ["Plan", "memory", "comm", "step_time", "training_stages", "decode_rows",
           "OPTIMIZATIONS", "show_bottleneck"]


# ============================================================ 2. 配置：一步怎么跑
@dataclass(frozen=True)
class Plan:
    """一次训练配置。每个字段都能对上某个优化手段或某个真实 API。

    method      full / lora / qlora      → 决定「哪些参数要梯度和优化器状态」
    micro_batch 单卡 micro-batch 大小     → 激活与 logits 直接 ∝ 它
    seq_len     单条序列长度              → 同上；注意注意力项 ∝ T²
    accum       梯度累积步数              → 通信与 step 频率降为 1/accum
    n_gpu       卡数                      → ZeRO 的分片数、AllReduce 的 N
    zero        0/1/2/3                   → 分片 优化器状态/梯度/参数
    precision   bf16 / fp32               → 权重与激活的字节数
    grad_dtype  fp32 / bf16               → 18B 与 16B 两套口径的分歧点
    ckpt        是否梯度检查点            → 激活 ×0.35，算力 ×1.33
    flash       是否 FlashAttention       → 不物化 [B,nh,T,T]
    packing     序列打包的有效 token 占比 → 0.7 = 未打包，约 30% 算力花在 padding 上
    optim       adamw / adamw8bit / sgd   → m,v 的字节数
    offload     none / optim / param      → 搬到 CPU 省显存、吃 PCIe
    overlap     通信与反向是否重叠        → 时间由"相加"变"取最大"
    tp          张量并行度                → 每层两次 AllReduce
    """

    spec: ModelSpec = QWEN3_06B
    method: str = "full"
    micro_batch: int = 4
    seq_len: int = 800
    accum: int = 1
    n_gpu: int = 1
    zero: int = 0
    precision: str = "bf16"
    grad_dtype: str = "fp32"
    ckpt: bool = False
    flash: bool = False
    packing: float = 0.7
    optim: str = "adamw"
    offload: str = "none"
    overlap: bool = False
    tp: int = 1
    lora_rank: int = 16

    # ---- 可训练参数量 T -------------------------------------------------
    @property
    def n_trainable(self) -> int:
        """全参 = 全部参数；LoRA/QLoRA = 只有低秩矩阵进梯度和 Adam。

        注意这里用 T 表示可训参数个数，与序列长度 T 同形；本文件所有涉及
        序列长度的地方一律写 seq_len，避免歧义。
        """
        if self.method == "full":
            return self.spec.n_params
        s = self.spec
        # 只挂 q/o 与 gate/up 的常见配置：A(d×r) + B(r×out)，r ≪ d
        per_layer = 2 * self.lora_rank * (2 * s.d + s.n_heads * s.head_dim + s.d_ff)
        return s.n_layers * per_layer

    @property
    def w_bytes(self) -> float:
        """基座权重的字节/参数：bf16 2、fp32 4、QLoRA 的 4bit 约 0.5。"""
        if self.method == "qlora":
            return 0.5
        return 4.0 if self.precision == "fp32" else 2.0

    @property
    def act_bytes(self) -> float:
        """注意力矩阵与 logits 的【元素】字节：由计算精度决定，与基座存储精度无关。

        注意：34sbhL 的 34 已经是字节系数（Korthikanti Eq.(6)），不要再乘这个值；
        本属性只用于「元素数 × 字节」的场景（注意力 score 矩阵、logits）。

        QLoRA 的基座是 4bit，但算子仍以 bf16 执行（compute dtype），
        所以激活不能跟着 0.5 一起缩水 —— 这是最常被算错的一处。
        """
        return 4.0 if self.precision == "fp32" else 2.0

    @property
    def g_bytes(self) -> float:
        return 4.0 if self.grad_dtype == "fp32" else 2.0

    @property
    def o_bytes(self) -> float:
        """优化器状态字节/可训参数：AdamW 8（m、v 各 fp32）、8-bit 2、SGD 0。"""
        return {"adamw": 8.0, "adamw8bit": 2.0, "sgd": 0.0}[self.optim]

    @property
    def master_bytes(self) -> float:
        """fp32 主权重副本：只有 AMP + 框架管理混合精度时才单独存在。"""
        if self.method == "qlora":
            return 4.0  # 反量化出来的部分在计算时是 bf16，这里只算可训参数的 fp32 副本
        return 4.0 if self.precision != "fp32" else 0.0

    # ---- 分片：ZeRO 把哪一份切开 ---------------------------------------
    def shard(self, what: str) -> float:
        """返回该分量在单卡上剩余的倍数（1.0 = 完全不切）。"""
        z = self.zero if self.n_gpu > 1 else 0
        n = self.n_gpu
        if what == "optim":
            return 1 / n if z >= 1 else 1.0        # ZeRO-1 只切优化器状态
        if what == "grad":
            return 1 / n if z >= 2 else 1.0        # ZeRO-2 再切梯度
        if what in ("param", "master"):
            return 1 / n if z >= 3 else 1.0        # ZeRO-3 连参数一起切
        return 1.0

    @property
    def tokens_per_step(self) -> int:
        """单卡每步处理的有效 token 数（算力账的分母）。"""
        return self.micro_batch * self.seq_len * self.accum


# ============================================================ 3. 三本账
def memory(p: Plan) -> dict[str, float]:
    """显存账（GB，十进制，单卡）—— 02 §1 的 16Ψ/18Ψ 与 §5.1 的激活。

    训练一步里，这些量不是同时出现的，但要按"峰值"求和：
        权重 + master + 梯度 + 优化器状态   → 静态，可纸面算
        激活 + logits(含 p−y) + workspace  → 动态

    静态的 16/18 B/参数分别是：
        bf16 权重 2 + bf16 梯度 2 + fp32 master 4 + Adam m,v 8 = 16
        把梯度换成 fp32 保存再 +2 = 18
    """
    s, T = p.spec, p.n_trainable
    weights = s.n_params * p.w_bytes * p.shard("param") / GB
    master = T * p.master_bytes * p.shard("master") / GB
    grads = T * p.g_bytes * p.shard("grad") / GB
    opt = T * p.o_bytes * p.shard("optim") / GB

    # 激活：34·s·b·h 已经是字节（selective 重算口径，Korthikanti Eq.(6)；
    # 全存是 sbh(34+5as/h)），不能再乘 act_bytes
    act = p.micro_batch * p.seq_len * s.n_layers * 34 * s.d / GB
    act *= 0.35 if p.ckpt else 1.0                    # 检查点：省约 65%
    if not p.flash:
        # 不物化 [B,nh,T,T] 时才省掉这块；它是平方项，且每层都各有一份
        attn_mat = p.micro_batch * s.n_heads * p.seq_len ** 2 * p.act_bytes / GB
        act += attn_mat * s.n_layers * (0.35 if p.ckpt else 1.0)

    # logits 与它的梯度 p−y 同形，各一份
    logits = 2 * p.micro_batch * p.seq_len * s.vocab * p.act_bytes / GB

    static = weights + master + grads + opt
    ws = 0.15 * (static + act + logits)                # 临时张量、通信 buffer、碎片
    if p.offload != "none":
        # 卸载到 CPU：显存账上扣掉，PCIe 上补回来（由 comm() 计入）
        if p.offload == "optim":
            opt, static = 0.0, weights + master + grads
        else:
            static = 0.0

    total = static + act + logits + ws
    return {"weights": weights, "master": master, "grads": grads, "opt": opt,
            "static": static, "act": act, "logits": logits, "ws": ws, "total": total}


def comm(p: Plan) -> dict[str, float]:
    """通信账（每卡字节，GB）—— 01 §4 / 03 §5。

    AllReduce 每 rank 收发 2(N-1)M/N，M = 梯度字节；
    ZeRO-2 只做 ReduceScatter（一半），ZeRO-3 再加前向 AllGather；
    TP 每层两次 AllReduce（训练前向 2 + 反向 2，共 4 次；推理只算前向 2 次）；
    梯度累积让通信频率降为 1/accum。
    """
    N = p.n_gpu
    M = p.n_trainable * p.g_bytes / GB
    if N == 1:
        base = 0.0
    elif p.zero >= 2:
        base = (N - 1) / N * M                       # ReduceScatter
        if p.zero >= 3:
            base += (N - 1) / N * p.spec.n_params * p.w_bytes / GB   # 前向 AllGather
    else:
        base = 2 * (N - 1) / N * M                   # 完整 AllReduce

    tp_cost = 0.0
    if p.tp > 1:
        # 每层 4 次 AllReduce（前向 2 + 反向 2），每次传 [B,T,d] 的激活；
        # Ring 每 rank 每次收发 2(N-1)/N·M（同下方 DP 的 AllReduce），故系数为 4×2；
        # 用 act_bytes（计算精度），不要用 w_bytes —— QLoRA 的 4bit 基座不缩激活
        layer_bytes = p.micro_batch * p.seq_len * p.spec.d * p.act_bytes / GB
        tp_cost = 4 * 2 * p.spec.n_layers * layer_bytes * (p.tp - 1) / p.tp

    per_step = (base + tp_cost) / p.accum
    return {"allreduce": base / p.accum, "tp": tp_cost / p.accum, "per_step": per_step}


def step_time(p: Plan, card: str = "rtx5090", link: str = "pcie5",
              mfu: float = DEFAULT_MFU) -> dict[str, float]:
    """时间账（秒/step）—— 03 §6 的 6ND 与 MFU。

    计算：6·P·S（反向是前向的 2 倍），检查点再加 33% 重算，打包填充率打折；
    通信：每卡 allreduce 字节 / 链路带宽；
    重叠：t = max(计算, 通信) 而不是相加 —— 这是唯一能真正突破上限的动作。
    """
    flops = 6 * p.spec.n_params * p.tokens_per_step / p.packing
    if p.ckpt:
        flops *= 1.33
    comp = flops / (PEAK_TFLOPS[card] * 1e12 * mfu)
    comm_t = comm(p)["per_step"] * GB / (LINK_BW_GBS[link] * 1e9)
    total = max(comp, comm_t) if p.overlap else comp + comm_t
    return {"comp": comp, "comm": comm_t, "total": total}


def report(p: Plan, card: str = "rtx5090", link: str = "pcie5") -> dict[str, float]:
    """一次算完三本账，供表格与断言使用。"""
    m, t = memory(p), step_time(p, card, link)
    return {"peak": m["total"], "static": m["static"], "act": m["act"],
            "opt": m["opt"], "comp": t["comp"], "comm": t["comm"], "time": t["total"]}


# ============================================================ 4. 优化手段表
@dataclass(frozen=True)
class Optimization:
    """一项优化 = 一句「它优化了训练一步的哪个环节」。

    targets  : 训练流程里的环节（前向 / 反向 / 裁剪 / step / 通信 / 数据）
    bottleneck: 它主要缓解哪种瓶颈（显存 / 算力 / 带宽 / 通信 / 填充浪费）
    api      : 真实世界里对应的开关（本仓库脚本或 HF/DeepSpeed 的参数名）
    apply    : 怎么改 Plan；返回新 Plan，便于逐项对照
    """

    key: str
    name: str
    targets: str
    bottleneck: str
    api: str
    apply: Callable[[Plan], Plan]


def _set(**kw) -> Callable[[Plan], Plan]:
    return lambda p: replace(p, **kw)


OPTIMIZATIONS: list[Optimization] = [
    Optimization(
        "amp", "梯度降为 bf16", "反向写梯度的字节",
        "显存 / 带宽", "DeepSpeed bf16 默认；HF 侧 bf16=True",
        _set(precision="bf16", grad_dtype="bf16"),
    ),
    Optimization(
        "ckpt", "梯度检查点", "反向前的激活驻留",
        "显存（换算力）", "SFTConfig(gradient_checkpointing=True)",
        _set(ckpt=True),
    ),
    Optimization(
        "flash", "FlashAttention", "前向的注意力矩阵",
        "显存 + 带宽", "attn_implementation='flash_attention_2'",
        _set(flash=True),
    ),
    Optimization(
        "packing", "序列打包", "padding 的无效计算",
        "算力浪费", "SFTConfig(packing=True)",
        _set(packing=1.0),
    ),
    Optimization(
        "accum", "梯度累积 + no_sync", "step 与 AllReduce 频率",
        "通信 / step 开销", "gradient_accumulation_steps=2 + no_sync()",
        _set(accum=2),
    ),
    Optimization(
        "adam8", "8-bit AdamW", "step 读写的 m、v",
        "显存（状态）", "SFTConfig(optim='paged_adamw_8bit')",
        _set(optim="adamw8bit"),
    ),
    Optimization(
        "lora", "LoRA", "梯度分配 + m、v",
        "显存（梯度+状态）", "LoraConfig(r=16, target_modules=[...])",
        _set(method="lora"),
    ),
    Optimization(
        "qlora", "QLoRA(NF4)", "前向读基座权重",
        "显存（权重）", "BitsAndBytesConfig(load_in_4bit=True)",
        _set(method="qlora"),
    ),
    Optimization(
        "overlap", "通算重叠", "反向与 AllReduce 并行",
        "时间（通信被藏起来）", "DDP 默认按 bucket 触发 AllReduce",
        _set(overlap=True),
    ),
]


def zero_plans(plan: Plan) -> list[tuple[str, Plan]]:
    """ZeRO 不是"一项开关"，而是三个递进的台阶：切优化器 → 切梯度 → 切参数。"""
    return [
        ("ZeRO-1 切优化器状态", replace(plan, zero=1)),
        ("ZeRO-2 再切梯度", replace(plan, zero=2)),
        ("ZeRO-3 再切参数", replace(plan, zero=3)),
    ]


# ============================================================ 6. 报告
def show_structure(spec: ModelSpec) -> None:
    total = spec.n_params
    print(f"\n[结构] {spec.name}：P = {total / 1e9:.3f}B，"
          f"d={spec.d} L={spec.n_layers} heads={spec.n_heads}/{spec.n_kv_heads} d_ff={spec.d_ff}")
    parts = spec.params_per_part()
    fpt = spec.flops_per_token()
    rows = []
    for k, v in parts.items():
        rows.append([k, f"{v / 1e6:8.1f}M", f"{v / total * 100:5.1f}%",
                     f"{fpt.get(k, 0.0) / 1e6:8.1f}M"])
    table(["部件", "参数", "占比", "前向 MFLOPs/token"], rows)


def show_step(p: Plan) -> None:
    """把一步拆成五个环节，标出每个环节新增了什么。"""
    m = memory(p)
    print(f"\n[一步的五段] 基线配置：{p.method}，B={p.micro_batch}，T={p.seq_len}，"
          f"accum={p.accum}，N={p.n_gpu}，ZeRO-{p.zero}")
    rows = [
        ["① 前向", "激活 + logits 落地", f"激活 {fmt_gb(m['act'])}", "2·P·S FLOPs", "0 MB"],
        ["② 反向", "梯度首次分配 + p−y", f"梯度 {fmt_gb(m['grads'])}", "4·P·S FLOPs（前向的 2 倍）", "0 MB"],
        ["③ 裁剪", "读一遍全部梯度", "0 MB", "O(P)", "0 MB"],
        ["④ step", "m、v 首次分配", f"优化器 {fmt_gb(m['opt'])}", "约 10·P（很少）", "0 MB"],
        ["⑤ AllReduce", "通信 buffer", "0 MB", "0",
         "—" if p.n_gpu == 1 else f"{comm(p)['per_step']:6.3f} GB/卡"],
    ]
    table(["环节", "新增了什么", "显存", "算力", "通信"], rows)
    base = report(p)
    print(f"  ⇒ 静态 {base['static']:.2f} + 激活 {base['act']:.2f} + logits {m['logits']:.2f}"
          f" + workspace {m['ws']:.2f} = 峰值 {base['peak']:.2f} GB")
    print(f"     单步 {base['time'] * 1000:.1f} ms"
          f"（计算 {base['comp'] * 1000:.1f} + 通信 {base['comm'] * 1000:.1f}）")


def show_optimizations(base: Plan) -> None:
    """单项开关在基线之上的效果。

    时间统一折算为「每 1k token」：梯度累积这类优化是「一步干更多活」，
    拿"每步耗时"比会得出"变慢了"的错误结论，折算后才能看到通信被摊薄。
    """
    b = report(base)
    b_norm = b["time"] / base.tokens_per_step * 1000
    print(f"\n[单项优化效果] 基线：{base.n_gpu} 卡，峰值 {b['peak']:.2f} GB，"
          f"{b_norm * 1000:.1f} us/1k token")
    rows = []
    for opt in OPTIMIZATIONS:
        p2 = opt.apply(base)
        r = report(p2)
        r_norm = r["time"] / p2.tokens_per_step * 1000
        rows.append([
            opt.name, opt.targets, opt.bottleneck,
            fmt_gb(r["peak"]), f"{(r['peak'] - b['peak']):+6.2f}",
            f"{r_norm * 1000:8.1f}", f"{(r_norm / b_norm - 1) * 100:+.0f}%",
        ])
    table(["优化", "作用的环节", "瓶颈", "峰值", "Δ显存", "us/1k tok", "Δ时间"], rows)

    print("\n  注：Δ时间 是每 1k token 的总耗时；QLoRA 的 4bit 反量化开销、"
          "FlashAttention 的 kernel 额外收益均未计入。")
    print("  对应真实开关（本仓库脚本或 HF/DeepSpeed 参数）：")
    for opt in OPTIMIZATIONS:
        print(f"    - {opt.name}：{opt.api}")


def show_zero(base: Plan) -> None:
    b = report(base)
    print(f"\n[ZeRO 台阶] 同一模型 {base.n_gpu} 卡，切得越深显存越低、通信越贵")
    rows = []
    for name, p in [("基线(不切)", base)] + zero_plans(base):
        r, c = report(p), comm(p)
        rows.append([name, fmt_gb(r["static"]), fmt_gb(r["opt"]), fmt_gb(r["peak"]),
                     fmt_ms(r["time"]), f"{c['per_step']:6.3f} GB"])
    table(["策略", "静态/卡", "优化器状态/卡", "峰值", "单步", "通信/卡"], rows)


def show_recipes(base_spec: ModelSpec) -> None:
    """三套真实可用的组合，对应本模块笔记里的三种场景。"""
    print("\n[推荐组合] 同一个 0.6B 模型，三张卡、三种活法")
    recipes = {
        "单卡 12G · 全参冒烟": replace(Plan(spec=base_spec), micro_batch=2, seq_len=512,
                                     ckpt=True, flash=True, optim="adamw8bit", accum=4),
        "单卡 24G · LoRA 长序列": replace(Plan(spec=base_spec, method="lora"),
                                     micro_batch=4, seq_len=2048, ckpt=True,
                                     flash=True, packing=0.7),
        "4×32G · 全参 ZeRO-2": replace(Plan(spec=base_spec), n_gpu=4, zero=2,
                                     micro_batch=1, seq_len=10240, accum=2,
                                     ckpt=True, flash=True, overlap=True),
    }
    rows = []
    for name, p in recipes.items():
        r = report(p)
        rows.append([name, fmt_gb(r["static"]), fmt_gb(r["act"]), fmt_gb(r["peak"]),
                     fmt_ms(r["comp"]), fmt_ms(r["comm"]), fmt_ms(r["time"]),
                     "够" if r["peak"] < (24 if p.n_gpu == 1 else 32) else "爆"])
    table(["组合", "静态", "激活", "峰值", "计算", "通信", "单步", "装得下?"], rows)


# ============================================================ 6.5 瓶颈判定
def training_stages(p: Plan, card: str = "rtx5090", mfu: float = DEFAULT_MFU) -> list[dict]:
    """把一个训练 step 拆成五段，逐段算 AI 并判定瓶颈。

    物理事实：前向/反向必须把权重从 HBM 读进 SM，这个搬运量与 batch 无关；
    激活与梯度则 ∝ 序列 token 数 S。分子 ∝ S、分母含一顶固定值，AI 因此 ∝ S。
    （按一次 micro-batch 计；accum=k 时整列 ×k，但 AI 不变。）
    """
    s, T = p.spec, p.n_trainable
    P = s.n_params
    S = p.micro_batch * p.seq_len
    w_read = P * p.w_bytes                      # 权重读一遍的字节
    g_bytes = T * p.g_bytes                     # 梯度字节
    # 34·s·b·h 已经是字节（selective 重算口径），不再乘 act_bytes
    act = p.micro_batch * p.seq_len * s.n_layers * 34 * s.d
    act *= 0.35 if p.ckpt else 1.0          # 检查点只留锚点，激活写入大幅减少
    bwd_mult = 6 if p.ckpt else 4           # 检查点要在反向里重算一遍前向（+2PS）

    def pack(name: str, flops: float, nbytes: float) -> dict:
        r = roofline(flops, nbytes, card, mfu)
        r["stage"] = name
        return r

    rows = [
        pack("① 前向", 2 * P * S, w_read + act),
        pack("② 反向", bwd_mult * P * S, w_read + act + g_bytes),
        pack("③ 梯度裁剪", 2.0 * T, g_bytes),
        pack("④ optimizer.step", 10.0 * T,
             T * (p.g_bytes + 2 * p.o_bytes + 2 * p.master_bytes + p.w_bytes)),
    ]
    comm_b = comm(p)["per_step"] * GB
    if p.n_gpu > 1:
        rows.append({"stage": "⑤ AllReduce", "flops": 0.0, "bytes": comm_b, "ai": 0.0,
                     "verdict": "通信受限", "t": comm_b / (LINK_BW_GBS["pcie5"] * 1e9),
                     "t_comp": 0.0, "t_mem": comm_b / (LINK_BW_GBS["pcie5"] * 1e9)})
    return rows


def decode_rows(spec: ModelSpec, card: str = "rtx5090", ctx: int = 1024,
                batches=(1, 8, 64, 256), tps=(1, 4)) -> list[dict]:
    """Decode 的 AI ≈ B：每生成一个 Token 都要把权重完整读一遍。

    这里把注意力的线性项（4·L·d·ctx·B）也算进去，因此
    AI 略小于 B；ctx→0 时才严格等于 B。TP 把权重与 KV 按卡切开，
    但每层多两次 AllReduce；decode 的消息很小，时间由往返延迟而非带宽决定，
    所以加速比永远低于 TP 倍率。
    """
    P = spec.n_params
    kv_req = kv_bytes_per_token(spec, 2.0) * ctx        # 字节/请求
    peak = PEAK_TFLOPS[card] * 1e12
    bw = HBM_BW_GBS[card] * 1e9
    rows = []
    for tp in tps:
        for b in batches:
            flops = (2 * P * b + 4 * spec.attn_layers * spec.d * ctx * b) / tp
            nbytes = (P * 2.0 + b * kv_req) / tp
            ai = flops / nbytes
            t_read, t_comp = nbytes / bw, flops / peak
            t_sync = 2 * spec.attn_layers * LATENCY_US * 1e-6 if tp > 1 else 0.0
            t = max(t_read, t_comp) + t_sync
            rows.append({"b": b, "tp": tp, "bytes": nbytes, "ai": ai,
                         "verdict": bottleneck(ai, card), "t": t, "tps": b / t,
                         "read": t_read, "sync": t_sync})
    return rows


def show_bottleneck(spec: ModelSpec = QWEN3_06B, card: str = "rtx5090",
                    vram: float = VRAM_GB["rtx5090"]) -> None:
    """按 Roofline 判据给每个阶段定性，并给出两张「同一物理量的两种行为」对照表。"""
    star = i_star(card)
    print(f"\n[瓶颈判定] Roofline：AI = FLOPs / Bytes，I* = {PEAK_TFLOPS[card]:.0f} TFLOPS"
          f" / {HBM_BW_GBS[card] / 1000:.2f} TB/s = {star:.0f} FLOP/B")

    # ---- 表一：分阶段瓶颈（train_full 的真实配置）
    train = replace(Plan(spec=spec), micro_batch=4, seq_len=800, accum=2, ckpt=True)
    stages = training_stages(train, card)
    print(f"\n一、一次 micro-batch 的分阶段瓶颈（{spec.name}，B=4，T=800，ckpt=True，单卡）")
    rows = []
    for r in stages:
        rows.append([r["stage"], f"{r['flops'] / 1e9:9.1f}G", fmt_gb(r["bytes"] / GB),
                     f"{r['ai']:8.1f}", r["verdict"], fmt_ms(r["t"])])
    table(["阶段", "FLOPs", "字节搬运", "AI", "判定", "预计耗时"], rows)

    m, t_all = memory(train), step_time(train, card)
    print(f"  ⇒ 峰值 {m['total']:.2f} GB / 本卡 {vram:.0f} GB ⇒ "
          f"{'容量够' if m['total'] < vram else '容量受限：会换页'}"
          f"；整步合计 {t_all['total'] * 1000:.0f} ms（step_time 另按 packing 0.7 与检查点重算折算）")
    print(f"  ⇒ 换到 12 GB 卡：{m['total']:.2f} GB > 12 GB ⇒ 必然换页（WDDM 溢出），"
          f"「利用率高但算力低」就是这个征兆")

    # ---- 表二：两种带宽
    print("\n二、同样叫「带宽」，加 batch 的效果完全相反")
    rows = [
        ["权重读取", "P（常数）", "S", "∝ S（被摊薄）", "有效", "加大 micro-batch / 序列"],
        ["激活读写", "S", "S", "常数", "无效", "梯度检查点、减小 batch"],
        ["参数访存（step/裁剪）", "P", "≈0~P", "常数，约 0.3", "无效", "8bit Adam、累积、ZeRO"],
        ["KV 读取（decode）", "B·ctx", "B", "上界 2P/kv_req", "递减", "PagedAttention、缩上下文"],
    ]
    table(["环节", "字节 ∝", "FLOPs ∝", "AI 随 batch", "加 batch", "正确手段"], rows)
    st = {r["stage"]: r for r in stages}
    print(f"  例：optimizer.step 的 AI = {st['④ optimizer.step']['ai']:.2f}，"
          f"只有 I* 的 {st['④ optimizer.step']['ai'] / star * 100:.1f}%："
          f"加 batch 不改变这个比值")

    # ---- 表三：decode 的 batch 与 TP
    print(f"\n三、Decode：{QWEN25_7B.name}，ctx=1024，权重 bf16，TP 切分 vs batch 摊薄")
    dec = decode_rows(QWEN25_7B, card)
    rows = [[f"B={r['b']}", f"TP={r['tp']}", fmt_gb(r["bytes"] / GB),
             f"{r['ai']:7.1f}", r["verdict"], f"{r['t'] * 1000:7.2f}", f"{r['tps']:8.0f}"]
            for r in dec]
    table(["batch", "并行", "每卡读字节", "AI", "判定", "步时(ms)", "tok/s"], rows)

    base = next(r for r in dec if r["b"] == 1 and r["tp"] == 1)
    tp4 = next(r for r in dec if r["b"] == 1 and r["tp"] == 4)
    fast = next(r for r in dec if r["b"] == 256 and r["tp"] == 4)
    print(f"  ⇒ TP=4、B=1：{base['t'] * 1000:.2f} → {tp4['t'] * 1000:.2f} ms"
          f"（{base['t'] / tp4['t']:.1f}×，低于 4×：多出 {tp4['sync'] * 1000:.2f} ms 层内同步）")
    print(f"  ⇒ B=256 + TP=4：{fast['tps']:.0f} tok/s，靠的是同一遍权重读出 256 个 Token")
    print("  注：batch 提高的是吞吐（tok/s），单请求延迟基本不变；TP 降的是延迟。"
          "账本未计入 kernel 效率下降，实测 TP 加速比通常再打六到七折。")


# ============================================================ 7. 自检
def _selftest() -> None:
    harden_console()
    print("=" * 78)
    print("训练优化账本 · 自检")
    print("=" * 78)

    spec = QWEN3_06B
    show_structure(spec)

    # 1. 参数量公式应当落在 0.6B 量级（公式给 596M；文件总值 0.752B 是 tied lm_head 重复计数）
    assert 0.55e9 < spec.n_params < 0.65e9, spec.n_params
    print(f"\n1. 参数量公式 {spec.n_params / 1e6:.1f}M，落在 0.6B 量级 ✓")

    # 2. 18 B/参数 与 16 B/参数 两套口径都必须能复现
    full18 = Plan(spec=spec, grad_dtype="fp32")
    full16 = Plan(spec=spec, grad_dtype="bf16")
    assert abs(memory(full18)["static"] * GB / spec.n_params - 18) < 1e-6
    assert abs(memory(full16)["static"] * GB / spec.n_params - 16) < 1e-6
    print("2. 静态账复现两套口径：fp32 梯度 18 B/参数、bf16 梯度 16 B/参数 ✓")

    # 3. ZeRO-3 把静态分片成 1/N（激活不切，所以峰值降得比静态少）
    base = Plan(spec=spec, n_gpu=4)
    z3 = replace(base, zero=3)
    s_ratio = memory(base)["static"] / memory(z3)["static"]
    assert abs(s_ratio - 4) < 1e-6, s_ratio
    assert memory(z3)["total"] > memory(z3)["static"]
    print(f"3. ZeRO-3：静态 {memory(base)['static']:.2f} → {memory(z3)['static']:.2f} GB（÷N），"
          f"但峰值仍含激活 ✓")

    # 4. LoRA 的优化器状态按 T/P 缩小，而不是"消失"
    lora = replace(base, method="lora")
    ratio = lora.n_trainable / base.n_trainable
    assert abs(memory(lora)["opt"] / memory(base)["opt"] - ratio) < 1e-9
    assert memory(lora)["weights"] == memory(base)["weights"]   # 基座权重一分不少
    print(f"4. LoRA：可训参数 {ratio * 100:.2f}% ⇒ 优化器状态 "
          f"{memory(base)['opt']:.2f} → {memory(lora)['opt']:.3f} GB，"
          f"但基座权重仍占 {memory(lora)['weights']:.2f} GB ✓")

    # 5. 检查点省激活、但要付 33% 算力
    ck = replace(base, ckpt=True)
    assert memory(ck)["act"] < memory(base)["act"] * 0.4
    assert step_time(ck)["comp"] > step_time(base)["comp"] * 1.3
    print("5. 梯度检查点：激活降到 35% 以下，计算时间 +33% ✓")

    # 6. 重叠把"相加"变"取最大"
    heavy = replace(base, micro_batch=1)
    ov = replace(heavy, overlap=True)
    t1, t2 = step_time(heavy), step_time(ov)
    assert abs(t2["total"] - max(t1["comp"], t1["comm"])) < 1e-12
    assert t2["total"] <= t1["total"] + 1e-12
    print(f"6. 通算重叠：{t1['total'] * 1000:.1f} → {t2['total'] * 1000:.1f} ms "
          f"（= max(计算, 通信)）✓")

    # 7. 通信公式：AllReduce 每卡 2(N-1)M/N，accum 让频率降为 1/k
    p4 = replace(Plan(spec=spec, n_gpu=4), accum=1)
    M = p4.n_trainable * p4.g_bytes / GB
    assert abs(comm(p4)["allreduce"] - 2 * 3 / 4 * M) < 1e-9
    assert abs(comm(replace(p4, accum=2))["allreduce"] - comm(p4)["allreduce"] / 2) < 1e-9
    print("7. AllReduce 每卡 2(N-1)M/N，梯度累积把通信频率降为 1/k ✓")

    # 8. Roofline：同一张卡上，前向/反向算力受限，step 与裁剪带宽受限
    st = {r["stage"]: r for r in
          training_stages(Plan(spec=spec, micro_batch=4, seq_len=800, ckpt=True))}
    assert st["① 前向"]["verdict"] == "算力受限"
    assert st["② 反向"]["verdict"] == "算力受限"
    assert st["④ optimizer.step"]["verdict"] == "带宽受限"
    assert st["③ 梯度裁剪"]["ai"] < 1.0
    print(f"8. Roofline：前向 AI={st['① 前向']['ai']:.0f}、step AI="
          f"{st['④ optimizer.step']['ai']:.2f}（I*={i_star('rtx5090'):.0f}）⇒ "
          f"前者算力受限、后者带宽受限 ✓")

    # 9. decode：AI 略小于 batch（KV 项把比值压低），TP 只改时间不改比值
    dec = decode_rows(QWEN25_7B)
    d1 = next(r for r in dec if r["b"] == 1 and r["tp"] == 1)
    d256 = next(r for r in dec if r["b"] == 256 and r["tp"] == 1)
    dtp = next(r for r in dec if r["b"] == 1 and r["tp"] == 4)
    assert d1["verdict"] == "带宽受限" and d1["ai"] < 2.0
    assert d256["verdict"] == "算力受限"
    assert abs(d256["ai"] - next(r for r in dec
                                 if r["b"] == 256 and r["tp"] == 4)["ai"]) < 1e-9
    assert dtp["t"] < d1["t"]              # TP 确实降低了单请求延迟
    assert dtp["t"] > d1["t"] / 4          # 但达不到 4 倍（层内同步）
    print(f"9. decode：B=1 的 AI={d1['ai']:.2f} 带宽受限；B=256 转算力受限；"
          f"TP=4 加速 {d1['t'] / dtp['t']:.1f}× < 4× ✓")

    # 10. 容量：train_full 配置在 12 GB 卡上必然换页，在 32 GB 卡上够用
    peak = memory(Plan(spec=spec, micro_batch=4, seq_len=800, ckpt=True))["total"]
    assert 12 < peak < 32, peak
    print(f"10. 容量：train_full 配置峰值 {peak:.2f} GB ⇒ 12 GB 卡换页、32 GB 卡够 ✓")

    print()
    show_step(Plan(spec=spec, micro_batch=4, seq_len=800))
    show_optimizations(Plan(spec=spec, micro_batch=2, seq_len=1024, n_gpu=4))
    show_zero(Plan(spec=spec, n_gpu=4, micro_batch=2, seq_len=1024))
    show_recipes(spec)
    show_bottleneck(spec)

    print("\n训练优化账本自检通过：结构拆分 / 三本账 / 优化映射 / ZeRO 台阶 / Roofline 判定 ✓")


def main() -> None:
    harden_console()
    parser = argparse.ArgumentParser(description="训练优化账本：瓶颈 → 手段 → 账")
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--method", choices=["full", "lora", "qlora"], default="full")
    parser.add_argument("--zero", type=int, default=2, choices=[0, 1, 2, 3])
    parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument("--card", default="rtx5090", choices=sorted(PEAK_TFLOPS),
                        help="用哪张卡的 P/β 做 Roofline 判定")
    parser.add_argument("--no-test", action="store_true", help="只看自定义配置，不跑自检")
    args = parser.parse_args()

    if not args.no_test:
        _selftest()

    custom = Plan(spec=QWEN3_06B, method=args.method, n_gpu=args.gpus,
                  zero=args.zero, seq_len=args.seq, micro_batch=2, ckpt=True, flash=True)
    print("\n[自定义]" + "=" * 69)
    show_step(custom)
    if args.no_test:                      # 自检里已经跑过一次，避免重复打印
        show_bottleneck(QWEN3_06B, args.card)


if __name__ == "__main__":
    main()
