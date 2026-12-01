"""生成全部配图（SVG + PNG），可离线复现。

运行：
    python shared/gen_figures.py
输出：
    shared/figures/*.svg / *.png
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from shared.ledger_core import (GB, QWEN3_06B, QWEN3_8B, ModelSpec,
                                kv_bytes_per_token)
from shared.visuals import (BG, BLUE, BLUE_L, GREEN, GREEN_L, INK, LINE, MUTED,
                            ORANGE, ORANGE_L, PANEL, PURPLE, PURPLE_L, RED,
                            RED_L, SVG, YELLOW, YELLOW_L, save_png,
                            setup_matplotlib)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "shared" / "figures"

B70 = ModelSpec("70B", vocab=128000, d=8192, n_layers=80, n_heads=64,
                n_kv_heads=8, head_dim=128, d_ff=28672, tie=False)


def title(svg: SVG, text: str, sub: str) -> None:
    svg.text(40, 44, text, size=24, weight="700")
    svg.text(40, 70, sub, size=13, fill=MUTED)


# ================================================================ 1. Block
def fig_transformer_block() -> Path:
    s = SVG(960, 800)
    title(s, "Transformer Block 的组装顺序", "Pre-Norm + RMSNorm + GQA(含 RoPE) + SwiGLU：残差直通，归一化只在子层入口")
    cx, w = 480, 360
    x = cx - w / 2

    s.text(cx, 112, "x   [B, T, d]", size=15, anchor="middle", weight="600")
    s.arrow(cx, 120, cx, 150)

    s.box(x, 150, w, 54, "RMSNorm", "逐 Token 在 d 维上归一化，只有缩放 γ", fill=BLUE_L, stroke=BLUE)
    s.arrow(cx, 204, cx, 232)

    s.box(x, 232, w, 76, "GQA 自注意力（Q/K 施加 RoPE）",
          ["Q: n_heads 组   K/V: n_kv_heads 组（n_kv < n_heads）", "softmax(QKᵀ/√d_h + 因果掩码) V"],
          fill=ORANGE_L, stroke=ORANGE)
    s.arrow(cx, 308, cx, 336)

    s.circle(cx, 358, 22)
    s.text(cx, 364, "+", size=20, anchor="middle", weight="700")
    s.line(x - 40, 358, cx - 22, 358, color=BLUE, sw=2)
    s.arrow(cx + 22, 358, cx + 78, 358, color=MUTED)
    s.text(cx + 92, 363, "残差", size=12, fill=MUTED)

    s.arrow(cx, 380, cx, 410)
    s.box(x, 410, w, 54, "RMSNorm", "第二个子层入口", fill=BLUE_L, stroke=BLUE)
    s.arrow(cx, 464, cx, 492)

    s.box(x, 492, w, 76, "SwiGLU FFN",
          ["down( silu(gate(x)) ⊙ up(x) )", "d_ff ≈ 8d/3，参数量 ≈ 3·d·d_ff"],
          fill=GREEN_L, stroke=GREEN)
    s.arrow(cx, 568, cx, 596)

    s.circle(cx, 618, 22)
    s.text(cx, 624, "+", size=20, anchor="middle", weight="700")
    s.line(x - 40, 618, cx - 22, 618, color=BLUE, sw=2)
    s.arrow(cx + 22, 618, cx + 78, 618, color=MUTED)
    s.text(cx + 92, 623, "残差", size=12, fill=MUTED)

    s.arrow(cx, 640, cx, 674)
    s.text(cx, 700, "y = x + FFN(RMSNorm(x + Attn(RMSNorm(x))))", size=14, anchor="middle", weight="600")

    # 左侧：张量形状
    s.tag(40, 232, "Q/K/V")
    s.multi(40, 280, ["q: [B, n_h, T, d_h]", "k/v: [B, n_kv, T, d_h]", "scores: [B, n_h, T, T]"], size=12)
    s.tag(40, 380, "为什么先归一化")
    s.multi(40, 428, ["残差主线不做缩放，", "深层梯度可以直通；", "γ 让每个子层自己", "决定输入尺度。"], size=12)

    # 右侧：参数与显存
    s.rect(760, 110, 170, 560, fill=PANEL, stroke=LINE)
    s.text(845, 142, "单层账本", size=15, anchor="middle", weight="700")
    s.multi(782, 178, [
        "参数 ≈ 12d²",
        "  Attention 4d²",
        "  FFN      8d²",
        "",
        "每 Token FLOPs",
        "  ≈ 28d²（FFN 占 85%）",
        "",
        "KV / Token",
        "  2·n_kv·d_h·bytes",
        "",
        "反向激活",
        "  约 12~20 个 T×d 张量",
    ], size=12, lh=22)

    return s.save(FIG / "01-transformer-block.svg")


# ================================================================ 2. RoPE
def fig_rope() -> Path:
    s = SVG(960, 470)
    title(s, "RoPE：把位置变成旋转角，注意力只看相对距离",
          "第 i 对维度按 θ_i = b^(-2i/d_h) 旋转；内积只依赖 (m − n)")

    ox, oy, R = 150, 340, 190
    s.line(ox - 30, oy, ox + R + 50, oy, color=LINE, sw=1.4, marker=True)
    s.line(ox, oy + 30, ox, oy - R - 40, color=LINE, sw=1.4, marker=True)
    s.text(ox + R + 56, oy + 4, "q₀", size=12, fill=MUTED)
    s.text(ox - 12, oy - R - 46, "q₁", size=12, fill=MUTED)

    a1, a2 = math.radians(22), math.radians(74)
    x1, y1 = ox + R * math.cos(a1), oy - R * math.sin(a1)
    x2, y2 = ox + R * 0.92 * math.cos(a2), oy - R * 0.92 * math.sin(a2)
    s.line(ox, oy, x1, y1, color=BLUE, sw=2.6, marker="arrow-b")
    s.line(ox, oy, x2, y2, color=ORANGE, sw=2.6, marker="arrow")
    s.text(x1 + 10, y1 + 6, "v", size=14, fill=BLUE, weight="600")
    s.text(x2 - 18, y2 - 10, "v·R(mθ)", size=14, fill=ORANGE, weight="600")

    arc = (f"M {ox + 58 * math.cos(a1)} {oy - 58 * math.sin(a1)} "
           f"A 58 58 0 0 0 {ox + 58 * math.cos(a2)} {oy - 58 * math.sin(a2)}")
    s.path(arc, stroke=PURPLE, sw=2)
    s.text(ox + 74, oy - 44, "mθ", size=13, fill=PURPLE, weight="600")
    s.multi(40, 408, ["旋转是正交变换：‖vR(θ)‖ = ‖v‖，", "注意力分数的尺度不会被位置编码改变。"], size=12)

    # 右侧：cos((m-n)θ) 曲线
    px, py, pw, ph = 540, 110, 370, 250
    s.rect(px, py, pw, ph, fill="#fff", stroke=LINE)
    xs = np.linspace(-8, 8, 321)
    for theta, color, label in ((1.0, BLUE, "θ = 1（高频，精细）"),
                                (0.22, ORANGE, "θ = 0.22（低频，远程）")):
        ys = np.cos(xs * theta)
        pts = " ".join(f"{px + 20 + (x + 8) / 16 * (pw - 40):.1f},"
                       f"{py + ph / 2 - y * (ph / 2 - 24):.1f}" for x, y in zip(xs, ys))
        s.parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        s.text(px + 24, py + (26 if theta == 1.0 else 48), label, size=12, fill=color, weight="600")
    s.line(px + 20, py + ph / 2, px + pw - 20, py + ph / 2, color=LINE, sw=1)
    s.text(px + pw / 2, py + ph - 12, "相对距离 m − n", size=12, fill=MUTED, anchor="middle")
    s.text(px - 6, py + 14, "分数", size=12, fill=MUTED, anchor="end")
    s.text(px + 20, py + ph + 30, "score(m, n) = q R(mθ) · (k R(nθ))ᵀ = q R((m−n)θ) kᵀ",
           size=13, fill=INK, weight="600")
    s.text(px + 20, py + ph + 56, "这就是 RoPE 能直接替换绝对位置编码、又保持相对性的原因。", size=12, fill=MUTED)

    return s.save(FIG / "02-rope-rotation.svg")


# ================================================================ 3. 张量形状
def fig_tensor_shapes() -> Path:
    s = SVG(960, 620)
    title(s, "张量形状直觉：同一批数字，四个视角", "从 [B, T, d] 到 [B, H, T, T]，每一步只做切分、转置与广播")

    def block(x, y, w, h, label, sub, fill, stroke):
        s.rect(x, y, w, h, fill=fill, stroke=stroke, rx=6)
        s.text(x + w / 2, y + h / 2 + 4, label, size=13, anchor="middle", weight="600", fill=stroke)
        if sub:
            s.text(x + w / 2, y + h + 18, sub, size=11, fill=MUTED, anchor="middle")

    # 1) token 输入
    for i in range(4):
        block(60 + i * 58, 120, 48, 90, f"t{i}", None, BLUE_L, BLUE)
    s.text(280, 108, "[B, T, d]", size=14, weight="700", fill=BLUE)
    s.multi(60, 240, ["每行是一个 Token 的 d 维向量；", "B 与 T 只决定“有多少行”，", "所有算子都在 d 维上作用。"], size=12)

    # 2) 拆头
    s.arrow(330, 165, 380, 165)
    for h in range(4):
        block(400, 108 + h * 26, 150, 20, f"head {h}: d_h", None, ORANGE_L, ORANGE)
    s.text(475, 92, "[B, H, T, d_h]", size=14, weight="700", fill=ORANGE, anchor="middle")
    s.text(475, 240, "d = H · d_h；GQA 只有 n_kv 组 K/V", size=12, fill=MUTED, anchor="middle")

    # 3) 分数矩阵
    s.arrow(580, 165, 630, 165)
    for r in range(4):
        for c in range(4):
            fill = "#feebc8" if c <= r else "#f7fafc"
            s.rect(650 + c * 26, 110 + r * 26, 26, 26, fill=fill, stroke="#e2e8f0", rx=2, sw=0.8)
    s.text(702, 92, "[B, H, T, T]", size=14, weight="700", fill=YELLOW, anchor="middle")
    s.text(702, 240, "下面三角可见（因果掩码）", size=12, fill=MUTED, anchor="middle")

    # 4) KV cache
    s.rect(650, 330, 230, 34, fill=GREEN_L, stroke=GREEN, rx=6)
    s.text(765, 353, "K cache  [B, n_kv, T_past, d_h]", size=12, anchor="middle", fill=GREEN, weight="600")
    s.rect(650, 372, 230, 34, fill=GREEN_L, stroke=GREEN, rx=6)
    s.text(765, 395, "V cache  [B, n_kv, T_past, d_h]", size=12, anchor="middle", fill=GREEN, weight="600")
    s.text(765, 430, "decode 每步只追加 1 个位置", size=12, fill=MUTED, anchor="middle")

    s.rect(60, 320, 500, 210, fill=PANEL, stroke=LINE)
    s.text(84, 352, "三个最容易写错的形状", size=14, weight="700")
    s.multi(84, 384, [
        "1. GQA 的 K/V 头数是 n_kv，不是 n_heads；repeat_kv 才把它‘借’给 Q 头。",
        "2. RoPE 作用在最后一维 d_h 上，不是整个 d；按二维对切片旋转。",
        "3. KV Cache 的 T 是「已生成长度」，每步只写 1 行，不要每步重算全量。",
        "",
        "记住：形状对了，99% 的张量 bug 当场暴露；",
        "      剩下 1% 是转置/步长写错，用 tensor_strides.py 验证。",
    ], size=12, lh=26)

    return s.save(FIG / "03-tensor-shapes.svg")


# ================================================================ 4. 分页 KV
def fig_kv_paging() -> Path:
    s = SVG(980, 640)
    title(s, "PagedAttention：逻辑序列 → block_table → 物理块池",
          "分配单位是块不是 Token；共享块靠 ref_cnt，写入前必须 COW")

    # 逻辑 token
    s.text(40, 118, "逻辑 Token（请求 A）", size=13, weight="700", fill=INK)
    for i in range(12):
        s.rect(40 + i * 54, 132, 50, 34, fill=BLUE_L, stroke=BLUE, rx=5)
        s.text(65 + i * 54, 154, f"t{i}", size=11, anchor="middle", fill=BLUE)
    s.line(40, 186, 40 + 12 * 54 - 4, 186, color=LINE, sw=1, dash="4 4")
    s.text(40, 208, "block_size = 4 → 3 个逻辑块", size=12, fill=MUTED)

    # block table
    s.text(40, 258, "block_table（每个请求一份，很小）", size=13, weight="700")
    for i, phys in enumerate([6, 2, 5]):
        s.rect(40 + i * 150, 274, 130, 52, fill=YELLOW_L, stroke=YELLOW, rx=8)
        s.text(105 + i * 150, 296, f"逻辑块 {i}", size=11, anchor="middle", fill=MUTED)
        s.text(105 + i * 150, 316, f"→ 物理块 {phys}", size=13, anchor="middle", fill=YELLOW, weight="700")
        s.arrow(40 + i * 150 + 65, 326, 40 + i * 150 + 65, 362, color=YELLOW)

    # 物理池
    s.text(40, 392, "物理块池（全局共享；编号可以乱序）", size=13, weight="700")
    pool_x, pool_y = 40, 410
    for b in range(8):
        used = b in (6, 2, 5)
        fill, stroke = (GREEN_L, GREEN) if used else (PANEL, LINE)
        s.rect(pool_x + b * 112, pool_y, 100, 92, fill=fill, stroke=stroke, rx=8)
        s.text(pool_x + b * 112 + 50, pool_y + 26, f"块 {b}", size=12, anchor="middle", weight="600")
        s.text(pool_x + b * 112 + 50, pool_y + 48, "ref=1" if used else "ref=0",
               size=11, anchor="middle", fill=MUTED)
        s.text(pool_x + b * 112 + 50, pool_y + 70, "4 个 slot" if used else "空闲",
               size=11, anchor="middle", fill=GREEN if used else MUTED)

    # 前缀共享与 COW
    s.rect(40, 528, 440, 86, fill=PURPLE_L, stroke=PURPLE)
    s.text(60, 556, "前缀共享：请求 B 命中块 6", size=13, weight="700", fill=PURPLE)
    s.multi(60, 580, ["ref_cnt(6): 1 → 2，不复制 KV 数据。", "B 要写块 6 时触发 COW：复制到新块再改。"], size=12, lh=20)

    s.rect(510, 528, 430, 86, fill=ORANGE_L, stroke=ORANGE)
    s.text(530, 556, "碎片对比（4 条序列 / block=16）", size=13, weight="700", fill=ORANGE)
    s.text(530, 582, "连续预留利用率 ≈ 32%，分页利用率 ≈ 99%", size=12, fill=INK)
    s.text(530, 602, "代价：多一次查表，phys = table[t//B]·B + t%B", size=12, fill=MUTED)

    return s.save(FIG / "04-kv-cache-paging.svg")


# ================================================================ 5. 显存阶梯
def fig_memory_ladder() -> Path:
    plt = setup_matplotlib()
    rows = []
    for spec in (QWEN3_06B, QWEN3_8B, B70):
        n = spec.n_params
        rows.append((spec.name, {
            "权重 bf16": n * 2 / GB,
            "权重 int4": n * 0.515625 / GB,
            "KV @8K": kv_bytes_per_token(spec, 2.0) * 8192 / GB,
            "训练静态 16B/参数": n * 16 / GB,
            "训练峰值(B=1,T=2048)": n * 16 / GB + 1 * 2048 * spec.n_layers * 34 * spec.d / GB,
        }))

    labels = list(rows[0][1].keys())
    colors = [BLUE, GREEN, ORANGE, PURPLE, RED]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    y = np.arange(len(labels))
    width = 0.26
    for i, (name, vals) in enumerate(rows):
        off = (i - 1) * width
        bars = ax.barh(y + off, [vals[k] for k in labels], height=width,
                       color=colors[i], label=name, alpha=0.9)
        for b, k in zip(bars, labels):
            v = vals[k]
            ax.text(v * 1.12, b.get_y() + b.get_height() / 2,
                    f"{v:.2f}" if v < 100 else f"{v:.0f}", va="center", fontsize=8.5, color=MUTED)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("GB（十进制，log 轴）")
    ax.set_title("显存阶梯：权重 / 量化 / KV / 训练静态 / 训练峰值", fontsize=14, loc="left", pad=30)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.005))
    ax.axvline(24, color=RED, ls="--", lw=1)
    ax.text(24, len(labels) - 0.35, " 24 GB 卡", color=RED, fontsize=9, va="bottom")
    ax.axvline(80, color=ORANGE, ls="--", lw=1)
    ax.text(80, len(labels) - 0.35, " 80 GB 卡", color=ORANGE, fontsize=9, va="bottom")
    fig.tight_layout()
    return save_png(fig, FIG / "05-memory-ladder.png")


# ================================================================ 6. KV 增长
def fig_kv_growth() -> Path:
    plt = setup_matplotlib()
    ctx = np.array([1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 64_000, 128_000])
    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    for n_kv, color, name in ((32, BLUE, "MHA（32 组）"), (8, GREEN, "GQA（8 组，主流）"), (1, ORANGE, "MQA（1 组）")):
        spec = replace(QWEN3_8B, n_kv_heads=n_kv)
        per = kv_bytes_per_token(spec, 2.0)
        ax.plot(ctx, per * ctx / GB, marker="o", ms=4, lw=2.2, color=color, label=name)
        ax.text(ctx[-1] * 1.04, per * ctx[-1] / GB, f"{per * 128000 / GB:.1f} GB",
                color=color, fontsize=9, va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("上下文长度 T（Token，batch=1，bf16）")
    ax.set_ylabel("单请求 KV 显存（GB，log）")
    ax.set_title("KV Cache 随上下文线性增长：GQA 把系数压到 1/4", fontsize=13.5, loc="left")
    ax.legend(frameon=False)
    ax.grid(True, which="both", alpha=0.35)
    fig.tight_layout()
    return save_png(fig, FIG / "06-kv-growth.png")


# ================================================================ 7. Roofline
def fig_roofline() -> Path:
    plt = setup_matplotlib()
    from shared.ledger_core import HBM_BW_GBS, PEAK_TFLOPS, i_star
    from llm.scratch.inference_ledger import decode_budget, prefill_budget

    peak, bw = PEAK_TFLOPS["rtx5090"], HBM_BW_GBS["rtx5090"]
    ai = np.logspace(0, 4, 300)
    roof = np.minimum(peak, bw * ai / 1e12)
    fig, ax = plt.subplots(figsize=(9.4, 5.6))
    ax.plot(ai, roof, color=BLUE, lw=2.4, label="Roofline（RTX 5090，bf16）")

    points = [
        ("prefill T=2048", prefill_budget(QWEN3_8B, 2048, 1), ORANGE),
        ("prefill T=8192", prefill_budget(QWEN3_8B, 8192, 1), RED),
        ("decode B=1", decode_budget(QWEN3_8B, 1, 2048), GREEN),
        ("decode B=32", decode_budget(QWEN3_8B, 32, 2048), PURPLE),
    ]
    for i, (name, p, color) in enumerate(points):
        achieved = p["flops"] / p["t"] / 1e12
        ax.scatter([p["ai"]], [achieved], s=70, color=color, zorder=5)
        # 最右侧的点向左标注，避免文字被画布裁掉
        right_edge = i == len(points) - 1
        ax.annotate(f"{name}\nAI={p['ai']:.1f} · {p['bound']}受限",
                    (p["ai"], achieved), textcoords="offset points",
                    xytext=(-8, 10) if right_edge else (8, 10),
                    ha="right" if right_edge else "left",
                    fontsize=8.5, color=color)

    star = i_star("rtx5090")
    ax.axvline(star, color=MUTED, ls="--", lw=1.2)
    ax.text(star * 1.05, 25, f"I* = P/β = {star:.0f} FLOP/B", color=MUTED, fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("算术强度 AI（FLOP / Byte）")
    ax.set_ylabel("等效算力（TFLOPS）")
    ax.set_title("三本账的交汇点：同一个模型，prefill 偏算力、decode 偏带宽", fontsize=13, loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.set_xlim(1, 1.2e4)
    ax.set_ylim(1, 300)
    fig.tight_layout()
    return save_png(fig, FIG / "07-roofline.png")


# ================================================================ 8. prefill/decode 与 PD
def fig_prefill_decode() -> Path:
    s = SVG(980, 560)
    title(s, "推理服务化：prefill 与 decode 是两种不同的工作点",
          "prefill 一次并行处理整段 prompt（算力受限）；decode 每步只出 1 个 Token（带宽受限）")

    s.rect(40, 100, 420, 200, fill=ORANGE_L, stroke=ORANGE)
    s.text(60, 132, "Prefill（预填充）", size=16, weight="700", fill=ORANGE)
    s.multi(60, 164, ["• 一次性把 prompt 的 T 个 Token 全部前向", "• 矩阵乘规模大，AI 高 → 算力受限",
                      "• 产出首个 Token，决定 TTFT", "• FLOPs ≈ 2ΨT + 4LdT²"], size=12.5, lh=24)
    for i in range(6):
        s.rect(80 + i * 60, 250, 52, 14, fill=ORANGE, stroke=ORANGE, rx=3, opacity=0.75)
    s.text(80, 288, "所有 Token 并行", size=11, fill=MUTED)

    s.rect(520, 100, 420, 200, fill=GREEN_L, stroke=GREEN)
    s.text(540, 132, "Decode（逐 Token）", size=16, weight="700", fill=GREEN)
    s.multi(540, 164, ["• 每步只处理 1 个新 Token，但读完整历史 KV", "• 权重每步读一遍 → 带宽受限",
                       "• 决定 TPOT（每 Token 延迟）", "• 字节 ≈ Ψ·w + KV(ctx)"], size=12.5, lh=24)
    for i in range(6):
        s.rect(560 + i * 60, 250, 40, 14, fill=GREEN, stroke=GREEN, rx=3, opacity=0.35 + i * 0.1)
    s.text(560, 288, "一次一个，依赖前一步", size=11, fill=MUTED)

    s.arrow(460, 200, 520, 200)
    s.text(490, 190, "KV Cache", size=11, fill=MUTED, anchor="middle")

    # PD 分离
    s.rect(40, 350, 900, 170, fill=PANEL, stroke=LINE)
    s.text(60, 382, "PD 分离（Prefill/Decode Disaggregation）", size=15, weight="700")
    s.box(80, 404, 210, 76, "Prefill 池", ["大 batch、短时高算力", "优化 TTFT"], fill=ORANGE_L, stroke=ORANGE)
    s.box(380, 404, 210, 76, "KV 传输", ["RDMA / NVLink", "只传 KV，不传权重"], fill=YELLOW_L, stroke=YELLOW)
    s.box(680, 404, 210, 76, "Decode 池", ["长驻、低算力", "优化 TPOT"], fill=GREEN_L, stroke=GREEN)
    s.arrow(290, 442, 380, 442)
    s.arrow(590, 442, 680, 442)
    s.text(510, 506, "收益来自两段各自挑到合适的工作点；KV 传输与调度是新增成本。", size=12, fill=MUTED, anchor="middle")

    return s.save(FIG / "08-prefill-decode.svg")


# ================================================================ 9. 分页碎片
def fig_fragmentation() -> Path:
    plt = setup_matplotlib()
    from llm.scratch.paged_kv_sim import fragmentation_compare

    workloads = {
        "短请求为主": [64, 96, 128, 160, 200, 256, 300, 384],
        "长短混合": [100, 400, 900, 3800],
        "长上下文为主": [3200, 3600, 3800, 4000],
    }
    names, cont, paged = [], [], []
    for name, lengths in workloads.items():
        st = fragmentation_compare(lengths, block_size=16, max_len=4096)
        names.append(name)
        cont.append(st["cont_util"] * 100)
        paged.append(st["paged_util"] * 100)

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.bar(x - 0.19, cont, 0.38, color=RED, label="连续预留（按 max_len 占坑）")
    ax.bar(x + 0.19, paged, 0.38, color=GREEN, label="分页（按块分配）")
    for xi, a, b in zip(x, cont, paged):
        ax.text(xi - 0.19, a + 2, f"{a:.1f}%", ha="center", fontsize=9, color=RED)
        ax.text(xi + 0.19, b + 2, f"{b:.1f}%", ha="center", fontsize=9, color=GREEN)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 112)
    ax.set_ylabel("KV 显存利用率（%）")
    ax.set_title("分页把 KV 利用率从 30% 量级拉回 95% 以上", fontsize=13, loc="left")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return save_png(fig, FIG / "09-paged-fragmentation.png")


# ================================================================ 10. 训练显存 vs batch
def fig_train_memory() -> Path:
    plt = setup_matplotlib()
    from llm.scratch.optimization_ledger import Plan, memory

    batches = np.array([1, 2, 4, 8, 16, 32])
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    for spec, color in ((QWEN3_06B, BLUE), (QWEN3_8B, ORANGE)):
        for ckpt, ls in ((False, "-"), (True, "--")):
            vals = [memory(Plan(spec=spec, micro_batch=int(b), seq_len=2048,
                                flash=True, ckpt=ckpt))["total"] for b in batches]
            ax.plot(batches, vals, ls, marker="o", ms=4, color=color,
                    label=f"{spec.name} · {'重算激活' if ckpt else '全存激活'}")
    ax.axhline(24, color=RED, ls=":", lw=1.5)
    ax.text(1.03, 24 * 1.06, "24 GB", color=RED, fontsize=9)
    ax.axhline(80, color=GREEN, ls=":", lw=1.5)
    ax.text(1.03, 80 * 1.06, "80 GB", color=GREEN, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("micro-batch（seq_len=2048, FlashAttention）")
    ax.set_ylabel("单卡训练峰值显存（GB，log）")
    ax.set_title("训练显存 = 静态地板 + 随 batch 线性增长的激活", fontsize=13, loc="left")
    ax.legend(frameon=False, ncol=2, fontsize=9)
    fig.tight_layout()
    return save_png(fig, FIG / "10-training-memory-vs-batch.png")


# ================================================================ RLHF 数据流
def _flow(name: str, heading: str, sub: str, stages, notes, formula) -> Path:
    s = SVG(1000, 560)
    title(s, heading, sub)
    n = len(stages)
    gap = 16
    w = (900 - gap * (n - 1)) / n
    y = 130
    for i, (head, body, color) in enumerate(stages):
        x = 50 + i * (w + gap)
        s.rect(x, y, w, 150, fill=color[0], stroke=color[1], rx=10)
        s.text(x + w / 2, y + 30, head, size=13.5, anchor="middle", weight="700", fill=color[1])
        s.multi(x + 12, y + 58, body, size=11, fill=MUTED, anchor="start", lh=19)
        if i < n - 1:
            s.arrow(x + w + 2, y + 75, x + w + gap - 2, y + 75)
    s.rect(50, 318, 900, 92, fill=PANEL, stroke=LINE)
    s.multi(68, 346, notes, size=12, lh=22)
    s.rect(50, 432, 900, 88, fill="#ffffff", stroke=LINE)
    s.text(68, 458, "目标函数", size=12, weight="700", fill=MUTED)
    s.multi(68, 482, formula, size=12.5, lh=22, fill=INK)
    return s.save(FIG / f"{name}.svg")


def fig_rlhf() -> list[Path]:
    out: list[Path] = []
    out.append(_flow(
        "11-sft-dataflow", "RLHF 第 1 环：SFT（指令微调）",
        "输入是“指令 + 回答”，只对回答部分计损失，把基座变成会听话的模型",
        [("指令数据", ["prompt + response", "对话模板拼成一条序列"], (BLUE_L, BLUE)),
         ("Token 化", ["input_ids / labels", "prompt 段 label = -100"], (BLUE_L, BLUE)),
         ("前向", ["逐位置 logits", "只保留回答段"], (ORANGE_L, ORANGE)),
         ("交叉熵", ["-Σ log p(y_t | y_<t)", "mask 掉 prompt"], (ORANGE_L, ORANGE)),
         ("SFT 模型", ["得到 π_SFT", "后续 RM / PPO 的起点"], (GREEN_L, GREEN))],
        ["要点：loss mask 决定“学谁的分布”；prompt 段不算损失，否则模型会去背题面。",
         "最小实现：rlhf/numpy/01_sft.py（字符级 tiny LM + 指令掩码，真实跑一个 epoch）。"],
        ["L_SFT(θ) = − Σ_t  m_t · log π_θ(y_t | x, y_<t)      m_t = 1 当且仅当 t 属于回答段"],
    ))
    out.append(_flow(
        "12-rm-dataflow", "RLHF 第 2 环：奖励建模（RM）",
        "同一 prompt 的两个回答做比较，学一个打分函数；Bradley-Terry 把偏好变成概率",
        [("偏好数据", ["(x, y_w, y_l)", "w = 人类更喜欢的回答"], (BLUE_L, BLUE)),
         ("两条前向", ["π_SFT 冻结", "各自取回答段 logp"], (BLUE_L, BLUE)),
         ("奖励头", ["r_φ(x, y) = 标量", "常用 last-token 隐状态"], (ORANGE_L, ORANGE)),
         ("成对损失", ["−log σ(r_w − r_l)", "只有差值有意义"], (ORANGE_L, ORANGE)),
         ("奖励模型", ["给 PPO 提供 r", "也可用于拒绝采样"], (GREEN_L, GREEN))],
        ["要点：奖励只在“同一 prompt 的两个回答之间”可比；绝对分值没有校准意义。",
         "最小实现：rlhf/numpy/02_reward_model.py（玩具偏好数据，验证排序准确率 > 90%）。"],
        ["L_RM(φ) = − E_(x,y_w,y_l) [ log σ( r_φ(x,y_w) − r_φ(x,y_l) ) ]"],
    ))
    out.append(_flow(
        "13-ppo-dataflow", "RLHF 第 3 环：PPO",
        "策略生成回答 → 奖励模型打分 → 优势估计 → 带裁剪的策略梯度；同时用 KL 拉住参考模型",
        [("Prompt 采样", ["π_old 生成回答", "记录旧 logp"], (BLUE_L, BLUE)),
         ("打分", ["RM 给 r", "可选形状/长度惩罚"], (BLUE_L, BLUE)),
         ("优势", ["GAE / 组内基线", "Â = r − V 或 r − mean"], (ORANGE_L, ORANGE)),
         ("裁剪更新", ["ratio = π/π_old", "clip(ratio, 1±ε)"], (ORANGE_L, ORANGE)),
         ("KL 约束", ["−β·KL(π‖π_ref)", "防止跑出语言模型"], (GREEN_L, GREEN))],
        ["要点：PPO 需要 4 个模型（策略、参考、奖励、价值），显存与工程复杂度最高。",
         "最小实现：rlhf/numpy/03_ppo.py（toy 序列任务，手写 GAE + clip + KL，能看到奖励上升）。"],
        ["L_PPO = − E[ min( ρ_t Â_t , clip(ρ_t, 1−ε, 1+ε) Â_t ) ] + β·KL(π_θ‖π_ref)"],
    ))
    out.append(_flow(
        "14-dpo-dataflow", "RLHF 第 4 环：DPO",
        "把“奖励 + PPO”解析地折叠成一个分类损失：不需要奖励模型，也不需要在线采样",
        [("偏好对", ["(x, y_w, y_l)", "与 RM 用同一批数据"], (BLUE_L, BLUE)),
         ("双模型 logp", ["当前 π_θ", "冻结 π_ref"], (BLUE_L, BLUE)),
         ("对数比", ["Δ = logπ/π_ref", "回答段求和"], (ORANGE_L, ORANGE)),
         ("成对 sigmoid", ["β·(Δ_w − Δ_l)", "β 控制偏离强度"], (ORANGE_L, ORANGE)),
         ("直接更新", ["一次前向即可", "无 RM、无 rollout"], (GREEN_L, GREEN))],
        ["要点：DPO 的隐含奖励 r = β log(π/π_ref) + β log Z(x)，成对相减时 Z 消去。",
         "最小实现：rlhf/numpy/04_dpo.py（有限回答空间 + 真实梯度核对，展示 Z 消去与损失下降）。"],
        ["L_DPO = − E[ log σ( β[ log(π_θ(y_w)/π_ref(y_w)) − log(π_θ(y_l)/π_ref(y_l)) ] ) ]"],
    ))
    out.append(_flow(
        "15-grpo-dataflow", "RLHF 第 5 环：GRPO / RLVR",
        "同一 prompt 采样一组回答，用可验证奖励打分，组内标准化当优势；不需要价值网络",
        [("Prompt x", ["同一问题", "采样 G 条回答"], (BLUE_L, BLUE)),
         ("G 条回答", ["温度采样", "记录旧 logp"], (BLUE_L, BLUE)),
         ("可验证奖励", ["答案对/错", "单元测试 / 正则"], (ORANGE_L, ORANGE)),
         ("组内标准化", ["Â_i = (r_i − mean)/std", "零和、方差为 1"], (ORANGE_L, ORANGE)),
         ("裁剪更新", ["PPO 式 ratio", "可选 KL 约束"], (GREEN_L, GREEN))],
        ["要点：GRPO 去掉的是 value 网络，不是 PPO 的裁剪；奖励全相同时 std=0，需跳过该组。",
         "最小实现：rlhf/numpy/grpo.py（算术题 exact-match 奖励，准确率从随机提升到 100%）。",
         "进阶实现：rlhf/torch_grpo/（bandit / char-LM / Qwen 三个 torch 版本，需自行安装依赖）。"],
        ["Â_i = (r_i − mean(r_1..G)) / (std(r_1..G) + ε)，其余与 PPO 裁剪目标相同"],
    ))
    return out


# ================================================================ 入口
def main() -> None:
    paths = [
        fig_transformer_block(),
        fig_rope(),
        fig_tensor_shapes(),
        fig_kv_paging(),
        fig_memory_ladder(),
        fig_kv_growth(),
        fig_roofline(),
        fig_prefill_decode(),
        fig_fragmentation(),
        fig_train_memory(),
    ]
    paths += fig_rlhf()
    for p in paths:
        print(f"generated {p.relative_to(ROOT)}  ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
