"""生成 README 首屏社交预览图 docs/figures/banner.png（1280x640）。

纯程序绘制、无外部素材、无随机量，重复运行结果一致：

    python shared/gen_banner.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

W, H = 1280, 640
DPI = 100
# 字号以 pt 计，本图 1pt = DPI/72 px；DejaVu Sans Mono 单字宽约 0.602 em
PX_PER_PT = DPI / 72
MONO_ADVANCE = 0.602
BG = "#0B1220"
PANEL = "#111C2E"
BORDER = "#22304A"
TITLE = "#F5F7FA"
MUTED = "#A9B4C4"
DIM = "#8FA3BD"

TAGS = [
    ("llm", "#38BDF8"),
    ("rl", "#34D399"),
    ("rlhf", "#A78BFA"),
    ("tools", "#FBBF24"),
]

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "banner.png"


def _mono_width(text, fontsize):
    return len(text) * fontsize * MONO_ADVANCE * PX_PER_PT


def _pill(ax, x, y, text, color, fontsize=20, pad=24, height=46):
    width = _mono_width(text, fontsize) + pad * 2
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0,rounding_size={height / 2}",
        linewidth=1.4,
        edgecolor=color,
        facecolor=color,
        alpha=0.14,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontfamily="DejaVu Sans Mono",
        color=color,
        zorder=4,
    )
    return width


def build() -> Path:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), W, H, facecolor=BG, edgecolor="none", zorder=0))

    # 右侧装饰光圈（固定坐标，不引入随机量）
    ax.add_patch(Circle((1110, 470), 168, facecolor="#38BDF8", alpha=0.07, zorder=1))
    ax.add_patch(Circle((1190, 215), 96, facecolor="#A78BFA", alpha=0.07, zorder=1))
    ax.add_patch(Circle((1010, 120), 52, facecolor="#34D399", alpha=0.08, zorder=1))

    # 标题
    ax.text(
        70,
        432,
        "llm-rl-from-scratch",
        fontsize=46,
        fontweight="bold",
        fontfamily="DejaVu Sans Mono",
        color=TITLE,
        va="baseline",
        zorder=4,
    )
    # 标题下划线：三段渐变色块
    for i, color in enumerate(("#38BDF8", "#34D399", "#A78BFA")):
        ax.add_patch(
            Rectangle(
                (70 + i * 46, 404),
                40,
                6,
                facecolor=color,
                edgecolor="none",
                zorder=4,
            )
        )

    # 副标题
    ax.text(
        70,
        356,
        "手写 LLM 各版本组件 + 从零实现 GRPO 对齐，全部可跑、可复现",
        fontsize=18,
        fontfamily="Microsoft YaHei",
        color=MUTED,
        va="baseline",
        zorder=4,
    )

    # 模块标签
    x = 70
    for text, color in TAGS:
        x += _pill(ax, x, 250, text, color) + 22

    # 运行命令面板
    panel = FancyBboxPatch(
        (70, 86),
        1140,
        78,
        boxstyle="round,pad=0,rounding_size=14",
        linewidth=1.2,
        edgecolor=BORDER,
        facecolor=PANEL,
        zorder=3,
    )
    ax.add_patch(panel)
    ax.text(
        100,
        125,
        "$",
        fontsize=17,
        fontfamily="DejaVu Sans Mono",
        color="#34D399",
        va="center",
        zorder=4,
    )
    cmd = "python shared/run_all.py"
    ax.text(
        124,
        125,
        cmd,
        fontsize=17,
        fontfamily="DejaVu Sans Mono",
        color="#E6EDF7",
        va="center",
        zorder=4,
    )
    ax.text(
        124 + _mono_width(cmd, 17) + 42,
        125,
        "# 35 个 numpy 示例 + 重画 15 张图 + 校验计算器",
        fontsize=15,
        fontfamily="Microsoft YaHei",
        color=DIM,
        va="center",
        zorder=4,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT,
        dpi=100,
        facecolor=BG,
        metadata={"Software": "shared/gen_banner.py"},
    )
    plt.close(fig)
    return OUT


if __name__ == "__main__":
    path = build()
    print(f"wrote {path}")
