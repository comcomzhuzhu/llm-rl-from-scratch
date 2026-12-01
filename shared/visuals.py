"""极简可视化工具：手写 SVG 图元 + matplotlib 中文字体设置。

只依赖标准库和 matplotlib；所有图都能在仓库内用一条命令重新生成。
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- 配色
INK = "#1a202c"
MUTED = "#4a5568"
LINE = "#cbd5e0"
BG = "#ffffff"
PANEL = "#f7fafc"
BLUE = "#2b6cb0"
BLUE_L = "#ebf4ff"
ORANGE = "#c05621"
ORANGE_L = "#fffaf0"
GREEN = "#2f855a"
GREEN_L = "#f0fff4"
PURPLE = "#6b46c1"
PURPLE_L = "#faf5ff"
RED = "#c53030"
RED_L = "#fff5f5"
YELLOW = "#b7791f"
YELLOW_L = "#fffff0"

FONT = ("-apple-system,BlinkMacSystemFont,'Segoe UI','Microsoft YaHei',"
        "'PingFang SC','Noto Sans CJK SC','Source Han Sans SC',sans-serif")


class SVG:
    """按顺序拼接图元的 SVG 画布。坐标单位就是像素。"""

    def __init__(self, width: int, height: int, bg: str = BG) -> None:
        self.w, self.h = width, height
        self.parts: list[str] = []
        self.bg = bg
        self._defs = (
            '<defs>'
            '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
            'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{MUTED}"/></marker>'
            '<marker id="arrow-b" viewBox="0 0 10 10" refX="9" refY="5" '
            'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{BLUE}"/></marker>'
            '</defs>'
        )

    # ---- 图元 ----------------------------------------------------
    def rect(self, x, y, w, h, fill=PANEL, stroke=LINE, rx=8, sw=1.2, dash=None, opacity=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"{d}/>'
        )
        return self

    def text(self, x, y, s, size=14, fill=INK, anchor="start", weight="400",
             family=FONT, opacity=1.0):
        s = (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}" font-family="{family}" '
            f'opacity="{opacity}">{s}</text>'
        )
        return self

    def multi(self, x, y, lines, size=13, fill=MUTED, anchor="start", lh=None, **kw):
        lh = lh or size + 6
        for i, line in enumerate(lines):
            self.text(x, y + i * lh, line, size=size, fill=fill, anchor=anchor, **kw)
        return self

    def line(self, x1, y1, x2, y2, color=MUTED, sw=1.6, dash=None, marker=False):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = ' marker-end="url(#arrow)"' if marker else ""
        self.parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="{sw}"{d}{m}/>'
        )
        return self

    def arrow(self, x1, y1, x2, y2, color=MUTED, sw=1.8, dash=None, marker="arrow"):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="{sw}"{d} marker-end="url(#{marker})"/>'
        )
        return self

    def circle(self, cx, cy, r, fill=PANEL, stroke=LINE, sw=1.4):
        self.parts.append(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}"/>'
        )
        return self

    def path(self, d, fill="none", stroke=BLUE, sw=2, dash=None):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>'
        )
        return self

    def box(self, x, y, w, h, title, sub=None, fill=PANEL, stroke=LINE,
            tfill=INK, size=14, sub_size=12, sub_fill=MUTED, rx=10):
        """带标题（可带多行副标题）的圆角框。"""
        self.rect(x, y, w, h, fill=fill, stroke=stroke, rx=rx)
        if sub:
            n = len(sub) if isinstance(sub, (list, tuple)) else 1
            lines = sub if isinstance(sub, (list, tuple)) else [sub]
            block = size + 4 + n * (sub_size + 5)
            top = y + (h - block) / 2 + size
            self.text(x + w / 2, top, title, size=size, fill=tfill,
                      anchor="middle", weight="600")
            self.multi(x + w / 2, top + size + 2, lines, size=sub_size,
                       fill=sub_fill, anchor="middle", lh=sub_size + 5)
        else:
            self.text(x + w / 2, y + h / 2 + size * 0.35, title, size=size,
                      fill=tfill, anchor="middle", weight="600")
        return self

    def tag(self, x, y, s, fill=BLUE_L, stroke=BLUE, color=BLUE, size=12, pad=8):
        w = len(s) * 7.2 + pad * 2
        self.rect(x, y, w, 24, fill=fill, stroke=stroke, rx=12, sw=1)
        self.text(x + w / 2, y + 16, s, size=size, fill=color, anchor="middle", weight="600")
        return w

    # ---- 输出 ----------------------------------------------------
    def save(self, path: str | os.PathLike) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        body = "\n".join(self.parts)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" role="img">\n'
            f'{self._defs}\n'
            f'<rect width="{self.w}" height="{self.h}" fill="{self.bg}"/>\n'
            f'{body}\n</svg>\n'
        )
        p.write_text(svg, encoding="utf-8")
        return p


def setup_matplotlib():
    """统一 matplotlib 的中文字体与留白；返回 pyplot。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "PingFang SC",
                            "Noto Sans CJK SC", "DejaVu Sans"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#718096",
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
    })
    return plt


def save_png(fig, path: str | os.PathLike) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, facecolor="white")
    return p
