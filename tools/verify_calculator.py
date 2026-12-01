"""用 Node 执行计算器内的同一段 JavaScript，与独立 Python 实现逐项对照。

这不是「再写一遍公式看看像不像」：JS 侧是从 HTML 里原样抽出的 compute()，
Python 侧按公式卡独立实现，两边对 4 组输入的中间量做数值比较。

运行：
    python tools/verify_calculator.py
输出：
    shared/outputs/calculator-verification.txt
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "tools" / "memory_calculator.html"
OUT = ROOT / "shared" / "outputs" / "calculator-verification.txt"
GB = 1e9
WB = {"bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": 0.5 + 0.015625}


def py_compute(c: dict) -> dict:
    L, d = int(c["layers"]), int(c["d"])
    nh, nkv = int(c["heads"]), int(c["kvHeads"])
    dh, dff, V = int(c["headDim"]), int(c["dff"]), int(c["vocab"])
    T, B, gen = int(c["seq"]), int(c["batch"]), int(c["genTokens"])
    tp, pp, dp = max(1, int(c["tp"])), max(1, int(c["pp"])), max(1, int(c["dp"]))
    zero = int(c["zero"])
    wb = WB[c["precision"]]
    kvb = 1 if c["kvPrecision"] == "fp8" else 2
    tie = str(c["tie"]) == "1"
    train = c["mode"] == "train"

    attn = L * (d * dh * nh + 2 * d * dh * nkv + dh * nh * d)
    ffn = L * 3 * d * dff
    norm = 2 * L * d + d
    embed = V * d
    lm = 0 if tie else V * d
    N = attn + ffn + norm + embed + lm

    weights = N * wb / GB / tp / pp
    kv_per_token = 2 * L * nkv * dh * kvb
    kv_per_req = kv_per_token * T
    kv = 0.0 if train else kv_per_req * B / GB / tp

    if train:
        act = 34 * B * T * L * d * (2 / 2) / GB
        if str(c["ckpt"]) == "1":
            act *= 0.35
        logits = 2 * B * T * V * 2 / GB
        grads = N * 2 / GB / tp / pp / (dp if zero >= 2 else 1)
        opt = N * 8 / GB / tp / pp / (dp if zero >= 1 else 1)
        master = N * 4 / GB / tp / pp / (dp if zero >= 3 else 1)
    else:
        # 推理逐层执行，激活缓冲可复用：2 个 [B,T,d] 工作区，不乘 L
        act = 2 * B * T * d * 2 / GB
        logits = grads = opt = master = 0.0

    static = weights + grads + opt + master
    ws = (0.15 if train else 0.08) * (static + act + logits)
    total = static + act + logits + kv + ws
    capacity = float(c["vram"]) * 0.9
    fits = total <= capacity

    peak, bw, mfu = float(c["peak"]), float(c["bw"]), float(c["mfu"])
    flops_pre = 2 * N * T * B + 4 * L * d * T * T * B
    bytes_pre = N * wb + kv_per_token * T * B
    t_pre = max(flops_pre / (peak * 1e12 * mfu), bytes_pre / (bw * 1e9))
    ctx = T + max(0, gen - 1)
    flops_dec = 2 * N * B + 4 * L * d * ctx * B
    bytes_dec = N * wb + kv_per_token * ctx * B
    t_dec = max(flops_dec / (peak * 1e12 * mfu), bytes_dec / (bw * 1e9))
    mem_bound = bytes_dec / (bw * 1e9) > flops_dec / (peak * 1e12 * mfu)
    bottleneck = "显存" if not fits else ("带宽" if mem_bound else "算力")

    return {
        "params": N, "weights": weights, "kv": kv, "kvPerToken": kv_per_token,
        "act": act, "logits": logits, "staticMem": static, "total": total,
        "fits": fits, "tPrefill": t_pre, "tDecode": t_dec,
        "aiPrefill": flops_pre / bytes_pre, "aiDecode": flops_dec / bytes_dec,
        "iStar": peak * 1e12 / (bw * 1e9), "bottleneck": bottleneck,
    }


CASES = [
    ("Qwen3-8B / 推理 / bf16 / 32K 上下文", {
        "mode": "infer", "precision": "bf16", "kvPrecision": "bf16",
        "layers": 36, "d": 4096, "heads": 32, "kvHeads": 8, "headDim": 128,
        "dff": 12288, "vocab": 151936, "tie": "0", "seq": 32768, "batch": 1,
        "genTokens": 256, "tp": 1, "pp": 1, "dp": 1, "zero": 0, "ckpt": 0,
        "vram": 32, "peak": 209.5, "bw": 1792, "mfu": 0.35,
    }),
    ("Qwen3-8B / 推理 / fp8 权重 + fp8 KV / 32 并发", {
        "mode": "infer", "precision": "fp8", "kvPrecision": "fp8",
        "layers": 36, "d": 4096, "heads": 32, "kvHeads": 8, "headDim": 128,
        "dff": 12288, "vocab": 151936, "tie": "0", "seq": 8192, "batch": 32,
        "genTokens": 256, "tp": 1, "pp": 1, "dp": 1, "zero": 0, "ckpt": 0,
        "vram": 80, "peak": 989, "bw": 3350, "mfu": 0.35,
    }),
    ("70B / 训练 / TP8 + ZeRO-1 / A100", {
        "mode": "train", "precision": "bf16", "kvPrecision": "bf16",
        "layers": 80, "d": 8192, "heads": 64, "kvHeads": 8, "headDim": 128,
        "dff": 28672, "vocab": 128000, "tie": "0", "seq": 2048, "batch": 1,
        "genTokens": 0, "tp": 8, "pp": 1, "dp": 8, "zero": 1, "ckpt": 1,
        "vram": 80, "peak": 312, "bw": 2000, "mfu": 0.35,
    }),
    ("Qwen3-0.6B / 训练 / 4090 / 激活重算（开）", {
        "mode": "train", "precision": "bf16", "kvPrecision": "bf16",
        "layers": 28, "d": 1024, "heads": 16, "kvHeads": 8, "headDim": 128,
        "dff": 3072, "vocab": 151936, "tie": "1", "seq": 1024, "batch": 4,
        "genTokens": 0, "tp": 1, "pp": 1, "dp": 1, "zero": 0, "ckpt": 1,
        "vram": 24, "peak": 165, "bw": 1000, "mfu": 0.35,
    }),
    ("Qwen3-0.6B / 训练 / 4090 / 激活全存（关）", {
        "mode": "train", "precision": "bf16", "kvPrecision": "bf16",
        "layers": 28, "d": 1024, "heads": 16, "kvHeads": 8, "headDim": 128,
        "dff": 3072, "vocab": 151936, "tie": "1", "seq": 1024, "batch": 4,
        "genTokens": 0, "tp": 1, "pp": 1, "dp": 1, "zero": 0, "ckpt": 0,
        "vram": 24, "peak": 165, "bw": 1000, "mfu": 0.35,
    }),
    ("Qwen3-8B / 训练 / TP2 / A100 / 激活重算（开）", {
        "mode": "train", "precision": "bf16", "kvPrecision": "bf16",
        "layers": 36, "d": 4096, "heads": 32, "kvHeads": 8, "headDim": 128,
        "dff": 12288, "vocab": 151936, "tie": "0", "seq": 2048, "batch": 1,
        "genTokens": 0, "tp": 2, "pp": 1, "dp": 1, "zero": 0, "ckpt": 1,
        "vram": 80, "peak": 312, "bw": 2000, "mfu": 0.35,
    }),
    ("Qwen3-8B / 训练 / TP2 / A100 / 激活全存（关）", {
        "mode": "train", "precision": "bf16", "kvPrecision": "bf16",
        "layers": 36, "d": 4096, "heads": 32, "kvHeads": 8, "headDim": 128,
        "dff": 12288, "vocab": 151936, "tie": "0", "seq": 2048, "batch": 1,
        "genTokens": 0, "tp": 2, "pp": 1, "dp": 1, "zero": 0, "ckpt": 0,
        "vram": 80, "peak": 312, "bw": 2000, "mfu": 0.35,
    }),
]

FIELDS = ["params", "weights", "kv", "kvPerToken", "act", "logits", "staticMem",
          "total", "tPrefill", "tDecode", "aiPrefill", "aiDecode", "iStar"]


def extract_core() -> str:
    html = HTML.read_text(encoding="utf-8")
    m = re.search(r"/\* ===== CALC-CORE-BEGIN ===== \*/(.*?)/\* ===== CALC-CORE-END ===== \*/",
                  html, re.S)
    if not m:
        raise SystemExit("找不到计算器内核标记")
    return m.group(1)


def run_node(core_js: str, cfg: dict) -> dict:
    node = shutil.which("node")
    if not node:
        raise SystemExit("需要 node 来执行计算器里的 JavaScript")
    with tempfile.TemporaryDirectory() as td:
        js = Path(td) / "core.js"
        js.write_text(
            core_js + "\nconsole.log(JSON.stringify(compute(JSON.parse(process.argv[2]))));\n",
            encoding="utf-8",
        )
        out = subprocess.run([node, str(js), json.dumps(cfg)],
                             capture_output=True, text=True, encoding="utf-8")
        if out.returncode != 0:
            raise SystemExit(f"node 执行失败：{out.stderr}")
        return json.loads(out.stdout)


def rel(a, b) -> float:
    if isinstance(a, bool) or isinstance(b, bool):
        return 0.0 if a == b else 1.0
    return abs(a - b) / max(1e-12, abs(b))


def main() -> None:
    core = extract_core()
    lines, ok_all = [], True
    for name, cfg in CASES:
        js = run_node(core, cfg)
        py = py_compute(cfg)
        worst = max((rel(js[f], py[f]), f) for f in FIELDS)
        ok = worst[0] < 1e-9 and js["fits"] == py["fits"] and js["bottleneck"] == py["bottleneck"]
        ok_all &= ok
        lines.append(f"\n=== {name}")
        lines.append(f"{'字段':<14}{'JS 计算器':>18}{'Python 对照':>18}{'相对误差':>12}")
        for f in FIELDS:
            lines.append(f"{f:<14}{js[f]:>18.6f}{py[f]:>18.6f}{rel(js[f], py[f]):>12.2e}")
        lines.append(f"{'fits':<14}{str(js['fits']):>18}{str(py['fits']):>18}")
        lines.append(f"{'bottleneck':<14}{js['bottleneck']:>18}{py['bottleneck']:>18}")
        lines.append(f"判定：{'一致' if ok else '不一致'}（最大相对误差 {worst[0]:.2e} @ {worst[1]}）")
        print(f"{name}: {'PASS' if ok else 'FAIL'}  total={js['total']:.2f} GB  "
              f"bottleneck={js['bottleneck']}  max_rel={worst[0]:.2e}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    header = ("计算器验证记录\n"
              "JS 来源：tools/memory_calculator.html 内 CALC-CORE 区块（原样抽取）\n"
              "Python 对照：tools/verify_calculator.py 内独立实现\n"
              "判据：13 个数值字段相对误差 < 1e-9，且 fits / bottleneck 一致\n"
              f"用例：{len(CASES)} 组，含推理/训练两种模式与梯度检查点开/关\n")
    OUT.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n详情写入 {OUT.relative_to(ROOT)}")
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
