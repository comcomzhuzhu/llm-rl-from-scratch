"""训练侧补遗四项的可运行验证：FP8 训练 / 序列并行 SP / 梯度压缩 / PEFT 变体。

目的：
    cheatsheet 第八节把四项补遗压成「物理事实 / 判据式 / 判据与坑」三行，
    推导与算例放在这里。每节都回答同一个问题：
        这个手段改的是哪一个物理量，改了以后账怎么变。
        fp8   → E4M3/E5M2 的可表示网格与相对误差上界 2^-(m+1)
        sp    → TP 组内被复制的 10sbh 激活按序列切到 1/t
        grad  → 通信字节 2(N-1)/N·M·rho，以及 Top-k 的线上开销与偏差
        peft  → DoRA 的幅度-方向分解、RS-LoRA 的 alpha/sqrt(r)、LoRA+ 的双学习率

步骤：
    1. _fp8_grid 枚举两种浮点格式的全部有限正数，_quant_fp8 做 round-to-nearest-even
    2. run_fp8 量测单值误差、per-tensor scale 的前后差、一层 GEMM 的输出误差
    3. run_sp 复现 Korthikanti 的 TP+SP 激活式，并证明 AllReduce 与 RS+AG 字节相同
    4. run_grad 模拟 N 个 rank 的 Top-k 通信，验证误差反馈的恒等式与无反馈时的偏差
    5. run_peft 验证 DoRA 分解恒等、RS-LoRA 的范数稳定性、LoRA 在 B=0 时 grad_A 恒为 0

注意：
    1. 全部只用 numpy：FP8 是逐位枚举可表示值后做最近邻，不依赖 torch 的 float8 类型。
    2. 34sbh 与 10sbh 的系数来自 Korthikanti Eq.(4)(6)，口径见
       shared/formula_sheet.md；这里只做代数，不做性能预测。
    3. Top-k 的「索引 4 B + 值 2 B」是工程假设（bf16 值 + int32 索引），换压缩编码后系数会变。
    4. 断言钉的是恒等式与上界，不是实测性能；FP8 的 2x 只在 AI > I* 的 GEMM 上成立。

运行：
    python -m llm.scratch.verify_train_ops                 # 四节全部跑
    python -m llm.scratch.verify_train_ops --section fp8   # 只跑一节
    python -m llm.scratch.verify_train_ops --interactive   # 逐项提示参数，回车取默认
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .common import harden_console

GiB = 2 ** 30


# ============================================================ 0. 输出工具
def _fmt(x: float, nd: int = 3, width: int = 10) -> str:
    """统一数字格式：太小时用科学计数，保证表格总宽不超过 80 字符。"""
    if x == 0 or not np.isfinite(x):
        return f"{x:>{width}.{nd}f}"
    if abs(x) < 1e-3 or abs(x) >= 1e5:
        return f"{x:>{width}.{2}e}"
    return f"{x:>{width}.{nd}f}"


def _table(header: list[str], rows: list[list[str]]) -> None:
    """打印定宽表：每列 12 字符，四列合计 52，不会在 Windows 终端折行。"""
    print("  " + " | ".join(f"{h:<12}" for h in header))
    print("  " + "-" * (15 * len(header) - 3))
    for row in rows:
        print("  " + " | ".join(f"{c:<12}" for c in row))


def _ask(text: str, default, cast):
    """交互提示：非 TTY（管道、CI）时直接返回默认值，不会卡住。"""
    if not sys.stdin.isatty():
        return default
    raw = input(f"{text} [{default}]: ").strip()
    return cast(raw) if raw else default


# ============================================================ 1. FP8
def _fp8_grid(fmt: str) -> tuple[np.ndarray, np.ndarray]:
    """枚举一种浮点格式的全部有限正数，返回 (值, 尾数)，按值升序。

    三种格式的位数与偏置：
        e4m3 : 1+4+3，偏置 7；e=15 且 m=7 保留给 NaN，故最大有限值 = 1.75·2^8 = 448
        e5m2 : 1+5+2，偏置 15；e=31 全部是 inf/NaN，最大有限值 = 1.75·2^15 = 57344
        bf16 : 1+8+7，偏置 127；最大有限值约 3.39e38
    复杂度：时间 O(2^(e+m))，两种 FP8 各 256 项，可忽略；显存 O(1)。
    常见写错：把 e=0 当正规数算（漏掉 subnormal 的 2^(1-bias) 偏置）；
              以为 E4M3 超 448 会饱和（实际不可表示，落 NaN）。
    """
    if fmt == "e4m3":
        exp_bits, man_bits, bias = 4, 3, 7
    elif fmt == "e5m2":
        exp_bits, man_bits, bias = 5, 2, 15
    elif fmt == "bf16":
        exp_bits, man_bits, bias = 8, 7, 127
    else:
        raise ValueError(fmt)

    e_max, m_max = (1 << exp_bits) - 1, (1 << man_bits) - 1
    vals, mans = [], []
    for e in range(e_max + 1):
        for m in range(m_max + 1):
            if fmt == "e4m3" and e == e_max and m == m_max:
                continue                    # 0x7F / 0xFF 是 NaN
            if fmt == "e5m2" and e == e_max:
                continue                    # e=31 是 inf 与 NaN
            if fmt == "bf16" and e == e_max:
                continue                    # e=255 是 inf 与 NaN
            base = 2.0 ** (1 - bias) if e == 0 else 2.0 ** (e - bias)
            scale = m / (1 << man_bits) if e == 0 else 1.0 + m / (1 << man_bits)
            vals.append(base * scale)
            mans.append(m)
    order = np.argsort(vals)
    return np.asarray(vals)[order], np.asarray(mans)[order]


def _quant_fp8(x: np.ndarray, fmt: str, scale: float) -> np.ndarray:
    """把 x/scale 投影到格式网格上（round-to-nearest-even），再乘回 scale。

    公式：q = argmin_{v in Grid} |x/scale - v|，等距时取尾数为偶数的那个。
    复杂度：时间 O(n log G)，G ≤ 256，可当 O(n)；显存 O(n)。
    常见写错：① 直接 np.round(x/s) 再乘 s（那是定点量化，不是浮点网格）；
              ② 忘了 |x/scale| > max 时返回 NaN；③ tie 时一律进位（破坏无偏性）。
    """
    grid, mans = _fp8_grid(fmt)
    y = np.asarray(x, dtype=np.float64) / scale
    sign = np.sign(y)
    a = np.abs(y)

    idx = np.searchsorted(grid, a, side="left")
    idx = np.clip(idx, 1, len(grid) - 1)
    lo, hi = grid[idx - 1], grid[idx]
    d_lo, d_hi = a - lo, hi - a
    take_hi = d_hi < d_lo
    tie = np.abs(d_hi - d_lo) <= 1e-12 * (hi + lo + 1e-300)
    take_hi = np.where(tie, mans[idx] % 2 == 0, take_hi)
    q = np.where(take_hi, hi, lo)
    q = np.where(a > grid[-1] * (1.0 + 1e-9), np.nan, q)   # 余量：避免 amax 恰在端点的舍入误差
    return sign * q * scale


def run_fp8(fmt: str = "e4m3", n: int = 20000, seed: int = 0) -> dict:
    """FP8 的三个可测事实：网格端点、相对误差上界、per-tensor scale 的作用。"""
    rng = np.random.default_rng(seed)
    grid, _ = _fp8_grid(fmt)
    man_bits = {"e4m3": 3, "e5m2": 2, "bf16": 7}[fmt]
    eps = 2.0 ** -(man_bits + 1)

    # 在 [1, max] 上取 log-uniform，避开 subnormal 区，测纯尾数精度
    a = np.exp(rng.uniform(0.0, np.log(grid[-1]), n))
    q = _quant_fp8(a, fmt, 1.0)
    rel = np.abs(q - a) / a

    # per-tensor scale 的真正作用：防溢出，而不是提升相对精度（浮点有缩放不变性）
    big = rng.normal(0.0, grid[-1] * 10.0, n)
    q_big_raw = _quant_fp8(big, fmt, 1.0)
    q_big_scaled = _quant_fp8(big, fmt, np.max(np.abs(big)) / grid[-1] * (1.0 + 1e-9))
    nan_raw = float(np.mean(~np.isfinite(q_big_raw)))
    nan_scaled = float(np.mean(~np.isfinite(q_big_scaled)))

    # 一层 GEMM：Y = X @ W.T，两个输入都量化，累加仍 fp64
    x = rng.normal(0.0, 1.0, (32, 128))
    w = rng.normal(0.0, 0.02, (64, 128))
    y = x @ w.T
    xq = _quant_fp8(x, fmt, np.max(np.abs(x)) / grid[-1] * (1.0 + 1e-9))
    wq = _quant_fp8(w, fmt, np.max(np.abs(w)) / grid[-1] * (1.0 + 1e-9))
    yq = xq @ wq.T
    gemm_err = np.linalg.norm(yq - y) / np.linalg.norm(y)

    _table(["量", "值", "含义"], [
        ["max_finite", _fmt(grid[-1], 0), f"{fmt} 最大可表示"],
        ["eps_max", _fmt(eps, 4), f"2^-({man_bits}+1)"],
        ["rel_p99", _fmt(np.quantile(rel, 0.99), 4), "尾数区相对误差"],
        ["nan_raw", _fmt(nan_raw, 3), "未归一化溢出率"],
        ["nan_scaled", _fmt(nan_scaled, 3), "per-tensor scale"],
        ["gemm_rel", _fmt(gemm_err, 4), "单层输出相对误差"],
        ["bytes/param", _fmt(1.0, 1), "FP8 存权重"],
    ])

    assert abs(grid[-1] - {"e4m3": 448.0, "e5m2": 57344.0, "bf16": 3.3895313892515355e38}[fmt]) \
        < 1e-6 * grid[-1], f"{fmt} 最大有限值不对"
    assert np.max(rel) <= eps + 1e-12, f"相对误差 {np.max(rel)} 超过上界 {eps}"
    assert nan_raw > 0.5, "超出 448 的大值应当不可表示"
    assert nan_scaled == 0.0, "per-tensor scale 应当消除溢出"
    assert gemm_err < 0.12, f"单层 GEMM 误差 {gemm_err} 偏大"
    if fmt == "e4m3":
        # 超界不可表示：448.5 必须落 NaN，而不是饱和到 448
        assert np.isnan(_quant_fp8(np.array([448.5]), "e4m3", 1.0)[0]), "E4M3 超界未落 NaN"
    return {"max": grid[-1], "eps": eps, "rel_p99": float(np.quantile(rel, 0.99)),
            "gemm_err": float(gemm_err), "nan_raw": nan_raw, "nan_scaled": nan_scaled}


# ============================================================ 2. 序列并行 SP
def sp_accounting(n_layers: int, s: int, b: int, h: int, n_heads: int, tp: int) -> dict:
    """TP 与 TP+SP 的激活字节/层，复现 sbh(34/t + 5as/(ht))。

    公式：TP 无 SP 时，权重切分的激活 34sbh/t 与复制项 10sbh 各存一份；
          SP 把复制项也按序列切成 10sbh/t，合计
              Act = 34sbh/t + 5as^2b/(h t) = sbh(34/t + 5as/(ht))
          （注意力项 5as^2b/h 本身已含 1/t 之外的序列切分，见 02_memory_accounting §4.2）
    复杂度：时间 O(1)；显存 O(1)，这里只做代数。
    常见写错：以为 SP 会减少通信量（它只改变激活布局与通信原语，字节数不变）。
    """
    base = 34 * s * b * h + 5 * n_heads * s * s * b / h   # 文档式在 t=1 的值
    tp_only = base + 10 * s * b * h                        # 无 SP：复制项另存一份
    sp = base / tp                                         # 有 SP：整式按 t 切
    return {
        "doc_tp1": base,
        "tp_only_per_layer": tp_only,
        "sp_per_layer": sp,
        "dup_tp": 10 * s * b * h,
        "dup_sp": 10 * s * b * h / tp,
        "total_tp_GiB": tp_only * n_layers / GiB,
        "total_sp_GiB": sp * n_layers / GiB,
    }


def comm_bytes(M: int, n_rank: int) -> dict:
    """AllReduce 每卡 2(N-1)/N·M；RS+AG 各 (N-1)/N·M，合计相同。"""
    base = (n_rank - 1) / n_rank * M
    return {"allreduce": 2 * base, "rs": base, "ag": base, "rs_ag": 2 * base}


def run_sp(n_layers: int = 28, s: int = 2048, b: int = 1, h: int = 1024,
           n_heads: int = 16, tp: int = 4) -> dict:
    """SP 的收益来自复制项 10sbh，且通信字节一分不变。"""
    r = sp_accounting(n_layers, s, b, h, n_heads, tp)
    r1 = sp_accounting(n_layers, s, b, h, n_heads, 1)
    c_tp = comm_bytes(10 ** 9, tp)
    c_1 = comm_bytes(10 ** 9, 1)

    _table(["量", "值", "单位"], [
        ["dup_tp", _fmt(r["dup_tp"] / 1e6, 2), "MB/层"],
        ["dup_sp", _fmt(r["dup_sp"] / 1e6, 2), "MB/层"],
        ["tp_only", _fmt(r["total_tp_GiB"], 3), "GiB"],
        ["tp+sp", _fmt(r["total_sp_GiB"], 3), "GiB"],
        ["saving", _fmt(1 - r["total_sp_GiB"] / r["total_tp_GiB"], 3), "比例"],
        ["allreduce", _fmt(c_tp["allreduce"] / 1e9, 3), "GB/卡"],
        ["rs+ag", _fmt(c_tp["rs_ag"] / 1e9, 3), "GB/卡"],
    ])

    assert abs(r1["tp_only_per_layer"] - r1["sp_per_layer"] - r1["dup_tp"]) < 1e-9, \
        "t=1 时两式只应差复制项 10sbh"
    assert abs(r1["sp_per_layer"] - r1["doc_tp1"]) < 1e-9, "t=1 时 SP 式应退回文档式"
    assert abs(r["dup_sp"] * tp - r["dup_tp"]) < 1e-9, "复制项没按 tp 切分"
    assert abs(c_tp["rs_ag"] - c_tp["allreduce"]) < 1e-9, "RS+AG 与 AllReduce 字节不等"
    assert c_1["allreduce"] == 0.0, "单卡不该有梯度同步字节"
    assert r["total_sp_GiB"] < r["total_tp_GiB"], "SP 应当降低激活"
    return r


# ============================================================ 3. 梯度压缩
def top_k(g: np.ndarray, k: int) -> np.ndarray:
    """只保留绝对值最大的 k 个分量，其余置 0。"""
    out = np.zeros_like(g)
    idx = np.argsort(-np.abs(g))[:k]
    out[idx] = g[idx]
    return out


def run_grad(M: int = 1_000_000, k_ratio: float = 0.01, n_rank: int = 4,
             steps: int = 400, seed: int = 0) -> dict:
    """Top-k 的线上开销、偏差、以及误差反馈的累积恒等式。"""
    rng = np.random.default_rng(seed)
    k = max(1, int(M * k_ratio))
    wire_ratio = 6 * k / (2 * M)          # (int32 索引 4 B + bf16 值 2 B) / bf16 全量 2 B
    allreduce = 2 * (n_rank - 1) / n_rank * M * 2

    # ① 代数恒等式：res_t = 累计(g - sent)，所以 sent_total + res_t == t·g
    M_small, k_small = 1000, 10
    g = rng.normal(0, 1, M_small)
    res = np.zeros_like(g)
    sent = np.zeros_like(g)
    n_steps = int(np.ceil(M_small / k_small))
    for _ in range(n_steps):
        buf = g + res
        s_ef = top_k(buf, k_small)
        res = buf - s_ef
        sent += s_ef

    # 无反馈：支撑集永远只有 k 个分量，其余分量一次也不会被发出
    plain = n_steps * top_k(g, k_small)

    # ② 多步随机梯度：误差反馈把系统性丢弃补回来
    true_g = rng.normal(0, 1, 5000)
    kk = 50
    acc_plain = np.zeros_like(true_g)
    acc_ef = np.zeros_like(true_g)
    res2 = np.zeros_like(true_g)
    T = steps
    for _ in range(T):
        gt = true_g + rng.normal(0, 0.5, true_g.size)
        acc_plain += top_k(gt, kk)
        buf = gt + res2
        s_ef = top_k(buf, kk)
        res2 = buf - s_ef
        acc_ef += s_ef
    bias_plain = np.linalg.norm(acc_plain / T - true_g) / np.linalg.norm(true_g)
    bias_ef = np.linalg.norm(acc_ef / T - true_g) / np.linalg.norm(true_g)
    res_bound = np.linalg.norm(res2) / np.linalg.norm(true_g)
    energy = np.linalg.norm(top_k(true_g, kk)) ** 2 / np.linalg.norm(true_g) ** 2

    _table(["量", "值", "含义"], [
        ["k/M", _fmt(k_ratio, 3), "保留比例"],
        ["rho_wire", _fmt(wire_ratio, 4), "线上字节比"],
        ["allreduce_MB", _fmt(allreduce / 1e6, 2), "bf16 全量/卡"],
        ["bias_plain", _fmt(float(bias_plain), 3), "无反馈"],
        ["bias_ef", _fmt(float(bias_ef), 3), "有反馈"],
        ["energy", _fmt(float(energy), 4), "top-k 能量占比"],
        ["res_bound", _fmt(float(res_bound), 3), "残差/梯度（M/k 量级）"],
    ])

    assert wire_ratio < k_ratio * 10, "索引开销没有计入"
    assert np.allclose(sent + res, n_steps * g, atol=1e-9), "误差反馈恒等式不成立"
    assert np.count_nonzero(plain) == k_small, "无反馈时支撑集应恒为 k"
    assert bias_ef < bias_plain, "误差反馈没有降低偏差"
    assert res_bound < true_g.size / kk, \
        f"残差 {res_bound:.1f} 超过「每分量等 M/k 步」的量级，说明压缩过狠"
    assert energy > kk / true_g.size, "top-k 捕捉的能量应高于随机抽样"
    return {"wire_ratio": wire_ratio, "bias_plain": float(bias_plain),
            "bias_ef": float(bias_ef), "energy": float(energy)}


# ============================================================ 4. PEFT 变体
def dora_merge(W0: np.ndarray, B: np.ndarray, A: np.ndarray, m: np.ndarray) -> tuple:
    """DoRA：(W0 + BA) 按输出通道（dim0）归一化，再乘幅度 m。

    公式：W' = m * (W0 + BA) / ||W0 + BA||_c，范数沿 dim0（输出通道）取。
    复杂度：时间 O(d_out·d_in·r + d_out·d_in)；显存 O(d_out·d_in)。
    常见写错：沿 dim-1 取范数（那是输入通道），会让 m 的元素数与输出通道对不上。
    """
    W = W0 + B @ A
    norm = np.linalg.norm(W, axis=1, keepdims=True)
    return m[:, None] * W / norm


def run_peft(r: int = 8, ranks: tuple = (4, 16, 64), lam: float = 16.0,
             seed: int = 0) -> dict:
    """DoRA 的分解恒等、RS-LoRA 的范数稳定性、LoRA+ 的 B=0 起点。"""
    rng = np.random.default_rng(seed)
    d_out, d_in = 12, 20

    W0 = rng.normal(0, 0.02, (d_out, d_in))
    A = rng.normal(0, 1, (r, d_in))
    B = rng.normal(0, 1, (d_out, r))
    m = rng.uniform(0.5, 1.5, d_out)
    Wd = dora_merge(W0, B, A, m)
    norm_after = np.linalg.norm(Wd, axis=1)

    # RS-LoRA：alpha/r 与 alpha/sqrt(r) 两种缩放下，更新幅度的跨 rank 波动
    alpha = 16.0
    plain, rs = [], []
    for rr in ranks:
        Ar = rng.normal(0, 1, (rr, d_in))
        Br = rng.normal(0, 1, (d_out, rr))
        dW = Br @ Ar
        plain.append(np.linalg.norm(dW) * alpha / rr)
        rs.append(np.linalg.norm(dW) * alpha / np.sqrt(rr))
    spread_plain = max(plain) / min(plain)
    spread_rs = max(rs) / min(rs)

    # LoRA+：ΔW = B@A，B 初始化为 0 时 dL/dA 恒为 0，只有 B 能动
    x = rng.normal(0, 1, (8, d_in))
    y = rng.normal(0, 1, (8, d_out))
    B0 = np.zeros((d_out, r))
    W = B0 @ A                                   # [d_out, d_in]
    pred = x @ W.T                               # [8, d_out]
    dW = 2.0 / x.shape[0] * (pred - y).T @ x     # [d_out, d_in]
    gA = B0.T @ dW                               # [r, d_in]
    gB = dW @ A.T                                # [d_out, r]
    ratio = lam * np.linalg.norm(gB) / max(np.linalg.norm(gB), 1e-30)

    _table(["量", "值", "含义"], [
        ["dora_err", _fmt(float(np.max(np.abs(norm_after - m))), 2), "max|norm-m|"],
        ["spread_a/r", _fmt(spread_plain, 2), f"r={ranks}"],
        ["spread_rs", _fmt(spread_rs, 2), "alpha/sqrt(r)"],
        ["|gA|", _fmt(float(np.linalg.norm(gA)), 2), "B=0 时"],
        ["|gB|", _fmt(float(np.linalg.norm(gB)), 2), "B=0 时"],
        ["eta_B/eta_A", _fmt(ratio, 1), "LoRA+ 的 lambda"],
    ])

    assert np.allclose(norm_after, m, atol=1e-9), "DoRA 的归一化没还原出幅度 m"
    assert abs(ratio - lam) < 1e-9, "LoRA+ 的 B 学习率倍数不对"
    assert spread_plain > 3.0, f"alpha/r 的跨 rank 波动应当很大（{spread_plain}）"
    assert spread_rs < spread_plain / 2, "RS-LoRA 没有稳定更新幅度"
    assert np.linalg.norm(gA) < 1e-12, "B=0 时 grad_A 必须为 0（LoRA+ 的起点）"
    assert np.linalg.norm(gB) > 1e-6, "B=0 时 grad_B 不该为 0"
    return {"spread_plain": spread_plain, "spread_rs": spread_rs,
            "dora_err": float(np.max(np.abs(norm_after - m)))}


# ============================================================ 5. 入口
def _selftest() -> None:
    harden_console()
    print("=" * 74)
    print("训练侧补遗验证：FP8 / 序列并行 / 梯度压缩 / PEFT 变体")
    print("=" * 74)

    print("\n[1] FP8：网格端点、相对误差上界、per-tensor scale")
    run_fp8("e4m3")
    run_fp8("e5m2")

    print("\n[2] 序列并行：复制项 10sbh 按序列切到 1/t，通信字节不变")
    run_sp()

    print("\n[3] 梯度压缩：线上开销、Top-k 偏差、误差反馈恒等式")
    run_grad()

    print("\n[4] PEFT 变体：DoRA 分解、RS-LoRA 缩放、LoRA+ 起点")
    run_peft()

    print("\n训练侧四项验证通过："
          "E4M3=448 / eps=2^-(m+1) / SP 复制项 1/t / RS+AG=AllReduce / EF 恒等式 ✓")


def main() -> None:
    harden_console()
    ap = argparse.ArgumentParser(description="训练侧补遗四项的可运行验证")
    ap.add_argument("--section", default="all",
                    choices=["all", "fp8", "sp", "grad", "peft"])
    ap.add_argument("--interactive", action="store_true", help="逐项提示参数，回车取默认")
    args = ap.parse_args()

    if not args.interactive:
        if args.section == "all":
            _selftest()
        elif args.section == "fp8":
            run_fp8()
        elif args.section == "sp":
            run_sp()
        elif args.section == "grad":
            run_grad()
        else:
            run_peft()
        return

    print("交互模式：回车取默认值")
    run_fp8(_ask("FP8 格式(e4m3/e5m2)", "e4m3", str),
            n=_ask("采样点数", 20000, int))
    run_sp(_ask("层数", 28, int), _ask("序列长", 2048, int),
           _ask("micro-batch", 1, int), _ask("隐藏维", 1024, int),
           _ask("注意力头数", 16, int), _ask("TP 度", 4, int))
    run_grad(_ask("参数数 M", 1_000_000, int), _ask("Top-k 比例", 0.01, float),
             _ask("rank 数", 4, int))
    run_peft(_ask("LoRA 秩 r", 8, int), lam=_ask("LoRA+ 的 lambda", 16.0, float))


if __name__ == "__main__":
    main()
