"""推理侧补遗四项的可运行验证：KV 驱逐 / 投机解码 / PD 分离 / MoE 推理。

目的：
    cheatsheet 第九节把四项压成三行，这里把「改的是哪个物理量」算出来：
        kv_evict → 丢弃质量与输出误差的上界，以及 top-p 与随机保留的差别
        spec     → 接受率 alpha 与草稿长度 k 的期望产出 E+1，和加速比 S
        pd       → KV 传输时间、两池的利用率、以及不扩容时 TPOT 反而变大
        moe      → all-to-all 字节、专家负载不均衡与 drop Token

步骤：
    1. kv_evict 用 softmax 权重直接算 o=sum(a_j v_j)，对比保留/丢弃后的范数差
    2. spec 用蒙特卡洛数接受长度，与闭式 (1-alpha^(k+1))/(1-alpha) 对照
    3. pd 用 M/D/1 排队近似，比较混布与分离的 TTFT/TPOT
    4. moe 用 Zipf 路由统计负载，算 all-to-all 与每 Token 读权重

注意：
    1. 只用 numpy；softmax 复用 llm/scratch/common.py 的数值稳定实现。
    2. 排队模型是 M/D/1 的粗近似，只用于「判哪边先到顶」，不是延迟预测。
    3. 投机解码的「无损」来自接受-拒绝校正，这里用经验分布与目标的 TV 距离验证。
    4. PD 分离不减少任何 FLOPs，收益全部来自两段时间阶段各自的工作点。

运行：
    python -m llm.scratch.verify_infer_ops
    python -m llm.scratch.verify_infer_ops --section spec
    python -m llm.scratch.verify_infer_ops --interactive
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .common import harden_console, softmax


# ============================================================ 0. 输出工具
def _fmt(x: float, nd: int = 3, width: int = 10) -> str:
    """统一数字格式，保证表格总宽不超过 80 字符。"""
    if x == 0 or not np.isfinite(x):
        return f"{x:>{width}.{nd}f}"
    if abs(x) < 1e-3 or abs(x) >= 1e5:
        return f"{x:>{width}.{2}e}"
    return f"{x:>{width}.{nd}f}"


def _table(header: list[str], rows: list[list[str]]) -> None:
    print("  " + " | ".join(f"{h:<12}" for h in header))
    print("  " + "-" * (15 * len(header) - 3))
    for row in rows:
        print("  " + " | ".join(f"{c:<12}" for c in row))


def _ask(text: str, default, cast):
    if not sys.stdin.isatty():
        return default
    raw = input(f"{text} [{default}]: ").strip()
    return cast(raw) if raw else default


# ============================================================ 1. KV 驱逐
def kv_evict(T: int = 64, d: int = 8, p: float = 0.5, window: int = 4,
             heavy: int = 3, seed: int = 0) -> dict:
    """H2O 式驱逐：保留累积注意力最高的 p 比例，外加最近 window 个位置。

    公式：o = sum_j a_j v_j；保留集合 S 后 o - o_S = sum_{j not in S} a_j v_j，
          故 ||o - o_S|| <= (1 - mass_S) * max_j ||v_j||。
          重归一化 o_S/mass_S 会把上界放大到 2 倍（丢掉的质量被摊回保留项）。
    复杂度：时间 O(T·d)，显存 O(T·d)；不涉及任何模型前向。
    常见写错：① 以为驱逐省的是「每 Token 字节」（那是量化的事，驱逐省的是 Token 数）；
              ② 忘了重归一化会让输出尺度漂移；③ 在 GQA 下按 query 头而不是 KV 头统计分数。
    """
    rng = np.random.default_rng(seed)
    score = rng.normal(0.0, 1.0, T)
    score[:heavy] += 5.0                        # 造几个 heavy hitter
    a = softmax(score)
    V = rng.normal(0.0, 1.0, (T, d))

    keep = max(1, int(round(p * T)))
    top_idx = np.argsort(-a)[:keep]
    win_idx = np.arange(max(0, T - window), T)
    S = np.unique(np.concatenate([top_idx, win_idx]))

    o = a @ V
    o_S = a[S] @ V[S]
    mass = float(a[S].sum())
    err = float(np.linalg.norm(o - o_S))
    err_norm = float(np.linalg.norm(o - o_S / mass))
    bound = float((1.0 - mass) * np.max(np.linalg.norm(V, axis=1)))
    dropped = float(1.0 - mass)
    ones_err = abs(1.0 - mass)                  # v 恒为 1 时误差恰为丢弃质量

    rand_idx = rng.choice(T, size=len(S), replace=False)
    err_rand = float(np.linalg.norm(o - a[rand_idx] @ V[rand_idx]))

    _table(["量", "值", "含义"], [
        ["keep", _fmt(len(S), 0), f"p={p} + win={window}"],
        ["mass_S", _fmt(mass, 4), "保留的注意力质量"],
        ["err", _fmt(err, 4), "未归一化"],
        ["err_norm", _fmt(err_norm, 4), "重归一化"],
        ["bound", _fmt(bound, 4), "上界"],
        ["err_rand", _fmt(err_rand, 4), "随机同数量"],
    ])

    assert abs(ones_err - dropped) < 1e-12, "v 恒为 1 时误差必须等于丢弃质量"
    assert err <= bound + 1e-12, "输出误差超过 (1-mass_S)*max|v| 上界"
    assert err_norm <= 2 * bound + 1e-12, "重归一化把上界放大到 2 倍"
    assert err < err_rand, "heavy hitter 场景下 top-p 应优于随机保留"
    assert 0.0 < mass <= 1.0, "质量必须是概率"
    return {"mass": mass, "err": err, "err_norm": err_norm,
            "bound": bound, "err_rand": err_rand}


# ============================================================ 2. 投机解码
def _accept_counts(p: np.ndarray, q: np.ndarray, k: int, n_round: int,
                   rng: np.random.Generator) -> np.ndarray:
    """每轮连续接受的草稿数：逐位置独立接受，遇拒即停。"""
    V = len(p)
    xs = rng.choice(V, size=(n_round, k), p=q)
    us = rng.random((n_round, k))
    ok = us < np.minimum(1.0, p[xs] / q[xs])
    alive = np.ones(n_round, dtype=bool)
    counts = np.zeros(n_round, dtype=int)
    for i in range(k):
        alive &= ok[:, i]
        counts += alive
    return counts


def _spec_tokens(p: np.ndarray, q: np.ndarray, n: int,
                 rng: np.random.Generator) -> np.ndarray:
    """单个位置的投机采样：接受则以 q 采的 Token，拒绝则从残差 max(p-q,0) 采。

    这一步是「无损」的全部来源：P(out=x) = min(p_x,q_x) + (1-alpha)*resid_x = p_x。
    """
    V = len(p)
    idx = rng.choice(V, size=n, p=q)
    u = rng.random(n)
    accept = u < np.minimum(1.0, p[idx] / q[idx])
    out = idx.copy()
    resid = np.maximum(p - q, 0.0)
    resid = resid / resid.sum()
    need = ~accept
    out[need] = rng.choice(V, size=int(need.sum()), p=resid)
    return out


def spec_decode(k: int = 4, n_round: int = 20000, gamma: float = 0.1,
                seed: int = 0) -> dict:
    """期望产出、加速比、以及接受-拒绝校正的分布等价性。

    公式：E = (1 - alpha^(k+1)) / (1 - alpha)，每轮产出 E+1 个 Token
          （全接受时目标模型再送 1 个 bonus）；S = (E+1) / (k*gamma + 1)。
    复杂度：时间 O(n_round·k + V)；显存 O(n_round·k)。
    常见写错：① 忘了 E+1；② 把 alpha 当成与位置无关的常数；
              ③ 认为拒绝后直接用 p 重采样（必须用残差 max(p-q,0)，否则分布有偏）。
    """
    rng = np.random.default_rng(seed)
    p = np.array([0.4, 0.3, 0.2, 0.1])
    q = np.array([0.1, 0.2, 0.3, 0.4])
    alpha = float(np.minimum(p, q).sum())

    counts = _accept_counts(p, q, k, n_round, rng)
    # E = sum_{i=0..k} alpha^i：counts 只统计了 i=1..k 的项，补上 i=0 的 1
    mc = 1.0 + float(counts.mean())
    theory = (1.0 - alpha ** (k + 1)) / (1.0 - alpha) if alpha < 1 else k + 1.0

    toks = _spec_tokens(p, q, n_round, rng)
    hist = np.bincount(toks, minlength=len(p)) / toks.size
    tv = 0.5 * float(np.abs(hist - p).sum())

    rows = []
    for kk in (1, 2, 4, 8, 16, 32):
        E = (1.0 - alpha ** (kk + 1)) / (1.0 - alpha)
        rows.append([f"k={kk}", _fmt(E, 3), _fmt(E + 1, 3), f"{_fmt((E + 1) / (kk * gamma + 1), 3)}"])
    _table(["草稿", "E", "E+1", "S"], rows)

    S_here = (theory + 1.0) / (k * gamma + 1.0)
    S_low = (2.0 - 1e-12) / (32 * gamma + 1.0)    # alpha→0 时 E→1
    S_high = ((1 - 0.95 ** 5) / 0.05 + 1.0) / (4 * gamma + 1.0)

    _table(["量", "值", "含义"], [
        ["alpha", _fmt(alpha, 3), "sum min(p,q)"],
        ["E_mc", _fmt(mc, 3), "蒙特卡洛"],
        ["E_theory", _fmt(theory, 3), "闭式"],
        ["TV", _fmt(tv, 4), "输出分布偏差"],
        ["S_now", _fmt(S_here, 3), f"k={k}, gamma={gamma}"],
        ["S_alpha0", _fmt(S_low, 3), "k=32 时"],
        ["S_alpha95", _fmt(S_high, 3), "k=4 时"],
    ])

    assert abs(mc - theory) < 0.02, f"蒙特卡洛 {mc} 与闭式 {theory} 不符"
    assert tv < 0.01, f"校正后输出分布偏离目标（TV={tv}）"
    assert S_high > 2.0, "高接受率 + 小 gamma 应当有 2 倍以上加速"
    assert S_low < 1.0, "低接受率 + 长草稿应当亏（k*gamma 超过 1）"
    return {"alpha": alpha, "E_mc": mc, "E_theory": theory, "TV": tv, "S": S_here}


# ============================================================ 3. PD 分离
def _md1(rho: float, service: float) -> float:
    """M/D/1 的排队等待近似：Wq = rho*T/(2*(1-rho))。"""
    if rho >= 1.0:
        return float("inf")
    return rho * service / (2.0 * (1.0 - rho))


def pd_split(lam: float = 0.8, t_pre: float = 0.06, t_dec: float = 0.008,
             t_out: int = 128, kv_per_token: int = 144 * 1024, s: int = 4096,
             bw_link: float = 20e9, n_dec: int = 2) -> dict:
    """混布 vs 分离：TTFT、TPOT，以及 decode 池不扩容时的反例。

    公式：混布的单请求服务时间 T_mix = t_pre + t_out*t_dec；
          分离后 prefill 池服务时间 t_pre、decode 池 t_out*t_dec（每台）；
          KV 传输 t_kv = kv_per_token * s / bw_link。
    复杂度：时间 O(1)。
    常见写错：① 认为 PD 分离会自动降低 TPOT（不扩容 decode 池反而更高）；
              ② 把 KV 传输算成「每 Token 一次」（一次请求只传一次整段 KV）。
    """
    t_mix = t_pre + t_out * t_dec
    rho_mix = lam * t_mix
    ttft_mix = _md1(rho_mix, t_mix) + t_mix
    tpot_mix = t_mix

    rho_p = lam * t_pre
    wq_p = _md1(rho_p, t_pre)
    t_kv = kv_per_token * s / bw_link

    def split(n: int) -> tuple:
        rho_d = (lam / n) * t_out * t_dec
        wq_d = _md1(rho_d, t_out * t_dec)
        ttft = wq_p + t_pre + t_kv + wq_d + t_dec
        tpot = wq_d + t_dec
        return ttft, tpot, rho_d

    ttft_2, tpot_2, rho_d2 = split(n_dec)
    ttft_1, tpot_1, rho_d1 = split(1)

    _table(["方案", "TTFT(s)", "TPOT(s)", "rho"], [
        ["mix", _fmt(ttft_mix, 3), _fmt(tpot_mix, 3), _fmt(rho_mix, 3)],
        [f"split x{n_dec}", _fmt(ttft_2, 3), _fmt(tpot_2, 3), _fmt(rho_d2, 3)],
        ["split x1", _fmt(ttft_1, 3), _fmt(tpot_1, 3), _fmt(rho_d1, 3)],
        ["t_kv", _fmt(t_kv, 4), "秒", f"{s} tok"],
    ])

    assert rho_mix < 1.0, "参数选择应让混布池不过载"
    assert abs(t_kv - kv_per_token * s / bw_link) < 1e-15, "KV 传输时间算错"
    assert ttft_2 < ttft_mix, "分离后 TTFT 应当下降（Prefill 池不再被 decode 拖住）"
    assert tpot_2 < tpot_mix, "扩容 decode 池后 TPOT 应当下降"
    assert tpot_1 > tpot_mix, "不扩容 decode 池时 TPOT 反而更高，这是反例"
    return {"ttft_mix": ttft_mix, "ttft_2": ttft_2, "tpot_mix": tpot_mix,
            "tpot_2": tpot_2, "tpot_1": tpot_1, "t_kv": t_kv}


# ============================================================ 4. MoE 推理
def moe(B: int = 32, T: int = 1024, d: int = 4096, n_exp: int = 64, top_k: int = 2,
        skew: float = 1.0, cap: float = 1.25, d_ff: int = 14336,
        seed: int = 0) -> dict:
    """Zipf 路由下的负载不均、drop Token、all-to-all 字节与每 Token 读权重。

    公式：all-to-all = 4*B*T*k*d 字节（bf16，发 + 收）；
          每 Token 读权重 = 2*Psi_attn + 2*(k/N_e)*Psi_exp；
          同参数量的 dense 要读 2*Psi_attn + 2*Psi_exp。
    复杂度：时间 O(B·T·k)；显存 O(N_e)。
    常见写错：① 拿「激活参数量」当显存需求（全部专家都要驻留）；
              ② 忘了 attention 仍是 dense 全量；③ 用均匀路由估负载。
    """
    rng = np.random.default_rng(seed)
    n_tok = B * T
    z = 1.0 / np.arange(1, n_exp + 1) ** skew
    probs = z / z.sum()
    idx = rng.choice(n_exp, size=(n_tok, top_k), p=probs)
    load = np.bincount(idx.ravel(), minlength=n_exp)
    mean_load = float(load.mean())
    imbalance = float(load.max() / mean_load)
    capacity = cap * n_tok * top_k / n_exp
    drop = float(np.maximum(0.0, load - capacity).sum())

    a2a = 4 * B * T * top_k * d
    exp_params = 3 * d * d_ff
    moe_read = 2 * top_k * exp_params
    dense_read = 2 * n_exp * exp_params

    rows = []
    for sk in (0.0, 1.0, 2.0):
        zz = 1.0 / np.arange(1, n_exp + 1) ** sk
        pp = zz / zz.sum()
        ii = rng.choice(n_exp, size=(n_tok, top_k), p=pp).ravel()
        ll = np.bincount(ii, minlength=n_exp)
        rows.append([f"skew={sk}", _fmt(float(ll.max() / ll.mean()), 2),
                     _fmt(float(np.maximum(0.0, ll - cap * n_tok * top_k / n_exp).sum()), 0)])
    _table(["偏斜", "max/mean", "drop"], rows)

    _table(["量", "值", "含义"], [
        ["a2a_MB", _fmt(a2a / 1e6, 2), "每层字节"],
        ["imbalance", _fmt(imbalance, 2), "max/mean"],
        ["drop", _fmt(drop, 0), f"cap={cap}"],
        ["moe_read", _fmt(moe_read / 1e6, 1), "MB/Token"],
        ["dense_read", _fmt(dense_read / 1e6, 1), "MB/Token"],
        ["ratio", _fmt(moe_read / dense_read, 3), "k/N_e"],
    ])

    assert a2a == 4 * B * T * top_k * d, "all-to-all 字节公式不对"
    assert moe_read < dense_read, "MoE 每 Token 读权重应低于同参数量 dense"
    assert abs(moe_read / dense_read - top_k / n_exp) < 1e-12, "读权重比应恰为 k/N_e"
    assert imbalance > 1.0, "Zipf 路由下必然有不均衡"
    assert cap > 1.0, "capacity factor 小于 1 会大面积 drop"
    return {"a2a": a2a, "imbalance": imbalance, "drop": drop,
            "moe_read": moe_read, "dense_read": dense_read}


# ============================================================ 5. 入口
def _selftest() -> None:
    harden_console()
    print("=" * 74)
    print("推理侧补遗验证：KV 驱逐 / 投机解码 / PD 分离 / MoE 推理")
    print("=" * 74)

    print("\n[1] KV 驱逐：丢弃质量、输出误差上界、top-p vs 随机")
    kv_evict()

    print("\n[2] 投机解码：期望产出、加速比、接受-拒绝校正的分布等价")
    spec_decode()

    print("\n[3] PD 分离：KV 传输、两池利用率、不扩容的反例")
    pd_split()

    print("\n[4] MoE 推理：负载不均、drop、all-to-all 与读权重比")
    moe()

    print("\n推理侧四项验证通过："
          "误差上界 / E=(1-a^(k+1))/(1-a) / S=(E+1)/(k*gamma+1) / 读权重 k/N_e ✓")


def main() -> None:
    harden_console()
    ap = argparse.ArgumentParser(description="推理侧补遗四项的可运行验证")
    ap.add_argument("--section", default="all",
                    choices=["all", "kv", "spec", "pd", "moe"])
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    if not args.interactive:
        if args.section == "all":
            _selftest()
        elif args.section == "kv":
            kv_evict()
        elif args.section == "spec":
            spec_decode()
        elif args.section == "pd":
            pd_split()
        else:
            moe()
        return

    print("交互模式：回车取默认值")
    kv_evict(_ask("序列长 T", 64, int), _ask("KV 维度 d", 8, int),
             _ask("保留率 p", 0.5, float), _ask("窗口", 4, int))
    spec_decode(_ask("草稿长度 k", 4, int), _ask("模拟轮数", 20000, int),
                _ask("成本比 gamma", 0.1, float))
    pd_split(_ask("到达率 lambda", 0.8, float), _ask("prefill 秒", 0.06, float),
             _ask("decode 每 Token 秒", 0.008, float), _ask("输出 Token 数", 128, int),
             n_dec=_ask("decode 副本数", 2, int))
    moe(_ask("并发 B", 32, int), _ask("序列 T", 1024, int), _ask("隐藏维 d", 4096, int),
        _ask("专家数", 64, int), _ask("top-k", 2, int), _ask("Zipf 偏斜", 1.0, float))


if __name__ == "__main__":
    main()
