# 公式卡

所有账本与计算器共用这一页的记号。改数字前先改这里，再改
`shared/ledger_core.py` 与 `tools/memory_calculator.html`，最后跑
`python tools/verify_calculator.py`。

## 记号

| 符号 | 含义 | 单位 |
|---|---|---|
| Ψ / N | 唯一参数量 | 个 |
| L | 层数 | — |
| d | 隐藏维度 | — |
| H / n_h | Query 头数 | — |
| n_kv | KV 头数（GQA） | — |
| d_h | 单头维度，`d = H·d_h` | — |
| V | 词表大小 | — |
| T | 序列长度 | Token |
| B | batch / 并发 | — |
| P | 峰值算力（bf16 稠密） | FLOP/s |
| β | HBM 带宽 | B/s |
| w | 每参数字节（bf16=2, fp8=1, int4≈0.516） | B |
| I* | Roofline 拐点 `P/β` | FLOP/B |

**容量统一十进制**：1 GB = 1e9 B，1 GB/s = 1e9 B/s。

## 1. 参数

```
N = V·d·(tie ? 1 : 2) + L·(4d² + 3·d·d_ff + 2d)
```

GQA 时 K/V 投影按 `n_kv` 缩放，单层 Attention 参数为
`d·d_h·H + 2·d·d_h·n_kv + d_h·H·d`。

## 2. 权重与训练静态

```
推理权重 = N · w
静态训练 = N · (2 + 2 + 4 + 8) = 16 B/参数
```

ZeRO-1 切优化器（÷DP）、ZeRO-2 再切梯度、ZeRO-3 再切参数；TP/PP 另按维度切。

## 3. KV Cache

```
KV/Token = 2 · L · n_kv · d_h · kv_bytes
单请求   = KV/Token · T
总 KV    = KV/Token · T · B / TP
```

## 4. 激活与 FLOPs

```
训练激活 ≈ 34 · B · T · L · d        (SwiGLU + selective 重算口径)
重算系数 ≈ 0.35
logits   = 2 · B · T · V · bytes
训练     ≈ 6·N·D                     (D = B·T·步数)
prefill  ≈ 2·N·T + 4·L·d·T²
decode   ≈ 2·N·B + 4·L·d·ctx·B
```

## 5. Roofline 与延迟

```
AI = FLOPs / Bytes
若 AI < I*  → 带宽受限
延迟下界 = max( FLOPs/(P·MFU), Bytes/β )
```

## 6. RLHF

```
SFT:   L = −Σ_t m_t log π(y_t | x, y_<t)
RM:    L = −log σ( r(x,y_w) − r(x,y_l) )
PPO:   L = −E[min(ρÂ, clip(ρ,1±ε)Â)] + β·KL(π‖π_ref)
DPO:   L = −log σ(β[(logπ_w−logπ_ref_w) − (logπ_l−logπ_ref_l)])
GRPO:  Â_i = (r_i − mean(r)) / (std(r) + ε)，其余同 PPO
```

## 7. 硬件参考（bf16 稠密峰值 / HBM）

| 卡 | 显存 | P (TFLOPS) | β (GB/s) | I* |
|---|---|---|---|---|
| RTX 4090 | 24 GB | 165 | 1000 | 165 |
| RTX 5090 | 32 GB | 209.5 | 1792 | 116.9 |
| A100 80G | 80 GB | 312 | 2000 | 156 |
| H100 80G | 80 GB | 989 | 3350 | 295.2 |

这些常数同时写在 `shared/ledger_core.py` 与计算器里，改动需两边同步并重跑校验。
