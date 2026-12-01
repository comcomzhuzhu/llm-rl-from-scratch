# 07 三本账：显存、算力、带宽

> 图：[05-memory-ladder.png](../../shared/figures/05-memory-ladder.png)、
> [07-roofline.png](../../shared/figures/07-roofline.png)、
> [10-training-memory-vs-batch.png](../../shared/figures/10-training-memory-vs-batch.png)
> 公式源：[shared/ledger_core.py](../../shared/ledger_core.py)

## 口径先统一

- 容量、带宽一律**十进制**：1 GB = 1e9 B，1 GB/s = 1e9 B/s。
  系统里显示的 24 GiB ≈ 25.8 GB，不要混用。
- 峰值 `P` 是 bf16 稠密算力，带宽 `β` 是 HBM 有效带宽，拐点 `I* = P/β`。
- 参数量记为 Ψ（唯一参数），嵌入与 lm_head tie 时只算一次。

## 第一本：权重与静态显存

```
推理权重 = Ψ · w_bytes
训练静态 = Ψ · (2 权重 + 2 梯度 + 4 fp32 master + 8 Adam m/v) = 16 B/参数
```

Qwen3-8B（Ψ≈8.19 B）：bf16 权重 16.38 GB；训练静态 131 GB。
ZeRO/TP/PP 只是把这些字节切开，不改变总量。

## 第二本：KV

```
KV/Token = 2 · L · n_kv · d_h · kv_bytes
```

Qwen3-8B 是 0.147 MB/Token；32K 单请求 4.83 GB。
图 06 展示 MHA/GQA/MQA 的系数差异：GQA 是主流默认，因为它在质量与容量之间折中。

## 第三本：激活与算力

```
训练激活 ≈ 34 · B · T · L · d  (字节)
训练 FLOPs ≈ 6 · Ψ · D          (D = B·T·steps)
prefill FLOPs ≈ 2ΨT + 4LdT²
decode  FLOPs ≈ 2ΨB + 4LdB·ctx
```

激活随 batch 线性增长，静态显存是地板。图 10 画了 0.6B / 8B 在 24/80 GB 卡上的
「地板 + 斜率」：重算把斜率降到 35%，但降不了地板。

## Roofline 判据

```
AI = FLOPs / Bytes
若 AI < I* → 带宽受限；否则算力受限
延迟下界 = max(FLOPs / (P·MFU), Bytes / β)
```

图 07 把 8B 的四个工作点放在同一张图上：prefill 在右侧（算力），decode 在左侧（带宽），
batch 增大把 decode 往右推。

## 数字对得上吗

`tools/verify_calculator.py` 用 Node 执行计算器里的同一段 JS，再和独立 Python 实现比对。
4 组输入、13 个字段全部一致（相对误差 0）。其中一组：

| 场景 | 每卡总量 | 判定 |
|---|---|---|
| Qwen3-8B · 推理 bf16 · 32K · 5090 | 23.10 GB | 放得下 |
| Qwen3-8B · fp8 权重 + fp8 KV · 32 并发 · H100 | 32.81 GB | 放得下 |
| 70B · 训练 · TP8 + ZeRO-1 · A100 | 110.85 GB | 显存放不下 |
| Qwen3-0.6B · 训练 · 重算开 · 4090 | 15.44 GB | 放得下（算力受限） |
| Qwen3-0.6B · 训练 · 重算关 · 4090 | 18.42 GB | 放得下 |

推理激活按 `2·B·T·d`（缓冲复用），训练激活按 `34·B·T·L·d`（随层数增长），
不能用同一个系数糊弄两种模式。

完整对照见 `shared/outputs/calculator-verification.txt`，
浏览器实测见 `shared/docs/verification.md`。

返回 [README](../../README.md)。
