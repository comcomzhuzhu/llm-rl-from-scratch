# 06 推理服务化：prefill 与 decode 是两种工作点

> 图：[08-prefill-decode.svg](../../shared/figures/08-prefill-decode.svg)
> 可跑：`python -m llm.scratch.inference_ledger`、`python -m llm.scratch.flash_decoding_sim`

## 两段完全不同的负载

| | Prefill | Decode |
|---|---|---|
| 一次处理 | 整个 prompt 的 T 个 Token | 1 个新 Token |
| 矩阵形状 | 大 GEMM | 向量 × 矩阵（GEMV） |
| 算术强度 | 高 | 低（≈ batch） |
| 受限因素 | 算力 | HBM 带宽 |
| 指标 | TTFT | TPOT |

decode 每步都要把全部权重读一遍（`Ψ·w` 字节），再读历史 KV。batch=1 时
AI 约等于 1 FLOP/B，远低于 5090 的 `I* = 209.5e12 / 1792e9 ≈ 117`，所以是带宽墙。
把 batch 加大能抬高 AI，但受 KV 显存限制；到某个点又会回到算力受限。

## 服务化的四个常用手段

1. **连续批处理**：请求完成立刻换入新请求，不整批等最慢的那条。
2. **分页 KV**：按块分配，消除长度不齐造成的碎片（见第 05 章）。
3. **Chunked prefill**：把长 prompt 切成小块，与 decode 交错，避免长 prefill 卡住 TPOT。
4. **PD 分离**：prefill 池与 decode 池分开部署，各自挑合适的工作点；
   KV 通过 RDMA/NVLink 从 prefill 传到 decode。收益是两段都更高效，
   成本是多了一次 KV 传输与调度。

## 用账本判断该优化哪边

```bash
python -m llm.scratch.inference_ledger --card rtx5090 --model qwen3-8b
```

输出会给出 prefill/decode 的 FLOPs、字节数、AI、理论延迟与瓶颈判定。
若 decode 落在 I* 左侧，优先做 KV 量化、GQA、连续批处理；
若 prefill 落在右侧，优先提 MFU、换更高峰值或做张量并行。

下一步：[07 三本账](07-memory-ledger.md)。
