# 03 从 Block 到 mini GPT：版本是递进的

> 对应图：[01-transformer-block.svg](../../shared/figures/01-transformer-block.svg)
> 可跑：`python -m llm.scratch.transformer_block`

## 一个 Block 只有两个子层

```
h = x + Attn(RMSNorm(x))
y = h + FFN(RMSNorm(h))
```

Pre-Norm 的残差是直通的：梯度可以从顶层一路回到嵌入，不需要穿过归一化。
RMSNorm 只做缩放、不做中心化，少一次减均值；SwiGLU 用门控相乘代替单一路径：

```
FFN(x) = down( silu(gate(x)) ⊙ up(x) )
```

单层参数约 `12d²`：Attention 四个投影 `4d²`，FFN 三个矩阵 `3·d·d_ff ≈ 8d²`。
这解释了为什么 FFN 通常占模型参数的 2/3。

## 版本递进（`transformer_block.py` 里逐层验证）

| 版本 | 内容 | 验证点 |
|---|---|---|
| v0 | 单头注意力 + 残差 | 形状与因果性 |
| v1 | 多头 / GQA + RoPE | 头合并、KV 头数 |
| v2 | Pre-Norm + SwiGLU + 完整 Block | 组装顺序、残差 |
| v3 | 堆 L 层 + 嵌入 + lm_head | 参数量与 `12d²` 账 |
| v4 | KV Cache 逐 Token 生成 | 与全量重算**逐元素一致** |

v4 的等价性是整个推理优化的地基：如果带 cache 与不带 cache 的输出对不上，
后面所有 PagedAttention、连续批处理都无从谈起。

## 参数量速算

```
N ≈ V·d（嵌入，tie 时与 lm_head 共享） + L·(4d² + 3·d·d_ff + 2d)
```

Qwen3-8B：L=36、d=4096、d_ff=12288、V=151936，算出来约 8.19 B
（其中 lm_head 0.62 B 未 tie）；去掉 lm_head 是 7.57 B。
公式只做量级核算，具体配置以厂商文件为准。

## 运行

```bash
python -m llm.scratch.transformer_block
```

最后一行输出：

```text
transformer_block.py 自检通过：Block 组装 / KV Cache 等价性 / 生成
```

下一步：[04 训练闭环](04-training-loop.md)。
