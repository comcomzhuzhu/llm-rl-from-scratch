# 04 训练闭环：手写反向传播与一个真实 step

> 可跑：`python -m llm.scratch.autograd`、`python -m llm.scratch.training_loop`

## 一个 step 的四件事

1. **前向**：嵌入 → L 个 Block → RMSNorm → lm_head → logits。
2. **反向**：从交叉熵开始，按计算图回传；矩阵乘、softmax、LayerNorm、注意力各有自己的
   局部梯度。
3. **裁剪**：全局梯度范数裁剪，防止单个坏 batch 把参数打飞。
4. **更新**：AdamW（解耦权重衰减）+ 学习率 warmup/cosine。

`autograd.py` 用 numpy 实现了一个最小反向引擎，并对每个算子做数值梯度对照；
`training_loop.py` 把它接到 mini GPT 上，真的训练一个字符级模型。

## 算力与显存

训练一步的 FLOPs 近似 `6ND`：前向 `2ND`、反向 `4ND`，N 是参数量、D 是 token 数。
静态显存约 `16 B/参数`（bf16 权重 2 + 梯度 2 + fp32 master 4 + Adam m/v 8）；
激活约 `34·B·T·L·d` 字节，激活重算可降到 35% 左右。

这两条账在 `training_loop.py` 的每次打印里都会出现，并在训练结束后用实测墙钟时间
反推等效 FLOP/s。**预测与实测分开标注**：CPU 上的实测不能否定 GPU 的账，
账本也不能当性能预测。

## 真实运行输出（节选）

```text
$ python -m llm.scratch.training_loop --steps 400
...
training_loop.py 自检通过：前向组装 / 反向传播 / AdamW / 梯度裁剪 / 学习率调度 / 生成
```

完整输出见 `shared/outputs/llm_scratch_training_loop.txt`。

## 为什么先写 numpy 版

框架会自动求导，也会自动掩盖形状错误。先用 numpy 把每个局部梯度写一遍，
再换 torch，调试时间通常更短：你会知道 `dlogits` 的形状为什么是 `[B,T,V]`，
以及为什么 softmax 的雅可比是 `diag(p) − ppᵀ`。

下一步：[05 KV Cache 与分页](05-kv-cache-paging.md)。
