# 01 张量形状直觉：先看形状，再看算子

> 对应图：[03-tensor-shapes.svg](../../shared/figures/03-tensor-shapes.svg)
> 可跑：`python -m llm.scratch.tensor_strides`、`python -m llm.scratch.matrix_products`

## 一条主线

一个 batch 的输入是 `[B, T]` 的 token id。嵌入之后变成 `[B, T, d]`：
B 是并行序列数，T 是序列长度，d 是隐藏维度。**从这一刻起，所有算子都在 d 维上做文章**，
B 和 T 只是「有多少行」。

注意力把 d 切成 H 份，每份 `d_h = d / H`：

```
[B, T, d] --reshape--> [B, T, H, d_h] --transpose--> [B, H, T, d_h]
```

Q 与 K 转置相乘得到 `[B, H, T, T]` 的分数矩阵，再乘 V 回到 `[B, H, T, d_h]`，
最后合并头得到 `[B, T, d]`。这四步里任何一步漏了 transpose，形状都可能「碰巧对」，
但数值全错——所以仓库里的 demo 都先断言形状，再断言数值。

## GQA 的关键一行

K/V 的头数是 `n_kv`，不是 `n_heads`：

```
k, v: [B, n_kv, T, d_h]
q:    [B, n_h,  T, d_h]
```

当 `n_h / n_kv = g` 时，K/V 在头维度上复制 g 份（`repeat_kv`）再和 Q 对齐。
这就是 GQA 省 KV 显存的全部秘密：**Q 的头数不变，K/V 的头数变少**。

## 为什么先验证步长

`tensor_strides.py` 用 numpy 的 `as_strided` 展示了「同一个 buffer、不同形状」：
转置、切片、广播都可能返回视图而不是新内存。写自定义 kernel 或做 in-place 操作时，
先确认 `strides` 与 `base`，比盯着数值 debug 快得多。

## 常见形状 bug 清单

1. 把 `d_h` 当成 `d` 传给 RoPE：位置编码只作用在最后一维。
2. GQA 的 K/V 直接按 `n_heads` reshape：头数对不上，广播后静默出错。
3. KV Cache 的 T 是「已生成长度」，不是 prompt 长度；decode 每步只追加 1 行。
4. 因果掩码加在 softmax 之前，且用 `-inf` 而不是 0。

## 自检输出（节选）

```text
tensor_strides.py 自检通过：stride / 三维排布 / 三种归约 / 视图 vs 新内存 / 一 buffer 多形状
matrix_products.py 自检通过：内积 / 外积 / GEMM / Hadamard / Frobenius / bmm
attention.py 自检通过：MHA / MQA / GQA / MLA / KV Cache
```

下一步：[02 RoPE 推导](02-rope.md)。
