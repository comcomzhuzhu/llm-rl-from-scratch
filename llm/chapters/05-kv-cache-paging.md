# 05 KV Cache：账本、分页与碎片

> 图：[04-kv-cache-paging.svg](../../shared/figures/04-kv-cache-paging.svg)、
> [06-kv-growth.png](../../shared/figures/06-kv-growth.png)、
> [09-paged-fragmentation.png](../../shared/figures/09-paged-fragmentation.png)
> 可跑：`python -m llm.scratch.paged_kv_sim`

## 每 Token 的 KV 账

```
KV/Token = 2 · L · n_kv · d_h · bytes
```

系数 2 是 K 和 V；`n_kv` 是 KV 头数（GQA 的关键）。Qwen3-8B（L=36、n_kv=8、d_h=128、
bf16）是 0.147 MB/Token：8K 上下文约 1.2 GB，128K 约 18.9 GB。单请求就能吃掉一张卡。

单请求 KV 随 T **线性**增长，但总显存是 `并发 × T` 的乘积。图 06 画了 MHA/GQA/MQA
三条线：GQA 把系数压到 MHA 的 1/4，这就是 8B 模型能在 24 GB 卡上跑长上下文的原因。

## 连续预留为什么会浪费

如果每个请求按 `max_len` 预留一整段连续显存，而实际长度参差不齐，
短请求会占着长坑不放。`paged_kv_sim.py` 的 `fragmentation_compare` 给出：
短请求为主的负载，连续预留利用率约 32%，分页约 99%。

## 分页的三层结构

```
逻辑 Token  t0..t11
   │  block_size = 4
   ▼
block_table = [6, 2, 5]        # 每个请求一份，很小
   │
   ▼
物理块池：块 6 / 2 / 5 被占用；其余空闲
```

- 分配单位是块，不是 Token；块可以乱序、可以不连续。
- 物理地址 `phys = table[t // B] · B + t % B`，多一次查表。
- 前缀共享：两个请求命中同一块时 `ref_cnt + 1`，不复制数据。
- 写时复制（COW）：共享块要被修改时，先复制到新块，再改。

`paged_kv_sim.py` 逐一验证了：映射正确、碎片率、前缀共享、COW、块池耗尽、
分页 attention 与连续 attention 数值等价。

## Flash Decoding 解决什么

长上下文 decode 时，一个请求只能沿 KV 维度切分并行。Flash Decoding 把 KV 切成多段，
各段并行算 partial softmax，再做一次归约。`flash_decoding_sim.py` 验证了
「单段退化、多段精确、归约顺序无关、空段去重」。

下一步：[06 推理服务化](06-serving-prefill-decode.md)。
