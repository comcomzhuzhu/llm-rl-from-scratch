# 2026-12-02 计算器激活公式修正 · 原始记录

> **只追加，不改写。** 本文件是当时的现场快照：数字、命令、判断都按发生时原样保留。
> 后续如有补充，加到文末「补充记录」，不要修改上面的段落；结论性说明见
> `docs/decisions/D-002-memory-activation-formula.md`。

## 1. 事件

`tools/memory_calculator.html` 的推理激活口径为 `act = 2·B·T·d·L`（乘层数），
导致 Qwen3-8B / 32K / bf16 在 32 GB 卡上被判「放不下」。核对后改为推理
`2·B·T·d`、训练 `34·B·T·L·d`，并用 Node + Python 双实现重新对数。

## 2. 当时的输入配置

| 项 | 值 |
|---|---|
| 模型 | Qwen3-8B：L=36，d=4096，H=32，n_kv=8，d_h=128，d_ff=12288，V=151936 |
| 序列 / 批 | T=32768，B=1，genTokens=256 |
| 精度 | 权重 bf16，KV bf16 |
| 并行 | TP=1，PP=1，DP=1，无 ZeRO |
| 硬件 | RTX 5090，32 GB，peak=209.5 TFLOPs，bw=1792 GB/s，MFU=0.35 |

## 3. 新旧数值对照

| 项 | 旧口径 `2·B·T·d·L` | 新口径 `2·B·T·d` |
|---|---|---|
| 激活 act | 19.33 GB | 0.54 GB |
| 每卡合计 total | 38.57 GB | 23.10 GB |
| 可用显存（32 GB × 0.9） | 28.80 GB | 28.80 GB |
| fits | false（放不下） | true（放得下） |

拆解（旧口径 38.57 GB）：权重 16.38 + 激活 19.33 + workspace 2.86 = 38.57，
**未含** 4.83 GB KV。新口径 23.10 GB 为：权重 16.38 + 激活 0.54 + KV 4.83 + workspace 1.35。
两数不能相减当作「激活节省」，`shared/docs/verification.md` §3.1 当时已特别标注这一点。

## 4. 修正后的逐字段快照（组 1）

摘自 `shared/outputs/calculator-verification.txt`，JS 计算器与独立 Python 实现对照：

```text
=== Qwen3-8B / 推理 / bf16 / 32K 上下文
字段                        JS 计算器         Python 对照        相对误差
params         8190726144.000000 8190726144.000000    0.00e+00
weights                16.381452         16.381452    0.00e+00
kv                      4.831838          4.831838    0.00e+00
kvPerToken          147456.000000     147456.000000    0.00e+00
act                     0.536871          0.536871    0.00e+00
staticMem              16.381452         16.381452    0.00e+00
total                  23.103627         23.103627    0.00e+00
fits                        True              True
bottleneck                    带宽                带宽
判定：一致（最大相对误差 0.00e+00 @ weights）
```

7 组用例（推理 2 + 训练 5）全部一致，包含检查点开/关与 ZeRO-1 场景。

## 5. 校验方式（当时实际执行的顺序）

1. 改 `tools/memory_calculator.html` 的 CALC-CORE 区块，只动 `compute()` 里激活那一支；
2. 同步 `tools/verify_calculator.py` 的 `py_compute()`（同一口径、独立实现）；
3. `python tools/verify_calculator.py`：正则抽出 HTML 里的 `compute()` 原文 → 临时 `.js`
   → Node 执行 → 与 Python 逐字段比值，判据为相对误差 `< 1e-9` 且 `fits`/`bottleneck` 一致；
4. `python shared/run_all.py` 复核 35 个示例全部通过，计算器校验并入汇总；
5. 浏览器实测（`python -m http.server 8765 --directory tools`）：确认两种模式的
   「当前模式的假设」文案、四张指标卡、训练模式性能表、控制台无 error/warning。

## 6. 结论（当时写下）

- 推理激活不随层数增长，`·L` 是量级错误；
- 修正后 8B/32K/bf16 由 38.57 GB → 23.10 GB，判定从「放不下」翻为「放得下」；
- 训练口径不变（`34·B·T·L·d`，检查点 ×0.35），因为反向确实需要每层激活；
- 两套口径在页面上以文案显式区分，避免读者混用。

## 补充记录

（暂无。新增证据请从这一节往下追加，保留日期。）
