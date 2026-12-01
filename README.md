# llm-rl-from-scratch

![llm-rl-from-scratch 首屏预览](docs/figures/banner.png)

**手写 LLM 各版本组件 + 从零实现 GRPO 对齐，全部可跑、可复现。**

这个仓库不教你「怎么调库」，而是把 Transformer 从张量形状一路组装到 mini GPT，
再把 RLHF 从 SFT、奖励模型、PPO、DPO 一直手写到 GRPO/RLVR——每一环都有可执行的
numpy/torch 实现、自检断言、真实运行输出，以及可离线打开的单文件显存计算器。

## 三行跑通

```bash
python -m pip install -r requirements.txt
python shared/run_all.py          # 35 个 numpy 示例 + 重画 15 张图 + 校验计算器
python -m http.server 8000 --directory tools   # 浏览器打开 /memory_calculator.html
```

不想装环境也可以直接双击 `tools/memory_calculator.html`：零依赖、离线可用。

![显存阶梯：权重 / 量化 / KV / 训练静态 / 训练峰值](shared/figures/05-memory-ladder.png)

## 这个仓库解决什么问题

- **看得懂形状**：`[B,T,d] → [B,H,T,T] → [B,H,T,d_h]`，每个算子都对应一个能跑的 demo。
- **算得清显存**：权重 / KV / 激活 / 优化器四本账，公式、图、计算器三处数字一致。
- **跑得通对齐**：SFT → RM → PPO → DPO → GRPO，每环一个最小实现和一张数据流图。
- **说得清瓶颈**：prefill 偏算力、decode 偏带宽的 roofline 判定，不用猜。

给三类人用：想从零写一遍 LLM 的工程师、要做容量规划的推理/训练同学、准备复现
RLHF/GRPO 论文但不想一上来就啃框架的学生。

## 仓库描述（可直接粘贴）

> 从零手写 LLM 与 RLHF：Transformer 组件、mini GPT、KV Cache / PagedAttention、
> 显存/算力/带宽三本账，以及 SFT → 奖励建模 → PPO → DPO → GRPO/RLVR 的可跑实现。
> 全部示例固定随机种子、带自检断言与真实输出，附离线单文件显存计算器。

**建议 topics**：`llm` `rl` `rlhf` `grpo` `dpo` `ppo` `from-scratch` `transformer`
`kv-cache` `gpu-memory` `tutorial`

## 目录

```
llm-rl-from-scratch/
├─ llm/        # 组件 → 组装 → mini LLM（各版本递进）+ 三本账
│  ├─ scratch/     # 20 个纯 numpy 模块（+ shared/ledger_core.py 共 21 个）
│  ├─ chapters/    # 形状、RoPE、Block、训练、KV、服务化、显存账
│  └─ notebooks/   # 已执行、带真实输出的 notebook
├─ rl/         # MDP/DP → 策略梯度 → PPO → DPO/GRPO 公式核对
│  ├─ scratch/     # 10 个 RL 校验脚本（numpy）
│  └─ chapters/
├─ rlhf/       # 单独成线：SFT → RM → PPO → DPO → GRPO/RLVR
│  ├─ numpy/       # 5 个可跑的最小实现（CPU 秒级）
│  ├─ torch_grpo/  # 3 个 torch 版本（bandit / char-LM / Qwen）
│  ├─ chapters/    # 每一环的数据流与损失函数
│  └─ notebooks/
├─ shared/     # 两边共用的账本 / 可视化 / 一键运行
│  ├─ ledger_core.py   # 唯一公式源：参数、KV、roofline、硬件常量
│  ├─ gen_figures.py   # 15 张图全部程序生成（SVG / matplotlib）
│  ├─ run_all.py       # 一条命令跑通全部
│  ├─ figures/  outputs/  docs/
├─ tools/      # 显存·算力·KV 计算器（单文件 HTML）+ 公式核对脚本
├─ README.md   LICENSE   .gitignore   requirements.txt
```

## 内容地图

| 主题 | 先看图 | 再跑 | 正文 |
|---|---|---|---|
| 张量形状直觉 | [03-tensor-shapes.svg](shared/figures/03-tensor-shapes.svg) | `python -m llm.scratch.tensor_strides` | [01-shapes](llm/chapters/01-shapes-and-components.md) |
| RoPE 推导 | [02-rope-rotation.svg](shared/figures/02-rope-rotation.svg) | `python -m llm.scratch.positional` | [02-rope](llm/chapters/02-rope.md) |
| Block 组装 / mini GPT | [01-transformer-block.svg](shared/figures/01-transformer-block.svg) | `python -m llm.scratch.transformer_block` | [03-block](llm/chapters/03-block-to-mini-gpt.md) |
| 训练闭环 | [10-training-memory.png](shared/figures/10-training-memory-vs-batch.png) | `python -m llm.scratch.training_loop` | [04-training](llm/chapters/04-training-loop.md) |
| KV Cache 与分页 | [04-kv-cache-paging.svg](shared/figures/04-kv-cache-paging.svg) | `python -m llm.scratch.paged_kv_sim` | [05-kv](llm/chapters/05-kv-cache-paging.md) |
| 推理服务化 / PD 分离 | [08-prefill-decode.svg](shared/figures/08-prefill-decode.svg) | `python -m llm.scratch.flash_decoding_sim` | [06-serving](llm/chapters/06-serving-prefill-decode.md) |
| 显存 / 算力 / 带宽账 | [07-roofline.png](shared/figures/07-roofline.png) | `python -m llm.scratch.inference_ledger` | [07-ledger](llm/chapters/07-memory-ledger.md) |
| MDP → DP → 策略梯度 | — | `python -m rl.scratch.dp_gridworld` | [rl/01](rl/chapters/01-mdp-to-dp.md) |
| PPO 裁剪 | [13-ppo-dataflow.svg](shared/figures/13-ppo-dataflow.svg) | `python -m rl.scratch.ppo_clip` | [rl/02](rl/chapters/02-policy-gradient-to-ppo.md) |
| SFT / RM | [11-sft](shared/figures/11-sft-dataflow.svg) · [12-rm](shared/figures/12-rm-dataflow.svg) | `python -m rlhf.numpy.sft` | [rlhf/README](rlhf/README.md) |
| DPO | [14-dpo-dataflow.svg](shared/figures/14-dpo-dataflow.svg) | `python -m rlhf.numpy.dpo` | [rl/03](rl/chapters/03-dpo-and-grpo-math.md) |
| GRPO / RLVR | [15-grpo-dataflow.svg](shared/figures/15-grpo-dataflow.svg) | `python -m rlhf.numpy.grpo` | [rl/03](rl/chapters/03-dpo-and-grpo-math.md) |

## 计算器：不是界面，是公式

`tools/memory_calculator.html` 只有一个文件、没有任何外部依赖。输入层数、隐藏维度、
头数、KV 头数、序列长度、精度、TP/PP/DP/ZeRO，输出：

- 权重 / 梯度 / 优化器 / 激活 / KV / 合计（每卡），以及能否放下；
- 剩余显存还能加多少路并发；
- prefill TTFT、decode TPOT、吞吐；
- 瓶颈判定：显存、带宽还是算力（按 `AI = FLOPs/Bytes` 与 `I* = P/β` 比较）；
- 每一项都给出对应的公式和代入后的数字。

公式与 `shared/ledger_core.py`、`llm/scratch/*_ledger.py` 同源。仓库里的
`tools/verify_calculator.py` 会把 HTML 中的 `compute()` 原样抽出来交给 Node 执行，
再和独立 Python 实现逐字段比对（7 组输入、13 个字段、相对误差 < 1e-9），
结果保存在 `shared/outputs/calculator-verification.txt`。

## 一键复现与真实输出

```bash
python shared/run_all.py              # 35/35 通过；每个 demo 的 stdout 存在 shared/outputs/
python shared/run_all.py --with-torch # 额外跑 3 个 torch GRPO 中的 2 个（需 torch）
```

notebook 已执行并保存输出：`llm/notebooks/`、`rl/notebooks/`、`rlhf/notebooks/`。

## 图的生成方式

15 张图全部由 `shared/gen_figures.py` 程序生成，不下载、不截图他人资料：

- 结构/数据流图 → 手写 SVG（`shared/visuals.py` 提供图元），矢量、可改文字；
- 显存阶梯、KV 增长、roofline、碎片率、训练显存曲线 → matplotlib PNG；
- 每张图的文件名、对应章节、复现命令见 [shared/docs/figures.md](shared/docs/figures.md)。

## 来源与取舍

两个旧仓库只作为素材来源，新项目**不搬运任何基于他人原稿改写的段落**。
保留的是可举证的原创实现与推导：RoPE 内积推导、张量形状、三本账、
PagedAttention/PD 分离笔记、numpy 算子 demo、RL 公式校验、miniGPT 全链路。
详细清单（含明确剔除项与理由）见 [shared/docs/provenance.md](shared/docs/provenance.md)。

## 许可

代码与文字均以 [MIT](LICENSE) 发布。仓库内不含模型权重、数据集与任何密钥；
`.gitignore` 已挡掉权重、`.env`、`debug.log`、虚拟环境与缓存目录。
