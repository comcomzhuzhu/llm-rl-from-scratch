# 图的生成方式

全部 15 张图由 `shared/gen_figures.py` 生成，不下载、不截图他人资料。

```bash
python -m shared.gen_figures
```

- 结构图 / 数据流图：手写 SVG，图元在 `shared/visuals.py`，文字可直接改；
- 定量图：matplotlib PNG，统一中文字体（Microsoft YaHei / SimHei / Noto Sans CJK SC），
  固定数据与坐标范围，重复运行字节级稳定。

| # | 文件 | 类型 | 生成函数 | 用在哪 |
|---|---|---|---|---|
| 1 | `01-transformer-block.svg` | 结构 | `fig_transformer_block` | llm/03 |
| 2 | `02-rope-rotation.svg` | 结构 + 曲线 | `fig_rope` | llm/02 |
| 3 | `03-tensor-shapes.svg` | 结构 | `fig_tensor_shapes` | llm/01 |
| 4 | `04-kv-cache-paging.svg` | 结构 | `fig_kv_paging` | llm/05 |
| 5 | `05-memory-ladder.png` | 定量 | `fig_memory_ladder` | README 首屏、llm/07 |
| 6 | `06-kv-growth.png` | 定量 | `fig_kv_growth` | llm/05 |
| 7 | `07-roofline.png` | 定量 | `fig_roofline` | llm/07 |
| 8 | `08-prefill-decode.svg` | 结构 | `fig_prefill_decode` | llm/06 |
| 9 | `09-paged-fragmentation.png` | 定量 | `fig_fragmentation` | llm/05 |
| 10 | `10-training-memory-vs-batch.png` | 定量 | `fig_train_memory` | llm/04 |
| 11 | `11-sft-dataflow.svg` | 数据流 | `_flow(...)` | rlhf/SFT |
| 12 | `12-rm-dataflow.svg` | 数据流 | `_flow(...)` | rlhf/RM |
| 13 | `13-ppo-dataflow.svg` | 数据流 | `_flow(...)` | rlhf/PPO、rl/02 |
| 14 | `14-dpo-dataflow.svg` | 数据流 | `_flow(...)` | rlhf/DPO、rl/03 |
| 15 | `15-grpo-dataflow.svg` | 数据流 | `_flow(...)` | rlhf/GRPO、rl/03 |

## 数据从哪来

| 图 | 数据来源 |
|---|---|
| 05 / 06 / 10 | `shared/ledger_core.py` 的 `ModelSpec`、`kv_bytes_per_token`；10 还调用 `optimization_ledger.memory` |
| 07 | `inference_ledger.prefill_budget / decode_budget` 与 `ledger_core.i_star` |
| 09 | `paged_kv_sim.fragmentation_compare` |
| 其余 | 代码中的常量与公式，不依赖运行结果 |

图 05 的 70B 是脚本内定义的 `ModelSpec`（L=80、d=8192、n_kv=8），
用于展示量级，不代表某个具体厂商模型。

## README 首屏预览图

`docs/figures/banner.png`（1280×640，社交预览比例）不在上面 15 张之列，由单独的
`shared/gen_banner.py` 程序生成：纯 matplotlib 图元拼版，无外部素材、无随机量。

```bash
python shared/gen_banner.py
```

- 深色底 `#0B1220`；标题用 DejaVu Sans Mono，副标题与命令面板用 Microsoft YaHei；
- 模块标签 `llm / rl / rlhf / tools` 与命令文本的坐标由 `_mono_width()` 按字号换算，
  改文案重跑即自动避让，不会重叠；
- 输出固定 1280×640，README 用相对路径 `docs/figures/banner.png` 引用。
