# 索引

只登记「值得被找到」的入口，按主题归并，不逐文件罗列（仓库共 131 个文件）。
用法：`rg -n "关键词" docs/INDEX.md` 找到行，再按锚点打开对应文件的具体位置。

| 路径 | 一句话 | 关键锚点 |
|---|---|---|
| [AGENTS.md](../AGENTS.md) | AI 入口：读取协议、地图、状态、最近决策 | 「读取协议」「地图」「当前状态」 |
| [README.md](../README.md) | 项目总览、三行跑通、内容地图、计算器说明 | L11 三行跑通、L67 内容地图、L84 计算器 |
| [docs/DECISIONS.md](DECISIONS.md) | 决策索引表 + 5 条决策全文 | D-001 … D-005 |
| [docs/STATE.md](STATE.md) | 覆盖写的当前状态：现在在哪、下一步、正在读什么 | 「现在在哪」「下一步」 |
| [docs/decisions/D-002-memory-activation-formula.md](decisions/D-002-memory-activation-formula.md) | 推理激活公式修正的完整论证 | 「被否掉的方案」「最终口径」「影响」「验证方式」 |
| [docs/raw/2026-12-02-calculator-formula-fix.md](raw/2026-12-02-calculator-formula-fix.md) | 当时的新旧数值对照与校验方式（只追加） | 「数值对照」「校验方式」 |
| `llm/chapters/` | 7 章正文：形状、RoPE、Block、训练、KV、服务化、显存账 | `01-shapes-and-components.md` … `07-memory-ledger.md` |
| `llm/scratch/` | 20 个纯 numpy 模块，含 2 份算子校验 | `attention.py`、`paged_kv_sim.py`、`verify_infer_ops.py` |
| `llm/notebooks/` | 3 个已执行、带真实输出的 notebook | `03_ledgers.ipynb`（三本账 + 图） |
| `rl/chapters/` | 3 章：MDP→DP、策略梯度→PPO、DPO/GRPO 数学 | `03-dpo-and-grpo-math.md` |
| `rl/scratch/` | 10 个 RL 校验脚本（numpy） | `ppo_clip.py`、`gae.py`、`dpo_grpo.py` |
| `rlhf/numpy/` | SFT / RM / PPO / DPO / GRPO 最小实现，CPU 秒级 | `sft.py`、`grpo.py` |
| `rlhf/torch_grpo/` | 3 个 torch 版本；只有 `grpo_qwen.py` 未实测 | `grpo_bandit.py`、`grpo_qwen.py` |
| [rlhf/README.md](../rlhf/README.md) | 对齐线总览：每一环的数据流与损失 | 「SFT」「奖励模型」「GRPO」 |
| [shared/ledger_core.py](../shared/ledger_core.py) | 唯一公式源：参数、KV、roofline、硬件常量 | L80 `ModelSpec`、L191 `i_star`、L226 `kv_bytes_per_token` |
| [shared/run_all.py](../shared/run_all.py) | 一键跑 35 个示例 + 出图 + 校验计算器 | L24 `NUMPY_DEMOS`、`--with-torch` |
| [shared/gen_figures.py](../shared/gen_figures.py) | 15 张图全部程序生成（SVG + matplotlib） | 见 [shared/docs/figures.md](../shared/docs/figures.md) |
| [shared/gen_banner.py](../shared/gen_banner.py) | README 首屏 1280×640 预览图 | `build()` |
| [shared/visuals.py](../shared/visuals.py) | SVG 图元与排版工具 | `_flow(...)` 系列 |
| [shared/docs/verification.md](../shared/docs/verification.md) | 验证记录：35/35、计算器 7 组、公式修正前后 | §3.1 修正记录、§4 浏览器实测 |
| [shared/docs/provenance.md](../shared/docs/provenance.md) | 来源与取舍：收什么、明确不收什么及理由 | 「明确不收的」表 |
| [shared/docs/figures.md](../shared/docs/figures.md) | 15 张图 + banner 的文件名/章节/生成函数对照 | L13 表格、末节 banner |
| `shared/outputs/` | 每个 demo 的真实 stdout 与 `run-summary.txt` | `calculator-verification.txt` |
| `shared/figures/` | 15 张已生成的图（9 SVG + 6 PNG） | `05-memory-ladder.png`、`15-grpo-dataflow.svg` |
| [tools/memory_calculator.html](../tools/memory_calculator.html) | 零依赖离线显存计算器 | L185–299 CALC-CORE、L384 推理假设文案 |
| [tools/verify_calculator.py](../tools/verify_calculator.py) | 抽取 HTML 的 `compute()` 交给 Node，与 Python 逐字段对照 | L29 `py_compute`、L92 `CASES`、L180 `main` |
| [.githooks/pre-commit](../.githooks/pre-commit) | 提交前调用 `check_memory.py` | `git config core.hooksPath .githooks` 启用 |
| [tools/check_memory.py](../tools/check_memory.py) | 记忆骨架一致性检查（4 项） | `check_agents_lines` 等四个函数 |
| `requirements.txt` / [LICENSE](../LICENSE) / `.gitignore` | 依赖 / MIT 许可 / 权重与密钥拦截规则 | `.gitignore` 首节「模型权重与训练产物」 |

## 维护约定

- 新增 `docs/decisions/*.md` 必须同时登记到本文件或 `docs/DECISIONS.md`，否则
  `python tools/check_memory.py` 会失败。
- 本表只写主题级入口；单个 `.py` 的存在与否靠 `llm/scratch/`、`rl/scratch/` 等目录概括。
