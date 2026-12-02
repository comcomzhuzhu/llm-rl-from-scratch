# AGENTS.md

给 AI 协作者（以及过几周回来的自己）的入口文件。只读这一份就能知道「该去看哪里」，
细节一律按需展开。

## 读取协议

三层展开，先索引后展开：

1. **开场**：只读本文件，拿到地图、当前状态、最近决策。
2. **定位**：不确定某主题写在哪，先 `rg -n "关键词" docs/INDEX.md`，从指针表拿到
   「路径 + 一句话 + 关键锚点」，再只打开那一个文件。
3. **展开**：要论证过程，按锚点行号读 `docs/decisions/*.md`；要看当时的现场数据，
   读 `docs/raw/*.md`（只追加、不改写）。

**不要一次性读全仓库，先索引后展开。**
`docs/DECISIONS.md` 是「索引 + 全量正文」的合并视图，`docs/decisions/` 是单条决策的
深挖；两者不互相抄写，深挖文档只写论证。

## 地图

| 路径 | 是什么 | 入口 / 命令 |
|---|---|---|
| `llm/` | 张量 → 组件 → mini GPT，附显存/算力/带宽三本账 | `llm/chapters/`、`python shared/run_all.py` |
| `rl/` | MDP/DP → 策略梯度 → PPO → DPO/GRPO 的公式核对 | `rl/chapters/`、`python -m rl.scratch.dp_gridworld` |
| `rlhf/` | SFT → RM → PPO → DPO → GRPO 最小实现（numpy + torch） | `rlhf/README.md`、`python -m rlhf.numpy.grpo` |
| `shared/` | 公式唯一来源与全部产物：账本、出图、一键运行 | `shared/ledger_core.py`、`shared/run_all.py` |
| `tools/` | 零依赖单文件显存计算器 + 公式核对脚本 | `tools/memory_calculator.html`、`python tools/verify_calculator.py` |
| `docs/` | 项目记忆：索引 → 决策 → 状态 → 原始记录 | `docs/INDEX.md` |

一条命令跑全部：`python shared/run_all.py`（35 个示例 + 15 张图 + 计算器校验）。

## 当前状态

- 远端：`github.com/comcomzhuzhu/llm-rl-from-scratch`，分支 `main`，SSH 走 443 端口。
- 最新提交：本文件所在的「项目记忆骨架」提交；上一提交 `0584bc5` 为 README 首屏图。
- 2026-12-02 实测：`python shared/run_all.py` → **35/35 通过**（Python 3.13.13）。
- 计算器：7 组输入 × 13 字段，与独立 Python 实现相对误差 `0.00e+00`。
- 未实测：`rlhf/torch_grpo/grpo_qwen.py`（缺 transformers/peft 与 Qwen 权重）。
- 可选下一步：补仓库 topics/描述、给 `check_memory.py` 加 CI、收敛 notebook 与正文重复。

## 最近决策

- **D-001** 新仓库只收可举证原创，不收任何改写原文 —— `docs/DECISIONS.md` 的 D-001 节
- **D-002** 推理激活改为 `2·B·T·d`，训练保留 `34·B·T·L·d` —— [全文](docs/decisions/D-002-memory-activation-formula.md)
- **D-003** 代码与文字统一以 MIT 发布 —— [LICENSE](LICENSE)、D-003 节
- **D-004** 命名 `llm-rl-from-scratch`，topics 按检索意图挑 —— D-004 节
- **D-005** 提交身份统一为 `alex <comcomzhuzhu@163.com>`（全局 + 仓库级） —— D-005 节

## 待裁决

1. 是否把 `check_memory.py` 接进 GitHub Actions（目前只有本地 pre-commit）。
2. `run_all.py` 会重写 `shared/outputs/*.txt`（含耗时），每次跑完工作区都 dirty，是否只提交汇总。
3. `grpo_qwen.py` 是补依赖说明，还是移到 `experimental/`。
4. 本机尚未执行 `git config core.hooksPath .githooks`，是否正式启用钩子。
5. notebook 与 `chapters/` 的内容重叠是否需要收敛。

## 提交前检查

```bash
git config core.hooksPath .githooks   # 启用一次即可
python tools/check_memory.py          # 手动跑：行数上限 / 决策 ID 重复 / decisions 登记 / 相对链接
```

`docs/STATE.md` 覆盖写「现在在哪」，`docs/DECISIONS.md` 与 `docs/raw/` 只追加。
