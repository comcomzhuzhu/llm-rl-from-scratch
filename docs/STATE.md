# 状态

> 本文件**覆盖写**：只回答「现在在哪、下一步、正在读哪些文件」，不记历史。
> 历史与论证去 `docs/DECISIONS.md`、`docs/decisions/`、`docs/raw/`。

## 现在在哪

- 分支 `main`，与 `origin/main` 同步；远端 `github.com/comcomzhuzhu/llm-rl-from-scratch`。
- 最新提交：项目记忆骨架（`AGENTS.md`、`docs/`、`tools/check_memory.py`、`.githooks/pre-commit`）。
- 上一提交：`0584bc5` README 首屏预览图 `docs/figures/banner.png`。
- 可执行状态：`python shared/run_all.py` → **35/35 通过**（2026-12-02 实测，Python 3.13.13）。
- 计算器：7 组 × 13 字段与独立 Python 实现一致，最大相对误差 `0.00e+00`。
- 已知脏点：跑完 `run_all.py` 会重写 `shared/outputs/*.txt`（含耗时），工作区随即 dirty；
  已回滚，未提交。

## 下一步

1. 给 GitHub 仓库补 About 描述与 topics（词表见 D-004）。
2. 决定是否启用 `.githooks`（`git config core.hooksPath .githooks`）以及是否加 CI 跑
   `tools/check_memory.py`。
3. `rlhf/torch_grpo/grpo_qwen.py` 补依赖说明（transformers/peft + 权重来源），或移入
   `experimental/`。
4. 收敛 notebook 与 `chapters/` 的重复叙述。
5. 若继续新增决策，按 D-006 起追加，并在 `docs/INDEX.md` 登记新文档。

## 正在读 / 正在改的文件

- 正在读：`docs/INDEX.md`（定位入口）、`docs/DECISIONS.md`（决策表）。
- 正在改：无。当前工作区干净，可以安全从 `main` 起步。
