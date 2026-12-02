# 决策记录

只追加，不改写。新决策追加在表末与正文末尾；推翻旧决策时新增一条并在正文里写「取代 D-xxx」。

| ID | 日期 | 一句话 | 全文 |
|---|---|---|---|
| D-001 | 2026-12-01 | 新仓库只收可举证原创，不收任何改写原文 | 本文 §D-001 |
| D-002 | 2026-12-01 | 推理激活改为 `2·B·T·d`，训练保留 `34·B·T·L·d` | [decisions/D-002-memory-activation-formula.md](decisions/D-002-memory-activation-formula.md) |
| D-003 | 2026-12-01 | 代码与文字统一以 MIT 发布 | 本文 §D-003 |
| D-004 | 2026-12-01 | 命名 `llm-rl-from-scratch`，topics 按检索意图挑 | 本文 §D-004 |
| D-005 | 2026-12-01 | 提交身份统一为 `alex <comcomzhuzhu@163.com>` | 本文 §D-005 |

---

## D-001 只收可举证原创，不收改写原文

**背景**：仓库内容来自两个旧本地仓库（`D:\pyproject\llm`、`D:\pyproject\Reinforcement_Learning`）。
源码里 grep 到 20 多处「原文档」「在原文档基础上补充」「吸收课件」这类标记，说明相当一部分
markdown 是二手改写，无法逐段举证原创性；旧仓库又都没有 LICENSE。

**被否掉的方案**：

- *整仓搬迁*：一次性搬过来最省事，但把无法举证的段落和旧目录结构一起带进新仓库，公开后
  版权归属说不清。
- *搬迁 + 删掉敏感文件*：只处理 `.env`/日志，改写段落仍然在里面，问题没解决。
- *保留原文只改标题*：等于换个壳继续发布他人内容。

**决定**：只收「可举证的原创实现与推导」——RoPE 内积推导、张量形状、三本账、
PagedAttention/PD 分离笔记、numpy 算子 demo、RL 公式校验、miniGPT 全链路；正文全部重写，
按「代码 + 图」组织；图全部程序生成，不用旧截图。

**落地**：`shared/docs/provenance.md` 用两张表分别写「收进来的（数量/位置/说明）」与
「明确不收的（内容/处理/理由）」；权重、`.env`、`debug.log`、`.venv`、缓存由 `.gitignore` 拦截。

**影响**：以后任何新增内容都要能指到「这段是我写的、这段能跑、这段有断言」；做不到就不入库。

---

## D-002 推理激活公式修正（摘要）

**背景**：计算器初版把推理激活写成 `2·B·T·d·L`，把每一层的 `[B,T,d]` 缓冲都累加。
推理是逐层串行、缓冲复用，乘 `L` 会把显存高估一个量级，导致 8B/32K 在 32 GB 卡上被误判「放不下」。

**决定**：推理 `act = 2·B·T·d·bytes`；训练保留 `act = 34·B·T·L·d·bytes`（开梯度检查点再 ×0.35）。

**影响**：Qwen3-8B / 32K / bf16 的每卡合计从 38.57 GB 变为 23.10 GB，判定由「放不下」变为
「放得下（可用 28.80 GB）」。

**为什么还要单独开一篇**：被否方案的理由、两项口径的物理依据、数值差异为何不等于激活差、
以及验证链路（抽 JS `compute()` 交给 Node 再与 Python 比对）都需要完整保留，不能压缩成三行。
全文见 [decisions/D-002-memory-activation-formula.md](decisions/D-002-memory-activation-formula.md)，
当时的现场数据见 [raw/2026-12-02-calculator-formula-fix.md](raw/2026-12-02-calculator-formula-fix.md)。

---

## D-003 采用 MIT 许可

**背景**：两个旧仓库都没有 LICENSE。仓库要公开到 GitHub，没有许可等于「保留一切权利」，
别人连 fork 学习都有顾虑。

**被否掉的方案**：

- *Apache-2.0*：专利授权与 NOTICE 流程对教学仓库偏重，且与「随便改随便跑」的定位不符。
- *GPL-3.0*：传染性会阻止读者把片段摘进自己的项目，与教学目的冲突。
- *不加许可*：默认全保留，等于不可用。

**决定**：MIT，版权行写 `Copyright (c) 2026 llm-rl-from-scratch contributors`（`LICENSE`）。

**影响**：可自由复制、修改、再发布，只需保留版权与许可声明。旧仓库整理进来的代码权利人为
同一作者；未来若引入第三方代码，必须单独标注来源与许可，不得混入本仓库的 MIT 声明
（见 `shared/docs/provenance.md` 的「许可说明」）。

**没做的事**：没有给每个源文件加 SPDX 头，保持正文可读性优先。

---

## D-004 项目命名与 topics 策略

**背景**：候选名有 `from-scratch-llm-rl`、`llm-and-rlhf`、`llm-rl-from-scratch`。

**决定**：用 `llm-rl-from-scratch`。

- GitHub 的搜索与列表排序按仓库名从左读，主题词前置命中率更高：`llm`、`rl` 打头，
  `from-scratch` 作定语收尾，读起来也像一句话；
- 与 README 主标题、首屏 banner、包结构（`llm/`、`rl/`、`rlhf/`）保持一致，不用二次解释；
- topics 取 11 个：`llm` `rl` `rlhf` `grpo` `dpo` `ppo` `from-scratch` `transformer`
  `kv-cache` `gpu-memory` `tutorial`，按「别人会怎么搜」排，不堆同义词。

**备注**：远程地址用 `ssh.github.com:443`（22 端口受限时的稳妥通道），仓库归属
`comcomzhuzhu`，README 里给出可直接粘贴的仓库描述。

---

## D-005 提交身份统一为本人

**背景**：仓库首个提交由工具以 `trae <solo-agent@trae.ai>` 创建。用户要求作者是本人，
并且「以后都用这个身份」。

**决定**：

- `git config --global user.name "alex"`、`user.email "comcomzhuzhu@163.com"`；
- 同时在仓库内写入同值的 repo-local 配置，保证该仓库提交一定用这个身份（局部优先于全局）。

**操作**：`git commit --amend --author="alex <comcomzhuzhu@163.com>" --no-edit`
（`1b23682` → `6d8606c`），committer 也随之为 `alex`；推送用
`git push --force-with-lease`，未使用 `--force`。

**影响**：历史只动过这一次 amend，没有改写其他提交；此后所有提交（包括工具代为提交）
都不再使用 trae 身份，也不再追加 `Assisted-by: trae` 标记。
