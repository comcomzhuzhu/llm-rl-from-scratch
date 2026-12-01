# 来源与取舍

新项目 `llm-rl-from-scratch` 是**重新组织**，不是把两个旧仓库搬过来。
两个旧仓库（`D:\pyproject\llm`、`D:\pyproject\Reinforcement_Learning`）只作为素材来源，
全程只读，未做任何修改。

## 收进来的：可举证的原创代码与推导

| 类别 | 数量 | 位置 | 说明 |
|---|---|---|---|
| LLM numpy 模块 | 20 | `llm/scratch/` | 形状/步长、矩阵乘、激活、归一化、位置、注意力、FFN、Block、采样、autograd、训练循环、分页 KV、Flash Decoding、量化、两份账本、两份算子校验 |
| 账本核心 | 1 | `shared/ledger_core.py` | 参数/KV/roofline/硬件常量的唯一来源 |
| RL 校验脚本 | 10 | `rl/scratch/` | DP、SARSA/Q、TD(λ)、线性发散、策略梯度、GAE、PPO clip、SAC、DPO/GRPO 公式核对、公共工具 |
| RLHF 最小实现 | 5 | `rlhf/numpy/` | SFT、奖励建模、PPO、DPO、GRPO，均为本次新写 |
| torch GRPO | 3 | `rlhf/torch_grpo/` | bandit、char-LM、Qwen 三个版本 |
| 正文 | 10 章 | `llm/chapters/`、`rl/chapters/`、`rlhf/` | 全部重写，按「代码 + 图」组织 |
| 图 | 15 | `shared/figures/` | 全部程序生成，无外部素材 |

代码层面保留了原来的公开接口与自检断言；只做了三类必要清理：

1. 把指向旧文档编号的注释（`09_ledger`、`§2.3`、`learning/code/...`）改成新工程内的路径；
2. 删掉 `try/except ImportError` 的旧路径兜底，统一用包内相对导入；
3. 修正少量跨仓库复制后失效的导入与命令行示例。

## 明确不收的：无法判定原创或不应公开的内容

| 内容 | 处理 | 理由 |
|---|---|---|
| 以「原文档」「原稿」为基础改写的 markdown 段落 | **全部不收** | 源仓库 grep 到 20+ 处「原文档 / 在原文档基础上补充 / 吸收课件」，无法逐段举证原创性 |
| `notes/new-rl-tutorial` 等外部教程笔记 | **全部不收** | 他人教程的笔记，版权归属不清 |
| 旧仓库的章节编号与目录结构 | **不复用** | 避免把「改写稿」的结构带进新仓库 |
| 注意力/FFN/训练流程的叙述性原文 | **重写** | 只保留可举证的推导（RoPE 内积、形状、账本），其余改成代码 + 图 |
| 模型权重（`.pt`/`.safetensors`/`.bin`/`.arrow`） | **不收** | 体积大、许可复杂、可用性差 |
| `.env`、`debug.log`、`.venv`、缓存目录 | **不收** | 过程文件与密钥风险；`.gitignore` 已挡 |
| `migrate_obsidian.py` | **不收** | 个人笔记迁移工具，与主题无关 |
| `check_math.py` | **不收** | 旧文档的公式检查器，新项目由各脚本自带断言替代 |
| 旧仓库的截图/图片 | **不收** | 来源不可考；新图全部程序生成 |

## 关于 3 个 torch GRPO 脚本

三个脚本作为「同一算法的框架版」保留：

- `grpo_bandit.py`、`grpo_char_lm.py`：本机已用 CPU torch 实跑通过，输出见
  `shared/outputs/rlhf_torch_grpo_*.txt`；
- `grpo_qwen.py`：需要 `transformers`/`peft` 与 Qwen 权重，**未在本机执行**，
  也不在 `run_all.py` 默认清单中。保留代码是为了展示 LoRA + GRPO 的完整接线，
  权重请自行从官方渠道获取。

## 许可说明

两个旧仓库没有 LICENSE。新仓库的代码与文字由本项目以 MIT 发布（见根目录 `LICENSE`）；
对于从旧仓库整理进来的代码，权利人为同一作者。若未来引入第三方代码，必须单独标注
来源与许可，不能混入本仓库的 MIT 声明。
