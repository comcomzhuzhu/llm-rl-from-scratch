# RLHF：五环可跑的最小实现

这里不是「调 TRL」，而是每一环都用 numpy 手写一遍，并把关键公式做成断言。
全部在 CPU 上秒级跑完，固定随机种子，输出保存在 `shared/outputs/`。

| 环节 | 最小实现 | 需要什么 | 数据流图 | 真实结果 |
|---|---|---|---|---|
| 1 SFT | [`numpy/sft.py`](numpy/sft.py) | 指令 + 回答，loss mask | [11-sft](../shared/figures/11-sft-dataflow.svg) | 回答段准确率 100% |
| 2 奖励建模 | [`numpy/reward_model.py`](numpy/reward_model.py) | 同一 prompt 的偏好对 | [12-rm](../shared/figures/12-rm-dataflow.svg) | 测试排序 77%（上限 81.6%） |
| 3 PPO | [`numpy/ppo.py`](numpy/ppo.py) | 策略、参考、奖励、价值 | [13-ppo](../shared/figures/13-ppo-dataflow.svg) | 期望回报 1.125 → 3.976 / 4.0 |
| 4 DPO | [`numpy/dpo.py`](numpy/dpo.py) | 偏好对 + 参考模型 | [14-dpo](../shared/figures/14-dpo-dataflow.svg) | 偏好准确率 73% → 80% |
| 5 GRPO/RLVR | [`numpy/grpo.py`](numpy/grpo.py) | 可验证奖励（exact match） | [15-grpo](../shared/figures/15-grpo-dataflow.svg) | 算术题 0% → 100% |

## 一条命令

```bash
python -m rlhf.numpy.sft
python -m rlhf.numpy.reward_model
python -m rlhf.numpy.ppo
python -m rlhf.numpy.dpo
python -m rlhf.numpy.grpo
```

或者从仓库根目录：

```bash
python shared/run_all.py
```

## 每一环在做什么

1. **SFT**：把「指令 + 回答」拼成一条序列，prompt 段 label 置 `-100`，只对回答段算交叉熵。
   玩具模型用线性 softmax，是为了让梯度可手推；换成 Transformer 时，损失与 mask 不变。
2. **RM**：Bradley-Terry 成对损失 `−log σ(r_w − r_l)`，只学分差，绝对分值没有校准含义。
   偏好标签本身带 σ 噪声，所以排序准确率有贝叶斯上限，脚本会把上限一起打印出来。
3. **PPO**：采样 → 奖励 → 优势 → ratio/clip → KL。包含优势归一化、自适应 KL 控制器、
   熵奖励；价值网络用表格基线替代，便于在 CPU 上跑完。
4. **DPO**：用闭式解把奖励消掉，得到只依赖 `log(π/π_ref)` 的分类损失。脚本先验证
   `β log(π*/π_ref) + β logZ = r`，再训练，并报告偏好准确率与上限。
5. **GRPO**：同一 prompt 采样 G 条，组内标准化当优势。奖励全同时 `std=0`，该组跳过。
   算术题用 exact match 作可验证奖励，不需要奖励模型。

## torch 版本（可选）

`torch_grpo/` 放了三个同一算法的 torch 实现：

- `grpo_bandit.py`：上下文赌博机，秒级，验证 ratio/clip 链路；
- `grpo_char_lm.py`：字符级自回归 LM，CPU 约 10 秒；
- `grpo_qwen.py`：Qwen 级模型 + LoRA，需要 `transformers`/`peft` 与本地权重。

前两个在 `pip install torch` 后可直接跑：

```bash
python -m rlhf.torch_grpo.grpo_bandit
python -m rlhf.torch_grpo.grpo_char_lm
```

`grpo_qwen.py` 不在 `run_all.py` 的默认清单里：它需要下载模型权重，而仓库明确不收录
权重文件。代码保留，依赖与启动方式见文件头注释。

## 阅读顺序

1. [RL 基础：MDP 与策略梯度](../rl/chapters/01-mdp-to-dp.md)
2. [PPO：从 REINFORCE 到裁剪](../rl/chapters/02-policy-gradient-to-ppo.md)
3. [DPO 与 GRPO 的数学](../rl/chapters/03-dpo-and-grpo-math.md)
4. 本目录 `numpy/` 下的五个脚本
