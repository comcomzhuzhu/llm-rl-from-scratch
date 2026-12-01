# RLHF 总览：五环如何接起来

> 代码：[rlhf/numpy](../numpy/) · 数据流图：[11](../shared/figures/11-sft-dataflow.svg)–[15](../shared/figures/15-grpo-dataflow.svg)

## 一张表看全链路

| 环节 | 输入 | 输出 | 损失/目标 | 显存特点 |
|---|---|---|---|---|
| SFT | 指令 + 回答 | π_SFT | 回答段交叉熵（mask prompt） | 与预训练相同 |
| RM | 同一 prompt 的偏好对 | r_φ | Bradley-Terry 成对 log-sigmoid | 多一个标量头 |
| PPO | prompt + RM + π_ref | π_θ | clip 比率 × 优势 + KL | 4 个模型，最重 |
| DPO | 偏好对 + π_ref | π_θ | 对 log(π/π_ref) 做分类 | 2 个模型，无采样 |
| GRPO | prompt + 可验证奖励 | π_θ | PPO 目标，组内标准化优势 | 2 个模型，无 value |

## 三条容易踩的线

1. **SFT 的 mask**：prompt 段 label 必须是 `-100`，否则模型会去背题面。
2. **RM 的尺度**：奖励只在同一 prompt 的两个回答之间有比较意义，绝对分值没有校准含义；
   偏好标签自带噪声，排序准确率存在贝叶斯上限。
3. **GRPO 的零方差组**：一组回答全对或全错时 `std=0`，优势全为 0，必须跳过该组，
   否则会把数值噪声当成信号。

## 从玩具到真实模型

五个 numpy 实现都做了「小模型 + 手推梯度」，换成 Transformer 时：

- 损失形式不变，只是 `log π(y|x)` 改成对回答段 token 求和；
- PPO 需要额外挂一个 value head；
- DPO/GRPO 仍然只需要策略与参考模型；
- 显存与吞吐回到 `llm/chapters/07-memory-ledger.md` 的三本账。

`rlhf/torch_grpo/` 里是同一套算法的 torch 版本，可用于对照实现细节。
