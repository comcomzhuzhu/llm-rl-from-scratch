# 03 DPO 与 GRPO：把 RLHF 折叠成分类损失

> 图：[14-dpo-dataflow.svg](../../shared/figures/14-dpo-dataflow.svg)、
> [15-grpo-dataflow.svg](../../shared/figures/15-grpo-dataflow.svg)
> 可跑：`python -m rlhf.numpy.dpo`、`python -m rlhf.numpy.grpo`、`python -m rl.scratch.dpo_grpo`

## DPO 的出发点

RLHF 的最优策略有闭式解：

```
π*(y|x) = (1/Z(x)) · π_ref(y|x) · exp(r(x,y)/β)
```

反解奖励：

```
r(x,y) = β log(π*(y|x)/π_ref(y|x)) + β log Z(x)
```

把 `r` 代入 Bradley-Terry 偏好模型，`log Z(x)` 在成对相减时消掉：

```
L_DPO = − log σ( β[ log(π_θ(y_w)/π_ref(y_w)) − log(π_θ(y_l)/π_ref(y_l)) ] )
```

于是不需要奖励模型、不需要在线采样，一次前向就能更新。
`dpo.py` 先验证闭式解能精确还原奖励（误差 4e-16），再验证 Z 消去与梯度，
最后在有限回答空间上把偏好准确率从 73% 提到 80%（该数据分布的贝叶斯上限约 79%）。

## GRPO：去掉价值网络

PPO 需要价值网络估计基线；GRPO 用「同一 prompt 的一组回答」的组内统计量代替：

```
Â_i = (r_i − mean(r_1..G)) / (std(r_1..G) + ε)
```

其余目标与 PPO 相同（ratio + clip + KL）。两个必须注意的点：

1. 组内奖励全相同（比如全对或全错）时 `std=0`，优势全为 0，**跳过该组**；
2. 奖励要可验证（exact match、单元测试、规则校验），否则又得回到奖励模型。

`grpo.py` 在 16 道算术题上做 RLVR：初始贪心准确率 0%（均匀策略恰好一个都没押中），
训练 50 步后贪心准确率 100%；`torch_grpo/grpo_bandit.py` 与 `grpo_char_lm.py`
是同一算法的 torch 版本。

## 三者怎么选

| | 需要奖励模型 | 需要价值网络 | 在线采样 | 典型场景 |
|---|---|---|---|---|
| PPO | 是 | 是 | 是 | 通用 RLHF，工程最重 |
| DPO | 否 | 否 | 否 | 有高质量偏好对，离线训练 |
| GRPO | 否（可验证奖励） | 否 | 是（组采样） | 数学/代码等 RLVR |

返回 [RLHF 总览](../../rlhf/README.md)。
