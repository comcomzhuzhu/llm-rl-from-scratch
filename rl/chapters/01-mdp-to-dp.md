# 01 MDP → 动态规划 → 时序差分

> 可跑：`python -m rl.scratch.dp_gridworld`、`python -m rl.scratch.sarsa_qlearning`、
> `python -m rl.scratch.td_lambda`

## 一个 MDP 由五件事定义

`(S, A, P, R, γ)`：状态、动作、转移、奖励、折扣。策略 `π(a|s)` 的价值满足贝尔曼期望方程：

```
V^π(s) = Σ_a π(a|s) [ R(s,a) + γ Σ_s' P(s'|s,a) V^π(s') ]
```

最优价值满足贝尔曼最优方程（把期望换成 max）：

```
V*(s) = max_a [ R(s,a) + γ Σ_s' P(s'|s,a) V*(s') ]
```

`dp_gridworld.py` 用一个小网格世界把策略评估、策略迭代、值迭代跑了一遍，
并用贝尔曼残差 `max|V − T V|` 验证收敛。

## 无模型：TD 与 SARSA

不知道 `P` 时，用采样代替期望：

```
TD 误差：δ_t = r_t + γ V(s_{t+1}) − V(s_t)
SARSA：  Q(s,a) ← Q(s,a) + α [ r + γ Q(s',a') − Q(s,a) ]
```

SARSA 是 on-policy，Q-learning 把 `Q(s',a')` 换成 `max_a' Q(s',a')`，变成 off-policy。
`td_lambda.py` 验证了 λ-return 的恒等式、λ=0/1 两个端点，以及「前向视图 ≡ 后向迹」。

## 为什么这些是 RLHF 的底座

PPO 的 GAE、DPO 的偏好建模、GRPO 的组内优势，全都可以在这几个式子上推出来。
先把这里的符号和递推写顺，后面读 PPO/GRPO 的损失函数就不会卡在记号上。

下一步：[02 策略梯度与 PPO](02-policy-gradient-to-ppo.md)。
