# 02 策略梯度与 PPO：从 REINFORCE 到裁剪

> 图：[13-ppo-dataflow.svg](../../shared/figures/13-ppo-dataflow.svg)
> 可跑：`python -m rl.scratch.policy_gradient`、`python -m rl.scratch.gae`、
> `python -m rl.scratch.ppo_clip`、`python -m rlhf.numpy.ppo`

## 策略梯度定理

```
∇J(θ) = E_{s~d^π, a~π}[ ∇log π_θ(a|s) · Â(s,a) ]
```

`Â` 可以是回报、Q、优势或 TD 误差；减去一个只依赖状态的基线 `b(s)` 不改变期望，
但能显著降方差。`policy_gradient.py` 同时算了「精确梯度」和「采样梯度」，
并验证基线无偏、方差下降。

## GAE：优势的偏差-方差旋钮

```
δ_t = r_t + γ V(s_{t+1}) − V(s_t)
Â_t = Σ_{l=0}^{∞} (γλ)^l δ_{t+l}
```

λ=0 退化为一步 TD 误差（低方差、高偏差），λ=1 退化为 Monte Carlo 优势（高方差、零偏差）。
`gae.py` 用递推与展开两种写法对照，结果逐元素相等。

## PPO 的裁剪目标

```
ρ_t = π_θ(a_t|s_t) / π_old(a_t|s_t)
L = − E[ min(ρ_t Â_t, clip(ρ_t, 1−ε, 1+ε) Â_t) ] + β·KL(π_θ‖π_ref)
```

- 比值在 `1±ε` 内时梯度正常；超出后梯度被截断，防止一次更新走太远。
- KL 项把策略拉在参考模型附近，RLHF 里参考模型就是 SFT 模型。
- 价值网络只在训练时用，推理时丢掉。

`ppo_clip.py` 用有限差分验证梯度：信任域外梯度为 0，裁剪与 KL 惩罚互相独立。
`rlhf/numpy/ppo.py` 是一个完整的上下文赌博机训练循环，包含优势归一化、
自适应 KL 学习率与熵奖励，最终收敛到最优策略的 99%。

## 真实输出（节选）

```text
PPO（上下文赌博机，4 个 prompt × 4 个回答）
  最优策略的期望回报 = 4.000
  初始策略的期望回报 = 1.125
  iter   0 | 期望回报  1.147 | 裁剪比例 0.0% | KL=0.0000 | lr=0.0750
  iter 200 | 期望回报  3.976 | 裁剪比例 0.0% | KL=0.0000 | lr=0.2000

最终期望回报 = 3.976（与最优差 0.6%）
学到的贪心动作（每个 prompt） = [0, 1, 2, 3]
```

裁剪比例为 0 说明步长足够小、没有触发裁剪；把学习率调大或增加复用 epoch 就会出现
非零裁剪比例。完整输出见 `shared/outputs/rlhf_numpy_ppo.txt`。

下一步：[03 DPO 与 GRPO 的数学](03-dpo-and-grpo-math.md)。
