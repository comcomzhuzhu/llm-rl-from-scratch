# 验证记录

环境：Windows / Python 3.13.13 / numpy 2.5.4 / matplotlib 3.11.2 /
torch 2.15.0+cpu / Node v24.22.1。所有命令在仓库根目录执行。

## 1. 一键运行

```bash
python shared/run_all.py
```

结果：**35/35 通过**；图重新生成成功；计算器校验通过。
每个模块的完整 stdout/stderr 与耗时在 `shared/outputs/<module>.txt`，
汇总在 `shared/outputs/run-summary.txt`。

覆盖范围：

- `llm/scratch` 20 个模块（含两份 `verify_*` 算子校验）；
- `rl/scratch` 10 个模块；
- `rlhf/numpy` 5 个环节；
- `shared/gen_figures.py` 15 张图；
- `tools/verify_calculator.py` 7 组公式对照。

torch 部分另行执行（见第 4 节）。

## 2. notebook 真实执行

5 个 notebook 已用 `nbclient` 在本地内核执行，输出已写入 `.ipynb`：

| notebook | 内容 |
|---|---|
| `llm/notebooks/01_components.ipynb` | 形状、归一化、RoPE、注意力、FFN |
| `llm/notebooks/02_mini_llm_and_kv.ipynb` | Block、分页 KV、Flash Decoding |
| `llm/notebooks/03_ledgers.ipynb` | 推理/训练账本 + 三张图 |
| `rl/notebooks/01_rl_basics.ipynb` | DP、策略梯度、PPO clip、DPO/GRPO 公式 |
| `rlhf/notebooks/01_rlhf_pipeline.ipynb` | SFT → RM → PPO → DPO → GRPO |

## 3. 计算器：7 组输入输出对照

`tools/verify_calculator.py` 把 HTML 里的 `compute()` **原样抽出**交给 Node 执行，
再与独立 Python 实现比对 13 个数值字段，相对误差全部为 `0.00e+00`。

### 3.1 修正记录：推理激活不能乘层数

- 原口径：`act = 2·B·T·d·L`（把每一层的 T×d 缓冲都累加）。
- 问题：推理逐层执行、缓冲复用，乘 L 会把显存高估一个量级。
- 更正：推理 `act = 2·B·T·d`；训练保留 `act = 34·B·T·L·d`，并支持梯度检查点 ×0.35。
- 数值对照（Qwen3-8B · 32K · bf16 · RTX 5090）：

| 口径 | 激活 | 每卡合计 | 判定 |
|---|---|---|---|
| 旧 `2·B·T·d·L` | 19.33 GB | **38.57 GB** | 放不下（错误结论） |
| 新 `2·B·T·d` | 0.54 GB | **23.10 GB** | 放得下（可用 28.8 GB） |

差异不只来自激活：合计里还包含 4.83 GB KV 与 1.34 GB workspace，
所以不是单纯的 38.6 − 19.3 = 19.3。

### 3.2 推理两组

**组 1：Qwen3-8B · 推理 · bf16 · 32K · RTX 5090**

输入：L=36，d=4096，H=32，n_kv=8，d_h=128，d_ff=12288，V=151936，T=32768，
B=1，TP=PP=DP=1，权重/KV 均 bf16，32 GB 卡。

输出：参数 8,190,726,144；权重 16.38 GB；KV/Token 147,456 B；KV 4.83 GB；
激活 0.54 GB；workspace 1.35 GB；合计 **23.10 GB**；**放得下**（可用 28.80 GB）；
内核 roofline 判定：带宽（decode AI=1.69 < I*=116.9）。

**组 2：Qwen3-8B · 推理 · fp8 权重 + fp8 KV · 8K · 32 并发 · H100**

输入：同组 1 的结构，precision=fp8，kvPrecision=fp8，T=8192，B=32，80 GB 卡。

输出：权重 8.19 GB；KV 19.33 GB；激活 4.29 GB；workspace 1.00 GB；
合计 **32.81 GB**；**放得下**（可用 72 GB）；decode 单步 8.39 ms，
decode AI=24.31 < I*=295.2（带宽侧）。

### 3.3 训练三组（含检查点开/关）

**组 3：70B · 训练 · TP8 + ZeRO-1 · A100**

输入：L=80，d=8192，H=64，n_kv=8，d_h=128，d_ff=28672，V=128000，T=2048，
B=1，TP=8，DP=8，ZeRO-1，激活重算，80 GB 卡。

输出：参数 70,549,512,192；权重 17.64 GB；静态 79.37 GB；激活 15.97 GB；
logits 1.05 GB；workspace 14.46 GB；合计 **110.85 GB**，放不下。

**组 4：Qwen3-0.6B · 训练 · RTX 4090 · 梯度检查点开启**

输入：L=28，d=1024，H=16，n_kv=8，d_h=128，d_ff=3072，V=151936，tie，
T=1024，B=4，24 GB 卡，ckpt=1。

输出：权重 1.19 GB；静态 9.54 GB；激活 1.40 GB；logits 2.49 GB；
合计 **15.44 GB**，放得下（可用 21.6 GB）。

**组 5：同组 4，梯度检查点关闭（ckpt=0）**

输出：其余字段相同，激活 3.99 GB；合计 **18.42 GB**，仍然放得下。
两组差值 2.98 GB，正好等于 `3.99 × (1 − 0.35) = 2.59` 加上 workspace 的联动部分；
推理组不出现梯度/优化器字段，训练组不出现 KV 字段，两种模式互不污染。

**组 6/7：Qwen3-8B · 训练 · TP2 · A100（重算开 / 关）**

输入：L=36，d=4096，T=2048，B=1，TP=2，无 ZeRO，80 GB 卡。

| 组 | 激活 | 每卡合计 | 判定 |
|---|---|---|---|
| 6 重算开 | 3.59 GB | **80.92 GB** | 放不下 |
| 7 重算关 | 10.27 GB | **88.59 GB** | 放不下 |

差值 7.67 GB（其中激活差 6.67 GB，其余是 workspace 联动）。两组都放不下，
但能清楚看到检查点对激活斜率的削减；是否放得下仍由静态地板（65.53 GB）决定，
这正是「重算降斜率、不降地板」的直观证据。

> 口径说明：内核返回的 `bottleneck` 是 **decode roofline** 判定；训练模式下页面
> 按 `6ND` 显示「算力 / 显存」，因此组 4/5 内核字段为「带宽」、页面徽章为「算力」。
> 两者回答的是不同问题，不是数字冲突。

完整逐字段对照见 `shared/outputs/calculator-verification.txt`。

## 4. 浏览器实测（改公式后重新验证）

用本地 `python -m http.server 8765 --directory tools` 打开页面，无头浏览器检查：

- 标题与横幅正常；
- 推理模式的「当前模式的假设」显示：`激活：2·B·T·d·bytes（两个工作缓冲）。推理逐层执行、缓冲复用，不乘层数 L。`；
- 训练模式的假设显示：`激活：34·B·T·L·d 字节，随层数 L 线性增长`；开启重算后追加 `×0.35`；
- 同一训练配置下，激活重算关闭 → 合计 166 GB；开启 → 合计 150 GB（激活项 23.0 → 9.68 GB）；
- 「显存账」四张指标卡正常，训练模式性能表出现「单步训练 FLOPs」与「训练吞吐」；
- 控制台无 error/warning。

## 5. torch GRPO 实跑

```bash
python -m rlhf.torch_grpo.grpo_bandit     # 期望奖励 0.250 → 0.989，贪心 33.3% → 100%
python -m rlhf.torch_grpo.grpo_char_lm    # exact match 随机 → 4/4 全中，约 8.5 s
```

`grpo_qwen.py` 需要 transformers/peft 与 Qwen 权重，未在本机执行；仓库不含权重。

## 6. 已知限制

- 账本是容量规划工具，不是性能预测；MFU、workspace、激活系数都是量级参数。
- 训练模式的价值网络在 PPO 玩具里用表格基线代替，真实 LLM 需要 value head。
- SFT/RM/DPO/GRPO 的玩具任务刻意做小，以便手推梯度；换成 Transformer 时损失形式不变。
