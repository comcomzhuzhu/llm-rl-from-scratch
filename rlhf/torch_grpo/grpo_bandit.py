"""GRPO 的完整链路：采样 → 组内优势 → 比值裁剪 → 策略更新。


任务：上下文老虎机（contextual bandit），6 个 prompt × 4 个候选动作。
  - 每个 prompt 有一个正确动作，答对得 1、答错得 0（二值奖励，与 RLVR 同形）；
  - 策略是一张 6×4 的 softmax 表（prompt → 动作分布），**没有 value 网络**；
  - 一次迭代：每个 prompt 采 G=8 条回答 → 组内优势 → 若干 inner epoch 的
    ratio/clip 更新。这就是 GRPO 的完整链路，只是把"一条回答"缩成"一个 token"。

为什么不写成监督学习：奖励只由环境（答案是否正确）给出，从不把正确动作当标签
喂给模型；梯度只通过 log π(a|s) 与组内优势的乘积回传。

归一化用哪一版：
    默认 **原始 GRPO**（DeepSeekMath [P26] §4.2）：
        A_hat_i = (r_i − mean(r)) / (std(r) + eps)
    组内奖励全同时 std≈0，优势恒为 0（等价于该组不产生梯度）——
    对应 04_grpo_rloo.md §2.2 的第一个坑。
    加 --no-std 可切到 **Dr. GRPO**（[P61]，arXiv:2503.14476）的形式
    A_hat_i = r_i − mean(r)，用来对照"不除标准差"会怎样。正文采用原始形式，
    理由是它与 DeepSeekMath/R1 的公开描述一致，便于对照论文与多数实现的默认
    配置；Dr. GRPO 只是同一目标的另一种归一化，见 §2.2。
    本任务每个 prompt 只有一个"回答 token"、长度恒为 1，所以长度归一那一条
    （§2.2 的长度偏差）在这里恒定不生效，能对照的只有除不除 std。

运行（本脚本是 code/ 下三个用到 torch 的示例之一，其余脚本只依赖 numpy）：
    .venv\\Scripts\\python.exe code/grpo_bandit.py
    .venv\\Scripts\\python.exe code/grpo_bandit.py --no-std
"""

# 让注解延迟求值：不写这一行时，torch.Tensor | None 这类写法在较老的 Python 上会在函数定义时求值并报错
from __future__ import annotations

import argparse          # 命令行参数：--no-std / --steps / --group / --inner / --lr / --clip / --seed / --device / --quiet
import sys               # 只用来判断"有没有带任何参数"：len(sys.argv) == 1 时走自检

import torch             # 本示例唯一需要张量框架的地方：logits 参数、multinomial 采样、Adam
import torch.nn.functional as F   # 只用 log_softmax / softmax 两个函数式接口，不建 nn.Module

from rl.scratch.common import harden_console  # Windows 控制台切成 UTF-8，否则中文输出在 cp936 下会乱码

# 任务规模写成模块常量而不是命令行参数：这两个数直接决定策略表的形状 (P, A)，
# 一旦可配，"6 prompt × 4 动作"这个示例就变成了另一个任务，注释里的数字也会全部失真
N_PROMPT = 6            # prompt 数 P：策略表的行数
N_ACTION = 4            # 动作数 A：策略表的列数（也是 softmax 的归一化维度）
CORRECT = torch.tensor([0, 1, 2, 3, 0, 1])      # 每个 prompt 的唯一正确动作；注意第 4、5 个 prompt 复用了 0/1，动作空间本身不要求唯一


def pick_device(name: str) -> torch.device:
    """--device auto 时有 CUDA 就用 CUDA，否则 CPU。"""
    if name == "auto":
        # is_available() 为 False 时不会报错，会静默落到 CPU：本示例规模极小，CPU 也是秒级；
        # 但"以为在 GPU 上跑"而随手调大 --group，就会把 CPU 的慢误判成算法问题
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 显式传入的名字不做兜底校验，交给 torch.device 直接抛错（比如拼成 "cdua"），
    # 立即失败好过悄悄回落到 CPU 却什么提示都没有
    return torch.device(name)


# ── 采样：一次迭代内每个 prompt 采 n_group 条回答 ──────────────────
def sample(logits: torch.Tensor, n_group: int):
    """按当前策略采样，返回动作 [P, G] 与采样时的 log π（即 old logprob）。"""
    # dim=-1 是动作轴：对每个 prompt 的 A=4 个分数做归一化，得到的 [P, A] 每行 exp 之和为 1
    # 用 log_softmax 而不是 softmax+log：内部先减最大值，避免概率下溢成 0 后 log(0) = -inf
    logp = F.log_softmax(logits, dim=-1)                        # [P, A]
    # exp() 还原成概率；multinomial 按权重有放回抽样，replacement=True 是必须的——
    # G=8 > A=4，不放回根本采不满；同一动作被重复采到也正常，它们奖励相同、优势也相同
    # 返回 [P, G]：第 p 行是 prompt p 的 G 个动作 id（int64）
    actions = torch.multinomial(logp.exp(), n_group, replacement=True)  # [P, G]
    # gather(dim=1, index=actions) 沿动作轴取出"被采中那一个"的 log π，得到 [P, G]
    # detach 是关键：old_logp 必须当作历史常数。若不 detach，ratio 的分子分母同源，
    # 比值恒等于 1、clip 永不被触发，训练看起来正常但策略梯度完全走偏（02 §5.1 症状 1）
    old_logp = logp.gather(1, actions).detach()                  # [P, G]
    return actions, old_logp


def rewards_of(actions: torch.Tensor) -> torch.Tensor:
    """环境打分：答对 1、答错 0。没有人工标签，只有结果反馈。"""
    # CORRECT 建在 CPU 上，这里 .to(actions.device) 搬到动作所在设备，避免跨设备比较直接报错；
    # [:, None] 把 [P] 变成 [P,1]，与 [P,G] 的 actions 广播成逐元素比较，结果 [P,G]
    # .float()：bool 转 0.0/1.0，后面要减均值、除 std，必须是浮点类型
    return (actions == CORRECT.to(actions.device)[:, None]).float()


def advantages_of(rewards: torch.Tensor, normalize_std: bool, eps: float = 1e-4):
    """组内优势；同时返回哪些组的奖励全同（没有可学的信号）。"""
    # 减组内均值：用"同一 prompt 的其他回答"当基线，抵消"这道题本身难不难"的影响，
    # keepdim=True 保持 [P,1]，才能和 [P,G] 的 rewards 广播；结果 [P,G]，每行和恰为 0
    adv = rewards - rewards.mean(dim=1, keepdim=True)
    # 组内极差 < 1e-6 视为"奖励全同"：二值奖励下这等价于 8 条回答要么全对、要么全错。
    # 这种组的优势恒为 0，这一步不产生任何梯度；统计它是为了把"没在学"和"学完了"区分开
    flat = (rewards.max(dim=1).values - rewards.min(dim=1).values) < 1e-6
    if normalize_std:
        # unbiased=False 用总体标准差（除以 G 而不是 G−1）：G 小时无偏版会被放大 G/(G−1)，
        # 而且 G=1 时无偏版的分母是 0；eps 防止全同组除零（尽管此时分子也恰为 0）
        adv = adv / (rewards.std(dim=1, keepdim=True, unbiased=False) + eps)
    # flat 是 bool [P]，adv 是 float [P,G]：两者一起返回，调用方各取所需
    return adv, flat


# ── 评估：贪心准确率与策略下的期望奖励 ────────────────────────────
def evaluate(logits: torch.Tensor):
    # 评估只读：no_grad 不建计算图，省显存也避免误把评估写进梯度
    with torch.no_grad():
        # [P, A] 概率表；与 logits 同形状，每行和为 1
        probs = F.softmax(logits, dim=-1)
        # argmax 沿动作轴取最优动作；并列时返回第一个下标（初始均匀策略下全是 0 号动作，
        # 而 6 个 prompt 里有 2 个正确答案是 0，所以初始准确率约 33%，不是 25%）
        # .float().mean().item()：先转浮点才能求均值，最后取成 python float 便于格式化
        acc = (probs.argmax(dim=-1) == CORRECT.to(logits.device)).float().mean().item()
        # 期望奖励 = 正确动作上的概率，对 6 个 prompt 取平均；均匀策略下恰为 1/4 = 0.25。
        # gather 的第二维必须是 [P,1]，才能沿动作轴取出一列
        exp_r = probs.gather(1, CORRECT.to(logits.device)[:, None]).mean().item()
    return acc, exp_r


def train(*, steps: int, n_group: int, inner: int, lr: float, clip: float,
          beta_kl: float, normalize_std: bool, seed: int, verbose: bool,
          device: torch.device):
    # 固定全局 RNG：初始参数（这里全 0，无随机）与 multinomial 采样都走它，同 seed 下整条链路可复现
    torch.manual_seed(seed)
    if device.type == "cuda":
        # CPU 与每张卡各有一套 RNG 状态，只设 manual_seed 时 CUDA 侧仍然是随机的
        torch.cuda.manual_seed_all(seed)
    # 策略参数就是这张 logits 表：[P, A] = [6, 4]，全 0 表示初始策略在 4 个动作上均匀（softmax(0)=0.25）
    # requires_grad=True 是它作为"可训练参数"的唯一标志——没有 nn.Module、没有 Parameter 包装
    logits = torch.zeros(N_PROMPT, N_ACTION, device=device, requires_grad=True)  # 策略参数
    # 参考策略固定为均匀分布：另建一张全 0 表，且不带梯度。
    # 必须是不带梯度的常量，否则 KL 项会把参考分布一起推走，"偏离初始策略"就失去意义
    ref_logp = F.log_softmax(torch.zeros(N_PROMPT, N_ACTION, device=device), dim=-1)  # 参考策略=均匀
    # Adam 直接优化这张表；用 Adam 而不是 SGD，是因为每步只有 6×8 个样本，自适应步长能让 30 步内稳定收敛
    opt = torch.optim.Adam([logits], lr=lr)

    # 训练前基线：均匀策略下 exp0≈0.25、acc0≈33%（并列 argmax 全取 0 号动作，恰好 2/6 正确）
    acc0, exp0 = evaluate(logits)
    first_group = None      # 只在第 0 步存一次 (奖励, 优势) 快照，结尾打印"组内优势长什么样"
    clip_hits = clip_slots = 0   # 越界槽位数 / 总槽位数：每步累加 inner*P*G 个 (prompt, 采样) 槽位
    flat_groups = 0         # 组内奖励全同（优势恒 0）的组数累计
    total_groups = 0        # 组数累计：每步固定 N_PROMPT 组，作为上面那个比例的分子/分母基准
    last_kl = 0.0           # 最近一次 inner 步的 KL 均值；初值只为让打印时变量一定有定义

    if verbose:
        # 三个数都是"策略当前状态"的直接读数：期望奖励看分布整体，贪心准确率看 argmax 是否对
        print(f"  初始    | 期望奖励 {exp0:.3f} | 贪心准确率 {acc0 * 100:5.1f}%")

    for step in range(steps):
        # 采样阶段：用当前策略重新采一批，old_logp 与这批动作绑定；inner 步内复用同一批（近似 on-policy）
        actions, old_logp = sample(logits, n_group)
        # 环境打分：[P, G] 的 0/1
        rewards = rewards_of(actions)
        # 组内优势：[P, G]；flat 是 [P] 的 bool，标记"这一组 8 条全对或全错"
        adv, flat = advantages_of(rewards, normalize_std)

        if first_group is None:
            # tolist() 转成 python 列表再存档：避免后面换设备/换 dtype 时快照跟着变，
            # 也方便结尾用 int()/round() 直接格式化
            first_group = (rewards[0].tolist(), adv[0].tolist())

        # 布尔张量求和得 0 维整型张量，int() 转 python int 才能累加
        flat_groups += int(flat.sum())
        # 每步都是 N_PROMPT 组，与 flat 的统计口径一一对应（flat_rate = 退化组数 / 总组数）
        total_groups += N_PROMPT

        for _ in range(inner):
            # 必须重算当前策略的 log π：上一步 inner 已经改过 logits，不能复用采样时那份；
            # gather 用的 actions 是采样阶段固定的 id，形状 [P, G]
            logp = F.log_softmax(logits, dim=-1).gather(1, actions)   # 当前 log π
            # ratio = π_θ(a|s) / π_old(a|s) = exp(logπ_θ − logπ_old)；
            # old 已 detach，所以梯度只从分子进来，比值真正随参数变化
            ratio = (logp - old_logp).exp()                            # π_θ / π_old

            # PPO 的悲观下界：优势 > 0 时把比值封顶在 1+clip（防止已正确的动作被推得过猛），
            # 优势 < 0 时把比值封底在 1−clip（防止一次把错误动作压死）；
            # min 取更保守的一侧，保证"更新幅度大"不会带来额外收益——这就是"信任域"的实现
            surrogate = torch.min(ratio * adv,
                                  ratio.clamp(1.0 - clip, 1.0 + clip) * adv)

            # k3 KL 估计（非负）：exp(Δ) − Δ − 1，Δ = logπ_ref − logπ_θ
            # 为什么用 k3 而不是 Σπ·log(π/π_ref)：k3 只需采到的这一个动作、且恒非负，
            # Δ=0 时为 0，Δ≠0 时 exp(Δ)−Δ−1>0；不必遍历整个动作空间做求和
            delta = ref_logp.gather(1, actions) - logp
            kl = delta.exp() - delta - 1.0

            # 负号：PyTorch 做最小化，而目标是最大化 surrogate − β·KL；
            # mean 对 P*G 个槽位取平均，等价于每个 prompt 等权（动作数相同，不会倾斜）
            loss = -(surrogate - beta_kl * kl).mean()
            # 清空 .grad：PyTorch 默认累加，不清会变成跨步求和
            opt.zero_grad()
            # 反传到 logits；loss 已是 0 维标量，不需要再传 gradient
            loss.backward()
            # 就地更新 leaf 参数（logits），不需要 no_grad 包裹
            opt.step()

            # 统计用：不建图即可，no_grad 省掉一次多余的计算图构造
            with torch.no_grad():
                # 越界判定只看 |ratio−1| > clip，与优势正负无关；
                # 优势恰为 0 的槽位即使越界也不影响梯度，所以这个比例是"裁剪触发率"的上界
                outside = (ratio < 1.0 - clip) | (ratio > 1.0 + clip)
                # 0 维整型张量转 python int 后累加
                clip_hits += int(outside.sum())
                # numel() = P*G，作为分母；每步 inner 次、每次一批，所以是累计占比
                clip_slots += outside.numel()
                # 取本次 inner 步的 KL 均值（不是全程平均）：k3 单步波动大，结尾这句只是终值读数
                last_kl = kl.mean().item()

        # 每个外步结束评估一次；真正的打印按下面的频率降采样
        acc, exp_r = evaluate(logits)
        if verbose and (step % 10 == 0 or step == steps - 1):
            # 退化组 = 本步奖励全同的组数 / 6；越界 = clip_hits/clip_slots（全部槽位，含优势为 0 的），
            # 分母 max(…,1) 防首次为 0
            print(f"  迭代 {step:3d} | 期望奖励 {exp_r:.3f} | 贪心准确率 {acc * 100:5.1f}% "
                  f"| 退化组 {int(flat.sum())}/{N_PROMPT} | 越界(全槽位) {clip_hits / max(clip_slots, 1) * 100:4.1f}% "
                  f"| KL {last_kl:.4f}")

    # 训练后再评估一次：与 acc0/exp0 同口径（同一套 logits 表），差值才是可比较的提升
    acc1, exp1 = evaluate(logits)
    # clip_frac 与 flat_rate 都用 max(…,1) 兜底：极端小步数下分母可能是 0（例如 inner=0 时从未统计过）
    return dict(acc0=acc0, exp0=exp0, acc1=acc1, exp1=exp1,
                first_group=first_group, clip_frac=clip_hits / max(clip_slots, 1),
                flat_rate=flat_groups / max(total_groups, 1), kl=last_kl)


def _selftest() -> None:
    # 先修控制台编码，保证后面所有中文与 × ÷ 等符号都能正常显示
    harden_console()
    # 自检不暴露 --device：自动选设备，有卡用卡
    device = pick_device("auto")
    # 全部超参写在一个 dict 里，第二段对照实验才能逐项复用（只改 normalize_std）
    args = dict(steps=30, n_group=8, inner=8, lr=0.05, clip=0.2,
                beta_kl=0.01, seed=0, verbose=True, device=device)

    print("GRPO on a 6-prompt × 4-action contextual bandit "
          f"（G={args['n_group']}, inner={args['inner']}, clip={args['clip']}, 二值奖励）")
    # 把实际设备打出来：CUDA 上附带显卡名，CPU 上只显示 cpu，避免"以为在 GPU 上跑"
    print(f"device：{device}" + (f"（{torch.cuda.get_device_name(0)}）" if device.type == "cuda" else ""))
    print("归一化：原始 GRPO，A_hat = (r - mean) / (std + eps)；组内奖励全同时优势为 0")
    # **args 展开：normalize_std 是显式传的，不在 dict 里，所以不会重复传参
    out = train(normalize_std=True, **args)

    print(f"\n训练前：期望奖励 {out['exp0']:.3f} | 贪心准确率 {out['acc0'] * 100:.1f}%")
    print(f"训练后：期望奖励 {out['exp1']:.3f} | 贪心准确率 {out['acc1'] * 100:.1f}%")
    # 元组解包：第 0 步 prompt 0 的 8 个奖励与对应的 8 个优势
    r0, a0 = out["first_group"]
    print("\n第 0 步 prompt 0 的组内优势（G=8）：")
    # 奖励是 0.0/1.0 浮点，int() 后打印成 0/1 更易读；优势保留 3 位小数即可看出正负与量级
    print("  奖励 r      =", [int(x) for x in r0])
    print("  A_hat       =", [round(x, 3) for x in a0])
    print(f"\n策略比值越界比例（|ratio−1| > {args['clip']}，全程累计；含优势为 0 的槽位，"
          f"故略高于真正被 clip 影响梯度的比例）："
          f"{out['clip_frac'] * 100:.1f}%")
    print(f"组内奖励全同的比例（没有梯度信号的组）：{out['flat_rate'] * 100:.1f}%")
    # 这里的 KL 是"最后一个 inner 步"的 token 平均，不是整段训练的积分/滑动平均（另两个脚本用的是 EMA）
    print(f"训练结束时（最后一次 inner 步）平均 KL(π_ref‖π_θ) 的 k3 估计：{out['kl']:.4f}")

    # 三条断言把"链路真的跑通"钉死：奖励明显上升、贪心策略学会多数动作、clip 确实被触发过
    assert out["exp1"] > out["exp0"] + 0.25, "期望奖励没有明显改善"
    assert out["acc1"] >= 0.8, "贪心策略没有学到多数正确动作"
    assert out["clip_frac"] > 0.0, "整个训练中 ratio 从未越界，clip 没被触发过"

    # 对照：Dr. GRPO 形式（不除 std），同一任务、同一随机种子
    print("\n对照：Dr. GRPO 形式 A_hat = r - mean（不除 std）")
    # 从 args 里剔除 verbose 再展开，否则会与显式的 verbose=False 重复传参而抛 TypeError
    out2 = train(normalize_std=False, verbose=False,
                 **{k: v for k, v in args.items() if k != "verbose"})
    # 对照实验只看结果量级，不再逐行打印：同一 seed 下差异只来自"除不除 std"
    print(f"  训练前 {out2['exp0']:.3f} -> 训练后 {out2['exp1']:.3f}"
          f"（贪心准确率 {out2['acc1'] * 100:.1f}%）"
          f" | 越界(全槽位) {out2['clip_frac'] * 100:.1f}% | 退化组 {out2['flat_rate'] * 100:.1f}%")

    print("\ngrpo_bandit.py 自检通过：采样→组内优势→ratio/clip 更新链路，"
          "奖励从随机水平升到接近满分，clip 确实被触发")


if __name__ == "__main__":
    # 命令行入口：不带任何参数时走自检（下面 len(sys.argv) == 1 分支），带参数才按 CLI 跑
    parser = argparse.ArgumentParser(description="GRPO 上下文老虎机示例")
    # store_true：不除 std 的 Dr. GRPO 形式，默认关闭（默认走论文里的原始 GRPO）
    parser.add_argument("--no-std", action="store_true",
                        help="改用 Dr. GRPO 形式（优势不除标准差）")
    parser.add_argument("--steps", type=int, default=30)      # 外层次数：每次重新采样一批
    parser.add_argument("--group", type=int, default=8)       # 每个 prompt 采几条（组大小 G）
    parser.add_argument("--inner", type=int, default=8)       # 每批数据做几次 ratio/clip 更新
    parser.add_argument("--lr", type=float, default=0.05)     # Adam 学习率；策略表只有 24 个参数，可以取得较大
    parser.add_argument("--clip", type=float, default=0.2)    # PPO 裁剪半径 ε：ratio 限制在 [0.8, 1.2]
    parser.add_argument("--seed", type=int, default=0)        # 采样与（无）初始化的随机种子
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="默认 auto：有 CUDA 就用 CUDA")
    parser.add_argument("--quiet", action="store_true")       # 关掉逐步打印，只留最后一行汇总
    ns = parser.parse_args()

    if len(sys.argv) == 1:
        # 只在"完全没给参数"时自检：给了 --steps 之类的参数就说明想自己调参，不该再跑一遍完整自检
        _selftest()
    else:
        harden_console()
        device = pick_device(ns.device)
        # 同上：CUDA 上附带显卡名，便于确认真的用到了哪张卡
        print(f"device：{device}" + (f"（{torch.cuda.get_device_name(0)}）"
                                     if device.type == "cuda" else ""))
        # CLI 没暴露 beta_kl，固定 0.01：示例里 KL 只用来演示 k3 的写法，不作为调参项
        res = train(steps=ns.steps, n_group=ns.group, inner=ns.inner, lr=ns.lr,
                    clip=ns.clip, beta_kl=0.01, normalize_std=not ns.no_std,
                    seed=ns.seed, verbose=not ns.quiet, device=device)
        # 一行汇总：期望奖励与贪心准确率的前后对比，外加两个诊断比例
        print(f"期望奖励 {res['exp0']:.3f} -> {res['exp1']:.3f} | "
              f"贪心准确率 {res['acc0'] * 100:.1f}% -> {res['acc1'] * 100:.1f}% | "
              f"越界(全槽位) {res['clip_frac'] * 100:.1f}% | 退化组 {res['flat_rate'] * 100:.1f}%")
