"""GRPO 的 token 级实现：字符级小语言模型上的完整训练链路。


与 grpo_bandit.py 的关系：
    grpo_bandit.py 把一条"回答"压成一次动作，长度恒为 1，掩码/长度归一/token 级
    clip 全部退化，只适合入门。本文件是真语言模型上的版本：
      - 自回归采样：给定 prompt 逐 token 生成，每 prompt 采 G 条；
      - 只对 completion token 算 log π、ratio、clip，prompt 与 padding 由掩码排除；
      - 组内优势按 prompt 分组，长度不同的回答做真实的 1/|o_i| 归一；
      - KL 到参考策略（初始权重快照）用 k3 估计，--kl-beta 默认 0 即关闭。

任务（可验证规则，不用 reward model）：
    prompt 是两个数字 token：(d, n)，含义是"把数字 d 重复 n 次"；
    completion 是 d 重复 n 次的字符序列，长度 n ∈ {1,2,3,4}。
    例：prompt "3 2" -> 目标 "33"；prompt "7 4" -> 目标 "7777"。
    奖励 = completion 各位置命中目标字符的平均（0 到 1，分级而非只给 0/1），
    这样组内才有可比较的差异；exact match 只用于打印指标。
    词表就是 10 个数字，动作空间即字符空间，不需要额外 EOS：completion 长度
    由 prompt 里的 n 决定，生成 n 个 token 即停（不是模型自己学停止）。

一个实现上的必要项：损失里带熵奖励（--ent-coef，默认 0.01）。G=8 时策略一旦
变确定，组内 8 条奖励全同、优势恒为 0，训练会停住（04 §2.2 讲的方差/难度问题）；
熵项只维持探索，不改变"采样→组内优势→ratio/clip 更新"这条链路。

运行（本脚本是 code/ 下三个用到 torch 的示例之一，另两个是 grpo_bandit.py 与
grpo_qwen.py，其余脚本只依赖 numpy）：
    .venv\\Scripts\\python.exe code/grpo_char_lm.py
    .venv\\Scripts\\python.exe code/grpo_char_lm.py --dr-grpo
"""

# 延迟注解求值：让 torch.Tensor | None 之类的写法在旧解释器上也能导入
from __future__ import annotations

import argparse          # 命令行参数：--dr-grpo / --steps / --prompts / --group / --inner / --lr / --clip / --kl-beta / --ent-coef / --seed / --device / --quiet
import copy              # 只用 deepcopy 复制一份参考策略（权重快照）
import sys               # 判断是否带了命令行参数：len(sys.argv) == 1 → 走自检
import time              # 统计墙钟耗时（自检要求 15 秒量级内跑完）

import torch             # 张量、采样、优化器
import torch.nn as nn    # 只有搭 TinyLM 需要 nn.Module / Linear / Embedding / LayerNorm
import torch.nn.functional as F   # log_softmax / softmax 等函数式接口

from rl.scratch.common import harden_console  # Windows 控制台 UTF-8，避免中文乱码

VOCAB = 10                      # 字符 '0'..'9'：词表大小，也是 lm_head 输出的维度
N_MAX = 4                       # completion 最长 4 个 token；同时也是 Dr. GRPO 常数归一的那个常数
PROMPT_LEN = 2                  # (d, n)：prompt 固定两个 token，拼在序列最前面
MAX_LEN = PROMPT_LEN + N_MAX    # 模型最大序列长度 = 2 + 4 = 6；位置编码表按这个长度建
SHOW_IDX = [12, 29, 10, 39]     # 打印采样结果用的 (d,n)： (3,1) (7,2) (2,3) (9,4)
                                # 推导：prompt 下标 i 对应 d = i // 4，n = i % 4 + 1
                                # 12//4=3, 12%4+1=1；29//4=7, 29%4+1=2；10→(2,3)；39→(9,4)


def pick_device(name: str) -> torch.device:
    """--device auto 时有 CUDA 就用 CUDA，否则 CPU。"""
    if name == "auto":
        # 没有 CUDA 时静默回落 CPU：本任务 CPU 几十秒也能跑完，但别把 CPU 的慢当成算法问题
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 显式名字不校验，让 torch.device 自己抛错（拼错设备名应立刻失败，而不是悄悄用 CPU）
    return torch.device(name)


# ── 模型：一个小型因果自注意力语言模型 ────────────────────────────
class Block(nn.Module):
    """Pre-LN 的因果自注意力 + MLP，一层就够这个任务。"""

    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        # 多头要求 d_model 能被 n_head 整除，否则没法平均切成 n_head 份。
        # assert 在这里够用：配置是硬编码的（32/2），不通就说明改错了常量
        assert d_model % n_head == 0
        self.n_head = n_head                 # 头数，用于 view/permute 时切分
        self.head_dim = d_model // n_head    # 每个头的维度：32/2 = 16
        # Pre-LN：先归一化再进子层，残差主干保持恒等路径，小模型上比 Post-LN 更容易训
        self.ln1 = nn.LayerNorm(d_model)
        # 一次线性层同时算 q、k、v：输出 3*d_model = 96，比三次单独投影少两次 kernel 启动
        self.qkv = nn.Linear(d_model, 3 * d_model)
        # 注意力输出投影：把拼接后的多头结果混回 d_model 维
        self.proj = nn.Linear(d_model, d_model)
        # MLP 前的归一化（Pre-LN 的第二个子层）
        self.ln2 = nn.LayerNorm(d_model)
        # 4 倍扩张的 FFN：4*d_model = 128 → GELU → 回到 d_model，是 Transformer 的常规比例
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D] = [N, 6, 32]；B 是批内序列数，T 是长度（固定 6），D 是 d_model
        b, t, d = x.shape
        # 进注意力前先归一化；h 的形状不变 [B,T,D]
        h = self.ln1(x)
        # qkv 线性：h @ W^T + b → [B,T,3D]；再 view 成 [B,T,3,nh,hd]（最后一个维度按 head 切）
        # permute(2,0,3,1,4) 把"3"提到最前、"头"提到 T 之前 → [3,B,nh,T,hd]，
        # 这样一次解包就能拿到三个 [B,nh,T,hd] 的张量，后面直接做批量矩阵乘
        q, k, v = self.qkv(h).view(b, t, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        # q @ k^T：[B,nh,T,T]；除以 sqrt(hd) 把点积方差拉回 O(1)，否则 softmax 会饱和成 one-hot、梯度接近 0。
        # attn_mask 是 [T,T] 的上三角 -inf，直接广播加到 [B,nh,T,T] 上（加 -inf 的效果是 softmax 后权重恰为 0）
        att = (q @ k.transpose(-2, -1)) / self.head_dim ** 0.5 + attn_mask
        # 在 key 维（dim=-1）归一化：每行是"位置 t 对所有可看位置的注意力权重"，行和 = 1
        att = att.softmax(dim=-1)
        # att @ v → [B,nh,T,hd]；transpose(1,2) → [B,T,nh,hd]；reshape → [B,T,D]，
        # 即把各头的输出按 head 顺序拼回 D 维（与拆分时的顺序一致，不能乱序）
        y = (att @ v).transpose(1, 2).reshape(b, t, d)
        # 残差：把注意力子层的增量加到主干上，梯度有恒等短路可走
        x = x + self.proj(y)
        # 第二个子层也是 Pre-LN：先归一化 → MLP → 残差加回
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    # 默认超参就写在签名里：d_model=32、2 头、2 层，参数量很小，CPU 也能在几十秒内训完
    def __init__(self, d_model: int = 32, n_head: int = 2, n_layer: int = 2):
        super().__init__()
        # token 嵌入：[10, 32]，把字符 id 映射成向量
        self.tok = nn.Embedding(VOCAB, d_model)
        # 可学习的位置嵌入：[6, 32]，因为位置只有 0..5，没必要用正余弦
        self.pos = nn.Embedding(MAX_LEN, d_model)
        # n_layer 个同构 Block，ModuleList 才能让参数被注册（普通 list 不会进 parameters()）
        self.blocks = nn.ModuleList([Block(d_model, n_head) for _ in range(n_layer)])
        # 输出前的最后归一化（Pre-LN 结构的惯例：最后一层输出不再归一，这里补一次）
        self.ln = nn.LayerNorm(d_model)
        # 语言模型头：32 → 10，每个位置输出词表上的 logits
        self.head = nn.Linear(d_model, VOCAB)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # ids: [N, T] int64，T 是当前序列长度（<= MAX_LEN）；返回 logits [N, T, VOCAB]
        t = ids.shape[1]
        # tok(ids) [N,T,D] + pos 查表 [T,D] 经 [None] 变成 [1,T,D] → 沿批次广播
        # 位置 id 用 arange(t) 而不是 arange(MAX_LEN)：生成过程中 T 在变长，但位置编号始终从 0 开始
        x = self.tok(ids) + self.pos(torch.arange(t, device=ids.device))[None]
        # 因果掩码：[T,T]，先全填 -inf 再 triu(1) 保留严格上三角 → 位置 i 只能看 j <= i（含自己）
        # 不做这一步，位置 t 就能看到自己的"答案"，训练 loss 会虚假地降到接近 0
        mask = torch.full((t, t), float("-inf"), device=ids.device).triu(1)
        for blk in self.blocks:
            x = blk(x, mask)         # 所有层共用同一份掩码，形状不变
        # 最后归一化后再过 head：[N,T,D] → [N,T,10]
        return self.head(self.ln(x))


# ── 自回归采样：把刚采出的 token 拼回去再采下一个 ─────────────────
@torch.no_grad()
def generate(model: TinyLM, prompt_ids: torch.Tensor, lengths: torch.Tensor,
             greedy: bool = False) -> torch.Tensor:
    """ids: [N, 2] -> [N, 2 + max(lengths)]，逐 token 生成。"""
    # no_grad：采样只前向，不需要任何梯度；不开的话每步都会留下计算图，很快把显存吃满
    # clone：不修改调用方传入的 prompt 张量（后面 reward 计算还要用它）
    seq = prompt_ids.clone()
    # 统一循环到最长的那条：同一批里长度不一致，只能按最大值多生成几步，多出来的用掩码丢掉
    for k in range(int(lengths.max())):
        # 第 k 步该继续生成的序列：[N,1] 的 bool。已完成的序列此列为 False，下一步会喂占位 token
        active = (lengths > k)[:, None]
        # 只取最后一个位置的 logits：[N, 10]。因果掩码保证它已经看过整条前缀
        logits = model(seq)[:, -1]
        # greedy=True 取 argmax（评估用，结果确定）；否则按 softmax 概率采样（训练用，必须保留随机性，
        # 否则 G 条完全相同、组内优势恒 0）。multinomial 的第二参数 1 表示每个序列采 1 个 token
        nxt = logits.argmax(-1, keepdim=True) if greedy else torch.multinomial(
            F.softmax(logits, dim=-1), 1)
        # 已生成完的序列继续喂一个占位 token，但会被 completion_mask 排除
        # torch.where 先按 active 选值再 cat：保持 [N, T+1] 的矩形形状，
        # 不能直接把长度不同的行从 batch 里摘掉，那样后面所有张量都失去对齐
        seq = torch.cat([seq, torch.where(active, nxt, torch.zeros_like(nxt))], dim=1)
    return seq


# ── token 级 log π：三处移位（02 §5.1）──────────────────────────
def completion_logp(model: TinyLM, ids: torch.Tensor, completion_mask: torch.Tensor):
    """返回 completion token 的 log π、同步左移后的掩码、逐 token 熵。

    三处同步移位：
        logits[:, :-1, :]   位置 t 的 logits 只看到 x_{<=t}，预测 y_{t+1}
        input_ids[:, 1:]    标签左移一位
        mask[:, 1:]         掩码同步左移，否则分母多算 1（02 §5.1 症状 2）
    """
    # 去掉最后一个位置：它没有"下一个 token"可预测，留着只会和错误标签配对
    logits = model(ids)[:, :-1, :]
    # 标签左移一位：位置 t 的目标就是 ids[t+1]
    labels = ids[:, 1:]
    # 先上转 float32 再 log_softmax：半精度下 log 的误差会被 exp(delta) 放大，ratio 与 KL 都靠它算。
    # （本模型是 fp32，这一句在当前配置下是 no-op，但保证精度语义不随 dtype 漂移）
    logp = F.log_softmax(logits.float(), dim=-1)
    # gather 沿词表轴取出"真实下一个 token"那一列，再 squeeze 掉长度 1 的末维 → [N, T-1]
    tok = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    # 逐 token 熵：对整条分布的 −Σp log p（不是采样到那个 token 的概率）。
    # 熵大 = 分布平、还在探索；熵小 = 已经变确定，组内容易全同、优势为 0
    ent = -(logp.exp() * logp).sum(-1)
    # 掩码也必须左移一位：位置 t 的 log π 预测的是 t+1，它是否计入损失应由 mask[t+1] 决定；
    # 不左移就会"最后一个 completion token 被丢掉、prompt 的最后一个 token 被误算进来"
    return tok, completion_mask[:, 1:].float(), ent


# ── 组内优势（04 §2.2 的两版）────────────────────────────────────
def advantages_of(rewards: torch.Tensor, normalize_std: bool, eps: float = 1e-4):
    """rewards: [P, G] -> [P, G]；同时返回奖励全同的组（无梯度信号）。"""
    # 减组内均值：基线来自"同一 prompt 的其他 G-1 条回答"，keepdim 保持 [P,1] 以便广播；每行和为 0
    adv = rewards - rewards.mean(dim=1, keepdim=True)
    # 极差 < 1e-6 视为全同（G 条奖励完全一样）：优势恒 0，这一组不产生梯度，属于"没信号"而不是"学好了"
    flat = (rewards.max(dim=1).values - rewards.min(dim=1).values) < 1e-6
    if normalize_std:
        # 原始 GRPO：除总体标准差（unbiased=False）。用无偏版会在 G=1 时分母为 0，
        # 且 G 小时整体被放大 G/(G-1)；eps 只是防止浮点上的 0 除，全同组分子本来就是 0
        adv = adv / (rewards.std(dim=1, keepdim=True, unbiased=False) + eps)
    # adv 是 [P,G] 的 float，flat 是 [P] 的 bool
    return adv, flat


# ── 奖励：可验证规则，逐位置命中率 ────────────────────────────────
def rewards_of(ids: torch.Tensor, prompts: torch.Tensor,
               lengths: torch.Tensor) -> torch.Tensor:
    """第 i 条回答：completion 的 n 个位置上有多少位等于 prompt 里的 d。"""
    # prompt 的第 0 位就是 d；[N] 形状
    d = prompts[:, 0]
    # 切出 completion 段：[N, ≤4]，真实长度由 lengths 截断
    # 上界写 PROMPT_LEN + N_MAX 而不是 ids.shape[1]：生成时长度可能因 lengths.max() 而变，
    # 但 completion 永远从第 2 位开始、最多 4 位
    comp = ids[:, PROMPT_LEN:PROMPT_LEN + N_MAX]
    # 逐位置比较是否等于 d；[N,1] 与 [N,4] 广播 → [N,4] 的 0/1
    hit = (comp == d[:, None]).float()
    # 有效位掩码：位置 j 是否落在真实长度 n 之内（补齐/占位的 0 不参与统计）
    idx = torch.arange(comp.shape[1], device=comp.device)[None] < lengths[:, None]
    # 命中数 / 真实长度 → [N]，取值 0..1 的分级奖励（不是 0/1 二值，组内才有可比较的差异）
    # lengths.float() 必须转浮点，否则整型除法会直接截断
    return (hit * idx).sum(1) / lengths.float()


def build_batch(prompts: torch.Tensor, lengths: torch.Tensor,
                ids: torch.Tensor):
    """拼出 completion_mask：prompt 两位为 0，只有真实回答 token 为 1。"""
    # n = 生成后序列总长（2 + 本批最大长度）
    n = ids.shape[1]
    # 位置下标 [1,n]，用来和 lengths 广播
    pos = torch.arange(n, device=ids.device)[None]
    # 两个条件同时成立才算 completion：pos >= 2（跳过 prompt）且 pos < 2 + 该条的真实长度；
    # 生成时为已完成的序列补的占位 token 落在 pos >= 2 + length，自然被排除
    mask = ((pos >= PROMPT_LEN) & (pos < PROMPT_LEN + lengths[:, None])).float()
    # prompts 原样返回：调用方需要它算 reward，这里只是把"ids + mask"打包成同一口径
    return ids, mask


# ── 评估 ─────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model: TinyLM, prompts: torch.Tensor, lengths: torch.Tensor,
             n_sample: int = 1, greedy: bool = False):
    """默认按策略采样（greedy=True 才贪心）：返回平均奖励、exact 比例与原始 ids。

    本文件的调用点都没有传 greedy，所以打印出来的 exact 是 n_sample 条采样回答的命中
    比例，不是 argmax 解码的结果；两者在策略还没收敛时会差得比较明显。
    """
    # repeat_interleave：把每条 prompt 连续复制 n_sample 份，得到 [P*n]；
    # 顺序是"每条 prompt 的若干样本连续排列"，与后面 [:4] / [::4] 的切片约定一致
    p = prompts.repeat_interleave(n_sample, 0)
    l = lengths.repeat_interleave(n_sample, 0)
    # 采样/贪心解码，返回 [P*n, 2+max_len]
    ids = generate(model, p, l, greedy=greedy)
    # 逐条奖励 → [P*n]
    r = rewards_of(ids, p, l)
    # 再切一次 completion 段做 exact match 判定
    comp = ids[:, PROMPT_LEN:PROMPT_LEN + N_MAX]
    # 有效位掩码与 rewards_of 里同义
    idx = torch.arange(comp.shape[1], device=comp.device)[None] < l[:, None]
    # exact match：所有真实位置都等于 d；补齐位置用 ~idx 强制为 True，不算错。
    # 这里用 p[:, 0:1] 而不是 p[:, 0]：[N,1] 才能和 [N,4] 广播
    exact = ((comp == p[:, 0:1]) | ~idx).all(dim=1).float()
    # 返回平均奖励、exact 比例、以及原始 ids（自检要打印具体样本）
    return r.mean().item(), exact.mean().item(), ids


# ── 训练 ─────────────────────────────────────────────────────────
def train(*, steps: int, n_prompt: int, n_group: int, inner: int, lr: float,
          clip: float, kl_beta: float, ent_coef: float, dr_grpo: bool,
          seed: int, verbose: bool, device: torch.device):
    # 固定全局随机种子：模型初始化与 torch.multinomial 都依赖它
    torch.manual_seed(seed)
    if device.type == "cuda":
        # CPU 与每张卡各有独立 RNG，只设 manual_seed 时 CUDA 侧仍然随机
        torch.cuda.manual_seed_all(seed)
    # 策略网络；.to(device) 把参数搬到目标设备（模型是在 CPU 上构造的）
    policy = TinyLM().to(device)
    # 参考策略 = 初始权重快照。deepcopy 复制一份完整参数，与 policy 不再共享内存
    ref = copy.deepcopy(policy)
    for p_ in ref.parameters():
        # 冻结参考策略：requires_grad=False 后即使不套 no_grad，前向也不会建图
        p_.requires_grad_(False)
    # Adam 只优化 policy。注意 TinyLM 没有 dropout/BatchNorm，所以 ref 不切 eval() 也不会有随机性
    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    # 构造全部 40 个 prompt（10 个数字 × 4 种长度）：
    # all_d 每个数字重复 4 次 → [0,0,0,0,1,1,1,1,...]；all_n 是 1,2,3,4 循环 10 遍
    all_d = torch.arange(VOCAB).repeat_interleave(N_MAX)
    # all_n 直接建在 device 上：后面要参与 generate 里的比较运算
    all_n = torch.arange(1, N_MAX + 1).repeat(VOCAB).to(device)
    # stack 成 [40,2]：列 0 是 d、列 1 是 n。all_d 先在 CPU 上与 all_n.cpu() 拼好再整体搬到 device，
    # 避免两次跨设备小拷贝
    all_prompts = torch.stack([all_d, all_n.cpu()], dim=1).to(device)   # 40 个 prompt

    # 训练前基线：每题采 20 条，共 800 条序列，降低采样噪声（n_sample=1 时方差太大，前后不可比）
    reward0, acc0, _ = evaluate(policy, all_prompts, all_n, n_sample=20)
    samples = []                    # 存 (step, 4 条代表性样本) 供自检打印
    clip_hits = clip_slots = 0      # token 级越界数 / 参与统计的 completion token 数
    flat_groups = total_groups = 0  # 奖励全同的组数 / 总组数
    last_kl = 0.0                   # KL 的指数滑动平均；初值 0 只为首次打印有定义

    if verbose:
        # acc0 是每题 20 条采样回答里的 exact 比例（evaluate 默认 greedy=False），不是贪心解码结果
        print(f"  初始    | 采样奖励 {reward0:.3f} | 采样 exact {acc0 * 100:5.1f}%")

    for step in range(steps):
        # 每步随机抽 n_prompt 个 prompt（有放回）：40 个全跑一遍太慢，抽样近似全量分布。
        # randint 不带 device → 返回 CPU 的 int64 下标，用它索引 device 上的张量是允许的
        idx = torch.randint(len(all_prompts), (n_prompt,))
        # repeat_interleave 让同一 prompt 的 G 条回答连续排列 → [P*G, 2]；
        # 这个"组优先、组内次之"的顺序必须与后面 adv.reshape(-1,1) 完全一致
        prompts = all_prompts[idx].repeat_interleave(n_group, 0)   # [P*G, 2]
        # 长度同步复制：[P*G]，决定每条要生成几个 token
        lengths = all_n[idx].repeat_interleave(n_group, 0)

        with torch.no_grad():
            # 采样阶段不建图：这一批动作只是"经验数据"，梯度只在 inner 的重算里产生
            ids = generate(policy, prompts, lengths)
        # 拼掩码：ids 原样返回，comp_mask [N, 2+max_len]
        ids, comp_mask = build_batch(prompts, lengths, ids)

        # 打分：[N] → view 成 [P, G]，行是 prompt、列是同一 prompt 的 G 条回答
        rewards = rewards_of(ids, prompts, lengths).view(n_prompt, n_group)
        # 组内优势：[P,G]；dr_grpo 时不除 std
        adv, flat = advantages_of(rewards, normalize_std=not dr_grpo)
        flat_groups += int(flat.sum())
        total_groups += n_prompt

        # 采样时的 log π（即 π_old）：用当前 policy 重算一遍而不是在 generate 里累积，
        # 这样 log π 的口径与 inner 里完全一致（同一函数、同一掩码），ratio 第一步才严格等于 1
        logp_old, mask, _ = completion_logp(policy, ids, comp_mask)
        # detach：π_old 是历史常数。不 detach 的话 ratio 分子分母同源，比值恒为 1、clip 永不触发
        logp_old = logp_old.detach()
        # 把 [P,G] 的优势扩到 token 维：[N,1] → expand_as(mask) → [N, T-1]。
        # expand 不复制内存，只是改 stride；同一行的所有 token 共享同一个组内优势
        adv_tok = adv.reshape(-1, 1).expand_as(mask)
        # 参考策略的 log π：ref 参数已冻结，前向不会建图，这里不需要额外 no_grad
        ref_logp, _, _ = completion_logp(ref, ids, comp_mask)

        for _ in range(inner):
            # 重新算当前策略的 log π 与逐 token 熵（上一步 inner 已更新过参数）
            logp, _, ent = completion_logp(policy, ids, comp_mask)
            # token 级比值 π_θ/π_old；old 已 detach，只有分子带梯度
            ratio = (logp - logp_old).exp()                       # token 级比值
            # 把比值夹到 [1-clip, 1+clip]：超出部分梯度为 0（clamp 在区间外导数为 0）
            clipped = ratio.clamp(1.0 - clip, 1.0 + clip)
            # 悲观下界：优势>0 时封顶、优势<0 时封底；min 让"更新更猛"不再带来额外收益。
            # adv_tok 与 ratio 都是 [N,T-1]，逐 token 相乘，不需要广播
            surrogate = torch.min(ratio * adv_tok, clipped * adv_tok)

            # k3 KL 估计：Δ = logπ_ref − logπ_θ，exp(Δ) − Δ − 1 恒非负，Δ=0 时为 0
            delta = ref_logp - logp                               # k3 KL 估计
            # 乘 mask 把 prompt 与 pad 位置的 KL 清零，避免"原始分布差异"被算进 loss
            kl = (delta.exp() - delta - 1.0) * mask

            # 长度归一：原始 GRPO 用 1/|o_i|（每条 completion 的真实 token 数），
            # Dr. GRPO 改用常数 N_MAX=4（去掉长度偏差，代价是短回答被过度归一、权重变小）
            # full_like 保证 dtype/device 与 mask.sum(1) 一致，避免除法的类型提升
            denom = mask.sum(1) if not dr_grpo else torch.full_like(mask.sum(1), N_MAX)
            # 先按序列求和再除分母 → [N]：每条回答一个标量，长度不同的回答不再因 token 多而权重更大
            per_seq = (surrogate * mask).sum(1) / denom           # 1/|o_i| 或常数归一
            kl_per_seq = kl.sum(1) / denom
            # 逐 token 熵同样按长度平均，量级才与 per_seq 可比
            ent_per_seq = (ent * mask).sum(1) / denom
            # 负号把"最大化"变成"最小化"：最大化 (surrogate − β·KL) 并对序列取均值，
            # 同时加熵奖励（最大化熵 → loss 里减）；ent_coef 只维持探索，不改变 GRPO 链路本身
            loss = -(per_seq - kl_beta * kl_per_seq).mean() - ent_coef * ent_per_seq.mean()

            opt.zero_grad()   # 清空上一步累积的梯度
            loss.backward()   # 反传；采样阶段的 ids/adv 都是常量，梯度只走 policy
            opt.step()        # 更新参数

            with torch.no_grad():
                # 越界统计只看真实 completion token：prompt 位置 ratio 恒为 1，混进来会稀释比例
                outside = ((ratio < 1.0 - clip) | (ratio > 1.0 + clip)) & (mask > 0)
                clip_hits += int(outside.sum())
                # 分母也只用真实 completion token 数，与上面的分子同口径
                clip_slots += int(mask.sum())
                # k3 估计逐 inner 步波动很大，打印用滑动平均
                # 0.9/0.1 的 EMA：单步噪声被压掉，但仍能反映最近几十步的趋势
                last_kl = 0.9 * last_kl + 0.1 * (kl.sum() / mask.sum()).item()

        # 打印频率：把总步数分成约 6 段；steps 很小时 max(…,1) 防止除 0 或永不打印
        if verbose and (step % max(steps // 6, 1) == 0 or step == steps - 1):
            # 评估 40 题 × 4 条采样，只为看趋势（比基线的 20 条噪声大，但省时间）
            r, a, ids_eval = evaluate(policy, all_prompts, all_n, n_sample=4)
            if step in (0, steps // 2, steps - 1):
                # ids_eval 是 [160, T]（40 题 × 4 条连续排列），[::4] 取每条 prompt 的第 1 条 → [40,T]，
                # 再按 SHOW_IDX 挑 4 行存快照
                samples.append((step, ids_eval[::4][SHOW_IDX].tolist()))
            print(f"  迭代 {step:3d} | 采样奖励 {r:.3f} | 采样 exact {a * 100:5.1f}% "
                  f"| 退化组 {int(flat.sum())}/{n_prompt} "
                  f"| 越界(全槽位) {clip_hits / max(clip_slots, 1) * 100:4.1f}% | KL {last_kl:.4f}")

    # 训练后终评：与 reward0/acc0 同口径（20 条采样），差值才可比较
    reward1, acc1, _ = evaluate(policy, all_prompts, all_n, n_sample=20)
    # max(…,1) 兜底极端配置下分母为 0（比如 inner=0 从未统计过 clip）
    return dict(reward0=reward0, acc0=acc0, reward1=reward1, acc1=acc1,
                clip_frac=clip_hits / max(clip_slots, 1),
                flat_rate=flat_groups / max(total_groups, 1), kl=last_kl,
                samples=samples, all_prompts=all_prompts, all_n=all_n)


def _fmt(prompt, ids, n):
    # prompt 是 [d, n] 的 python 列表，取第 0 位当目标字符
    d = int(prompt[0])
    # 从第 2 位开始取 n 个 token，拼成字符串（落成 "333" 这样的可比文本）
    comp = "".join(str(int(x)) for x in ids[PROMPT_LEN:PROMPT_LEN + n])
    # <4 左对齐补空格，让多行输出对齐；命中判定用整串相等，避免"部分正确"被算成对
    return f"prompt=({d},{n}) 目标={str(d) * n:<4} 采样={comp:<4} 命中={'OK' if comp == str(d) * n else 'x'}"


def _selftest() -> None:
    harden_console()
    device = pick_device("auto")
    if device.type == "cpu" and torch.get_num_threads() > 4:
        # 这个模型每步只有几十万个乘加，线程再多同步开销就超过并行收益，反而更慢
        torch.set_num_threads(4)
    # 计时起点：自检要在十几秒量级内跑完
    t0 = time.time()
    # 超参集中在一个 dict 里方便打印；steps=400 是让"从随机到学会复制"这段曲线完整走完
    args = dict(steps=400, n_prompt=8, n_group=8, inner=2, lr=5e-3, clip=0.2,
                kl_beta=0.0, ent_coef=0.01, dr_grpo=False, seed=0, verbose=True,
                device=device)

    print("GRPO 在字符级 TinyLM 上（词表 10，completion 长 1–4，G=8，"
          f"inner={args['inner']}，clip={args['clip']}）")
    # 打印实际设备：CUDA 附带卡名，CPU 只显示 cpu
    print(f"device：{device}" + (f"（{torch.cuda.get_device_name(0)}）" if device.type == "cuda" else ""))
    print("归一化：原始 GRPO，A_hat=(r-mean)/(std+eps)，损失按 1/|o_i| 归一到序列")
    # 默认跑原始 GRPO（不传 --dr-grpo 对应的就是 dr_grpo=False）
    out = train(**args)

    print(f"\n训练前：采样奖励 {out['reward0']:.3f} | 采样 exact {out['acc0'] * 100:.1f}%")
    print(f"训练后：采样奖励 {out['reward1']:.3f} | 采样 exact {out['acc1'] * 100:.1f}%")
    # 样例同样来自采样解码（evaluate 默认 greedy=False），与上面的 exact 指标同口径
    print("\n训练中间的采样结果（采样解码，4 个代表性 prompt）：")
    for step, rows in out["samples"]:
        print(f"  迭代 {step}:")
        # rows 是 4 行（对应 SHOW_IDX），zip 上对应的 prompt 与真实长度后逐行格式化
        for i, (prompt, ids) in enumerate(zip(out["all_prompts"][SHOW_IDX].tolist(), rows)):
            print("    " + _fmt(prompt, ids, int(out["all_n"][SHOW_IDX[i]])))

    print(f"\ntoken 级越界比例（|ratio-1| > {args['clip']}，全程累计；含优势为 0 的 token）："
          f"{out['clip_frac'] * 100:.1f}%")
    print(f"组内奖励全同的比例（无梯度信号的组）：{out['flat_rate'] * 100:.1f}%")
    # 这里的 KL 是 EMA（0.9/0.1）后的值，不是最终单步的即时值
    print(f"训练结束时平均 KL(π_ref‖π_θ) 的 k3 估计（EMA）：{out['kl']:.4f}")

    # 三条断言覆盖"真的学会了 + clip 链路真的生效"：奖励大幅提升、exact 接近满分、ratio 确实越界过
    assert out["reward1"] > out["reward0"] + 0.5, "采样奖励没有明显改善"
    assert out["acc1"] >= 0.9, "采样解码没有学会复制任务"
    assert out["clip_frac"] > 0.0, "整个训练中 token 级 ratio 从未越界"

    # 末尾汇总耗时：CPU 上若远超十几秒，通常是线程数或设备选择出了问题
    print(f"\ngrpo_char_lm.py 自检通过：自回归采样→completion 掩码→token 级 "
          f"log π→组内优势→ratio/clip 更新，exact match 从随机水平升到接近满分"
          f"（{time.time() - t0:.1f} s）")


if __name__ == "__main__":
    # CLI 入口：无参数 → 自检；有参数 → 按用户给的超参训练
    parser = argparse.ArgumentParser(description="字符级 TinyLM 上的 token 级 GRPO")
    parser.add_argument("--dr-grpo", action="store_true",
                        help="Dr. GRPO 形式：优势不除 std、长度归一改成常数")
    parser.add_argument("--steps", type=int, default=400)      # 外层迭代数
    parser.add_argument("--prompts", type=int, default=8)      # 每步抽几个 prompt（P）
    parser.add_argument("--group", type=int, default=8)        # 每个 prompt 采几条（G）
    parser.add_argument("--inner", type=int, default=2)        # 同一批数据做几次更新
    parser.add_argument("--lr", type=float, default=5e-3)      # 小模型从零训，学习率可以偏大
    parser.add_argument("--clip", type=float, default=0.2)     # PPO 裁剪半径
    parser.add_argument("--kl-beta", type=float, default=0.0)  # 默认关掉 KL：先看纯 GRPO 链路
    parser.add_argument("--ent-coef", type=float, default=0.01)  # 熵奖励：防止策略过早变确定、优势恒 0
    parser.add_argument("--seed", type=int, default=0)         # 随机种子
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="默认 auto：有 CUDA 就用 CUDA")
    parser.add_argument("--quiet", action="store_true")        # 关掉逐步打印
    ns = parser.parse_args()

    if len(sys.argv) == 1:
        # 只在"完全没给参数"时自检；给了参数说明想自己调，不该再跑一遍 400 步
        _selftest()
    else:
        harden_console()
        device = pick_device(ns.device)
        if device.type == "cpu" and torch.get_num_threads() > 4:
            # 与自检同理：小模型在 CPU 上线程过多反而更慢
            torch.set_num_threads(4)
        t0 = time.time()
        # 设备与耗时是排查"为什么这么慢"的两个首要读数
        print(f"device：{device}" + (f"（{torch.cuda.get_device_name(0)}）"
                                     if device.type == "cuda" else ""))
        res = train(steps=ns.steps, n_prompt=ns.prompts, n_group=ns.group,
                    inner=ns.inner, lr=ns.lr, clip=ns.clip, kl_beta=ns.kl_beta,
                    ent_coef=ns.ent_coef, dr_grpo=ns.dr_grpo, seed=ns.seed,
                    verbose=not ns.quiet, device=device)
        # 一行汇总：奖励/exact 的前后对比 + 两个诊断比例 + 墙钟
        print(f"采样奖励 {res['reward0']:.3f} -> {res['reward1']:.3f} | "
              f"采样 exact {res['acc0'] * 100:.1f}% -> {res['acc1'] * 100:.1f}% | "
              f"越界(全槽位) {res['clip_frac'] * 100:.1f}% | 退化组 {res['flat_rate'] * 100:.1f}% | "
              f"{time.time() - t0:.1f} s")
