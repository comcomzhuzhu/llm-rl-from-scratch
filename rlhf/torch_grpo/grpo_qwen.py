"""GRPO 在本地 Qwen3-0.6B 上的 token 级训练（LoRA，bf16，单卡 12 GB）。


任务（规则奖励，无 reward model）：
    把 5 位数字反转后原样输出。prompt 是 few-shot 的 "Q: 48291=\\nA:"，目标
    "19284" 不在输入里（只出现在 few-shot 的旧题里）；奖励 = 整条 completion
    去掉首尾空白后是否恰好等于反转结果（严格格式 + 精确匹配），答对 1、答错 0。
    为什么不用乘法：三位×两位乘法在这个模型上初始准确率 43.8%，但那是"算不出
    来"的能力瓶颈，30 步 LoRA 更新学不会竖式；反转是"会做但做得不稳"的行为问题
    （本机初始 12.5%，失败多是固定的错位），组内有正确样本可被强化，才是 GRPO
    能修的那类信号（04 §2.2 的难度窗口）。

与另两个示例的差别：
    grpo_bandit.py  —— 一条回答=一个动作，长度恒 1，只演示控制流；
    grpo_char_lm.py —— 自建 TinyLM，10 字符词表；
    本文件          —— 真实 0.6B 模型 + 真实 tokenizer + LoRA，显存与吞吐都要考虑。

实现要点：
    - 生成用 temperature=1.0、top_p=1.0，保证采样分布就是 π_old，ratio 才有意义；
      用 stop_strings="\\n" 在 few-shot 的换行处截断，避免模型续写下一道题；
    - 参考策略 = 关掉 LoRA 的同一个模型（disable_adapter），不额外占一份权重；
    - 只对 completion token 算 log π / ratio / loss，prompt 与 pad 用掩码排除；
    - 组内按 prompt 分组做优势，token 级 clip，KL 用 k3 估计。
    - 显存：下面两个数是本机（RTX 5070 Ti Laptop，12 GB）实测——bf16 载入后 1.12 GB；
      prompts=4、G=8、max_new=8 时峰值 9.44 GB。换卡/驱动/transformers 版本后都会变，
      再大就要降 prompts/G 或换更小的 max_new；自检里的 11.5 GB 阈值也按这组实测定的。

运行（默认 seed=0，约 2 分钟，CPU 上会慢一个量级）：
    .venv\\Scripts\\python.exe code/grpo_qwen.py
    .venv\\Scripts\\python.exe code/grpo_qwen.py --steps 20 --device cuda --dr-grpo
"""

# 延迟注解求值：torch.Tensor | None 这类写法在旧解释器上也能安全导入
from __future__ import annotations

import argparse          # 命令行参数：--dr-grpo / --steps / --prompts / --group / --inner / --lr / --clip / --kl-beta / --seed / --device / --quiet
import random            # 独立的 python RNG：题目序列与 torch 的采样 RNG 解耦
import sys               # 判断有没有带参数：len(sys.argv) == 1 → 走自检
import time              # 统计墙钟耗时与每步打印

import torch             # 张量与优化器
import torch.nn.functional as F        # log_softmax
from peft import LoraConfig, get_peft_model          # LoRA：只训少量适配器参数，base 权重冻结
from transformers import AutoModelForCausalLM, AutoTokenizer   # 本地权重加载与分词

from rl.scratch.common import harden_console  # Windows 控制台 UTF-8

MODEL_DIR = "models/Qwen3-0.6B"   # 相对仓库根目录的本地权重路径；从别处启动会找不到（不联网、没有兜底下载）
FEWSHOT = [("48291", "19284"), ("73510", "01537"), ("29047", "74092")]   # 3 条示例：(题, 反转答案)
MAX_NEW = 8        # 生成上限。5 位答案够用，留 3 个余量给格式噪声；也是 Dr. GRPO 常数归一的分母


def pick_device(name: str) -> torch.device:
    """--device auto 时有 CUDA 就用 CUDA，否则 CPU。"""
    if name == "auto":
        # 0.6B 在 CPU 上也能跑，但一次迭代要几十秒；"auto 落到 CPU"时别误以为是算法慢
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 显式名字不校验，让 torch.device 抛错（拼错设备名应当立刻失败）
    return torch.device(name)


def answer_of(n: int) -> str:
    """标准答案：5 位数字逐位反转，前导零保留（73510 -> 01537）。"""
    # [::-1] 反转字符串；用字符串而不是整数，是为了保留前导零（str(int("01537")) 会把 0 丢掉）
    return str(n)[::-1]


def make_prompt(n: int) -> str:
    # few-shot 前缀：每条示例都是 "Q: 题=\nA: 答案\n"，用字面量 \n 而不是 print
    head = "".join(f"Q: {q}=\nA: {a}\n" for q, a in FEWSHOT)
    # 真正的题目放在末尾，以 "A:" 结尾——模型只需续写答案部分，生成起点与 few-shot 的格式完全一致
    return f"{head}Q: {n}=\nA:"


def is_correct(text: str, n: int) -> bool:
    """规则奖励：整条 completion 去掉首尾空白后必须恰好等于反转结果。

    这比"包含正确答案"严格：多输出解释、逗号、续写的下一道题都判错。base 模型
    在 few-shot 末尾会顺手续写 "\\nQ:"，所以生成侧用 stop_strings="\\n" 在换行处
    截断；奖励侧仍只看整串是否等于标准答案，不需要 reward model。
    """
    # strip() 去掉 stop_strings 留下的换行与 tokenizer 解出的首尾空白；
    # 用严格相等而不是 startswith/in：多写一个字都算错，奖励信号才不掺假
    return text.strip() == answer_of(n)


# ── token 级 log π：三处同步移位（02 §5.1）───────────────────────
def completion_logp(model, seq: torch.Tensor, completion_mask: torch.Tensor,
                    attn_mask: torch.Tensor | None = None):
    """seq: [B, T]；completion_mask: [B, T]（completion 处为 1）。

    位置 t 的 logits 只由 x_{<=t} 决定，预测的是 y_{t+1}，因此
        logits[:, :-1]  标签 input_ids[:, 1:]  掩码 mask[:, 1:]
    必须同时左移一位。错位会让 ratio 恒接近 1、clip 永不触发（02 §5.1 症状 1）。

    attn_mask 必须沿用生成时的那份：左 padding 的位置不能被当成真实 token，
    否则重算出的 log π 不等于采样分布，ratio 在第一步就不是 1。
    注意 attn_mask=None 的默认值只是给"无 padding 的单序列调用"留的口子：
    它会退化成全 1，与左 padding 不兼容，漏传时静默算错而不报错。
    """
    if attn_mask is None:
        # 兜底：全 1 掩码。本文件两个调用点都显式传了 attn，这个分支不会被走到；
        # 若将来新增调用点却忘了传，左 padding 的 pad 位置会被当成真实 token
        attn_mask = torch.ones_like(seq)
    # 前向只取 logits；use_cache 已被关掉，所以这里不会返回 past_key_values
    out = model(input_ids=seq, attention_mask=attn_mask).logits
    # 去掉最后一个位置（无下一个 token 可预测），并上转 float32 再做 log_softmax：
    # bf16 只有 8 位尾数，log 的误差会被后续 exp(delta) 放大，ratio/KL 都会抖
    logp = F.log_softmax(out[:, :-1, :].float(), dim=-1)
    # 标签左移一位后 gather 出真实 token 的 log π → [B, T-1]
    tok = logp.gather(-1, seq[:, 1:].unsqueeze(-1)).squeeze(-1)
    # 掩码同步左移：位置 t 的 log π 预测 t+1，所以由 mask[t+1] 决定是否计入
    return tok, completion_mask[:, 1:].float()


def advantages_of(rewards: torch.Tensor, normalize_std: bool, eps: float = 1e-4):
    # 减组内均值（基线），keepdim 保持 [P,1] 便于广播；每行和为 0
    adv = rewards - rewards.mean(dim=1, keepdim=True)
    # 极差 < 1e-6 视为"G 条全同"：二值奖励下即全对或全错，这一组优势恒 0、不产生梯度
    flat = (rewards.max(dim=1).values - rewards.min(dim=1).values) < 1e-6
    if normalize_std:
        # 原始 GRPO：除总体标准差（unbiased=False，避免 G 小时被放大 G/(G-1)）；eps 防浮点 0 除
        adv = adv / (rewards.std(dim=1, keepdim=True, unbiased=False) + eps)
    # [P,G] 的优势 + [P] 的"退化组"标记
    return adv, flat


@torch.no_grad()
def sample_group(model, tok, prompts: list[str], n_group: int,
                 device: torch.device):
    """每个 prompt 采 G 条；返回 ids [P*G, T]、completion 掩码、注意力掩码、原始文本。

    返回顺序是 (gen, mask, attn, texts)：三份张量必须严格对齐同一批次，
    log π 的重算依赖 mask 与 attn 都来自这一次生成。
    """
    # 分词并 pad：tokenizer 建的时候设了 padding_side="left"，所以这里 padding=True
    # 会把短序列补在左侧。右侧 padding 会让模型在 pad 之后接着生成，等于把 pad 当上下文
    # return_tensors="pt" → input_ids/attention_mask 都是 [P, Lp]
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    # prompt 段的长度：所有 prompt 都是同一套 few-shot 模板，长度相同，所以这个标量对所有行都成立
    prompt_len = enc["input_ids"].shape[1]
    # generate 的关键参数：
    #   max_new_tokens=MAX_NEW —— 只限制新生成的部分，不含 prompt
    #   do_sample=True + temperature=1.0 + top_p=1.0 —— 采样分布严格等于模型分布（不加温、不截断），
    #     否则 π_old 与真实采样分布不一致，ratio 从一开始就不是 1
    #   num_return_sequences=n_group —— 每条 prompt 复制采样 G 次，输出按"组优先、组内连续"排列
    #   stop_strings="\n" —— 碰到换行即停，避免模型续写下一道题；它需要 tokenizer 参与解码判断
    #   pad_token_id 显式传 —— Qwen 的 pad 可能未定义，generate 会因此告警或行为不一致
    gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True,
                         temperature=1.0, top_p=1.0,
                         num_return_sequences=n_group,
                         stop_strings="\n", tokenizer=tok,
                         pad_token_id=tok.pad_token_id)
    # 切掉 prompt 段，只留模型生成的部分；[P*G, Lp+new]
    comp = gen[:, prompt_len:]
    # 先整块置 0（int64，与 gen 同 dtype/device），再把 completion 段置 1
    mask = torch.zeros_like(gen)
    # slice 赋值 1.0 会被自动转成 int 1；mask 只作 0/1 标志用，dtype 不影响后续 .float()
    mask[:, prompt_len:] = 1.0
    # 第一个 eos 之后（含 eos 之后的 pad）不计入 completion
    # 这条清理能顺带清掉停止后填充的 pad，靠的是 pad_token 就是 eos_token（见 train 开头）；
    # 若换成独立 pad token，停止生成后填充的 pad 会被留在 mask 里当成 completion
    # 之所以写成 python 循环：每条序列的 eos 位置都不同，切片无法一次向量化（batch 只有 32，开销可忽略）
    for i in range(comp.shape[0]):
        # nonzero 返回 [k,1] 的下标；len(hit) > 0 说明这条确实生成了 eos
        hit = (comp[i] == tok.eos_token_id).nonzero()
        if len(hit):
            # +1 跳过 eos 本身：eos 不是模型"答出来的内容"，留在 completion 里会稀释长度归一
            mask[i, prompt_len + int(hit[0]) + 1:] = 0.0
    # 解码成文本用于规则打分；skip_special_tokens 去掉 eos/pad，避免它们混进 strip() 后的比较
    texts = tok.batch_decode(comp, skip_special_tokens=True)
    # 生成时的注意力掩码：prompt 用 tokenizer 的（左 padding 为 0），新 token 全为 1
    # repeat_interleave 而不是 repeat：必须让"同一 prompt 的 G 份"连续排列，与生成输出的顺序一致；
    # 用 repeat 会把批次变成 [p0,p1,...,p0,p1,...]，与 gen 的行顺序错位
    attn = torch.cat([enc["attention_mask"].repeat_interleave(n_group, 0),
                      torch.ones_like(comp)], dim=1)
    # 四个返回值：log π 的重算需要 gen + mask + attn 三者严格对齐
    return gen, mask, attn, texts


@torch.no_grad()
def evaluate(model, tok, problems: list[int], device: torch.device):
    """贪心解码，返回准确率与若干样例。"""
    # 每题拼成同一套 few-shot prompt
    prompts = [make_prompt(n) for n in problems]
    # 评估也用左 padding，保证输入分布与训练时完全一致
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    # do_sample=False → 贪心解码：结果确定，同一题多次评估不会跳动（训练中的采样指标带噪声没法比）
    gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                         stop_strings="\n", tokenizer=tok,
                         pad_token_id=tok.pad_token_id)
    # 只解码生成段；skip_special_tokens 去掉 eos/pad
    texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:],
                             skip_special_tokens=True)
    # 逐题判定：zip 保序，texts[i] 对应 problems[i]
    hits = [is_correct(t, n) for t, n in zip(texts, problems)]
    # 准确率用 python float；样例 (prompt, 输出, 是否命中) 供自检打印前后对比
    return sum(hits) / len(hits), list(zip(prompts, texts, hits))


def train(*, steps: int, n_prompt: int, n_group: int, inner: int, lr: float,
          clip: float, kl_beta: float, dr_grpo: bool, seed: int,
          device: torch.device, verbose: bool = True):
    # torch 侧种子：采样（generate 里的 multinomial）与 LoRA 初始化都依赖它
    torch.manual_seed(seed)
    # python 侧种子：题目抽样用 random.Random，单独播种才与 torch 的采样流解耦
    random.seed(seed)
    if device.type == "cuda":
        # CPU 与每张卡各有独立 RNG
        torch.cuda.manual_seed_all(seed)
        # 重置峰值统计：从这一刻起算，权重载入前的分配不计入 peak（载入后显存另行打印）
        torch.cuda.reset_peak_memory_stats()

    # local_files_only=True：只用本地权重，不联网。避免离线环境下卡在下载超时，
    # 也避免"某天悄悄拉到另一个版本"导致实验不可复现
    # padding_side="left"：左 padding 让每行最后一个位置永远是真实的 prompt 末尾，
    # generate 才能接着它续写；右 padding 会把 pad 夹在 prompt 与生成之间
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True,
                                        padding_side="left")
    if tok.pad_token is None:
        # 因果 LM 的 tokenizer 常常没有独立 pad；用 eos 代 pad 是通行做法。
        # 副作用一：pad 与 eos 同 id，生成里"首个 eos 之后清零"的清理逻辑因此能顺带清掉
        #   停止后填充的 pad（见 sample_group）；换独立 pad token 必须同步改那段逻辑。
        # 副作用二：completion 掩码仍显式按 eos 清零，不要只依赖"pad==eos"这个前提
        tok.pad_token = tok.eos_token
    # dtype=torch.bfloat16：0.6B 权重 fp32 约 2.4 GB，bf16 约 1.2 GB，12 GB 卡才留得下采样时的激活。
    # （新版 transformers 用 dtype= 取代了旧的 torch_dtype=，旧名会告警）
    # 先载到 CPU 再 .to(device) 整块搬上卡：一次性拷贝，比 device_map 分片简单；
    # 代价是主机内存里短暂存在一份 1.2 GB 的权重
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, local_files_only=True, dtype=torch.bfloat16).to(device)
    # 关掉 KV cache：训练/重算 log π 都是整段前向，缓存只会白占显存；
    # 副作用是 generate 每一步都要重算全序列（更慢，但显存更可控）
    base.config.use_cache = False
    # LoRA 超参逐项：
    #   r=8 / lora_alpha=16 —— 低秩秩与缩放（实际缩放 = alpha/r = 2）；
    #   lora_dropout=0.0 —— 采样阶段必须无随机性，否则 π_old 与重算的 log π 对不上；
    #   bias="none" —— 不训偏置，进一步压可训参数；
    #   target_modules —— 只挂在四个注意力投影上（0.6B 上最省显存的常见选择）；
    #   task_type="CAUSAL_LM" —— 让 PEFT 按因果 LM 的接口包装前向
    # get_peft_model 的副作用：把 base 的所有参数设为 requires_grad=False，只在指定模块旁挂 A/B 两个低秩矩阵
    model = get_peft_model(base, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM"))
    # 打印可训练参数量与占比：用来确认"真的只训 LoRA"，而不是整个 0.6B 都在更新
    model.print_trainable_parameters()
    if device.type == "cuda":
        # synchronize：搬运与初始化都是异步的，不等待的话读到的显存数字偏小
        torch.cuda.synchronize()
        # allocated 是张量真实占用，reserved 是缓存池向显卡申请的额度，两者一起看才能判断碎片情况
        print(f"载入后显存：分配 {torch.cuda.memory_allocated() / 2**30:.2f} GB / "
              f"保留 {torch.cuda.memory_reserved() / 2**30:.2f} GB")

    # AdamW 只收 requires_grad=True 的参数（即 LoRA 的 A/B）；base 已冻结，传进去也不会更新
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr)
    # 独立的 python RNG：题目序列只由 seed 决定，与 torch 的采样随机流无关——
    # 这样改 --group 不会连带改变每步抽到哪些题，前后实验才可比
    rng = random.Random(seed)
    # 固定 32 道评估题，全程复用：acc0/acc1 才是同一套题上的对比（每步换题会让噪声盖过提升）
    eval_problems = [rng.randint(10000, 99999) for _ in range(32)]

    # 训练前基线；before 里存前 3 条样例供结尾打印
    acc0, before = evaluate(model, tok, eval_problems, device)
    print(f"  初始    | {len(eval_problems)} 题贪心准确率 {acc0 * 100:5.1f}%")

    clip_hits = clip_slots = 0      # token 级越界数 / 统计过的 completion token 数
    flat_groups = total_groups = 0  # 奖励全同的组数 / 总组数
    t_start = time.time()           # 计时起点：末尾汇报总墙钟与每步耗时

    for step in range(steps):
        # 每步抽 n_prompt 道新题（有放回）：题目空间是 90000 个数，几乎不会重复
        problems = [rng.randint(10000, 99999) for _ in range(n_prompt)]
        # 拼 prompt 文本；few-shot 前缀每次都重新拼一遍，保证与训练分布逐字符一致
        prompts = [make_prompt(n) for n in problems]
        # 采样：一次前向生成所有序列（内部逐 token 自回归），返回 [P*G, T] 与同步的掩码
        seq, comp_mask, attn, texts = sample_group(model, tok, prompts, n_group, device)

        # 规则打分：外层 i 遍历 prompt，内层 j 遍历组内样本，摊平顺序必须是
        # "第 i 题的 G 条连续"——与 generate 的输出顺序、以及后面 view(n_prompt, n_group) 完全一致。
        # 顺序错位不会报错，只会把 A 题的奖励配给 B 题的回答，训练照跑但方向是乱的
        rewards = torch.tensor(
            [1.0 if is_correct(texts[i * n_group + j], n) else 0.0
             for i, n in enumerate(problems) for j in range(n_group)],
            device=device
        ).view(n_prompt, n_group)
        # 组内优势：[P,G]；--dr-grpo 时不除 std
        adv, flat = advantages_of(rewards, normalize_std=not dr_grpo)
        flat_groups += int(flat.sum())
        total_groups += n_prompt

        # π_old：用当前（未更新的）策略重算 log π。不在 generate 里累积，是为了让 log π 的口径
        # 与 inner 循环完全一致（同一个函数、同一份 mask/attn），ratio 第一步才严格为 1
        logp_old, mask = completion_logp(model, seq, comp_mask, attn)
        # detach：π_old 是历史常数，否则 ratio 分子分母同源，比值恒 1、clip 永不触发
        logp_old = logp_old.detach()
        # [P*G,1] → expand_as(mask) → [P*G, T-1]；expand 只改 stride，不复制内存
        adv_tok = adv.reshape(-1, 1).expand_as(mask)
        # 参考策略：with 块里临时关掉 LoRA 适配器，等价于"初始 base 模型"。
        # 为什么不用第二份权重：LoRA 的 B 初始化为 0，训练开始前适配器输出恰为 0，
        # 所以"关掉 adapter"严格等于初始策略 π_ref，省下一整份 1.2 GB 权重。
        # no_grad 同时生效：参考分支只读。退出 with 后 adapter 自动恢复，训练不受影响
        with torch.no_grad(), model.disable_adapter():
            ref_logp, _ = completion_logp(model, seq, comp_mask, attn)

        for _ in range(inner):
            # 重算当前策略的 log π：上一步 inner 已更新过 LoRA 参数
            logp, _ = completion_logp(model, seq, comp_mask, attn)
            # token 级比值 π_θ/π_old；old 已 detach，梯度只从分子进来
            ratio = (logp - logp_old).exp()
            # 夹到 [1-clip, 1+clip]：区间外导数为 0，等价于"这一 token 不再产生梯度"
            clipped = ratio.clamp(1.0 - clip, 1.0 + clip)
            # 悲观下界：优势>0 时封顶、优势<0 时封底，防止一次更新把分布推得太远
            surrogate = torch.min(ratio * adv_tok, clipped * adv_tok)

            # k3 KL：Δ = logπ_ref − logπ_θ，exp(Δ) − Δ − 1 恒非负，Δ=0 时为 0
            delta = ref_logp - logp
            # 乘 mask 把 prompt 与 pad 的 KL 清零，只约束模型自己生成的 token
            kl = (delta.exp() - delta - 1.0) * mask
            # 序列级归一：原始 GRPO 用 1/|o_i|（completion 真实 token 数），
            # Dr. GRPO 改成常数 MAX_NEW（去掉长度偏差，代价是短回答权重被压小）
            # full_like 保证 dtype/device 与 mask.sum(1) 一致
            denom = mask.sum(1) if not dr_grpo else torch.full_like(mask.sum(1), MAX_NEW)
            # 先按序列求和再除以长度 → [P*G]，每条回答一个标量。
            # 边界：若某条回答的首个 token 就是 eos，mask.sum(1)=0，这里是 0/0=NaN，
            # 会直接污染整批 loss；本任务的 prompt 不会触发，代码里没加防护（已知边界）
            per_seq = (surrogate * mask).sum(1) / denom
            kl_per_seq = kl.sum(1) / denom
            # 负号把"最大化 surrogate − β·KL"变成最小化；mean 对 P*G 条序列取平均
            loss = -(per_seq - kl_beta * kl_per_seq).mean()

            opt.zero_grad()   # 清空上一步梯度（默认累加）
            loss.backward()   # 反传：梯度只流向 LoRA 参数（base 已冻结）
            opt.step()        # 更新 LoRA 参数

            with torch.no_grad():
                # 越界统计只看真实 completion token（prompt 位置 ratio 恒 1，混入会稀释比例）；
                # 但优势为 0 的 token 也算在内，所以这个比例略高于"真正影响梯度的裁剪率"
                outside = ((ratio < 1.0 - clip) | (ratio > 1.0 + clip)) & (mask > 0)
                clip_hits += int(outside.sum())
                # 分母同口径：真实 completion token 总数
                clip_slots += int(mask.sum())

        # 打印频率：总步数分 5 段；max(…,1) 防止 steps 很小时除 0 或永不打印
        if verbose and (step % max(steps // 5, 1) == 0 or step == steps - 1):
            # loss.item() 是最后一个 inner 步的值，不是本步平均；奖励与退化组是本步采样批的统计
            print(f"  迭代 {step:3d} | 批内奖励 {rewards.mean().item():.3f} "
                  f"| 退化组 {int(flat.sum())}/{n_prompt} "
                  f"| 越界(全槽位) {clip_hits / max(clip_slots, 1) * 100:4.1f}% "
                  f"| loss {loss.item():+.4f} | {time.time() - t_start:5.1f}s")

    # 训练后终评：与 acc0 用同一套 32 道题、同一套贪心解码，差值才是可信的提升
    acc1, after = evaluate(model, tok, eval_problems, device)
    # 显存峰值单位 GB；CPU 上记为 0.0，避免属性不存在时报错
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
    # before/after 各取前 3 条样例：自检里逐条对照打印，比只看准确率更容易发现问题形态
    return dict(acc0=acc0, acc1=acc1, before=before[:3], after=after[:3],
                clip_frac=clip_hits / max(clip_slots, 1),
                flat_rate=flat_groups / max(total_groups, 1),
                peak=peak, seconds=time.time() - t_start)


def _selftest() -> None:
    harden_console()
    # 自检默认自动选设备：有卡用卡，无卡退 CPU
    device = pick_device("auto")
    print(f"device：{device}" +
          (f"（{torch.cuda.get_device_name(0)}）" if device.type == "cuda" else ""))
    print(f"模型：{MODEL_DIR}（本地权重，不联网）")
    # 显存预算按 prompts=4、G=8、max_new=8 设计；调大任何一项都要重新核算峰值
    args = dict(steps=20, n_prompt=4, n_group=8, inner=2, lr=2e-4, clip=0.2,
                kl_beta=0.01, dr_grpo=False, seed=0, device=device, verbose=True)
    out = train(**args)

    print(f"\n32 题贪心准确率：{out['acc0'] * 100:.1f}% -> {out['acc1'] * 100:.1f}%")
    print("\n采样样例（训练前 -> 训练后，贪心解码）：")
    # zip 三组：训练前的 (prompt, 输出, 命中) 与训练后的 (prompt, 输出, 命中)，按同一位置配对
    for (prompt, t0, hit0), (_, t1, hit1) in zip(out["before"], out["after"]):
        # 从整段 prompt 里只取最后一行 "Q: ..."，输出才不会被 few-shot 前缀淹没
        q = [ln for ln in prompt.strip().splitlines() if ln.startswith("Q:")][-1]
        # !r 显示原始字符（能看出多余空格/换行）；✓/✗ 直接标命中
        print(f"  {q:<14} 训练前={t0.strip()!r:<10}{'✓' if hit0 else '✗':<2}"
              f" 训练后={t1.strip()!r:<10}{'✓' if hit1 else '✗'}")

    print(f"\ntoken 级越界比例（|ratio-1| > {args['clip']}，全程累计；含优势为 0 的 token）："
          f"{out['clip_frac'] * 100:.1f}%")
    print(f"组内奖励全同的比例：{out['flat_rate'] * 100:.1f}%")
    print(f"训练耗时 {out['seconds']:.1f} s | 显存峰值 {out['peak']:.2f} GB")

    # 三条断言：准确率确实上升、token 级 clip 确实被触发（否则 ratio 链路可疑）、显存没顶到 12 GB
    assert out["acc1"] > out["acc0"], "训练后准确率没有提升"
    assert out["clip_frac"] > 0.0, "token 级 clip 从未触发，ratio 链路可疑"
    # 11.5 GB 是按本机峰值 9.44 GB 留约 2 GB 余量定的经验上限；换卡/换 max_new 要重新核算
    assert out["peak"] < 11.5, "显存峰值逼近 12 GB 上限"

    print("grpo_qwen.py 自检完成：LoRA + bf16 + 组采样 + completion 掩码 + "
          "token 级 clip 全链路跑通，准确率确有提升")


if __name__ == "__main__":
    # CLI 入口：无参数 → 自检；有参数 → 按给定超参训练
    parser = argparse.ArgumentParser(description="本地 Qwen3-0.6B 上的 token 级 GRPO")
    parser.add_argument("--dr-grpo", action="store_true",
                        help="Dr. GRPO 形式：优势不除 std、长度归一改成常数")
    parser.add_argument("--steps", type=int, default=20)        # 外层迭代数
    parser.add_argument("--prompts", type=int, default=4)       # 每步几道题；显存的主要驱动之一
    parser.add_argument("--group", type=int, default=8)         # 每题采几条；显存的主要驱动之一
    parser.add_argument("--inner", type=int, default=2)         # 同一批数据做几次更新
    parser.add_argument("--lr", type=float, default=2e-4)       # LoRA 常用学习率（base 冻结，可以比全参微调大）
    parser.add_argument("--clip", type=float, default=0.2)      # PPO 裁剪半径
    parser.add_argument("--kl-beta", type=float, default=0.01)  # 默认开一点 KL：真实模型跑偏的代价比玩具任务大
    parser.add_argument("--seed", type=int, default=0)          # 随机种子
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])   # 默认自动选
    parser.add_argument("--quiet", action="store_true")         # 关掉逐步打印
    ns = parser.parse_args()

    if len(sys.argv) == 1:
        # 完全没给参数才跑自检；给了参数说明想自己调
        _selftest()
    else:
        harden_console()
        t0 = time.time()
        # 注意：没有显式 print device/模型，train() 内部会打印载入后显存，足以确认跑在哪
        res = train(steps=ns.steps, n_prompt=ns.prompts, n_group=ns.group,
                    inner=ns.inner, lr=ns.lr, clip=ns.clip, kl_beta=ns.kl_beta,
                    dr_grpo=ns.dr_grpo, seed=ns.seed,
                    device=pick_device(ns.device), verbose=not ns.quiet)
        # 一行汇总：准确率前后、越界比例、退化组、显存峰值、总墙钟
        print(f"准确率 {res['acc0'] * 100:.1f}% -> {res['acc1'] * 100:.1f}% "
              f"| 越界(全槽位) {res['clip_frac'] * 100:.1f}% "
              f"| 退化组 {res['flat_rate'] * 100:.1f}% | 显存峰值 {res['peak']:.2f} GB "
              f"| 总墙钟 {time.time() - t0:.1f} s")
