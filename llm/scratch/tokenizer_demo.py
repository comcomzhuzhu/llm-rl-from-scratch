"""手写一个 BPE 训练器：理解分词器到底在做什么。

BPE（Byte Pair Encoding）的核心只有两步：
    ① 统计相邻符号对，把出现频率最高的那一对合并成新符号；
    ② 重复 N 次，得到的合并序列就是"学习到的词表"。

工业级分词器（tiktoken / sentencepiece / HuggingFace tokenizers）
在这之上还做了 byte-level 编码、正则预切分、特殊 Token 处理等，
但算法骨架就是这两步。

运行：
"""

from __future__ import annotations

from collections import Counter

from .common import harden_console

__all__ = [
    "word_frequencies",
    "learn_bpe",
    "apply_bpe",
    "tokenize",
    "detokenize",
    "vocabulary",
]

EOW = "</w>"          # end-of-word 标记：让"词尾"和"词中"的同一字符可区分


# ---------------------------------------------------------------- 训练
def word_frequencies(corpus: str) -> dict[tuple[str, ...], int]:
    """把语料切成"词 → 频次"，每个词表示成字符元组 + 词尾标记。"""
    freqs: Counter = Counter()
    for word in corpus.split():
        freqs[tuple(word) + (EOW,)] += 1
    return dict(freqs)


def _merge(pair: tuple[str, str],
           freqs: dict[tuple[str, ...], int]) -> dict[tuple[str, ...], int]:
    """把 freqs 里所有的 pair 合并成一个符号，返回新的频次表。"""
    a, b = pair
    out: dict[tuple[str, ...], int] = {}
    for word, f in freqs.items():
        merged, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                merged.append(a + b)
                i += 2
            else:
                merged.append(word[i])
                i += 1
        key = tuple(merged)
        out[key] = out.get(key, 0) + f
    return out


# ── 公式 ──────────────────────────────────────────────────────────
#   freq(a, b) = Σ_{word ∋ ab} count(word)          # 相邻符号对的全语料频次
#   merge* = argmax_{a,b} freq(a, b)                # 每轮合并一个
#   V = |base_chars| + num_merges                   # 词表大小线性增长
# ── 复杂度 ────────────────────────────────────────────────────────
#   朴素实现（本版）：每轮重算全部对并重写全部词 → O(M · |corpus|)
#   工业实现（sentencepiece / tiktoken）用优先队列 + 增量更新，
#   大致降到 O(|corpus| log|corpus|)；在 100GB 语料上这是小时与分钟的区别。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 忘了 end-of-word 标记：词尾的 's' 和词中的 's' 会被合到一起，
#      得到 “lowest” 与 “newer” 共用碎片，压缩率反而下降。
#   ② 频次相同时没有稳定排序：Python 的 dict 顺序影响结果，
#      跨运行不可复现（本版用 (freq, pair) 元组排序保证确定性）。
#   ③ 每轮都从原始语料重算：必须在**上一轮合并后**的语料上继续，
#      否则词表重叠、合并规则互相覆盖（旧实现可能重新合并已合并的碎片）。
#   ④ 只在词边界内合并却期望跨词：真正的 BPE 不跨空格，标题中的“预切分”就是这个。
def learn_bpe(corpus: str, num_merges: int = 20, verbose: bool = False):
    """返回合并规则列表 [(a, b), ...]，顺序即优先级。"""
    freqs = word_frequencies(corpus)
    merges: list[tuple[str, str]] = []

    for step in range(num_merges):
        pairs: Counter = Counter()
        for word, f in freqs.items():
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += f
        if not pairs:
            break
        # 频次最高者优先；频次相同时按字典序，保证结果可复现
        best, count = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
        merges.append(best)
        freqs = _merge(best, freqs)
        if verbose:
            print(f"  merge {step + 1:2d}: {best[0]!r} + {best[1]!r} "
                  f"→ {best[0] + best[1]!r}   (freq {count})")

    return merges


# ---------------------------------------------------------------- 编码 / 解码
# ── 公式 ──────────────────────────────────────────────────────────
#   按 merges 的**优先级顺序**依次应用：
#   symbols_0 = list(word) + [EOW]
#   symbols_{i+1} = apply_merge_i(symbols_i)
#   Token 数必然单调不增，与训练时的应用顺序完全一致
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 O(M · |word|)：M 为合并规则数（3~5 万）、|word| 为子词数。
#   这就是分词器“快”的原因：与模型大小无关，只和字符串长度有关。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 用一个 dict 遍历合并规则：顺序就乱了，训练和应用不一致 → 分词结果不同。
#      必须是 list（或 dict + 显式按 id 排序）。
#   ② 匹配后忘了 i += 2：会把刚合并的符号再吃一次，产生错位的子词。
#   ③ 已合成一个符号时仍继续循环：不会错，但白白 O(M)；本版提前 break。
#   ④ 训练时带 EOW、推理时忘带：词尾规则全部命不中，分出来的粒度与训练时不同。
def apply_bpe(word: str, merges) -> list[str]:
    """按学到的合并顺序，把一个词编码成子词列表。"""
    symbols = list(word) + [EOW]
    for a, b in merges:
        out, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        symbols = out
        if len(symbols) == 1:          # 已经合成一个整体，后面的合并不可能再命中
            break
    return symbols


def tokenize(text: str, merges) -> list[str]:
    """对整段文本分词。注意：没有做正则预切分，按空格切词。"""
    tokens: list[str] = []
    for word in text.split():
        tokens.extend(apply_bpe(word, merges))
    return tokens


def detokenize(tokens) -> str:
    """把子词拼回文本：词尾标记还原成空格。"""
    return "".join(tokens).replace(EOW, " ").strip()


def vocabulary(merges) -> list[str]:
    """基础字符集 + 合并得到的新符号。"""
    base = set()
    for a, b in merges:
        base.update(list(a))
        base.update(list(b))
    vocab = set(base)
    vocab.update(a + b for a, b in merges)
    return sorted(vocab)


# ---------------------------------------------------------------- 演示
CORPUS_EN = """
low lower lowest newer newest wider widest
low low low lower lower newest newest newest
new news newspaper wider wide widely
"""

CORPUS_ZH = """
大模型 大模型 大模型 预训练 预训练 微调 微调 微调
大模型 推理 推理 部署 部署 部署 部署
强化学习 强化学习 对齐 对齐 对齐 偏好 偏好
"""


def _selftest() -> None:
    harden_console()
    print("── 英文语料：BPE 学会把常见词片段合成一个 Token ──")
    merges = learn_bpe(CORPUS_EN, num_merges=12, verbose=True)
    assert merges, "没有学到任何合并规则"

    # 高频词被合成少量子词
    toks = tokenize("lowest newer", merges)
    print(f"  'lowest newer' → {toks}  ({len(toks)} 个 Token)")
    assert len(toks) < len("lowest newer")     # 一定比字符数少

    # 往返一致
    text = "low lower newest wider"
    assert detokenize(tokenize(text, merges)) == text, "分词不可逆"

    # 罕见词退化到字符级（这是 BPE 的兜底能力）
    rare = tokenize("zzz", merges)
    print(f"  罕见词 'zzz' → {rare}")
    assert len(rare) == 4, "未见过的字符应该退化成：3 个字符 + 1 个词尾标记"

    # 词表：基础字符 + 合并产物
    vocab = vocabulary(merges)
    assert "low" in vocab or any(len(t) > 1 for t in vocab)
    print(f"  学到的词表（{len(vocab)} 个）：{vocab[:8]} ...")

    print("\n── 中文语料：BPE 会把高频词固化成单个 Token ──")
    # 留足够的合并次数，让每个高频词都能被完整合并成一个符号
    zh = learn_bpe(CORPUS_ZH, num_merges=40)
    print(f"  学到 {len(zh)} 条合并规则：{zh[:6]} ...")
    ztoks = tokenize("大模型 微调 部署", zh)
    print(f"  '大模型 微调 部署' → {ztoks}")
    assert "大模型" + EOW in ztoks, f"高频词应该被合并：{ztoks}"
    assert detokenize(ztoks) == "大模型 微调 部署"

    # 合并数越多，平均 Token 数越少（压缩率提升，但词表变大）
    print("\n── 合并次数与压缩率的关系 ──")
    for n in (0, 4, 8, 16):
        m = learn_bpe(CORPUS_EN, num_merges=n)
        avg = len(tokenize(CORPUS_EN, m)) / len(CORPUS_EN.split())
        print(f"  merges={n:2d} → 平均 {avg:.2f} Token/词")

    print("\ntokenizer_demo.py 自检通过：BPE 训练 / 编码 / 解码 ✓")


if __name__ == "__main__":
    _selftest()
