"""分页 KV Cache 的最小物理层模拟（纯 numpy，不需要 vllm / torch）。


公式
----
逻辑 Token t 的物理 slot（block_size = B）：

    phys(t) = block_table[t // B] * B + (t % B)

单块字节数（L 层、n_kv 个 KV 头、单头维度 d_h、每元素 b 字节）：

    bytes_block = 2 * B * L * n_kv * d_h * b

分页后的内部碎片（每请求最后一块可能未填满）：

    waste(seq) = (B - T % B) % B

复杂度
------
建表/追加：O(T)；COW 复制：O(B * d)；attention：O(T^2 * d)（朴素实现，仅用于校验）。

常见写错的地方
--------------
1. 把 block_table 当成连续数组：phys 必须由 `t // B` 与 `t % B` 两步算出，
   物理块编号可以任意、乱序、跨请求交织。
2. 共享块直接写：ref_cnt > 1 时写入会污染别的序列，必须先复制（COW）。
3. 用 data_ptr / id 判断"是否共享"：这里以 ref_cnt 为准，
   与 PyTorch 的 `_base` 判据同源——看引用关系，不看数值相等。
"""

from __future__ import annotations

import hashlib

import numpy as np

from .common import harden_console


# ---------------------------------------------------------------- 物理块池
class BlockPool:
    """固定大小物理块池：分配、引用计数、释放、KV 数据存储。

    目的：模拟 vLLM 的 block pool —— 分配单位是块，不是 Token。
    步骤：alloc() 取块（ref_cnt=1）→ 写入（可能触发 COW）→ release() 归还。
    注意：块被释放后数据不清零，依赖 ref_cnt 判断归属，这一点与真实实现一致。
    """

    def __init__(self, num_blocks: int, block_size: int, head_dim: int) -> None:
        self.block_size = block_size
        self.head_dim = head_dim
        self.ref_cnt = np.zeros(num_blocks, dtype=np.int32)
        # 从高位开始分配，让 phys(t) 明显不等于 t：物理块号与逻辑下标无关
        self.free = list(range(num_blocks))
        self.K = np.zeros((num_blocks, block_size, head_dim), dtype=np.float64)
        self.V = np.zeros((num_blocks, block_size, head_dim), dtype=np.float64)
        self.token_ids = np.full((num_blocks, block_size), -1, dtype=np.int64)
        self.cow_copies = 0

    # -- 分配与释放 ---------------------------------------------------
    def alloc(self) -> int:
        if not self.free:
            raise RuntimeError("block pool exhausted: 需要抢占（recompute/swap）")
        blk = self.free.pop()
        self.ref_cnt[blk] = 1
        self.K[blk] = 0.0
        self.V[blk] = 0.0
        self.token_ids[blk] = -1
        return blk

    def incref(self, blk: int) -> None:
        self.ref_cnt[blk] += 1

    def release(self, blk: int) -> None:
        self.ref_cnt[blk] -= 1
        if self.ref_cnt[blk] == 0:
            self.free.append(blk)
        elif self.ref_cnt[blk] < 0:
            raise AssertionError("ref_cnt 变成负数：释放次数多于分配次数")

    def free_blocks(self) -> int:
        return len(self.free)

    def used_blocks(self) -> int:
        return int(np.count_nonzero(self.ref_cnt))


def token_vector(tok: int, dim: int) -> np.ndarray:
    """给每个 token 一个确定性的向量，方便 COW 前后逐元素比对。"""
    return np.random.default_rng(tok).standard_normal(dim)


# ---------------------------------------------------------------- 序列视图
class PagedSequence:
    """一个请求的 KV 视图：只持有 block_table，不持有连续内存。"""

    def __init__(self, pool: BlockPool, tokens: tuple[int, ...] | list[int] = ()) -> None:
        self.pool = pool
        self.block_table: list[int] = []
        self.num_tokens = 0
        if tokens:
            self.append(tokens)

    # -- 核心：逻辑下标 -> 物理 slot ----------------------------------
    def slot(self, t: int) -> int:
        """phys(t) = block_table[t // B] * B + (t % B)。"""
        B = self.pool.block_size
        return self.block_table[t // B] * B + (t % B)

    def append(self, tokens: tuple[int, ...] | list[int]) -> None:
        B = self.pool.block_size
        d = self.pool.head_dim
        for tok in tokens:
            if self.num_tokens % B == 0:            # 需要新块
                blk = self.pool.alloc()
                self.block_table.append(blk)
            else:                                    # 写当前尾块
                blk = self.block_table[-1]
                if self.pool.ref_cnt[blk] > 1:      # 共享尾块 -> 写前复制
                    new_blk = self.pool.alloc()
                    self.pool.K[new_blk] = self.pool.K[blk].copy()
                    self.pool.V[new_blk] = self.pool.V[blk].copy()
                    self.pool.token_ids[new_blk] = self.pool.token_ids[blk].copy()
                    self.pool.cow_copies += 1
                    self.pool.release(blk)
                    self.block_table[-1] = new_blk
                    blk = new_blk
            off = self.num_tokens % B
            self.pool.token_ids[blk, off] = tok
            self.pool.K[blk, off] = token_vector(tok, d)
            self.pool.V[blk, off] = token_vector(tok + 1, d)
            self.num_tokens += 1

    # -- 共享已有块（prefix caching 的落地动作） ----------------------
    def share_blocks(self, blocks: list[int], num_tokens: int | None = None) -> None:
        """把已有物理块挂到本序列；num_tokens 用于表达"尾块未填满"。"""
        for blk in blocks:
            self.pool.incref(blk)
            self.block_table.append(blk)
        full = len(blocks) * self.pool.block_size
        self.num_tokens = full if num_tokens is None else num_tokens

    # -- 按逻辑顺序取回 K/V -------------------------------------------
    def gather_kv(self) -> tuple[np.ndarray, np.ndarray]:
        B = self.pool.block_size
        logical = []
        for blk in self.block_table:
            logical.append(self.pool.K[blk])
        k = np.concatenate(logical, axis=0)[: self.num_tokens]
        v = np.concatenate([self.pool.V[b] for b in self.block_table], axis=0)[: self.num_tokens]
        assert k.shape[0] == self.num_tokens and B > 0
        return k, v

    def release_all(self) -> None:
        for blk in self.block_table:
            self.pool.release(blk)
        self.block_table.clear()
        self.num_tokens = 0


# ---------------------------------------------------------------- 前缀缓存
def block_hashes(tokens: list[int], block_size: int, salt: bytes = b"") -> list[bytes]:
    """链式哈希：h_i = H(h_{i-1} || 第 i 块 token 字节)。

    只对"整块"计算：不满一块的尾部无法复用。
    """
    out: list[bytes] = []
    parent = salt
    full = len(tokens) - len(tokens) % block_size
    for start in range(0, full, block_size):
        chunk = np.asarray(tokens[start : start + block_size], dtype=np.int64).tobytes()
        parent = hashlib.sha256(parent + chunk).digest()
        out.append(parent)
    return out


class PrefixCache:
    """hash -> 物理块编号的字典，模拟自动前缀缓存（APC）。"""

    def __init__(self) -> None:
        self.table: dict[bytes, int] = {}
        self.hits = 0
        self.queries = 0

    def match(self, hashes: list[bytes]) -> list[int]:
        """返回连续命中的物理块（遇到第一个未命中就停）。"""
        self.queries += 1
        matched: list[int] = []
        for h in hashes:
            if h not in self.table:
                break
            matched.append(self.table[h])
        if matched:
            self.hits += 1
        return matched

    def insert(self, hashes: list[bytes], blocks: list[int]) -> None:
        for h, blk in zip(hashes, blocks):
            self.table.setdefault(h, blk)

    def hit_rate(self) -> float:
        return self.hits / self.queries if self.queries else 0.0


# ---------------------------------------------------------------- attention
def dense_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """标准因果 attention：softmax(QK^T / sqrt(d)) V。"""
    d = q.shape[-1]
    scores = q @ k.T / np.sqrt(d)
    T = q.shape[0]
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = np.where(mask, -np.inf, scores)
    scores = scores - scores.max(axis=1, keepdims=True)
    p = np.exp(scores)
    p = p / p.sum(axis=1, keepdims=True)
    return p @ v


def fragmentation_compare(lengths: list[int], block_size: int, max_len: int) -> dict[str, float]:
    """连续预留 vs 分页：两种口径的 Token 浪费与利用率。"""
    reserved = len(lengths) * max_len
    used = sum(lengths)
    paged_blocks = sum((n + block_size - 1) // block_size for n in lengths)
    paged_capacity = paged_blocks * block_size
    return {
        "reserved": float(reserved),
        "used": float(used),
        "cont_util": used / reserved,
        "paged_blocks": float(paged_blocks),
        "paged_capacity": float(paged_capacity),
        "paged_waste": float(paged_capacity - used),
        "paged_util": used / paged_capacity,
    }


# ---------------------------------------------------------------- 自检
def main() -> None:
    harden_console()
    B, d = 16, 8

    # 1) 地址映射：02 篇的算例
    pool = BlockPool(num_blocks=64, block_size=B, head_dim=d)
    seq = PagedSequence(pool, tokens=list(range(100)))
    assert len(seq.block_table) == 7, len(seq.block_table)          # ceil(100/16) = 7
    assert seq.slot(40) == seq.block_table[2] * B + 8
    assert seq.slot(0) == seq.block_table[0] * B
    print(f"[1] 100 token -> {len(seq.block_table)} 块, "
          f"block_table[:3]={seq.block_table[:3]}, slot(40)={seq.slot(40)} (≠40)")
    assert seq.slot(40) != 40, "物理 slot 不应恰好等于逻辑下标"
    seq.release_all()
    assert pool.used_blocks() == 0 and pool.free_blocks() == 64

    # 2) 碎片率：连续接管的浪费远大于分页
    lengths = [100, 400, 900, 3800]
    st = fragmentation_compare(lengths, B, max_len=4096)
    assert abs(st["cont_util"] - 5200 / 16384) < 1e-12
    assert st["paged_blocks"] == 327 and st["paged_waste"] == 32.0
    assert abs(st["paged_util"] - 5200 / 5232) < 1e-12
    print(f"[2] 连续利用率={st['cont_util']:.1%}  分页利用率={st['paged_util']:.1%}  "
          f"分页块数={int(st['paged_blocks'])} 浪费={int(st['paged_waste'])} token")

    # 3) 前缀缓存：第二个请求整块复用，ref_cnt 变 2
    pool = BlockPool(num_blocks=256, block_size=B, head_dim=d)
    cache = PrefixCache()
    prompt = list(range(512))                      # 32 整块
    a = PagedSequence(pool, tokens=prompt)
    hs = block_hashes(prompt, B)
    assert len(hs) == 32
    cache.insert(hs, a.block_table)
    b = PagedSequence(pool)
    hit = cache.match(block_hashes(prompt, B))
    b.share_blocks(hit)
    assert len(hit) == 32 and b.num_tokens == 512
    assert all(pool.ref_cnt[blk] == 2 for blk in hit)
    assert cache.hit_rate() == 1.0
    print(f"[3] 前缀命中 {len(hit)} 块, ref_cnt={pool.ref_cnt[hit[0]]}, "
          f"命中率={cache.hit_rate():.0%}")

    # 4) COW：共享含未满尾块的前缀后再写，触发一次复制且内容一致
    pool2 = BlockPool(num_blocks=64, block_size=B, head_dim=d)
    t1 = PagedSequence(pool2, tokens=list(range(20)))   # 2 块，尾块只填 4 个
    t2 = PagedSequence(pool2)
    t2.share_blocks(t1.block_table, num_tokens=20)      # 共享同一段前缀
    assert t2.num_tokens == 20
    assert pool2.ref_cnt[t1.block_table[1]] == 2        # 尾块被两条序列共享
    old_tail = t1.block_table[1]
    tail_before = pool2.token_ids[old_tail].copy()
    t2.append([99])                                     # 写共享尾块 -> COW
    assert pool2.cow_copies == 1
    assert t2.block_table[1] != old_tail                # 换到了新块
    assert pool2.ref_cnt[old_tail] == 1                 # 原块只剩 t1 引用
    assert np.array_equal(pool2.token_ids[t2.block_table[1]][:4], tail_before[:4])
    assert t1.num_tokens == 20                          # t1 未被污染
    print(f"[4] COW 次数={pool2.cow_copies}, 尾块前 4 个 Token 与原块一致")

    # 5) 分页 attention == 稠密 attention（同一份 K/V，不同取数路径）
    pool3 = BlockPool(num_blocks=128, block_size=B, head_dim=d)
    p = PagedSequence(pool3, tokens=list(range(40)))
    k_paged, v_paged = p.gather_kv()
    k_dense = np.stack([token_vector(t, d) for t in range(40)])
    v_dense = np.stack([token_vector(t + 1, d) for t in range(40)])
    assert np.allclose(k_paged, k_dense) and np.allclose(v_paged, v_dense)
    q = np.random.default_rng(0).standard_normal((40, d))
    out_paged = dense_attention(q, k_paged, v_paged)
    out_dense = dense_attention(q, k_dense, v_dense)
    assert np.allclose(out_paged, out_dense, atol=1e-12)
    print(f"[5] 分页/稠密 attention 最大误差={np.abs(out_paged - out_dense).max():.2e}")

    # 6) 块池耗尽 -> 需要抢占
    tiny = BlockPool(num_blocks=3, block_size=B, head_dim=d)
    PagedSequence(tiny, tokens=list(range(48)))        # 正好 3 块
    try:
        PagedSequence(tiny, tokens=[1])
        raise AssertionError("应当抛出块池耗尽")
    except RuntimeError as exc:
        print(f"[6] 块池耗尽 -> {exc}")

    print("全部断言通过：block_table 映射 / 碎片率 / 前缀共享 / COW / attention 等价 / 块池耗尽")


if __name__ == "__main__":
    main()
