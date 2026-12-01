"""形状的物理本质：一条连续缓冲 + shape + stride。

（两层真相见 1.1，块/段/数术语见 1.2，内存/排布/归约/视图见 1.6 ~ 1.9）

这里只依赖 numpy 回答四个问题：
    1. 多维数组在内存里到底是什么？（一条一维缓冲）
    2. stride 是怎么推出来的？（从右往左累乘）
    3. 归约某一维时，输出形状与数值由什么决定？
    4. 哪些操作共享内存（视图），哪些会真的开一块新内存？

运行自检：
"""

from __future__ import annotations

import numpy as np

from .common import harden_console

__all__ = ["c_strides", "flat_offset", "reduce_shape"]


# ── 公式 ──────────────────────────────────────────────────────────
#   stride[n-1] = 1
#   stride[d]   = stride[d+1] * shape[d+1]
#   即 stride[d] = 所有更内层维度的长度之积（最内维优先 / C 序，即 row-major）
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 O(ndim)，空间 O(ndim)。只是一次从右往左的累乘。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 从左往右推（会把 [8,660] 推成 (1,8)，那是 Fortran 序 / 最外维优先）。
#   ② 拿 numpy 的 .strides 直接用：它的单位是**字节**，要先除以 itemsize。
#   ③ 以为 stride 是常量：转置/切片/expand 都会得到不同的 stride，
#      同一块内存可以有无数种 stride。
def c_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """按最内维优先（C 序）规则，由 shape 推出 stride（单位：元素个数）。"""
    out: list[int] = []
    acc = 1
    for dim in reversed(shape):
        out.append(acc)
        acc *= dim
    return tuple(reversed(out))


# ── 公式 ──────────────────────────────────────────────────────────
#   offset(i0, i1, ..., ik) = Σ_d i_d * stride[d]
#   这才是"下标 -> 内存地址"的唯一换算；shape 只是解释方式。
# ── 复杂度 ────────────────────────────────────────────────────────
#   O(ndim)，硬件里由地址生成单元完成，几乎免费。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 以为 offset 是"dim0 下标乘某个固定长度"，那只对 rank=2 成立；
#      rank=3 是 64*i + 8*j + k，rank=4 还得再加一项。
#   ② 用二维几何词去描述 rank >= 3，无处可挂；改说 dim0/dim1/dim2 与块/段/数。
def flat_offset(shape: tuple[int, ...], index: tuple[int, ...]) -> int:
    """返回该下标在一维缓冲里的位置（元素个数，从 0 起）。"""
    if len(shape) != len(index):
        raise ValueError("shape 与 index 的维数必须一致")
    return sum(i * s for i, s in zip(index, c_strides(shape)))


# ── 公式 ──────────────────────────────────────────────────────────
#   归约 dim=d：划掉形状里的第 d 项，其余按下标顺序保留
#   若 ndim >= 2 且 d == 0：shape[1:]
#   若 0 < d <= ndim - 1：shape[:d] + shape[d+1:]（d = -1 时最常用）
#   若 ndim == 1：变成 () 即 0 维标量
# ── 复杂度 ────────────────────────────────────────────────────────
#   O(1)：只做一次元组拼接，不碰数据。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① 以为"归约后 dim0 就不是样本轴了"——不，dim0 永远是样本轴，
#      只是每个槽位里的东西从"一条序列"变成了"一个数"。
#   ② 以为 keepdims 是"保留原形状"——它只是把该维长度设成 1。
#   ③ 用形状去反推归约了哪一维：(8,8,8) 归约任意一维都是 (8,8)。
def reduce_shape(shape: tuple[int, ...], dim: int, keepdims: bool = False) -> tuple[int, ...]:
    """模拟 sum/mean/argmax 的输出形状。"""
    ndim = len(shape)
    d = dim + ndim if dim < 0 else dim
    if not 0 <= d < ndim:
        raise ValueError(f"dim={dim} 超出范围（ndim={ndim}）")
    if keepdims:
        return shape[:d] + (1,) + shape[d + 1:]
    return shape[:d] + shape[d + 1:]


def _selftest() -> None:
    harden_console()

    # ---- 1. stride 由 shape 推出，从右往左累乘
    assert c_strides((8, 660)) == (660, 1)
    assert c_strides((8, 8, 8)) == (64, 8, 1)
    assert c_strides((2, 4, 6, 16)) == (384, 96, 16, 1), "四维 q 的 stride"
    assert c_strides((5,)) == (1,)
    print("  1) stride：[(8,660)->(660,1)] [(8,8,8)->(64,8,1)] [(2,4,6,16)->(384,96,16,1)]")

    # ---- 2. 三维排布：512 个格子，数组值 == 一维下标
    x = np.arange(512).reshape(8, 8, 8)
    assert x.flags["C_CONTIGUOUS"] and x.nbytes == 512 * x.itemsize
    assert [s // x.itemsize for s in x.strides] == [64, 8, 1], "numpy 的 strides 单位是字节"
    # 闭式与实测逐个对齐：x[i,j,k] == 64i + 8j + k
    i, j, k = np.indices((8, 8, 8))
    assert np.array_equal(x, 64 * i + 8 * j + k)
    assert flat_offset((8, 8, 8), (3, 4, 5)) == 3 * 64 + 4 * 8 + 5 == 229
    # 三个锚点：最内维 +1、中间维 +8、dim0 +64
    assert x[0, 0, 1] - x[0, 0, 0] == 1
    assert x[0, 1, 0] - x[0, 0, 0] == 8
    assert x[1, 0, 0] - x[0, 0, 0] == 64
    print("  2) 三维排布：x[3,4,5]=229，最内维 +1 / 中间维 +8 / dim0 +64")

    # ---- 3. 三种归约：形状相同，数值与含义完全不同
    last, mid, first = x.sum(-1), x.sum(1), x.sum(0)
    assert last.shape == mid.shape == first.shape == (8, 8), "对称形状下三者输出同形"
    assert reduce_shape((8, 8, 8), -1) == (8, 8)
    assert reduce_shape((8, 8, 8), -1, keepdims=True) == (8, 8, 1)
    assert reduce_shape((8, 660), -1) == (8,)
    assert reduce_shape((8,), -1) == (), "一维归约成 0 维标量"

    # 闭式：x[i,j,k] = 64i + 8j + k
    #   sum(-1): 512i + 64j + 28      （28 = 0+1+...+7）
    #   sum( 1): 512i +  8k + 224     （224 = 8*(0+1+...+7)）
    #   sum( 0):  64j +  8k + 1792    （1792 = 64*(0+1+...+7)）
    assert np.array_equal(last, 512 * i[:, :, 0] + 64 * j[:, :, 0] + 28)
    assert np.array_equal(mid, 512 * i[:, 0, :] + 8 * k[:, 0, :] + 224)
    assert np.array_equal(first, 64 * j[0, :, :] + 8 * k[0, :, :] + 1792)
    assert (last[0, 0], mid[0, 0], first[0, 0]) == (28, 224, 1792)
    assert (last[1, 0], mid[1, 0], first[1, 0]) == (540, 736, 1856)
    # 总量守恒：三种归约的和都等于整体和（0+1+...+511 = 511*512/2）
    total = 511 * 512 // 2
    assert last.sum() == mid.sum() == first.sum() == x.sum() == total
    # 归约两维
    assert x.sum((0, 2)).shape == (8,) and x.sum((1, 2)).shape == (8,)
    print(f"  3) 归约：sum(-1)/(-2)/0 都是 (8,8)，但 [0,0] 分别为 28/224/1792，总和守恒 {total}")

    # ---- 4. 归约输出是**新缓冲**，与输入无任何共享
    assert not np.shares_memory(last, x), "归约必须新开内存"
    assert last.base is None and last.flags["C_CONTIGUOUS"]
    assert last.nbytes == 64 * last.itemsize and last.nbytes < x.nbytes
    saved = int(last[0, 0])
    last[0, 0] = -1
    assert int(x.sum(-1)[0, 0]) == saved, "改输出不能影响输入"
    print("  4) 归约输出：新缓冲（shares_memory=False，base=None），改它不影响输入")

    # ---- 5. 视图 vs 复制：只看有没有共享同一块内存
    col = x[:, 3, :]                    # 切片 -> 视图
    t = x.T                             # 转置 -> 视图（只换 stride）
    assert np.shares_memory(col, x) and col.base is not None
    assert np.shares_memory(t, x) and t.base is not None
    assert not t.flags["C_CONTIGUOUS"], "转置后不再连续"
    assert [s // x.itemsize for s in t.strides] == [1, 8, 64], "转置只是交换 stride"
    assert not np.shares_memory(t.reshape(-1), x), "非连续上 reshape 只能复制"
    # 切片只多一个 offset：stride 不变，首地址会偏移（所以别用首地址判视图）
    assert [s // x.itemsize for s in col.strides] == [64, 1], "切片保留原 stride，没搬数据"
    assert (col.ctypes.data - x.ctypes.data) // x.itemsize == 24, "只差 offset = 3*8 = 24 个元素"
    cont = np.ascontiguousarray(t)          # 真正按新顺序拷一份
    assert cont.flags["C_CONTIGUOUS"] and not np.shares_memory(cont, x)
    assert cont[0, 0, 0] == x[0, 0, 0] and cont[0, 0, 1] == x[1, 0, 0], "重排后元素搬了家"
    print("  5) 视图/复制：切片与转置共享内存（切片只多 offset=24）；非连续 reshape 会复制")

    # ---- 5b. 同一块内存能被雕成任意形状：只换 stride，不换数据
    flat = np.arange(8 * 660)
    pair = (flat.reshape(8, 660), flat.reshape(660, 8))   # 两种切法，一个 buffer
    for view in pair:
        assert np.shares_memory(view, flat), "reshape 只写元数据，不搬数据"
        assert view.flags["C_CONTIGUOUS"]
    assert [s // flat.itemsize for s in pair[0].strides] == [660, 1]
    assert [s // flat.itemsize for s in pair[1].strides] == [8, 1]
    assert flat.reshape(8, 660).T.strides[0] == flat.itemsize, "转置把步长交换成 (1, 660)"
    print("  5b. 同一 buffer：(8,660) 与 (660,8) 共享内存，只有 stride 不同")

    # ---- 5c. 切片的物理含义：stride 不变 + 一个 offset，对应评测里的 [:, T:]
    gr = np.arange(3 * 690).reshape(3, 690)
    sl = gr[:, 660:]
    assert sl.shape == (3, 30)
    assert [s // gr.itemsize for s in sl.strides] == [690, 1], "stride 没变 → 数据没搬"
    assert (sl.ctypes.data - gr.ctypes.data) // gr.itemsize == 660, "只多了 offset=660"
    assert np.shares_memory(sl, gr) and sl.base is not None, "是视图"
    assert sl.nbytes // sl.itemsize == 90, "视图只暴露 3*30 个元素，底层 buffer 仍是 2070 个"
    print("  5c. 切片：shape (3,30)、stride 仍 (690,1)、offset=660 → 视图，不拷贝")

    # ---- 6. 落到真实形状：池化 = 对 token 维归约
    b, t_, d = 2, 6, 4
    h = np.arange(b * t_ * d, dtype=np.float64).reshape(b, t_, d)
    pooled = h.mean(axis=1)
    assert pooled.shape == (b, d)
    assert np.allclose(pooled[0], h[0].mean(axis=0)), "mean(1) 就是每条序列的平均池化"
    print("  6) 池化：mean(1) 把 [B,T,d] 压成 [B,d]，即对 token 维求平均")

    print("tensor_strides.py 自检通过：stride / 三维排布 / 三种归约 / 视图 vs 新内存 / 一 buffer 多形状 / 切片 offset ✓")


if __name__ == "__main__":
    _selftest()
