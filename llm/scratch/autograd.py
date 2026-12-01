"""手写一个微型自动微分引擎：理解 PyTorch 的 autograd 到底在做什么。

设计目标不是性能，而是**让每一行都能对上数学公式**：
    - 每个 Tensor 记下 forward 时的输入（`_prev`）和一个闭包 `_backward`
    - `backward()` 先做拓扑排序，再逆序执行闭包
    - 闭包内部只做一件事：把上游梯度乘上局部雅可比，累加到输入的 `.grad`


运行自检：
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .common import harden_console

__all__ = [
    "Tensor",
    "matmul",
    "softmax",
    "cross_entropy",
    "layer_norm",
    "rms_norm",
    "embedding",
    "attention",
    "numeric_grad",
    "print_tree",
]


# ---------------------------------------------------------------- 核心：Tensor
class Tensor:
    """一个"值 + 梯度 + 怎么回传"的三元组。

    为什么不存完整的雅可比矩阵？
      因为绝大多数算子的雅可比是稀疏/结构化的（如矩阵乘、softmax），
      存下来是 O(n^2) 甚至更糟。存一个闭包，反向时现算，这就是 reverse-mode AD。
    """

    __slots__ = ("data", "grad", "requires_grad", "_backward", "_prev", "_op")

    def __init__(self, data, requires_grad: bool = False,
                 _prev: Sequence["Tensor"] = (), _op: str = "leaf"):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad: np.ndarray | None = None
        self.requires_grad = requires_grad
        self._prev = tuple(_prev)
        self._op = _op
        self._backward: Callable[[], None] = lambda: None

    # ---- 便捷属性
    @property
    def shape(self):
        return self.data.shape

    def __repr__(self) -> str:
        return f"Tensor({self._op}, shape={self.shape}, grad={'Y' if self.grad is not None else 'N'})"

    # ---- 反向传播主循环
    def backward(self) -> None:
        """拓扑排序 + 逆序执行。"""
        topo: list[Tensor] = []
        visited: set[int] = set()

        def build(t: Tensor) -> None:
            if id(t) in visited:
                return
            visited.add(id(t))
            for p in t._prev:
                build(p)
            topo.append(t)          # 后序 → 父节点一定排在子节点之后

        build(self)

        # 标量 loss 的种子梯度是 1
        for t in topo:
            t.grad = np.zeros_like(t.data)
        self.grad = np.ones_like(self.data)

        for t in reversed(topo):
            t._backward()

    # ---- 算符重载（让表达式能写成 a * b + c）
    def __add__(self, other):
        return add(self, as_tensor(other))

    def __radd__(self, other):
        return add(as_tensor(other), self)

    def __mul__(self, other):
        return mul(self, as_tensor(other))

    def __rmul__(self, other):
        return mul(as_tensor(other), self)

    def __matmul__(self, other):
        return matmul(self, as_tensor(other))

    def __sub__(self, other):
        return add(self, mul(as_tensor(other), -1.0))

    def __neg__(self):
        return mul(self, -1.0)

    def sum(self):
        return _sum(self)

    def mean(self):
        return _mul_scalar(_sum(self), 1.0 / self.data.size)


def as_tensor(x) -> Tensor:
    """把 numpy / 标量包成不需要梯度的常量 Tensor。"""
    return x if isinstance(x, Tensor) else Tensor(x, requires_grad=False)


def _accum(t: Tensor, g: np.ndarray) -> None:
    """梯度累加。同一节点被用到多次时，梯度是**相加**（多元链式法则）。"""
    if not t.requires_grad:
        return
    if t.grad is None:
        t.grad = np.zeros_like(t.data)
    t.grad = t.grad + g


def _unbroadcast(g: np.ndarray, shape: tuple) -> np.ndarray:
    """把广播过的梯度"缩回"原形状（对多出来的轴求和）。"""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


# ---------------------------------------------------------------- 基础算子
def add(a: Tensor, b: Tensor) -> Tensor:
    """y = a + b  →  ∂y/∂a = 1, ∂y/∂b = 1（残差连接的"直通"就靠这个 1）。

    复杂度：时间 O(n)，显存 0（不需要保存中间量）。
    """
    out = Tensor(a.data + b.data, a.requires_grad or b.requires_grad,
                 (a, b), "add")

    def _backward():
        _accum(a, _unbroadcast(out.grad, a.shape))
        _accum(b, _unbroadcast(out.grad, b.shape))

    out._backward = _backward
    return out


def mul(a: Tensor, b: Tensor) -> Tensor:
    """y = a * b  →  ∂y/∂a = b, ∂y/∂b = a（注意用**前向时的值**，不是反向时的）。

    常见写错：把 b.data 写成 b.grad。
    """
    out = Tensor(a.data * b.data, a.requires_grad or b.requires_grad,
                 (a, b), "mul")

    def _backward():
        _accum(a, _unbroadcast(out.grad * b.data, a.shape))
        _accum(b, _unbroadcast(out.grad * a.data, b.shape))

    out._backward = _backward
    return out


def _mul_scalar(t: Tensor, s: float) -> Tensor:
    out = Tensor(t.data * s, t.requires_grad, (t,), "scale")

    def _backward():
        _accum(t, out.grad * s)

    out._backward = _backward
    return out


def matmul(a: Tensor, b: Tensor) -> Tensor:
    """Y = A @ B  →  ∂L/∂A = G @ Bᵀ，∂L/∂B = Aᵀ @ G。

    复杂度：时间 2mnk，显存 mn。
    这是全模型唯一真正贵的算子（>95% FLOPs）。

    **坑（本项目真踩过）**：当 A 是 [B, T, d] 而 B 是 [d, d] 时，
    `Aᵀ @ G` 得到的是 [B, d, d]——权重被用了 B 次，梯度必须**沿 batch 求和**
    才能回到 [d, d]。漏了这一步，AdamW 里就会出现
    `non-broadcastable output operand with shape (32,32) does not match (1,32,32)`。
    所以下面两个方向都包了一层 `_unbroadcast`。
    """
    out = Tensor(a.data @ b.data, a.requires_grad or b.requires_grad,
                 (a, b), "matmul")

    def _backward():
        _accum(a, _unbroadcast(out.grad @ b.data.swapaxes(-1, -2), a.shape))
        _accum(b, _unbroadcast(a.data.swapaxes(-1, -2) @ out.grad, b.shape))

    out._backward = _backward
    return out


def _sum(t: Tensor) -> Tensor:
    """全部元素求和 → 梯度是"每个位置都拿 1"。"""
    out = Tensor(t.data.sum(), t.requires_grad, (t,), "sum")

    def _backward():
        _accum(t, np.ones_like(t.data) * out.grad)

    out._backward = _backward
    return out


def transpose(t: Tensor, axes: tuple | None = None) -> Tensor:
    out = Tensor(t.data.transpose(axes), t.requires_grad, (t,), "transpose")

    def _backward():
        inv = None if axes is None else tuple(np.argsort(axes))
        _accum(t, out.grad.transpose(inv))

    out._backward = _backward
    return out


def reshape(t: Tensor, new_shape: tuple) -> Tensor:
    out = Tensor(t.data.reshape(new_shape), t.requires_grad, (t,), "reshape")

    def _backward():
        _accum(t, out.grad.reshape(t.shape))

    out._backward = _backward
    return out


def relu(t: Tensor) -> Tensor:
    """ReLU 反向：(x>0) ? g : 0。0 点不可导，工程上取 0。"""
    mask = t.data > 0
    out = Tensor(t.data * mask, t.requires_grad, (t,), "relu")

    def _backward():
        _accum(t, out.grad * mask)

    out._backward = _backward
    return out


# ---------------------------------------------------------------- 带公式的算子
def softmax(z: Tensor, axis: int = -1) -> Tensor:
    """softmax 的反向：G_z = y ⊙ (G − ⟨G, y⟩)。

    为什么不能直接写 diag(y) − yyᵀ？
      V=150K 时那个矩阵是 150K×150K = 45 GB（fp16）。下面这个式子是它的
      等价 O(V) 实现 —— 数学正确 ≠ 工程可行。
    """
    x = z.data - np.max(z.data, axis=axis, keepdims=True)
    e = np.exp(x)
    y = e / np.sum(e, axis=axis, keepdims=True)
    out = Tensor(y, z.requires_grad, (z,), "softmax")

    def _backward():
        g = out.grad
        gy = np.sum(g * y, axis=axis, keepdims=True)
        _accum(z, y * (g - gy))

    out._backward = _backward
    return out


def cross_entropy(logits: Tensor, labels: np.ndarray) -> Tensor:
    """交叉熵（已做 log-softmax 融合）：L = mean(-log p_label)。

    反向只需一步减法：∂L/∂logits = (softmax − onehot) / N。
    这条式子是整个训练的入口 —— 见 06_math/02_softmax_crossentropy.md。
    """
    z = logits.data
    m = z.max(axis=-1, keepdims=True)
    lse = m + np.log(np.sum(np.exp(z - m), axis=-1, keepdims=True))
    log_p = z - lse                          # log_softmax，数值稳定
    n = labels.shape[0]
    loss = -log_p[np.arange(n), labels].mean()

    out = Tensor(loss, logits.requires_grad, (logits,), "cross_entropy")

    def _backward():
        p = np.exp(log_p)
        p[np.arange(n), labels] -= 1.0       # p − onehot
        _accum(logits, p / n * out.grad)

    out._backward = _backward
    return out


def layer_norm(x: Tensor, gamma: Tensor, beta: Tensor,
               eps: float = 1e-5) -> Tensor:
    """LayerNorm 反向。

    dx = (1/σ)·[ dy − mean(dy) − x̂·mean(dy·x̂) ]，dy = g⊙γ
    两个 mean 就是那个把"均值方向"投影掉的中心化算子 ——
    这也是 Post-Norm 会切断残差直通路径的数学原因。
    """
    mu = x.data.mean(axis=-1, keepdims=True)
    var = x.data.var(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = (x.data - mu) * inv
    y = xhat * gamma.data + beta.data

    out = Tensor(y, x.requires_grad or gamma.requires_grad or beta.requires_grad,
                 (x, gamma, beta), "layer_norm")

    def _backward():
        g = out.grad
        _accum(gamma, _unbroadcast((g * xhat).reshape(-1, xhat.shape[-1]).sum(0),
                                   gamma.shape))
        _accum(beta, _unbroadcast(g.reshape(-1, g.shape[-1]).sum(0), beta.shape))
        if not x.requires_grad:
            return
        dy = g * gamma.data
        m1 = dy.mean(axis=-1, keepdims=True)
        m2 = (dy * xhat).mean(axis=-1, keepdims=True)
        _accum(x, inv * (dy - m1 - xhat * m2))

    out._backward = _backward
    return out


def rms_norm(x: Tensor, gamma: Tensor, eps: float = 1e-6) -> Tensor:
    """RMSNorm 反向：dx = (1/rms)·[ dy − x̂·mean(dy·x̂) ]  （比 LayerNorm 少一个 mean）。"""
    ms = np.mean(x.data ** 2, axis=-1, keepdims=True)
    rms = np.sqrt(ms + eps)
    xhat = x.data / rms
    y = xhat * gamma.data

    out = Tensor(y, x.requires_grad or gamma.requires_grad, (x, gamma), "rms_norm")

    def _backward():
        g = out.grad
        _accum(gamma, _unbroadcast((g * xhat).reshape(-1, xhat.shape[-1]).sum(0),
                                   gamma.shape))
        if not x.requires_grad:
            return
        dy = g * gamma.data
        m = (dy * xhat).mean(axis=-1, keepdims=True)
        _accum(x, (dy - xhat * m) / rms)

    out._backward = _backward
    return out


def embedding(table: Tensor, ids: np.ndarray) -> Tensor:
    """查表。反向用 np.add.at 而不是 fancy indexing：同一个 ID 出现多次时要**累加**。"""
    out = Tensor(table.data[ids], table.requires_grad, (table,), "embedding")

    def _backward():
        g = np.zeros_like(table.data)
        np.add.at(g, ids.reshape(-1), out.grad.reshape(-1, table.shape[-1]))
        _accum(table, g)

    out._backward = _backward
    return out


def attention(q: Tensor, k: Tensor, v: Tensor, mask: np.ndarray | None = None) -> Tensor:
    """单头注意力，形状 [B, T, d_h]。

    使用 -1e9 而不是 -inf 做掩码：-inf 在 softmax 里会与 0 相乘产生 nan，
    反向传播时更难排查。
    """
    d_h = q.shape[-1]
    scores = matmul(q, transpose(k, (0, 2, 1))) * (1.0 / np.sqrt(d_h))
    if mask is not None:
        scores = add(scores, as_tensor(mask))
    attn = softmax(scores, axis=-1)
    return matmul(attn, v)


# ---------------------------------------------------------------- 数值梯度
def numeric_grad(f: Callable[[np.ndarray], float], x: np.ndarray,
                 eps: float = 1e-6) -> np.ndarray:
    """中心差分：∂f/∂x_i ≈ [f(x+εe_i) − f(x−εe_i)] / 2ε。

    ε 的选择：太大 → 截断误差 O(ε²)，太小 → 舍入误差 O(δ/ε)。
    float64 下 1e-6 附近最平衡。
    """
    g = np.zeros_like(x)
    flat = x.reshape(-1)
    for i in range(flat.size):
        old = flat[i]
        flat[i] = old + eps
        fp = f(x)
        flat[i] = old - eps
        fm = f(x)
        flat[i] = old
        g.reshape(-1)[i] = (fp - fm) / (2 * eps)
    return g


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b))))


def print_tree(t: Tensor, indent: int = 0) -> None:
    """打印计算图，帮助理解拓扑排序的顺序。"""
    print("  " * indent + f"{t._op:>14}  shape={str(t.shape):<12} "
          f"grad={'✓' if t.grad is not None else '·'}")
    for p in t._prev:
        print_tree(p, indent + 1)


# ---------------------------------------------------------------- 自检
def _selftest() -> None:
    harden_console()
    rng = np.random.default_rng(0)

    # ---- 1. 标量链式法则：z = x*y + x  →  ∂z/∂x = y+1, ∂z/∂y = x
    x = Tensor(3.0, requires_grad=True)
    y = Tensor(4.0, requires_grad=True)
    z = x * y + x
    z.backward()
    assert np.isclose(x.grad, 5.0), x.grad          # y + 1 = 5
    assert np.isclose(y.grad, 3.0), y.grad          # x = 3
    print("1. 标量链式法则：∂z/∂x = y+1 = 5, ∂z/∂y = x = 3 ✓")

    # ---- 2. 矩阵乘：C = A@B，L = sum(C)  →  ∂L/∂A = 1@Bᵀ, ∂L/∂B = Aᵀ@1
    A = Tensor(rng.normal(size=(3, 4)), requires_grad=True)
    B = Tensor(rng.normal(size=(4, 2)), requires_grad=True)
    C = matmul(A, B)
    C.sum().backward()
    gA = np.ones((3, 2)) @ B.data.T
    gB = A.data.T @ np.ones((3, 2))
    assert np.allclose(A.grad, gA) and np.allclose(B.grad, gB)
    print(f"2. 矩阵乘反向：∂L/∂A 与解析解误差 {rel_err(A.grad, gA):.1e} ✓")

    # ---- 2b. 批量矩阵乘：[B,T,d] @ [d,d] → 权重梯度必须对 batch 求和
    Xb = Tensor(rng.normal(size=(2, 5, 4)), requires_grad=True)
    Wb = Tensor(rng.normal(size=(4, 3)), requires_grad=True)
    matmul(Xb, Wb).sum().backward()
    assert Wb.grad.shape == (4, 3), Wb.grad.shape      # 不能是 (2,4,3)
    assert np.allclose(Wb.grad, np.einsum("btk,btj->kj", Xb.data, np.ones((2, 5, 3))))
    print(f"2b. 批量矩阵乘：[2,5,4]@[4,3] → W.grad 形状 {Wb.grad.shape} ✓")

    # ---- 3. softmax + 交叉熵：梯度必须等于 (p − onehot)/N
    logits = Tensor(rng.normal(scale=2.0, size=(1, 6)), requires_grad=True)
    label = np.array([3])
    loss = cross_entropy(logits, label)
    loss.backward()
    m = logits.data.max(axis=-1, keepdims=True)
    p = np.exp(logits.data - m) / np.exp(logits.data - m).sum(axis=-1, keepdims=True)
    expect = p.copy()
    expect[np.arange(1), label] -= 1.0
    assert np.allclose(logits.grad, expect)
    print(f"3. softmax+CE 梯度 = p − onehot：误差 {rel_err(logits.grad, expect):.1e}，"
          f"loss = {loss.data:.4f} ✓")

    # ---- 4. LayerNorm 反向 vs 数值梯度
    #  注意：不能用 sum(LN(x)) 做 loss —— LayerNorm 会把"常数方向"投影掉，
    #  sum 正好就是那个方向，梯度恒为 0（这不是 bug，是 04_backprop 讲的中心化算子）。
    probe = rng.normal(size=8)          # 固定探测器方向，让 loss 落在非退化子空间

    def ln_loss(w):
        xx = Tensor(w, requires_grad=True)
        gn = Tensor(np.ones(8), requires_grad=False)
        bt = Tensor(np.zeros(8), requires_grad=False)
        return float((layer_norm(xx, gn, bt) * probe).sum().data)

    W0 = rng.normal(size=(2, 8))
    xx = Tensor(W0, requires_grad=True)
    gn = Tensor(np.ones(8))
    bt = Tensor(np.zeros(8))
    (layer_norm(xx, gn, bt) * probe).sum().backward()
    num = numeric_grad(ln_loss, W0.copy())
    assert rel_err(xx.grad, num) < 1e-6
    print(f"4. LayerNorm 反向 vs 数值梯度：相对误差 {rel_err(xx.grad, num):.1e} ✓")

    #  反例：loss = sum(LN(x)) 的梯度应当精确为 0
    xx2 = Tensor(W0, requires_grad=True)
    layer_norm(xx2, gn, bt).sum().backward()
    assert float(np.abs(xx2.grad).max()) < 1e-12
    print("4b. sum(LayerNorm(x)) 的梯度恒为 0（常数方向被投影掉）✓")

    # ---- 5. 注意力（含因果掩码）的 Q/K/V 梯度
    Bn, Tn, Dh = 1, 4, 3
    Q0 = rng.normal(size=(Bn, Tn, Dh))
    K0 = rng.normal(size=(Bn, Tn, Dh))
    V0 = rng.normal(size=(Bn, Tn, Dh))
    mask = np.where(np.tril(np.ones((Tn, Tn))) > 0, 0.0, -1e9)[None]

    def attn_loss(vals, q, k, v, which, want_grad=False):
        args = {"q": q, "k": k, "v": v}
        args[which] = vals
        ts = {n: Tensor(args[n], requires_grad=(n == which)) for n in ("q", "k", "v")}
        out = attention(ts["q"], ts["k"], ts["v"], mask)
        total = mul(out, out).sum()
        if want_grad:
            total.backward()
            return ts[which].grad
        return float(total.data)

    for name, base in (("q", Q0), ("k", K0), ("v", V0)):
        exact = attn_loss(base, Q0, K0, V0, name, want_grad=True)
        num = numeric_grad(
            lambda val, n=name: attn_loss(val, Q0, K0, V0, n), base.copy())
        err = rel_err(exact, num)
        assert err < 1e-5, (name, err)
        print(f"5.{name} 注意力梯度（带因果掩码）：相对误差 {err:.1e} ✓")

    # ---- 6. embedding 对重复 ID 的累加梯度
    table = Tensor(np.zeros((5, 3)), requires_grad=True)
    ids = np.array([[1, 1, 2]])
    embedding(table, ids).sum().backward()
    assert np.allclose(table.grad[1], 2.0) and np.allclose(table.grad[2], 1.0)
    assert np.allclose(table.grad[0], 0.0)
    print("6. embedding 重复 ID 梯度累加（id=1 出现两次 → 梯度 2）✓")

    # ---- 7. 计算图结构（拓扑序的可视化）
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(3.0, requires_grad=True)
    (a * b + a).backward()
    print("7. 计算图（顶点为 loss，缩进表示子节点）：")
    c = Tensor(4.0, requires_grad=True)
    root = (a * b + c) * a
    root.backward()
    print_tree(root)

    print("\nautograd.py 自检通过：链式法则 / matmul / softmax+CE / "
          "LayerNorm / 注意力 / embedding ✓")


if __name__ == "__main__":
    _selftest()
