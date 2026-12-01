"""归一化：LayerNorm / RMSNorm，以及 Pre-Norm / Post-Norm 的放置对比。

运行自检：
"""

from __future__ import annotations

import numpy as np

from .common import harden_console

__all__ = ["layer_norm", "rms_norm", "pre_norm_block", "post_norm_block"]


# ── 公式 ──────────────────────────────────────────────────────────
#   y = (x − μ) / √(σ² + ε) ⊙ γ + β，  μ/σ² 沿**最后一维**统计
# ── 复杂度 ────────────────────────────────────────────────────────
#   时间 O(n)（两遍：一遍算均值方差、一遍归一化）；参数量仅 2d。
#   但 memory-bound：每 Token 要读两遍整行，所以它在 decode 里不可忽略。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① ε 加在 sqrt 外面：1/√σ² + ε，数值上完全不是一回事。
#   ② 用有偏还是无偏方差（PyTorch 默认无偏的 LN、有偏的 var(unbiased=False)），
#      与实现不一致时，训练能跑但与论文数值对不上。
#   ③ 沿错误维度统计（沿 batch/序列维 → 样本间信息泄露，等价于作弊）。
def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray,
               eps: float = 1e-5):
    """LayerNorm：在**最后一维**（特征维）上做标准化，样本间互不影响。

        y = (x - mean) / sqrt(var + eps) * gamma + beta

    注意 eps 加在 sqrt **里面**（先加再开方），这与 RMSNorm 的实现容易混淆。
    """
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)          # 有偏方差，与 PyTorch 一致
    return (x - mu) / np.sqrt(var + eps) * gamma + beta


# ── 公式 ──────────────────────────────────────────────────────────
#   y = x / √(mean(x²) + ε) ⊙ γ      （不减均值，也没有 β）
# ── 复杂度 ────────────────────────────────────────────────────────
#   比 LayerNorm 少一遍均值计算（约 10~15% 的归一化耗时），参数量 d。
#   这就是它不仅“省参”，还能让 GPU 少一次全局归约的原因。
# ── 常见写错 ──────────────────────────────────────────────────────
#   ① ε 放在 sqrt 外；② 误以为它比 LayerNorm “更强”（它丢掉了去均值，
#      对输入的整体偏移更敏感）；③ 与 QK-Norm 混用顺序搞反。
def rms_norm(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6):
    """RMSNorm：不减均值，只用均方根归一化，也没有 beta。

        y = x / sqrt(mean(x^2) + eps) * gamma

    省掉均值计算与 beta 参数，约快 7%~15%，效果相当。
    """
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms * gamma


def pre_norm_block(x: np.ndarray, f, g1: np.ndarray, g2: np.ndarray):
    """Pre-Norm：归一化放在子层**之前**，残差是"干净"的直通路。

        h = x + f(Norm(x))
        y = h + g(Norm(h))

    梯度可以从 y 一路经过 "+" 直达 x，所以深层也能训。
    """
    h = x + f(rms_norm(x, g1))
    return h + f(rms_norm(h, g2))


def post_norm_block(x: np.ndarray, f, g1: np.ndarray, g2: np.ndarray,
                    b1: np.ndarray, b2: np.ndarray):
    """Post-Norm（原论文）：归一化放在残差**之后**。

        y = Norm(x + f(x))

    残差直通路被 Norm 挡住，需要 warmup 才能训深。
    """
    h = layer_norm(x + f(x), g1, b1)
    return layer_norm(h + f(h), g2, b2)


def _dir_derivative(depth: int, use_pre_norm: bool = True) -> float:
    """沿“所有维度同时加同一个常数”的方向求方向导数。

    这个方向能区分两种放置方式：
      · Pre-Norm 的残差是恒等直通，常数方向被完整保留，并随深度放大；
      · Post-Norm 的 LayerNorm 会把均值方向投影掉，该方向导数恒为 0。

    宏观含义：Pre-Norm 中“整体上调激活尺度”的信号能一路传到输入，
    而 Post-Norm 把它抹掉了（也意味着残差不再是干净的直通路）。
    """
    gamma = np.ones(4)
    x = np.ones((1, 4))
    e = np.ones((1, 4))                      # 常数方向
    f = lambda z: 0.1 * z                    # noqa: E731

    def run(x0):
        h = x0.copy()
        for _ in range(depth):
            if use_pre_norm:
                h = h + f(rms_norm(h, gamma))
            else:
                h = layer_norm(h + f(h), gamma, np.zeros(4))
        return h

    eps = 1e-5
    d = (run(x + eps * e) - run(x - eps * e)) / (2 * eps)
    return float(np.linalg.norm(d))



def _selftest() -> None:
    harden_console()
    rng = np.random.default_rng(0)
    x = rng.normal(3.0, 5.0, size=(2, 6))
    g = np.ones(6)
    b = np.zeros(6)

    # LayerNorm 后：均值 0、方差 1
    y = layer_norm(x, g, b)
    assert np.allclose(y.mean(axis=-1), 0.0, atol=1e-9)
    assert np.allclose(y.var(axis=-1), 1.0, atol=1e-4)

    # gamma/beta 生效
    y2 = layer_norm(x, 2.0 * g, 1.0 + b)
    assert np.allclose(y2, 2.0 * y + 1.0)

    # RMSNorm：均方根为 1，但均值不一定为 0
    r = rms_norm(x, g)
    assert np.allclose(np.sqrt(np.mean(r * r, axis=-1)), 1.0, atol=1e-4)
    assert not np.allclose(r.mean(axis=-1), 0.0, atol=1e-3)

    # 两者对"整体缩放"的不同反应
    # LayerNorm 对 x 与 10x 输出几乎相同（尺度不变）；RMSNorm 同样尺度不变
    assert np.allclose(y, layer_norm(10.0 * x, g, b), atol=1e-4)
    assert np.allclose(r, rms_norm(10.0 * x, g), atol=1e-4)

    # 全零输入：RMSNorm 靠 eps 兜底，不产生 nan
    assert np.all(np.isfinite(rms_norm(np.zeros((1, 4)), np.ones(4))))

    # Pre-Norm / Post-Norm 尺寸保持
    f = lambda z: z * 0.5                        # noqa: E731
    assert pre_norm_block(x, f, g, g).shape == x.shape
    assert post_norm_block(x, f, g, g, b, b).shape == x.shape

    # 梯度：Pre-Norm 的恒等直通路保留常数方向，Post-Norm 被归一化抹掉
    gp = _dir_derivative(12, use_pre_norm=True)
    gq = _dir_derivative(12, use_pre_norm=False)
    print(f"  12 层后的方向导数： Pre-Norm {gp:.4f}  Post-Norm {gq:.4f}")
    assert gp > 1.0, "Pre-Norm 应保留并放大残差直通路"
    assert gq < 1e-3, "Post-Norm 的 LayerNorm 应把均值方向投影掉"

    print("norm.py 自检通过：LayerNorm / RMSNorm / Pre-Post-Norm ✓")


if __name__ == "__main__":
    _selftest()
