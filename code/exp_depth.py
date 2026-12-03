"""Pre-LN 与 Post-LN 在深层堆叠下的梯度对比。

做法：随机初始化 L 层，输入随机张量，用全 1 的上游梯度反传，
测量回传到输入端的梯度范数，以及残差流自身的方差。

这不是训练实验，但足以说明为什么现代模型都改用 Pre-LN：
Post-LN 的恒等路径被 LayerNorm 打断，梯度要穿过 L 个归一化的雅可比。
"""

import numpy as np
import tf_numpy as T


class PostLNLayer:
    """原论文的顺序：先残差相加，再归一化。"""

    def __init__(self, d, h, d_ff, rng):
        self.attn = T.Attention(d, h, rng)
        self.ln1 = T.LayerNorm(d)
        self.ffn = T.FFN(d, d_ff, rng)
        self.ln2 = T.LayerNorm(d)

    def forward(self, x):
        a = self.attn.forward(x)
        y = self.ln1.forward(x + a)
        f = self.ffn.forward(y)
        return self.ln2.forward(y + f)

    def backward(self, dz):
        dln2 = self.ln2.backward(dz)
        dy = dln2 + self.ffn.backward(dln2)
        dln1 = self.ln1.backward(dy)
        dx, _ = self.attn.backward(dln1)
        return dx + dln1


def run(kind, L, d=32, h=4, d_ff=64, B=4, n=8, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(B, n, d))
    layers = []
    for _ in range(L):
        layers.append(T.EncoderLayer(d, h, d_ff, rng) if kind == "pre"
                      else PostLNLayer(d, h, d_ff, rng))

    cur = x
    for layer in layers:
        cur = layer.forward(cur)
    out_var = cur.var()

    # 上游梯度不能取常数：LayerNorm 的输出对常数梯度方向的导数为 0
    # （减均值那一步把常数分量完全投影掉了），那样测出来的永远是 0。
    d = rng.normal(size=cur.shape)
    d_norm = np.linalg.norm(d)
    for layer in reversed(layers):
        if kind == "pre":
            d = layer.backward(d)
        else:
            d = layer.backward(d)

    # 相对梯度：回传到输入的范数 / 上游梯度的范数（衡量信号保真度）
    return np.linalg.norm(d) / d_norm, out_var


def main():
    print(f"{'层数':>4} {'Pre 梯度保真':>14} {'Post 梯度保真':>14} "
          f"{'Pre 残差流方差':>15} {'Post 输出方差':>15}")
    print("-" * 70)
    rows = []
    for L in [1, 2, 4, 8, 16, 32]:
        gp, vp = run("pre", L)
        gq, vq = run("post", L)
        rows.append((L, gp, gq, vp, vq))
        print(f"{L:>4} {gp:>14.4f} {gq:>14.4f} {vp:>15.4f} {vq:>15.4f}")

    v0, v1 = rows[0][3], rows[-1][3]
    print()
    print(f"Pre-LN 的残差流方差：{v0:.2f}（1 层）-> {v1:.2f}（32 层），约 {v1/v0:.0f} 倍。")
    print("每层都在往残差流上直接累加，深度越大尺度越大，")
    print("这就是 Pre-LN 必须在末端补一个 LayerNorm 才能接输出层的原因。")
    print("Post-LN 的输出方差恒为 1，因为每层末尾都归一化了。")
    print()
    print("关于梯度：这个指标在随机初始化下区分度有限，两种结构都只是在放大信号，")
    print("看不出 Post-LN 的真实问题——那属于训练动态，单次反传测不出来。")
    print()
    print("能说清差异的是结构本身：")
    print("  Pre-LN   ∂y/∂x = I + F'(LN(x))")
    print("  Post-LN  ∂z/∂x = J_LN · (I + F'(x))")
    print("Pre-LN 的 I 是纯粹的恒等项，梯度基准值永远是 1，与深度无关；")
    print("Post-LN 每层都要额外乘一个 LayerNorm 的雅可比 J_LN。J_LN 会把梯度")
    print("投影到与常数方向正交的子空间，连续乘 L 次后方向偏移不断累积。")
    print("这才是 Post-LN 必须靠 warmup 压住早期步长的原因。")


if __name__ == "__main__":
    main()
