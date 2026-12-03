"""三个数值实验，把注意力里最容易被含糊带过的三件事量出来。

    1. 一个 3 个 token 的注意力矩阵，能逐个数对上
    2. 因果掩码前后 A 的变化
    3. 不除以 sqrt(d_k) 时 softmax 如何饱和、梯度如何消失
"""

import numpy as np
import tf_numpy as T


def section(title):
    print("\n" + "=" * 62)
    print(title)
    print("=" * 62)


def show(mat, row_labels, col_labels):
    # 中文按 2 列宽显示，所以标签用 <3 补齐，保证表格对齐
    print("  " + " " * 3 + "".join(f"{c:>8}" for c in col_labels))
    for i, row in enumerate(mat):
        print(f"  {row_labels[i]:<3}" + "".join(f"{v:8.3f}" for v in row))


def main():
    # ------------------------------------------------------------------
    section("实验 1：3 个 token 的注意力矩阵")
    tokens = ["猫", "追", "老鼠"]
    # 2 维特征：[动物性, 动作性]
    X = np.array([[1.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 0.0]])
    Wq = np.eye(2)
    Wk = np.eye(2)
    Wv = np.eye(2)

    Q, K, Vv = X @ Wq, X @ Wk, X @ Wv
    dk = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(dk)
    A = T.softmax(scores, -1)
    out = A @ Vv

    print("X（第 0 维=动物性，第 1 维=动作性）：")
    for t, v in zip(tokens, X):
        print(f"  {t:<4} {v}")
    print(f"\nQKᵀ / sqrt(d_k)   （d_k={dk}，所以除以 {np.sqrt(dk):.3f}）：")
    show(scores, tokens, tokens)
    print("\nsoftmax 后每行和为 1：")
    show(A, tokens, tokens)
    print("行和：", np.round(A.sum(-1), 6))
    print("\n输出 = A · V：")
    for t, v in zip(tokens, out):
        print(f"  {t:<4} {np.round(v, 3)}")
    print("\n解读：'猫' 与 '老鼠' 特征完全相同，注意力对半开（各 0.40）；")
    print("     '追' 与两者都正交，只分到 0.20 的底噪，但仍不是 0——")
    print("     softmax 永远给所有位置留一点概率，这是它和 argmax 的关键区别。")

    # ------------------------------------------------------------------
    section("实验 2：因果掩码改变了什么")
    mask = T.causal_mask(3)
    A_masked = T.softmax(scores + mask, -1)
    print("加掩码前：")
    show(A, tokens, tokens)
    print("\n加掩码后（-inf 位置 softmax 后正好为 0）：")
    show(A_masked, tokens, tokens)
    print("行和：", np.round(A_masked.sum(-1), 6))
    print("\n注意第 0 行的形状：它只剩自己一个有效位置，权重恒为 1。")
    print("这解释了为什么序列第一个位置的自注意力输出等于它自己的 V。")

    # ------------------------------------------------------------------
    section("实验 3：为什么必须除以 sqrt(d_k)")
    print(f"{'d_k':>5} {'未缩放 A.max':>13} {'缩放 A.max':>12} "
          f"{'未缩放 雅可比':>14} {'缩放 雅可比':>12}")
    print("-" * 62)
    rng = np.random.default_rng(0)
    n_q, n_k = 32, 8
    # 上游梯度必须非均匀：softmax 对常数上游的导数恒为 0，测不出饱和
    dA = rng.normal(size=(1, n_q, n_k))
    dA /= np.abs(dA).max()

    def stats(s):
        a = T.softmax(s, -1)
        ds = T.softmax_backward(dA, a)
        # 雅可比放大倍数：输出梯度与输入梯度的 L1 比值，不含 k 的尺度干扰
        return a.max(-1).mean(), np.abs(ds).sum() / np.abs(dA).sum()

    first = last = None
    for dk in [4, 16, 64, 256, 1024]:
        q = rng.normal(size=(1, n_q, dk))
        k = rng.normal(size=(1, n_k, dk))
        raw = q @ k.transpose(0, 2, 1)
        m_raw, j_raw = stats(raw)
        m_s, j_s = stats(raw / np.sqrt(dk))
        if dk == 4:
            first = j_raw
        last = j_raw
        print(f"{dk:>5} {m_raw:>13.4f} {m_s:>12.4f} {j_raw:>14.4f} {j_s:>12.4f}")

    print()
    print("q·k 是 d_k 个独立项之和，方差为 d_k，标准差为 sqrt(d_k)，")
    print("所以未缩放的 logits 尺度是 O(sqrt(d_k))，随维度增长。")
    print(f"结果是：d_k 从 4 到 1024，softmax 从接近均匀滑到几乎 one-hot，")
    print(f"单层注意力分支的梯度被压掉 {first/last:.0f} 倍（{first:.3f} -> {last:.3f}）；")
    print("而除以 sqrt(d_k) 后，这个倍数稳定在 0.10 附近，与 d_k 无关。")
    print()
    print("这就是论文里 'pushing the softmax into regions where it has")
    print("extremely small gradients' 的定量版本。残差连接会保住一条直通路径，")
    print("但注意力分支内部的梯度确实被磨薄了，层数一多就明显。")


if __name__ == "__main__":
    main()
if __name__ == "__main__":
    main()
