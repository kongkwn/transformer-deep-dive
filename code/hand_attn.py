"""手推一遍注意力：每一步都把矩阵打印出来，最后和 tf_numpy 的实现对齐。

用一个能口算的规模：3 个 token、d_model = d_k = 2、单头。
所有参数都是小整数，算错了立刻看得出来。
"""

import numpy as np
import tf_numpy as T

np.set_printoptions(precision=3, suppress=True, linewidth=120)

X = np.array([[1.0, 0.0],        # t1
              [0.0, 1.0],        # t2
              [1.0, 1.0]])       # t3
Wq = np.array([[1.0, 1.0],
               [0.0, 1.0]])
Wk = np.array([[1.0, 0.0],
               [1.0, 1.0]])
Wv = np.array([[1.0, 1.0],
               [1.0, 0.0]])


def sec(t):
    print("\n" + "=" * 66)
    print(t)
    print("=" * 66)


def show(name, m):
    print("\n%s  shape=%s" % (name, m.shape))
    for row in np.atleast_2d(m):
        print("   [" + "  ".join("%7.3f" % v for v in row) + "]")


def main():
    sec("步骤 0：输入")
    show("X", X)
    print("\n行是 token，列是特征。3 个 token，每个 2 维。")

    sec("步骤 1：Q / K / V 生成（三套独立的投影）")
    print("\nWq =\n%s\nWk =\n%s\nWv =\n%s" % (Wq, Wk, Wv))
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    show("Q = X·Wq", Q)
    show("K = X·Wk", K)
    show("V = X·Wv", V)
    print("\n手算第一行验证：x1=[1,0] → q1 = [1*1+0*0, 1*1+0*1] = [1, 1]")
    print("同一个 x1 乘不同的 W，得到三个完全不同的向量——这就是三套投影的意义。")

    sec("步骤 2：打分 S = Q·Kᵀ（还没缩放）")
    S_raw = Q @ K.T
    show("S_raw", S_raw)
    print("\nS[i][j] = 第 i 个 token 的 query 和第 j 个 token 的 key 的点积。")
    print("手算 S[0][2]：q1=%s 与 k3=%s 的点积 = %.0f" %
          (Q[0], K[2], S_raw[0][2]))

    sec("步骤 3：缩放 S = S_raw / √d_k")
    dk = Q.shape[1]
    S = S_raw / np.sqrt(dk)
    print("\nd_k = %d，所以除以 √%d = %.4f" % (dk, dk, np.sqrt(dk)))
    show("S", S)
    print("\n为什么除：S_raw 是 d_k 个乘积之和，方差随 d_k 线性增长，")
    print("标准差是 √d_k。不除的话 d_k 越大，softmax 越接近 one-hot，梯度越薄。")

    sec("步骤 4：Softmax 归一化（逐行）")
    A = T.softmax(S, -1)
    show("A", A)
    for i in range(3):
        e = np.exp(S[i] - S[i].max())
        print("  第 %d 行：exp(%s) = %s，归一化后 = %s" %
              (i + 1, np.array2string(S[i], precision=3),
               np.array2string(e, precision=3), np.array2string(A[i], precision=3)))
    print("\n每行和为 1：%s" % np.array2string(A.sum(1), precision=6))
    print("注意 A 不对称：A[0][2]=%.3f 但 A[2][0]=%.3f。" % (A[0][2], A[2][0]))
    print("「t1 多关注 t3」和「t3 多关注 t1」是两件事，这正是不共用 Q/K 的原因。")

    sec("步骤 5：加权求和 O = A·V")
    O = A @ V
    show("O", O)
    print("\n手算第一行：")
    parts = " + ".join("%.3f*%s" % (A[0][j], np.array2string(V[j], precision=0)) for j in range(3))
    print("         = " + parts)
    print("         = [%.3f, %.3f]" % (O[0][0], O[0][1]))
    print("输出仍然是每个位置一个 d_k 维向量，但内容已经混入了其他位置的信息。")

    sec("步骤 6：和 tf_numpy 的实现对齐")
    rng = np.random.default_rng(0)
    att = T.Attention(d=2, h=1, rng=rng)
    att.wq.W[...] = Wq
    att.wk.W[...] = Wk
    att.wv.W[...] = Wv
    att.wo.W[...] = np.eye(2)          # 输出投影设为单位矩阵，方便和手算结果直接比
    for layer in (att.wq, att.wk, att.wv, att.wo):
        layer.b[...] = 0.0
    out = att.forward(X[None])[0]
    show("tf_numpy 的输出", out)
    print("\n手算与代码的最大绝对差：%.2e" % np.abs(out - O).max())
    assert np.allclose(out, O, atol=1e-12)

    sec("反例：如果忘了除以 √d_k")
    A_bad = T.softmax(S_raw, -1)
    show("A（未缩放）", A_bad)
    print("\n最大权重从 %.3f 涨到 %.3f，分布更尖。" % (A.max(), A_bad.max()))
    print("d_k 只有 2 时差别不明显；d_k=64 或 1024 时，softmax 会饱和成 one-hot，")
    print("反向传播回 q/k 的梯度趋于 0——这就是 demo_attention.py 实验 3 测到的那 8 倍衰减。")


if __name__ == "__main__":
    main()
