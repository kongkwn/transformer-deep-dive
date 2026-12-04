"""长程依赖：第 1 步的输入，隔 T 步之后还剩下多少影响？

指标：s(T) = || d h_T / d x_1 ||，用中心差分算（只做前向，不需要反传）。
这是梯度沿时间回传时同一条雅可比连乘的放大倍数，也直接衡量"信息保真度"。

四个模型同样的维度、同样的脉冲输入，唯一差别是"信息怎么往下传"：
  RNN 随机初始化       U 的谱半径 0.9，典型的稳定初始化
  RNN 近恒等初始化     U = 0.99·I，IRNN 那类做法，理论上最能保号
  GRU                  两个门，h 做线性插值
  LSTM 遗忘门偏置 1    f≈0.73
  LSTM 遗忘门偏置 3    f≈0.95，训练后常见的位置
"""
import numpy as np

F = np.float64
D = 16
EPS = 1e-6
T = 1


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class RNN:
    def __init__(self, rng, radius=None, name=None):
        if radius is None:
            self.U = np.eye(D) * 0.99
            self.name = name or "RNN 近恒等 U=0.99I"
        else:
            U = rng.normal(size=(D, D)) / np.sqrt(D)
            ev = np.max(np.abs(np.linalg.eigvals(U)))
            self.U = U * radius / ev
            self.name = name or "RNN 随机 U 谱半径 0.9"
        self.w = rng.normal(size=D) * 0.5
        self.h0 = rng.normal(size=D) * 0.3

    def run(self, x1):
        h = self.h0.copy()
        for t in range(T):
            h = np.tanh(self.U @ h + self.w * (x1 if t == 0 else 0.0))
        return h


class GRU:
    def __init__(self, rng):
        k = 1.0 / np.sqrt(D)
        self.Wz, self.Wr, self.Wh = (rng.normal(size=(D, D)) * k for _ in range(3))
        self.uz, self.ur, self.uh = (rng.normal(size=D) * 0.5 for _ in range(3))
        self.h0 = rng.normal(size=D) * 0.3
        self.name = "GRU"

    def run(self, x1):
        h = self.h0.copy()
        for t in range(T):
            x = x1 if t == 0 else 0.0
            z = sigmoid(self.Wz @ h + self.uz * x)
            r = sigmoid(self.Wr @ h + self.ur * x)
            hh = np.tanh(self.Wh @ (r * h) + self.uh * x)
            h = (1 - z) * h + z * hh
        return h


class LSTM:
    def __init__(self, rng, forget_bias):
        k = 1.0 / np.sqrt(D)
        self.W = rng.normal(size=(4 * D, D)) * k
        self.w = rng.normal(size=4 * D) * 0.5
        self.b = np.zeros(4 * D)
        self.b[D:2 * D] = forget_bias
        self.h0 = rng.normal(size=D) * 0.3
        self.c0 = np.zeros(D)
        self.name = "LSTM b_f=%.0f" % forget_bias

    def run(self, x1):
        h, c = self.h0.copy(), self.c0.copy()
        for t in range(T):
            x = x1 if t == 0 else 0.0
            a = self.W @ h + self.w * x + self.b
            f = sigmoid(a[:D])
            i = sigmoid(a[D:2 * D])
            g = np.tanh(a[2 * D:3 * D])
            o = sigmoid(a[3 * D:])
            c = f * c + i * g
            h = o * np.tanh(c)
        return h


def sensitivity(model, x1=1.0):
    hp = model.run(x1 + EPS)
    hm = model.run(x1 - EPS)
    return np.linalg.norm((hp - hm) / (2 * EPS))


def main():
    global T
    rng = np.random.default_rng(7)
    models = [RNN(rng, 0.9), RNN(rng), GRU(rng), LSTM(rng, 1.0), LSTM(rng, 3.0), LSTM(rng, 5.0)]
    Ts = [1, 5, 10, 25, 50, 100]

    print("s(T) = 第 1 步的脉冲传到第 T 步还剩多少（越小 = 越记不住）\n")
    print("%-22s" % "模型" + "".join("%11s" % ("T=%d" % t) for t in Ts))
    print("-" * (22 + 11 * len(Ts)))

    table = {}
    for m in models:
        row = []
        for t in Ts:
            T = t
            row.append(sensitivity(m))
        table[m.name] = row
        print("%-22s" % m.name + "".join("%11.2e" % v for v in row))

    print("\n每步平均衰减因子 λ = (s(100)/s(1))^(1/99)，1.00 = 完全不衰减：")
    print("%-22s %10s %12s %10s" % ("模型", "λ/步", "s(100)/s(1)", "100 步后剩"))
    for m in models:
        s1, s100 = table[m.name][0], table[m.name][-1]
        lam = (s100 / s1) ** (1.0 / 99.0)
        print("%-22s %10.3f %12.1e %9.1f%%" % (m.name, lam, s100 / s1, 100 * s100 / s1))

    np.save("seq_decay.npy", np.array([table[m.name] for m in models]))
    print("\n已保存 seq_decay.npy", np.array([table[m.name] for m in models]).shape)


if __name__ == "__main__":
    main()
