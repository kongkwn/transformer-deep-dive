"""消融：去掉位置编码后，反转任务还能不能学会。

反转任务对顺序的依赖是极端的——同样的字符集合，顺序不同答案就不同。
如果模型真的拿不到位置信息，它在编码器侧对 "abcdef" 和 "fedcba"
会输出完全相同的一组向量，这个任务就不可能做对。
"""

import numpy as np
import tf_numpy as T
from train_tiny import make_batch, greedy_decode, ITOS, VOCAB, L


def run(use_pe, steps=400, seed=0):
    rng = np.random.default_rng(seed)
    model = T.Transformer(VOCAB, d=32, h=2, d_ff=64, n_enc=2, n_dec=2,
                          max_len=L + 2, seed=1, use_pe=use_pe)
    opt = T.Adam(model.param_dict(), lr=3e-3)
    for _ in range(steps):
        src, tin, tout = make_batch(rng, 32)
        logits = model.forward(src, tin)
        loss, dl = T.cross_entropy(logits, tout)
        model.backward(dl)
        opt.step(model.grad_dict())

    src, tin, tout = make_batch(np.random.default_rng(7), 200)
    logits = model.forward(src, tin)
    acc = float((logits.argmax(-1) == tout).mean())

    out = greedy_decode(model, src[:6])
    samples = []
    for i in range(6):
        s = "".join(ITOS[t] for t in src[i])
        got = "".join(ITOS.get(int(t), "?") for t in out[i] if t != 2)
        samples.append((s, got))
    return loss, acc, samples


def main():
    print(f"{'配置':<14}{'末步 loss':>10}{'token acc':>12}")
    print("-" * 38)
    res = {}
    for name, use_pe in [("有位置编码", True), ("无位置编码", False)]:
        loss, acc, samples = run(use_pe)
        res[name] = (loss, acc, samples)
        print(f"{name:<14}{loss:>10.4f}{acc:>11.1%}")

    print()
    for name in res:
        print(f"{name} 的贪心解码：")
        for s, g in res[name][2]:
            print(f"    {s} -> {g}")
        print()

    print("结论：")
    print("  编码器是双向的，没有位置编码时它对输入完全是置换等变的——")
    print("  把 token 顺序打乱，输出只是同样被打乱，模型无法知道谁是第一个。")
    print("  解码器虽然有因果掩码泄露了一点顺序信号，但不足以补回编码器的缺失。")
    print()
    print("  这也说明一件事：Transformer 对顺序的感知不是天生的，")
    print("  全靠外部注入。所以位置编码不是'可选优化'，是结构的一部分。")


if __name__ == "__main__":
    main()
