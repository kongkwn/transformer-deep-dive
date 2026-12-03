"""训练一个极小的 encoder-decoder 来学"反转字符串"。

这个任务小到几秒能收敛，但它把整条链路都覆盖了：
    编码器读入 -> 交叉注意力取用 -> 因果掩码保证不看未来 -> 逐 token 输出

如果这四项里有任何一项写错，loss 就下不去。所以它是比 loss 曲线更硬的自检。
"""

import numpy as np
import tf_numpy as T

PAD, BOS, EOS = 0, 1, 2
CHARS = "abcdef"
STOI = {c: i + 3 for i, c in enumerate(CHARS)}
ITOS = {i + 3: c for i, c in enumerate(CHARS)}
VOCAB = 3 + len(CHARS)
L = len(CHARS)


def make_batch(rng, batch):
    src = np.zeros((batch, L), dtype=int)
    tin = np.zeros((batch, L), dtype=int)
    tout = np.zeros((batch, L), dtype=int)
    for b in range(batch):
        perm = rng.permutation(len(CHARS))
        word = [CHARS[i] for i in perm]
        rev = word[::-1]
        src[b] = [STOI[c] for c in word]
        tin[b] = [BOS] + [STOI[c] for c in rev[:-1]]
        tout[b] = [STOI[c] for c in rev[1:]] + [EOS]
    return src, tin, tout


def token_accuracy(model, rng, batch=64):
    src, tin, tout = make_batch(rng, batch)
    logits = model.forward(src, tin)
    pred = logits.argmax(-1)
    return float((pred == tout).mean())


def greedy_decode(model, src):
    """推理时没有任何 target，只能一个 token 一个 token 喂回去。"""
    B = src.shape[0]
    ys = np.full((B, 1), BOS, dtype=int)
    for _ in range(L):
        logits = model.forward(src, ys)
        nxt = logits[:, -1:].argmax(-1)
        ys = np.concatenate([ys, nxt], axis=1)
    return ys[:, 1:]


def main():
    rng = np.random.default_rng(0)
    model = T.Transformer(VOCAB, d=32, h=2, d_ff=64, n_enc=2, n_dec=2,
                          max_len=L + 2, seed=1)
    opt = T.Adam(model.param_dict(), lr=3e-3)

    steps = 400
    print(f"参数量 {sum(p.size for p in model.param_dict().values()):,}")
    print(f"{'step':>5} {'loss':>8} {'token acc':>10}")
    print("-" * 26)

    history = []
    for step in range(1, steps + 1):
        src, tin, tout = make_batch(rng, 32)
        logits = model.forward(src, tin)
        loss, dlogits = T.cross_entropy(logits, tout)
        model.backward(dlogits)
        opt.step(model.grad_dict())
        history.append(loss)

        if step % 50 == 0 or step == 1:
            acc = token_accuracy(model, rng)
            print(f"{step:>5} {loss:>8.4f} {acc:>9.1%}")

    print("-" * 26)
    print(f"首步 loss {history[0]:.4f}（随机猜约为 {np.log(VOCAB):.4f}）"
          f" -> 末段均值 {np.mean(history[-20:]):.4f}")

    src, tin, tout = make_batch(np.random.default_rng(7), 8)
    out = greedy_decode(model, src)
    print("\n贪心解码（训练集之外的随机样本）：")
    for i in range(8):
        s = "".join(ITOS[t] for t in src[i])
        gold = "".join(ITOS[t] for t in tout[i] if t != EOS)
        got = "".join(ITOS.get(int(t), "?") for t in out[i] if t != EOS)
        flag = "ok " if got == gold else "ERR"
        print(f"  [{flag}] {s} -> {got}   (应为 {gold})")

    np.save("loss_history.npy", np.array(history))


if __name__ == "__main__":
    main()
