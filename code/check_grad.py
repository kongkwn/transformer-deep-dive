"""用中心差分校验手写反向传播。

思路：对任意标量函数 f 和参数 p，数值梯度 (f(p+eps) - f(p-eps)) / 2eps
与解析梯度应当一致到 1e-6 量级。只要有一处链式法则写错，这里立刻报出来。

这比"loss 能下降"严格得多：loss 下降只说明方向大致对，梯度错了照样能降。
"""

import numpy as np
import tf_numpy as T

EPS = 1e-6


def num_grad(param, f, eps=EPS):
    """param 会被原地扰动，所以必须传真实参数数组。"""
    g = np.zeros_like(param)
    flat = param.reshape(-1)
    for i in range(flat.size):
        old = flat[i]
        flat[i] = old + eps
        fp = f()
        flat[i] = old - eps
        fm = f()
        flat[i] = old
        g.reshape(-1)[i] = (fp - fm) / (2 * eps)
    return g


def check(name, module, fwd, eps=EPS, seed=0):
    out = fwd()
    rng = np.random.default_rng(seed)
    dout = rng.normal(size=out.shape)

    module.backward(dout)
    grads = dict(module.named_grads())

    worst, worst_name, total = 0.0, "", 0
    for pname, p in module.named_params():
        if p.size == 0:
            continue

        def f():
            return float((fwd() * dout).sum())

        ng = num_grad(p, f, eps)
        ag = grads[pname]
        # 分母设下限 1：真实梯度为零时两侧都是 1e-10 级浮点噪声，
        # 用噪声做分母会把 1e-16 的绝对差放大成 100% 误差。
        scale = max(1.0, np.abs(ng).max(), np.abs(ag).max())
        err = np.abs(ng - ag).max() / scale
        total += 1
        if err > worst:
            worst, worst_name = err, pname

    status = "OK  " if worst < 1e-6 else "FAIL"
    print(f"[{status}] {name:<22} 参数张量 {total:>3}  最大相对误差 {worst:.2e}  ({worst_name})")
    return worst


def main():
    rng = np.random.default_rng(42)
    d, h, d_ff = 6, 2, 8
    B, n, m, V = 2, 4, 3, 5

    x = rng.normal(size=(B, n, d))
    kv = rng.normal(size=(B, n, d))
    mask = T.causal_mask(n, n)
    enc = rng.normal(size=(B, n, d))

    results = []

    lin = T.Linear(d, 7, rng)
    results.append(check("Linear", lin, lambda: lin.forward(x)))

    ln = T.LayerNorm(d)
    results.append(check("LayerNorm", ln, lambda: ln.forward(x)))

    att = T.Attention(d, h, rng)
    results.append(check("Attention (self)", att, lambda: att.forward(x)))

    att2 = T.Attention(d, h, rng)
    results.append(check("Attention (causal)", att2, lambda: att2.forward(x, mask=mask)))

    att3 = T.Attention(d, h, rng)
    results.append(check("Attention (cross)", att3, lambda: att3.forward(x, kv=kv)))

    ffn = T.FFN(d, d_ff, rng)
    results.append(check("FFN", ffn, lambda: ffn.forward(x)))

    enc_layer = T.EncoderLayer(d, h, d_ff, rng)
    results.append(check("EncoderLayer", enc_layer, lambda: enc_layer.forward(x)))

    dec_layer = T.DecoderLayer(d, h, d_ff, rng)
    results.append(check("DecoderLayer", dec_layer, lambda: dec_layer.forward(x, enc)))

    model = T.Transformer(V, d=d, h=h, d_ff=d_ff, n_enc=1, n_dec=1, max_len=8, seed=1)
    src = rng.integers(0, V, size=(B, n))
    tgt = rng.integers(0, V, size=(B, m))
    results.append(check("Transformer (e2e)", model, lambda: model.forward(src, tgt)))

    print()
    if max(results) < 1e-6:
        print("全部通过：前向与反向的每一条链式法则都对得上。")
    else:
        print("存在未通过项，检查上面标 FAIL 的模块。")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
