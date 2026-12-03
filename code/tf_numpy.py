"""从零实现的 Transformer（纯 numpy，前向 + 手写反向）。

这份代码的目的不是性能，而是把每个矩阵的形状和每条链式法则的来路摊开。
每一层都显式写了 backward，可以拿去做有限差分校验（见 check_grad.py）。

约定：
    B  batch
    n  源序列长度（编码器侧）
    m  目标序列长度（解码器侧）
    d  模型维度
    h  注意力头数，d_k = d / h
"""

import numpy as np

F = np.float64


# ----------------------------------------------------------------------------
# 基础算子
# ----------------------------------------------------------------------------

def softmax(x, axis=-1):
    """数值稳定版：先减最大值，避免 exp 溢出。"""
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def softmax_backward(dout, out):
    """softmax 的雅可比是 diag(p) - p p^T，但不必显式构造。

    dL/dx = p * (dL/dy - sum(dL/dy * p))
    这一行就是注意力反向里最关键的一步，写错的话梯度看起来"能跑"但会偏。
    """
    return out * (dout - np.sum(dout * out, axis=-1, keepdims=True))


def gelu(x):
    """tanh 近似的 GELU，和 BERT/GPT-2 的实现一致。"""
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x ** 3)))


def gelu_backward(x):
    c = np.sqrt(2.0 / np.pi)
    t = np.tanh(c * (x + 0.044715 * x ** 3))
    dt = (1.0 - t ** 2) * c * (1.0 + 3 * 0.044715 * x ** 2)
    return 0.5 * (1.0 + t) + 0.5 * x * dt


def sinusoidal_pe(max_len, d):
    """正弦位置编码，返回 (max_len, d)。

    第 2i 维用 sin，第 2i+1 维用 cos，频率 1/10000^(2i/d)。
    偶数维和奇数维共享同一个频率，拼起来是一个单位圆上的点。
    """
    pos = np.arange(max_len)[:, None]                    # (L,1)
    idx = np.arange(d)[None, :]                          # (1,d)
    angle = pos / np.power(10000.0, (2 * (idx // 2)) / d)
    pe = np.zeros((max_len, d), dtype=F)
    pe[:, 0::2] = np.sin(angle[:, 0::2])
    pe[:, 1::2] = np.cos(angle[:, 1::2])
    return pe


def causal_mask(n, m=None):
    """上三角（不含对角线）置 -inf，形状 (n, m)，可直接广播到 (B,h,n,m)。"""
    m = n if m is None else m
    tri = np.triu(np.ones((n, m), dtype=F), k=1)
    return np.where(tri > 0, -np.inf, 0.0)


# ----------------------------------------------------------------------------
# 可训练层
# ----------------------------------------------------------------------------

class Linear:
    def __init__(self, d_in, d_out, rng, bias=True):
        lim = np.sqrt(6.0 / (d_in + d_out))              # Xavier 均匀初始化
        self.W = rng.uniform(-lim, lim, (d_in, d_out)).astype(F)
        self.b = np.zeros(d_out, dtype=F) if bias else None
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b) if bias else None

    def forward(self, x):
        self.x = x
        y = x @ self.W
        return y if self.b is None else y + self.b

    def backward(self, dy):
        d = dy.shape[-1]
        x2 = self.x.reshape(-1, self.x.shape[-1])
        dy2 = dy.reshape(-1, d)
        self.dW[...] = x2.T @ dy2
        if self.b is not None:
            self.db[...] = dy2.sum(0)
        return dy @ self.W.T

    def named_params(self, prefix=""):
        out = [(prefix + "W", self.W)]
        if self.b is not None:
            out.append((prefix + "b", self.b))
        return out

    def named_grads(self, prefix=""):
        out = [(prefix + "W", self.dW)]
        if self.b is not None:
            out.append((prefix + "b", self.db))
        return out


class LayerNorm:
    """对最后一维（特征维）做归一化，与 batch 无关。

    这也是它适合变长序列的原因：每个 token 各自算自己的均值和方差。
    """

    def __init__(self, d, eps=1e-5):
        self.g = np.ones(d, dtype=F)
        self.b = np.zeros(d, dtype=F)
        self.dg = np.zeros_like(self.g)
        self.db = np.zeros_like(self.b)
        self.eps = eps

    def forward(self, x):
        mu = x.mean(-1, keepdims=True)
        var = x.var(-1, keepdims=True)
        std = np.sqrt(var + self.eps)
        xhat = (x - mu) / std
        self.cache = (xhat, std)
        return xhat * self.g + self.b

    def backward(self, dy):
        xhat, std = self.cache
        m = dy.shape[-1]
        self.dg[...] = (dy * xhat).reshape(-1, m).sum(0)
        self.db[...] = dy.reshape(-1, m).sum(0)
        dxhat = dy * self.g
        # 三项分别来自：分母、减均值、方差对 x 的依赖
        dx = (dxhat - dxhat.mean(-1, keepdims=True)
              - xhat * (dxhat * xhat).mean(-1, keepdims=True)) / std
        return dx

    def named_params(self, prefix=""):
        return [(prefix + "g", self.g), (prefix + "b", self.b)]

    def named_grads(self, prefix=""):
        return [(prefix + "g", self.dg), (prefix + "b", self.db)]


class Embedding:
    def __init__(self, vocab, d, rng, scale=0.02):
        self.E = rng.normal(0, scale, (vocab, d)).astype(F)
        self.dE = np.zeros_like(self.E)

    def forward(self, idx):
        self.idx = idx
        return self.E[idx]

    def backward(self, dout):
        self.dE[...] = 0.0
        np.add.at(self.dE, self.idx.reshape(-1), dout.reshape(-1, dout.shape[-1]))
        return None                                      # 词表嵌入不需要向上反传

    def named_params(self, prefix=""):
        return [(prefix + "E", self.E)]

    def named_grads(self, prefix=""):
        return [(prefix + "E", self.dE)]


# ----------------------------------------------------------------------------
# 注意力
# ----------------------------------------------------------------------------

class Attention:
    """多头注意力。参数化方式：4 个 d×d 投影，而不是 h 组 d×(d/h)。

    两者数学等价，但前者实现更简单，也提示了一件事：
    所谓"每个头独立的投影"，其实就是同一个大矩阵里互不重叠的列块。
    """

    def __init__(self, d, h, rng):
        assert d % h == 0, "d 必须能被 h 整除"
        self.d, self.h, self.dk = d, h, d // h
        self.wq = Linear(d, d, rng)
        self.wk = Linear(d, d, rng)
        self.wv = Linear(d, d, rng)
        self.wo = Linear(d, d, rng)

    def forward(self, x, kv=None, mask=None):
        B, n, d = x.shape
        src = x if kv is None else kv
        m = src.shape[1]

        q = self.wq.forward(x)                           # (B,n,d)
        k = self.wk.forward(src)                         # (B,m,d)
        v = self.wv.forward(src)                         # (B,m,d)

        # 拆头：(B,L,d) -> (B,h,L,dk)
        qh = q.reshape(B, n, self.h, self.dk).transpose(0, 2, 1, 3)
        kh = k.reshape(B, m, self.h, self.dk).transpose(0, 2, 1, 3)
        vh = v.reshape(B, m, self.h, self.dk).transpose(0, 2, 1, 3)

        scale = np.sqrt(self.dk)
        scores = (qh @ kh.transpose(0, 1, 3, 2)) / scale  # (B,h,n,m)
        if mask is not None:
            scores = scores + mask                       # 必须在 softmax 之前
        A = softmax(scores, -1)                          # (B,h,n,m)
        O = A @ vh                                       # (B,h,n,dk)

        O = O.transpose(0, 2, 1, 3).reshape(B, n, d)     # 拼头
        out = self.wo.forward(O)

        self.cache = (q, k, v, qh, kh, vh, A, O, x, src, B, n, m, scale, kv is None)
        return out

    def backward(self, dout):
        q, k, v, qh, kh, vh, A, O, x, src, B, n, m, scale, is_self = self.cache

        dO = self.wo.backward(dout)                                  # (B,n,d)
        dO_h = dO.reshape(B, n, self.h, self.dk).transpose(0, 2, 1, 3)

        dA = dO_h @ vh.transpose(0, 1, 3, 2)                         # (B,h,n,m)
        dvh = A.transpose(0, 1, 3, 2) @ dO_h                         # (B,h,m,dk)

        ds = softmax_backward(dA, A) / scale                         # 缩放也要反传
        dqh = ds @ kh
        dkh = ds.transpose(0, 1, 3, 2) @ qh

        dq = dqh.transpose(0, 2, 1, 3).reshape(B, n, self.d)
        dk = dkh.transpose(0, 2, 1, 3).reshape(B, m, self.d)
        dv = dvh.transpose(0, 2, 1, 3).reshape(B, m, self.d)

        dq_in = self.wq.backward(dq)
        dkv_in = self.wk.backward(dk) + self.wv.backward(dv)
        if is_self:
            # 自注意力里 q/k/v 都来自同一个 x，两条支路必须相加
            return dq_in + dkv_in, dq_in + dkv_in
        return dq_in, dkv_in

    def named_params(self, prefix=""):
        return (self.wq.named_params(prefix + "wq.")
                + self.wk.named_params(prefix + "wk.")
                + self.wv.named_params(prefix + "wv.")
                + self.wo.named_params(prefix + "wo."))

    def named_grads(self, prefix=""):
        return (self.wq.named_grads(prefix + "wq.")
                + self.wk.named_grads(prefix + "wk.")
                + self.wv.named_grads(prefix + "wv.")
                + self.wo.named_grads(prefix + "wo."))


class FFN:
    """逐位置前馈网络：两层线性 + 中间激活，d_ff 通常是 4d。

    它是参数量的主体（约 2/3）。作用不是"混合 token"，而是给每个位置
    一个非线性的键值存储：第一层把特征投射成一堆模式，第二层按模式加权取回。
    """

    def __init__(self, d, d_ff, rng):
        self.fc1 = Linear(d, d_ff, rng)
        self.fc2 = Linear(d_ff, d, rng)

    def forward(self, x):
        h = self.fc1.forward(x)
        self.h = h
        g = gelu(h)
        return self.fc2.forward(g)

    def backward(self, dy):
        dg = self.fc2.backward(dy)
        dh = dg * gelu_backward(self.h)
        return self.fc1.backward(dh)

    def named_params(self, prefix=""):
        return self.fc1.named_params(prefix + "fc1.") + self.fc2.named_params(prefix + "fc2.")

    def named_grads(self, prefix=""):
        return self.fc1.named_grads(prefix + "fc1.") + self.fc2.named_grads(prefix + "fc2.")


# ----------------------------------------------------------------------------
# 层：Pre-LN 结构
# ----------------------------------------------------------------------------

class EncoderLayer:
    """y = x + Attn(LN(x));  z = y + FFN(LN(y))"""

    def __init__(self, d, h, d_ff, rng):
        self.ln1 = LayerNorm(d)
        self.attn = Attention(d, h, rng)
        self.ln2 = LayerNorm(d)
        self.ffn = FFN(d, d_ff, rng)

    def forward(self, x, mask=None):
        a = self.attn.forward(self.ln1.forward(x), mask=mask)
        y = x + a
        f = self.ffn.forward(self.ln2.forward(y))
        return y + f

    def backward(self, dz):
        dy = dz + self.ln2.backward(self.ffn.backward(dz))
        da, _ = self.attn.backward(dy)
        dx = dy + self.ln1.backward(da)
        return dx

    def named_params(self, prefix=""):
        return (self.ln1.named_params(prefix + "ln1.")
                + self.attn.named_params(prefix + "attn.")
                + self.ln2.named_params(prefix + "ln2.")
                + self.ffn.named_params(prefix + "ffn."))

    def named_grads(self, prefix=""):
        return (self.ln1.named_grads(prefix + "ln1.")
                + self.attn.named_grads(prefix + "attn.")
                + self.ln2.named_grads(prefix + "ln2.")
                + self.ffn.named_grads(prefix + "ffn."))


class DecoderLayer:
    """y = x + SelfAttn(LN(x), causal)
       z = y + CrossAttn(LN(y), kv=enc_out)
       w = z + FFN(LN(z))
    """

    def __init__(self, d, h, d_ff, rng):
        self.ln1 = LayerNorm(d)
        self.self_attn = Attention(d, h, rng)
        self.ln2 = LayerNorm(d)
        self.cross_attn = Attention(d, h, rng)
        self.ln3 = LayerNorm(d)
        self.ffn = FFN(d, d_ff, rng)

    def forward(self, x, enc_out, causal=None, enc_mask=None):
        a = self.self_attn.forward(self.ln1.forward(x), mask=causal)
        y = x + a
        c = self.cross_attn.forward(self.ln2.forward(y), kv=enc_out, mask=enc_mask)
        z = y + c
        f = self.ffn.forward(self.ln3.forward(z))
        return z + f

    def backward(self, dw):
        dz = dw + self.ln3.backward(self.ffn.backward(dw))
        dc, dkv = self.cross_attn.backward(dz)
        dy = dz + self.ln2.backward(dc)
        da, _ = self.self_attn.backward(dy)
        dx = dy + self.ln1.backward(da)
        return dx, dkv

    def named_params(self, prefix=""):
        return (self.ln1.named_params(prefix + "ln1.")
                + self.self_attn.named_params(prefix + "self_attn.")
                + self.ln2.named_params(prefix + "ln2.")
                + self.cross_attn.named_params(prefix + "cross_attn.")
                + self.ln3.named_params(prefix + "ln3.")
                + self.ffn.named_params(prefix + "ffn."))

    def named_grads(self, prefix=""):
        return (self.ln1.named_grads(prefix + "ln1.")
                + self.self_attn.named_grads(prefix + "self_attn.")
                + self.ln2.named_grads(prefix + "ln2.")
                + self.cross_attn.named_grads(prefix + "cross_attn.")
                + self.ln3.named_grads(prefix + "ln3.")
                + self.ffn.named_grads(prefix + "ffn."))


# ----------------------------------------------------------------------------
# 完整模型
# ----------------------------------------------------------------------------

class Transformer:
    def __init__(self, vocab, d=32, h=2, d_ff=64, n_enc=1, n_dec=1,
                 max_len=32, tie=True, seed=0, use_pe=True):
        rng = np.random.default_rng(seed)
        self.d, self.max_len, self.vocab = d, max_len, vocab
        self.emb_src = Embedding(vocab, d, rng)
        self.emb_tgt = Embedding(vocab, d, rng)
        self.pe = sinusoidal_pe(max_len, d)
        self.enc = [EncoderLayer(d, h, d_ff, rng) for _ in range(n_enc)]
        self.dec = [DecoderLayer(d, h, d_ff, rng) for _ in range(n_dec)]
        self.ln_f = LayerNorm(d)
        self.out = Linear(d, vocab, rng)
        self.tie = tie
        self.use_pe = use_pe

    # -- 前向 ----------------------------------------------------------------
    def encode(self, src):
        x = self.emb_src.forward(src)
        if self.use_pe:
            x = x + self.pe[:src.shape[1]]
        for layer in self.enc:
            x = layer.forward(x)
        return x

    def decode(self, tgt, enc_out):
        m = tgt.shape[1]
        x = self.emb_tgt.forward(tgt)
        if self.use_pe:
            x = x + self.pe[:m]
        causal = causal_mask(m)
        dkv_total = None
        for layer in self.dec:
            x = layer.forward(x, enc_out, causal=causal)
        x = self.ln_f.forward(x)
        logits = self.out.forward(x)
        return logits

    def forward(self, src, tgt):
        enc_out = self.encode(src)
        logits = self.decode(tgt, enc_out)
        self._cache = (src, tgt, enc_out)
        return logits

    # -- 反向 ----------------------------------------------------------------
    def backward(self, dlogits):
        src, tgt, enc_out = self._cache
        B, m, V = dlogits.shape

        d = self.ln_f.backward(self.out.backward(dlogits))

        denc = np.zeros_like(enc_out)
        for layer in reversed(self.dec):
            d, dkv = layer.backward(d)
            denc += dkv

        for layer in reversed(self.enc):
            denc = layer.backward(denc)

        self.emb_src.backward(denc)
        self.emb_tgt.backward(d)
        return None

    # -- 参数 ----------------------------------------------------------------
    def named_params(self):
        p = self.emb_src.named_params("emb_src.") + self.emb_tgt.named_params("emb_tgt.")
        for i, l in enumerate(self.enc):
            p += l.named_params(f"enc{i}.")
        for i, l in enumerate(self.dec):
            p += l.named_params(f"dec{i}.")
        p += self.ln_f.named_params("ln_f.") + self.out.named_params("out.")
        return p

    def named_grads(self):
        g = self.emb_src.named_grads("emb_src.") + self.emb_tgt.named_grads("emb_tgt.")
        for i, l in enumerate(self.enc):
            g += l.named_grads(f"enc{i}.")
        for i, l in enumerate(self.dec):
            g += l.named_grads(f"dec{i}.")
        g += self.ln_f.named_grads("ln_f.") + self.out.named_grads("out.")
        return g

    def param_dict(self):
        return dict(self.named_params())

    def grad_dict(self):
        return dict(self.named_grads())


# ----------------------------------------------------------------------------
# 损失与优化器
# ----------------------------------------------------------------------------

def cross_entropy(logits, target):
    """logits (B,m,V), target (B,m) -> loss, dlogits"""
    B, m, V = logits.shape
    shifted = logits - logits.max(-1, keepdims=True)
    logsumexp = np.log(np.exp(shifted).sum(-1, keepdims=True))
    logp = shifted - logsumexp
    loss = -logp.reshape(-1, V)[np.arange(B * m), target.reshape(-1)].mean()

    dlogits = np.exp(logp)
    dlogits.reshape(-1, V)[np.arange(B * m), target.reshape(-1)] -= 1.0
    dlogits /= (B * m)
    return loss, dlogits


class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = params
        self.lr, self.b1, self.b2, self.eps = lr, betas[0], betas[1], eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads):
        self.t += 1
        for k, p in self.params.items():
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)
