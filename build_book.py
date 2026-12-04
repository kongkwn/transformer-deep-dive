"""把 docs/*.md 汇编成一页可读的完整讲义 book.html。

- Markdown 子集 -> HTML（标题/表格/代码/列表/引用）
- 关键位置注入手绘 SVG 图（图里用的都是真实实验数据）
- 生成左侧目录，顶部补一段「从这里开始」
"""

import html
import os
import re
import json
import math

ROOT = os.path.dirname(os.path.abspath(__file__))
DOCS = [
    # 08 是总纲，排在最前；编号沿用它作为补写篇的序号
    ("08", "系统精讲"),
    ("00", "手推注意力"),
    ("01", "注意力的数学"),
    ("02", "多头与维度账本"),
    ("03", "位置编码"),
    ("04", "残差与归一化"),
    ("05", "掩码与解码器"),
    ("06", "踩坑清单"),
    ("07", "大模型路线"),
    ("09", "前史"),
]

INK = "#1f2933"
MUT = "#6b7785"
LINE = "#d3dae3"
BLU = "#2f6df6"
GRN = "#0f9d76"
AMB = "#b8690a"
RED = "#c0392b"
FONT = "font-family=\"MiSans, 'Microsoft YaHei', system-ui, sans-serif\""


# ----------------------------------------------------------------------------- 图元

def svg(w, h, body):
    return ('<svg viewBox="0 0 %d %d" width="100%%" %s xmlns="http://www.w3.org/2000/svg">'
            % (w, h, FONT)) + body + "</svg>"


def esc(s):
    """SVG 里 < 与 & 必须转义，否则整个图会被解析器截断。"""
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def box(x, y, w, h, l1, l2="", fill="#ffffff", stroke=LINE, tcol=INK, fs=12, r=7):
    l1, l2 = esc(l1), esc(l2)
    s = '<rect x="%g" y="%g" width="%g" height="%g" rx="%g" fill="%s" stroke="%s" stroke-width="1.2"/>' % (
        x, y, w, h, r, fill, stroke)
    if l2:
        s += '<text x="%g" y="%g" text-anchor="middle" font-size="%g" fill="%s">%s</text>' % (
            x + w / 2, y + h / 2 - 2, fs, tcol, l1)
        s += '<text x="%g" y="%g" text-anchor="middle" font-size="%g" fill="%s">%s</text>' % (
            x + w / 2, y + h / 2 + 13, fs - 1.5, MUT, l2)
    else:
        s += '<text x="%g" y="%g" text-anchor="middle" font-size="%g" fill="%s">%s</text>' % (
            x + w / 2, y + h / 2 + fs * 0.36, fs, tcol, l1)
    return s


def arr(x1, y1, x2, y2, col=MUT, dash="", width=1.3, head=True):
    d = ' stroke-dasharray="%s"' % dash if dash else ""
    mk = ' marker-end="url(#ah)"'
    return ('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="%s" stroke-width="%g"%s%s/>'
            % (x1, y1, x2, y2, col, width, d, mk if head else ""))


def txt(x, y, s, size=11.5, col=MUT, anchor="middle", weight="normal"):
    return ('<text x="%g" y="%g" text-anchor="%s" font-size="%g" fill="%s" font-weight="%s">%s</text>'
            % (x, y, anchor, size, col, weight, esc(s)))


def arrow_defs():
    return ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
            'fill="context-stroke"/></marker></defs>')


def fig(caption, body, w=800, h=400):
    return ('<figure>' + svg(w, h, arrow_defs() + body) +
            '<figcaption>' + caption + '</figcaption></figure>')


# ----------------------------------------------------------------------------- 图 1 全景

def fig_overview():
    b = []
    b.append(txt(150, 26, "编码器 × N", 12.5, INK, weight="600"))
    b.append(txt(465, 26, "解码器 × N", 12.5, INK, weight="600"))
    enc = ["多头自注意力", "Add & LayerNorm", "前馈 FFN", "Add & LayerNorm"]
    dec = ["掩码自注意力", "Add & LayerNorm", "交叉注意力  K,V←编码器",
           "Add & LayerNorm", "前馈 FFN", "Add & LayerNorm"]
    for i, t in enumerate(enc):
        b.append(box(55, 40 + i * 42, 190, 32, t, fill="#eef3ff", stroke="#c3d5f7"))
    for i, t in enumerate(dec):
        b.append(box(360, 40 + i * 42, 210, 32, t,
                     fill="#fff5e6" if i == 2 else "#eefaf4",
                     stroke="#f0d5a8" if i == 2 else "#bfe6d6"))
    # 整列输出的括号：避免箭头看起来是从 FFN 出去的
    b.append('<path d="M 252 56 V 184" fill="none" stroke="%s" stroke-width="1.3"/>' % BLU)
    b.append(arr(252, 140, 354, 140, BLU, dash="5 4", width=1.6))
    b.append(txt(303, 130, "K, V", 10.5, BLU))
    b.append(arr(572, 140, 634, 140))
    b.append(box(636, 124, 126, 30, "Linear", fill="#fff"))
    b.append(box(636, 162, 126, 30, "Softmax", fill="#fff"))
    b.append(arr(699, 156, 699, 160, MUT, width=1, head=False))
    b.append(txt(699, 212, "P(y_t)", 11, MUT))

    b.append(arr(150, 316, 150, 200))
    b.append(arr(465, 316, 465, 284))
    b.append(txt(160, 300, "+ 位置编码", 10.5, MUT, "start"))
    b.append(txt(475, 300, "+ 位置编码", 10.5, MUT, "start"))
    b.append(txt(150, 336, "源序列 X  (B, n, d)", 11.5, INK))
    b.append(txt(465, 336, "目标序列 Y（右移一位）", 11.5, INK))
    return fig("数据只朝一个方向流动：编码器把源序列压成 (B,n,d) 的上下文化表示；"
               "解码器每层先看自己（掩码自注意力），再通过交叉注意力去编码器输出里取信息（Q 来自解码器，"
               "K/V 来自编码器），最后接 Linear+Softmax 出词表概率。", "".join(b), 800, 352)


# ----------------------------------------------------------------------------- 图 2 前向反向链

def fig_chain():
    nodes = [("X", "(B, n, d)"), ("Q,K,V = XW", "(B, n, d)"), ("S = QKᵀ/√d_k", "(B, h, n, m)"),
             ("A = softmax(S)", "(B, h, n, m)"), ("O = AV", "(B, h, n, d_k)"),
             ("拼接 + W_O", "(B, n, d)")]
    backs = ["dX = dQ·Wqᵀ + …", "dWq = Xᵀ·dQ", ("dS = A⊙(dA − p·g)", "再除以 √d_k"),
             "dA = dO·Vᵀ", "dV = Aᵀ·dO", "dO"]
    b = []
    w, gap, x0 = 112, 12, 34
    for i, (l1, l2) in enumerate(nodes):
        x = x0 + i * (w + gap)
        b.append(box(x, 42, w, 52, l1, l2, fill="#eef3ff", stroke="#c3d5f7", fs=11.5))
        if i:
            b.append(arr(x - gap, 68, x - 2, 68, BLU))
    b.append(txt(400, 26, "前向：四步，形状从左到右", 12, BLU, weight="600"))
    b.append(txt(400, 190, "反向：每一步都是前向的转置乘法，顺序完全倒过来", 12, AMB, weight="600"))
    for i, s in enumerate(backs):
        x = x0 + (len(nodes) - 1 - i) * (w + gap)
        if isinstance(s, tuple):
            b.append(box(x, 208, w, 46, s[0], s[1], fill="#fdf3e6", stroke="#eed7b3", fs=9.6))
        else:
            b.append(box(x, 208, w, 46, s, fill="#fdf3e6", stroke="#eed7b3", fs=10))
        if i:
            b.append(arr(x + w + gap, 231, x + w + 2, 231, AMB))
    for i in range(len(nodes)):
        x = x0 + i * (w + gap) + w / 2
        b.append(arr(x, 96, x, 204, "#cfd6de", dash="3 4", width=1, head=False))
    b.append(txt(34, 300, "最易错的两处：", 12, INK, "start", weight="600"))
    b.append(txt(34, 322, "① 缩放因子在反向里还要再除一次（它作用在 softmax 之前）；"
                          "② softmax 的雅可比是 p⊙(g − p·g)，不是 p⊙g。", 11.5, MUT, "start"))
    b.append(txt(34, 344, "这两处写错，前向全对、loss 也能降，只有梯度校验抓得到。", 11.5, MUT, "start"))
    return fig("把这张图默写出来，就算过了第一关。上下两行节点一一对应，"
               "反向往回走的时候每一步都是「转置 + 换顺序」。", "".join(b), 800, 370)


# ----------------------------------------------------------------------------- 图 3 缩放实验

def fig_scale():
    dk = [4, 16, 64, 256, 1024]
    raw = [0.0932, 0.0477, 0.0253, 0.0077, 0.0120]
    scl = [0.1097, 0.1016, 0.1008, 0.0979, 0.1013]
    x0, x1 = 90, 700
    y0, y1 = 60, 270           # 0.13 -> 0
    ymax = 0.13

    def px(i):
        return x0 + (math.log2(dk[i]) - 2) / 8 * (x1 - x0)

    def py(v):
        return y1 - v / ymax * (y1 - y0)

    b = []
    for t in [0, 0.05, 0.10]:
        b.append('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="#eef1f5"/>' % (x0, py(t), x1, py(t)))
        b.append(txt(x0 - 12, py(t) + 4, "%.2f" % t, 10.5, MUT, "end"))
    for i in range(len(dk)):
        b.append(txt(px(i), y1 + 22, str(dk[i]), 11, MUT))
    b.append(txt((x0 + x1) / 2, y1 + 46, "d_k（对数刻度）", 11.5, MUT))
    b.append(txt(x0 - 30, 34, "softmax 反向的雅可比放大倍数", 10.5, MUT, "start"))

    for series, col, name in [(raw, RED, "未缩放"), (scl, BLU, "除以 √d_k")]:
        pts = " ".join("%g,%g" % (px(i), py(v)) for i, v in enumerate(series))
        b.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2.2"/>' % (pts, col))
        for i, v in enumerate(series):
            b.append('<circle cx="%g" cy="%g" r="3.6" fill="#fff" stroke="%s" stroke-width="2"/>'
                     % (px(i), py(v), col))
        b.append(txt(px(len(series) - 2) + 6, py(series[-2]) - 12, name, 11, col, "middle", "600"))

    b.append(txt(400, 340, "同一组随机 q/k，只改是否除以 √d_k：未缩放的曲线一路下滑 8 倍，"
                           "缩放后是一条水平线。", 11.5, MUT))
    b.append(txt(400, 362, "这就是论文里 “pushing the softmax into regions where it has "
                           "extremely small gradients” 的定量版本。", 11.5, MUT))
    return fig("纵轴是 softmax 反向时对梯度的放大倍数（输出/输入 L1 范数比）。"
               "d_k 越大，未缩放的 logits 越分散、softmax 越接近 one-hot，回传梯度被压得越薄。",
               "".join(b), 800, 380)


# ----------------------------------------------------------------------------- 图 4 多头

def fig_head():
    b = []
    b.append(box(30, 44, 90, 40, "X", "(B,L,8)", fill="#eef3ff", stroke="#c3d5f7"))
    b.append(arr(122, 64, 158, 64, BLU))
    b.append(box(160, 44, 110, 40, "reshape", "(B,L,2,4)", fill="#fff"))
    b.append(arr(272, 64, 308, 64, BLU))
    b.append(box(310, 44, 110, 40, "transpose", "(B,2,L,4)", fill="#fff"))
    b.append(arr(422, 64, 460, 64, BLU))
    b.append(arr(465, 78, 465, 108, BLU))
    b.append(box(410, 110, 110, 40, "头 1 ", "L×L, d_k=4", fill="#eef3ff", stroke="#c3d5f7"))
    b.append(box(410, 160, 110, 40, "头 2 ", "L×L, d_k=4", fill="#eef3ff", stroke="#c3d5f7"))
    b.append(arr(465, 202, 465, 232, BLU))
    b.append(arr(465, 236, 465, 232, BLU, head=False))
    b.append(arr(410, 240, 372, 240, BLU))
    b.append(arr(410, 240, 372, 240, BLU, head=False))
    b.append(box(250, 220, 120, 40, "concat", "(B,L,8)", fill="#fff"))
    b.append(arr(248, 240, 210, 240, BLU))
    b.append(box(90, 220, 118, 40, "× W_O", "(B,L,8)", fill="#eefaf4", stroke="#bfe6d6"))

    b.append(txt(400, 300, "总维度不变：h × d_k = d。所以参数量 4d² 与 h 无关，计算量 n²d 也与 h 无关。",
                 12, INK))
    b.append(txt(400, 324, "多头的收益不是“更大”，而是“同时在 h 个低维子空间里做匹配”。", 11.5, MUT))
    b.append(txt(400, 348, "d_k 变小还有个副作用：点积的方差变小，此时 √d_k 的缩放依然恰好抵消它。", 11.5, MUT))
    return fig("拆头的正确顺序是先 reshape 再 transpose。若直接 transpose(B,L,h,dk) 得到的是 (h,L,B,dk)，"
               "头会跨 batch 混在一起——这类错误前向不报错，只是悄悄算错。", "".join(b), 800, 360)


# ----------------------------------------------------------------------------- 图 5 位置编码

def fig_pe():
    n, d = 22, 32
    cw, chh = 19, 12
    x0, y0 = 78, 44

    def color(v):
        base = (47, 109, 246) if v >= 0 else (216, 118, 44)
        a = abs(v)
        return "rgb(%d,%d,%d)" % tuple(int(255 - (255 - c) * a * 0.85) for c in base)

    b = []
    for p in range(n):
        for j in range(d):
            i = j // 2
            ang = p / (10000 ** (2 * i / d))
            v = math.sin(ang) if j % 2 == 0 else math.cos(ang)
            b.append('<rect x="%g" y="%g" width="%g" height="%g" fill="%s"/>'
                     % (x0 + j * cw, y0 + p * chh, cw - 1, chh - 1, color(v)))
    for p in [0, 6, 11, 16, 21]:
        b.append(txt(x0 - 10, y0 + p * chh + 9, "pos=%d" % p, 10.5, MUT, "end"))
    for j in [0, 8, 16, 24, 31]:
        b.append(txt(x0 + j * cw + cw / 2, y0 - 8, str(j), 10.5, MUT))
    b.append(txt(x0 + d * cw / 2, y0 + n * chh + 28, "维度 j（偶数维 sin，奇数维 cos）", 11.5, MUT))
    b.append(txt(x0 - 62, y0 + n * chh / 2, "位置", 11, MUT, "start"))
    lx = x0 + d * cw + 22
    b.append(txt(lx, y0 + 20, "+1", 10.5, MUT, "start"))
    for k in range(20):
        v = 1 - k / 19 * 2
        b.append('<rect x="%g" y="%g" width="16" height="9" fill="%s"/>' % (lx, y0 + 26 + k * 9, color(v)))
    b.append(txt(lx, y0 + 26 + 20 * 9 + 14, "−1", 10.5, MUT, "start"))
    b.append(txt(400, 352, "左边低维振荡极快（波长 2π），右边高维几乎是直线。"
                           "同一维度上相邻位置只差一个固定相移，", 11.5, MUT))
    b.append(txt(400, 374, "这就是「相对位置可以线性表达」的来源，也是 RoPE 能把相对位置塞进旋转矩阵的前提。",
                 11.5, MUT))
    return fig("每行是一个位置，每列是一个维度，颜色是 sin/cos 取值。这张表可以自己用十行 numpy 生成，"
               "生成一次比看十遍公式管用。", "".join(b), 800, 392)


# ----------------------------------------------------------------------------- 图 6 Pre/Post-LN

def fig_ln():
    b = []
    panels = [("Post-LN（原论文）", "z = LN(x + F(x))", ["F(x)", "+", "LN"], "#eef3ff", "#c3d5f7", 128),
              ("Pre-LN（现在主流）", "y = x + F(LN(x))", ["LN", "F(·)", "+"], "#eefaf4", "#bfe6d6", 180)]
    for k, (name, formula, order, fill, stroke, plus_y) in enumerate(panels):
        ox = 34 + k * 396
        cx = ox + 118
        b.append(txt(ox + 150, 26, name, 12.5, INK, weight="600"))
        b.append(txt(ox + 150, 44, formula, 11, MUT))
        b.append(txt(ox + 6, 78, "x", 11, INK))
        for i, t in enumerate(order):
            y = 58 + i * 52
            b.append(box(cx - 56, y, 112, 30, t, fill="#fff" if t in ("+", "LN") else fill,
                         stroke=stroke))
            if i:
                b.append(arr(cx, y - 20, cx, y - 2, MUT, width=1.1))
        # 残差旁路：从输入 x 绕到 "+" 的左边缘
        b.append('<path d="M %g 74 V %g H %g" fill="none" stroke="%s" stroke-width="1.3" '
                 'marker-end="url(#ah)"/>' % (ox + 16, plus_y, cx - 58, AMB))
        b.append(txt(ox + 22, plus_y - 8, "残差", 9.5, AMB, "start"))
        b.append(arr(cx, 194, cx, 216, MUT, width=1.1))
        b.append(txt(cx + 10, 222, "下一层", 10.5, MUT, "start"))
    b.append(txt(400, 276, "差别只在残差绕过了谁：Post-LN 绕过 F，但出口要过 LN；"
                           "Pre-LN 绕过 LN 和 F，出口不过 LN。", 11.5, MUT))
    b.append(txt(400, 298, "于是梯度里那个恒等项 I，Post-LN 每层都被 J_LN 左乘一次，"
                           "Pre-LN 一次也不乘——这就是后者能堆很深、前者必须 warmup 的结构原因。",
                 11.5, MUT))
    return fig("图中橙色是残差旁路。看它和 LN 的相对位置，就决定了恒等项是否被雅可比污染。",
               "".join(b), 800, 314)


# ----------------------------------------------------------------------------- 图 7 方差增长

def fig_var():
    depth = [1, 4, 8, 16, 32]
    pre = [1.6452, 3.9117, 7.3647, 16.2425, 31.9604]
    x0, x1, y0, y1 = 80, 660, 60, 280
    ymax = 34

    def px(i):
        return x0 + i / (len(depth) - 1) * (x1 - x0)

    def py(v):
        return y1 - v / ymax * (y1 - y0)

    b = []
    for t in [0, 10, 20, 30]:
        b.append('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="#eef1f5"/>' % (x0, py(t), x1, py(t)))
        b.append(txt(x0 - 12, py(t) + 4, str(t), 10.5, MUT, "end"))
    for i, dd in enumerate(depth):
        b.append(txt(px(i), y1 + 22, str(dd), 11, MUT))
    b.append(txt((x0 + x1) / 2, y1 + 46, "层数 L", 11.5, MUT))
    b.append(txt(x0 - 30, 34, "残差流方差", 10.5, MUT, "start"))

    pts = " ".join("%g,%g" % (px(i), py(v)) for i, v in enumerate(pre))
    b.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2.2"/>' % (pts, BLU))
    for i, v in enumerate(pre):
        b.append('<circle cx="%g" cy="%g" r="3.6" fill="#fff" stroke="%s" stroke-width="2"/>'
                 % (px(i), py(v), BLU))
        b.append(txt(px(i), py(v) - 12, "%.1f" % v, 10.5, BLU))
    b.append('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="%s" stroke-width="2.2" stroke-dasharray="5 4"/>'
             % (x0, py(1.0), x1, py(1.0), GRN))
    b.append(txt(x1 - 6, py(1.0) - 10, "Post-LN 输出方差恒为 1", 11, GRN, "end"))

    b.append(txt(400, 340, "Pre-LN 每层把 F(LN(x)) 直接加到残差流上，方差按 Var(x)+c 线性累加；"
                           "32 层涨了 19 倍。", 11.5, MUT))
    b.append(txt(400, 362, "Post-LN 每层末尾都归一化，所以出口尺度恒定，原论文也就不需要 final LN。",
                 11.5, MUT))
    return fig("这是前向的尺度，不是梯度。它解释的是「Pre-LN 为什么必须在末端补一个 LayerNorm」，"
               "而不是「Post-LN 为什么训不动」——后者属于训练动态，见本篇末尾的边界说明。",
               "".join(b), 800, 380)


# ----------------------------------------------------------------------------- 图 8 掩码

def fig_mask():
    n = 5
    cell = 58
    x0, y0 = 150, 56
    b = []
    for i in range(n):
        b.append(txt(x0 - 14, y0 + i * cell + cell / 2 + 4, "t=%d" % (i + 1), 11, MUT, "end"))
        b.append(txt(x0 + i * cell + cell / 2, y0 - 14, "t=%d" % (i + 1), 11, MUT))
    b.append(txt(x0 - 96, y0 + n * cell / 2, "查询", 11, MUT))
    b.append(txt(x0 + n * cell / 2, y0 - 34, "被查的 key", 11.5, MUT))
    for i in range(n):
        for j in range(n):
            x, y = x0 + j * cell, y0 + i * cell
            if j <= i:
                b.append('<rect x="%g" y="%g" width="%g" height="%g" fill="#eaf1fe" stroke="#fff" stroke-width="2"/>'
                         % (x, y, cell, cell))
                b.append(txt(x + cell / 2, y + cell / 2 + 4, "0", 13, BLU))
            else:
                b.append('<rect x="%g" y="%g" width="%g" height="%g" fill="#fdecec" stroke="#fff" stroke-width="2"/>'
                         % (x, y, cell, cell))
                b.append(txt(x + cell / 2, y + cell / 2 + 5, "−∞", 14, RED))
    lx = x0 + n * cell + 40
    b.append(txt(lx, 92, "0：可见，权重照常", 11.5, BLU, "start"))
    b.append(txt(lx, 116, "−∞：softmax 前加上，", 11.5, RED, "start"))
    b.append(txt(lx, 134, "     exp 后精确为 0", 11.5, RED, "start"))
    b.append(txt(lx, 170, "为什么不能加 −1 之类", 11, INK, "start", "600"))
    b.append(txt(lx, 190, "的小常数：exp(−1)≈0.37，", 11, MUT, "start"))
    b.append(txt(lx, 208, "被遮的位置仍会分到", 11, MUT, "start"))
    b.append(txt(lx, 226, "约 27% 的权重，", 11, MUT, "start"))
    b.append(txt(lx, 244, "等于没遮。", 11, MUT, "start"))
    b.append(txt(400, 388, "训练时用一次性矩阵乘（并行），推理时可以只算最后一行并配合 KV cache——"
                           "数学上等价，只是省掉重复计算。", 11.5, MUT))
    return fig("上三角是「未来」，必须遮住。这个矩阵每个 batch、每个头都一样，所以只需算一次缓存起来。",
               "".join(b), 800, 404)


# ----------------------------------------------------------------------------- 图 9 loss 曲线

def fig_loss():
    p = os.path.join(ROOT, "code", "loss_history.npy")
    if not os.path.exists(p):
        return ""
    import numpy as _np
    h = _np.load(p)
    step = max(1, len(h) // 160)
    ys = h[::step]
    xs = [i * step + 1 for i in range(len(ys))]
    x0, x1, y0, y1 = 78, 720, 50, 240

    def py(v):
        v = max(v, 1e-3)
        lo, hi = math.log10(1e-3), math.log10(3.0)
        return y1 - (math.log10(v) - lo) / (hi - lo) * (y1 - y0)

    def px(s):
        return x0 + (s - 1) / max(1, len(h)) * (x1 - x0)

    b = []
    for t in [3.0, 1.0, 0.1, 0.01, 0.001]:
        b.append('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="#eef1f5"/>' % (x0, py(t), x1, py(t)))
        b.append(txt(x0 - 12, py(t) + 4, ("%g" % t), 10.5, MUT, "end"))
    for s in [1, 100, 200, 300, 400]:
        b.append(txt(px(s), y1 + 20, str(s), 10.5, MUT))
    pts = " ".join("%g,%g" % (px(x), py(v)) for x, v in zip(xs, ys))
    b.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="1.8"/>' % (pts, BLU))
    b.append(txt(x0 - 12, 34, "loss（对数轴）", 10.5, MUT, "start"))
    b.append(txt((x0 + x1) / 2, y1 + 44, "训练步数", 11.5, MUT))
    b.append(txt(px(210), py(1.0) - 14, "200 步左右开始陡降：交叉注意力对上位了", 11, AMB, "middle"))
    b.append(txt(px(330), py(0.004) - 20, "400 步：0.0016", 11, GRN, "middle"))
    return fig("400 步、纯 numpy、7 秒。loss 长期卡在 1.4 附近是因为在学「什么时候开始反转」，"
               "一旦交叉注意力找到对齐关系就陡降——这条曲线本身就是整栈联通的最好证据。",
               "".join(b), 800, 270)


# ----------------------------------------------------------------------------- 图 10 手推矩阵

def fig_hand():
    S = [[0.707, 1.414, 2.121], [0.000, 0.707, 0.707], [0.707, 2.121, 2.828]]
    A = [[0.140, 0.284, 0.576], [0.198, 0.401, 0.401], [0.074, 0.306, 0.620]]
    cell = 54

    def grid(x0, y0, m, shade):
        out = []
        for i in range(3):
            for j in range(3):
                v = m[i][j]
                fill, edge = "#ffffff", "#dde3ea"
                if shade:
                    t = min(1.0, v / 0.7) * 0.85
                    fill = "rgb(%d,%d,%d)" % tuple(int(255 - (255 - c) * t) for c in (47, 109, 246))
                    edge = "#ffffff"
                out.append('<rect x="%g" y="%g" width="%g" height="%g" fill="%s" stroke="%s" '
                           'stroke-width="2"/>' % (x0 + j * cell, y0 + i * cell, cell, cell, fill, edge))
                out.append(txt(x0 + j * cell + cell / 2, y0 + i * cell + cell / 2 + 4,
                               "%.3f" % v, 11.5, "#fff" if shade and v > 0.42 else INK))
        return "".join(out)

    b = []
    b.append(txt(100 + cell * 1.5, 40, "缩放后的分数 S", 12.5, INK, weight="600"))
    b.append(txt(420 + cell * 1.5, 40, "逐行 softmax 后的 A", 12.5, INK, weight="600"))
    for k, gx in [(0, 100), (1, 420)]:
        for j in range(3):
            b.append(txt(gx + j * cell + cell / 2, 62, "t%d" % (j + 1), 10.5, MUT))
        for i in range(3):
            b.append(txt(gx - 14, 80 + i * cell + cell / 2 + 4, "t%d" % (i + 1), 10.5, MUT, "end"))
    b.append(grid(100, 80, S, False))
    b.append(grid(420, 80, A, True))
    b.append(arr(100 + 3 * cell + 12, 161, 412, 161, MUT))
    b.append(txt(356, 150, "exp + 归一化", 10.5, MUT))

    b.append(txt(640, 96, "每行和为 1", 12, INK, weight="600"))
    b.append(txt(640, 118, "0.140+0.284+0.576=1.000", 11, MUT, "start"))
    b.append(txt(640, 156, "A 不对称", 12, INK, weight="600"))
    b.append(txt(640, 178, "A[0][2]=0.576", 11, BLU, "start"))
    b.append(txt(640, 196, "A[2][0]=0.074", 11, RED, "start"))
    b.append(txt(640, 220, "→ 三套投影的意义", 10.5, MUT, "start"))

    b.append(txt(400, 292, "同一个 X 乘三个不同的 W 得到 Q/K/V；Q 与 K 的点积给出 3×3 的分数矩阵；"
                           "逐行 softmax 后每行和为 1；再用 A 去混合 V。", 11.5, MUT))
    b.append(txt(400, 314, "四步全部可手算，没有一步需要调库。", 11.5, MUT))
    return fig("左边是缩放后的分数，右边是归一化后的权重（颜色越深权重越大）。"
               "盯住第一行第三列和第三行第一列这两个格子，它们不相等——这就是为什么要三套投影。",
               "".join(b), 800, 330)


# ----------------------------------------------------------------------------- 图 11 三条路线

def fig_eras():
    bands = [
        ("2017–2022", "打地基", ["Transformer 定骨架", "GPT-3 175B 稠密", "GLM 自回归填空"],
         "#eef3ff", "#c3d5f7"),
        ("2023–2024", "配方收敛", ["Pre-RMSNorm + SwiGLU", "+ RoPE + GQA", "LLaMA 1/2/3、Qwen2"],
         "#eef3ff", "#c3d5f7"),
        ("2025–2026", "稀疏与系统", ["MoE / 稀疏 / 线性注意力", "混合思考 + Agent", "LLaMA4、Qwen3-Next、GLM-5"],
         "#fff5e6", "#f0d5a8"),
    ]
    b = []
    b.append(txt(400, 32, "三次转向：先改块内，再改参数效率，最后改推理怎么花时间", 12.5, INK, weight="600"))
    for i, (era, name, items, fill, stroke) in enumerate(bands):
        x = 30 + i * 251
        b.append('<rect x="%g" y="56" width="236" height="150" rx="10" fill="%s" stroke="%s" '
                 'stroke-width="1.2"/>' % (x, fill, stroke))
        b.append(txt(x + 118, 84, era, 11, MUT))
        b.append(txt(x + 118, 106, name, 13.5, INK, weight="600"))
        for k, it in enumerate(items):
            b.append(txt(x + 118, 136 + k * 22, it, 11.5, "#3d4b59"))
        if i:
            b.append(arr(x - 18, 131, x - 4, 131, MUT, width=1.2))
    b.append(txt(400, 236, "骨架没变，变的是旋钮：归一化、位置编码、注意力变体、FFN 还是 MoE、目标与训练。",
                 11.5, MUT))
    return fig("三代人问的是三个不同的问题：结构能不能并行（2017–2022）、同样的钱能不能训出更强的模型"
               "（2023–2024）、一次推理该花多少算力（2025–2026）。", "".join(b), 800, 252)


# ----------------------------------------------------------------------------- Markdown

def inline(t):
    """先把行内代码抽成占位符，处理完粗体/斜体/链接再放回去。

    否则 `**因为 `x` 是……**` 这种「粗体里含代码」会被代码切分打断，
    粗体的两个星号落在不同片段里，页面上就会露出原始 **。
    """
    codes = []

    def stash(m):
        codes.append(m.group(1))
        return "\x00%d\x00" % (len(codes) - 1)

    s = re.sub(r"`([^`]+)`", stash, t)
    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    s = re.sub(r"\x00(\d+)\x00",
               lambda m: "<code>" + html.escape(codes[int(m.group(1))]) + "</code>", s)
    return s


def render_table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], cells[2:]
    s = ["<div class='tw'><table><thead><tr>"]
    s += ["<th>" + inline(c) + "</th>" for c in head]
    s.append("</tr></thead><tbody>")
    for row in body:
        s.append("<tr>" + "".join("<td>" + inline(c) + "</td>" for c in row) + "</tr>")
    s.append("</tbody></table></div>")
    return "".join(s)


def parse(md, doc_id, figs, toc):
    lines = md.split("\n")
    out, i, n, k = [], 0, len(lines), 0
    while i < n:
        s = lines[i].strip()
        if s.startswith("```"):
            lang = s[3:].strip().lower()
            i += 1
            buf = []
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            if lang == "html":
                # ```html 块原样输出，用于 <details> 折叠问答等 markdown 表达不了的结构
                out.append("\n".join(buf))
            else:
                out.append("<pre><code>" + html.escape("\n".join(buf)) + "</code></pre>")
            continue
        if not s:
            i += 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            lvl, t = len(m.group(1)), m.group(2).strip()
            k += 1
            hid = "%s-s%d" % (doc_id, k)
            cls = ""
            if t in ("结论先行", "本篇的可执行部分", "这次实现的实际结果"):
                cls = " class='lead'"
            out.append("<h%d id='%s'%s>%s</h%d>" % (lvl, hid, cls, inline(t), lvl))
            if lvl == 1:
                toc.append((1, t, hid))
            elif lvl == 2:
                toc.append((2, t, hid))
            key = (doc_id, t)
            if key in figs:
                out.append(figs[key])
            i += 1
            continue
        if re.match(r"^(-{3,}|\*{3,})$", s):
            out.append("<hr>")
            i += 1
            continue
        if s.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            out.append(render_table(rows))
            continue
        if re.match(r"^[-*]\s+", s):
            items = []
            while i < n and re.match(r"^\s*[-*]\s+", lines[i]):
                items.append(re.sub(r"^\s*[-*]\s+", "", lines[i]).strip())
                i += 1
            out.append("<ul>" + "".join("<li>" + inline(x) + "</li>" for x in items) + "</ul>")
            continue
        if re.match(r"^\d+\.\s+", s):
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                items.append(re.sub(r"^\s*\d+\.\s+", "", lines[i]).strip())
                i += 1
            out.append("<ol>" + "".join("<li>" + inline(x) + "</li>" for x in items) + "</ol>")
            continue
        if s.startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(re.sub(r"^\s*>\s?", "", lines[i]).strip())
                i += 1
            out.append("<blockquote>" + "".join("<p>" + inline(x) + "</p>" for x in buf if x) + "</blockquote>")
            continue
        buf = [s]
        i += 1
        while i < n:
            t = lines[i].strip()
            if (not t or t.startswith(("#", "```", "|", ">")) or re.match(r"^[-*]\s", t)
                    or re.match(r"^\d+\.\s", t) or re.match(r"^(-{3,})$", t)):
                break
            buf.append(t)
            i += 1
        out.append("<p>" + inline(" ".join(buf)) + "</p>")
    return "\n".join(out)



def fig_seq():
    b = []
    xs = [120 + 80 * i for i in range(7)]

    def nodes(y):
        s = ""
        for i, x in enumerate(xs):
            s += ('<circle cx="%g" cy="%g" r="13" fill="#ffffff" stroke="%s" stroke-width="1.2"/>'
                  % (x, y, LINE))
            s += ('<text x="%g" y="%g" text-anchor="middle" font-size="11.5" fill="%s">%d</text>'
                  % (x, y + 4, INK, i + 1))
        return s

    def brace(x1, x2, y, d=-8, col=LINE):
        return ('<path d="M %g %g V %g H %g V %g" fill="none" stroke="%s" stroke-width="1.3"/>'
                % (x1, y, y + d, x2, y, col))

    b.append(txt(60, 26, "CNN：固定窗口，逐层扩大", 12.5, INK, "start", "600"))
    b.append(nodes(88))
    for k, i in enumerate((0, 2, 4)):
        b.append(brace(xs[i], xs[i + 2], 66 - 10 * k, -8, BLU))
    b.append(txt(60, 120, "k=3 时一层跨 2 步，感受野 2L+1：看到第 7 个位置要叠 3 层",
                 11.5, MUT, "start"))

    b.append(txt(60, 160, "RNN：一个状态逐个传", 12.5, INK, "start", "600"))
    b.append(nodes(200))
    for i in range(6):
        b.append(arr(xs[i] + 14, 200, xs[i + 1] - 15, 200, AMB, width=1.3))
    b.append(txt(60, 232, "7 个位置 = 6 跳；梯度回传要连乘 6 次，1000 步就是连乘 1000 次",
                 11.5, MUT, "start"))

    b.append(txt(60, 272, "注意力：一次看到全部", 12.5, INK, "start", "600"))
    b.append(nodes(312))
    b.append(brace(xs[0], xs[6], 326, 10, GRN))
    b.append(txt(60, 364, "位置 7 生成时直接连到位置 1，1 跳；任意两点都是 1 跳",
                 11.5, MUT, "start"))

    return fig("三种连接方式，决定「信息要走几跳」。跳数越少，长程依赖越容易学。",
               "".join(b), 800, 386)


# ----------------------------------------------------------------------------- 开篇

START_HTML = """
<section class="hero">
  <div class="kicker">从零实现 · 全部结论有实测数字</div>
  <h1 class="doctitle">Transformer 结构通读</h1>
  <p class="lead-p">这一页是完整的：五个部件（编码器-解码器、自注意力、多头、位置编码、残差与 LayerNorm）
     的<b>结论</b>、<b>推导</b>、<b>图</b>和<b>可跑的命令</b>都在同一页里，从上往下读就能走完。
     配套代码是 450 行纯 numpy，不依赖任何框架。</p>

  <div class="startbox">
    <div class="sb-title">如果只做一件事：先跑通这三条命令（10 分钟）</div>
    <pre><code>cd D:/Works/Workspaces/transformer-deep-dive/code
python check_grad.py      # 应该输出 9 个模块全部 OK
python demo_attention.py  # 看真实数字：注意力矩阵、掩码、缩放实验
python train_tiny.py      # 7 秒训完，看 loss 从 2.54 掉到 0.0016</code></pre>
    <p>为什么先跑代码：Transformer 的难点几乎全在<b>形状</b>和<b>广播</b>上，不在概念上。
       看到 <code>check_grad.py</code> 打出 9 行 OK，你手上就有了一个「基准物」——
       后面任何一个公式看不懂，都可以去 <code>tf_numpy.py</code> 里找到它对应的那三行。</p>
  </div>

  <h2 class="sec" id="order">学习顺序：只有一张表</h2>
  <p>全书十篇，顺序就是篇序：<b>08 → 00 → 01 → 02 → 03 → 04 → 05 → 06 → 07</b>，
     最后是 09 前史（讲 CNN → RNN → LSTM → GRU → Transformer 各自解决了什么、代价是什么，
     不依赖前面任何一篇，随时可读）。本篇是总纲，先把地图拿到手；00 篇开始动手算。</p>
  <p>每天读哪篇、跑哪个脚本、怎么验收，全部写在第 08 篇<b>第 15 节</b>的那张 21 天表里。
     <b>不存在第二份计划</b>——这张表是唯一的一份，按它走就行，不用自己排。</p>
  <p>如果只想快速看懂结构、不碰代码：08 篇第 1–5 节 → 00 篇手推 → 02 篇 → 04 篇 → 06 篇，两天能过完。
     想让这些数字变成手上的能力，就按 15 节走，一步别跳。</p>

  <h2 class="sec">先看全景：一个 batch 在模型里走一遍</h2>
  <p>先说读法：<b>别按论文的目录顺序读</b>（先讲整体结构、再讲注意力、再讲位置编码），
     而是跟着<b>一批数据被处理的先后顺序</b>读。整条路径只有五步，每步只做一件事，
     形状也只变一次。下面这张表就是那五步：第一遍只读第二、三列（做了什么、形状怎么变），
     最右一列是读代码时回来查名字用的。</p>

  <table class="flow">
    <thead><tr><th>步</th><th>这一步做了什么</th><th>形状怎么变</th><th>对应部件</th></tr></thead>
    <tbody>
      <tr><td>1</td><td>一句话被切成 n 个 token，每个 token 换成词表里的<b>整数编号</b>；B 句话一起送进来</td>
          <td><code>(B, n)</code> 整数</td><td>分词 + 词表</td></tr>
      <tr><td>2</td><td>每个编号去嵌入表里取出一行 <code>d</code> 维向量，整数变成小数</td>
          <td><code>(B, n, d)</code></td><td>Embedding</td></tr>
      <tr><td>3</td><td>给每个位置加一个只和位置有关的向量，否则模型分不清「猫追老鼠」和「老鼠追猫」</td>
          <td>不变 <code>(B, n, d)</code></td><td>位置编码</td></tr>
      <tr><td>4</td><td>过 N 层编码器。每层两步：先让 n 个位置<b>互相看一眼</b>（自注意力），再对每个位置<b>各自</b>做一次小网络（FFN）</td>
          <td>不变 <code>(B, n, d)</code></td><td>编码器 × N</td></tr>
      <tr><td>5</td><td>过 N 层解码器，每层三步：看自己已经生成的部分（掩码自注意力）→ 去编码器输出里查（交叉注意力）→ FFN；
          最后接一个线性层 + softmax，得到每个位置上「下一个词是词表里每个词」的概率</td>
          <td><code>(B, m)</code> → <code>(B, m, V)</code></td><td>解码器 × N + 输出层</td></tr>
    </tbody>
  </table>

  <p>上面这段流程里最容易被术语挡住的是最后一句「只有两处做了跨位置的信息交换」。它的白话版是：</p>
  <ul>
    <li>序列里每个位置本来各算各的。位置 3 算出来的向量，正常情况下和位置 5 的内容毫无关系。</li>
    <li><b>自注意力</b>是第一个例外：它让同一句话里的位置互相看，位置 3 的结果会掺进位置 5 的信息。</li>
    <li><b>交叉注意力</b>是第二个例外：它让解码器的位置去看编码器的输出，也就是「输出第 3 个词时，回头查源句子的哪几个词」。</li>
    <li>除此之外的部件——FFN、LayerNorm、残差相加、最后的线性层——<b>都是逐位置单独算的</b>：
        把位置 3 的向量单独拿出来，照样能算出结果，不需要知道位置 4 是什么。</li>
  </ul>
  <p>所以「读懂 Transformer」其实可以压缩成两个问题：<b>位置之间怎么交换信息</b>（注意力），
     <b>每个位置自己怎么加工</b>（FFN + 归一化）。剩下的都是围绕这两件事的工程细节。</p>
  <FIGURE_OVERVIEW>
  <p>这张图里，真正需要你记住的只有三条线：编码器内部是<b>自注意力 → FFN</b>；解码器多一条<b>交叉注意力</b>，
     它的 Q 来自解码器自己、K/V 来自编码器；解码器的自注意力被<b>掩码</b>遮掉右侧，因为训练时不能看未来。</p>

  <h2 class="sec">跑通之后长什么样</h2>
  <FIGURE_LOSS>
  <p>这条曲线值得看两遍。前 200 步 loss 卡在 1.4 附近几乎不动，很多人在这里就放弃了；
     实际上模型在学「什么时候开始反转」，交叉注意力一旦找到源序列和目标序列的对齐关系，loss 会陡然下降。
     如果这条曲线一直平着，几乎可以断定是掩码写反或者交叉注意力接错了。</p>
  <p>中间 200–300 步那几次尖峰会吓人，那是学习率 3e-3 偏大导致的抖动，Adam 自己会把它拉回来；
     这不是 bug，也不是「训练失败」的信号。判断训练是否正常，看的是<b>趋势</b>和<b>末段均值</b>，不是某一步的尖峰。</p>

  <div class="tip">
    <b>读法建议</b>：每章开头的「结论先行」是压缩过的，第一遍读不懂很正常，先往下看推导；
    读完再回头，会发现那三句话就是全章。每章末尾的「本篇的可执行部分」给出对应的命令。<br>
    只想先知道各家模型差在哪，可以直接跳到第 07 章，那一章不依赖前面任何一章。
  </div>
</section>
"""


CSS = """
:root { --ink:#1f2933; --mut:#6b7785; --line:#e3e8ee; --acc:#2f6df6; }
* { box-sizing:border-box; }
body { margin:0; background:#fbfcfd; color:var(--ink);
  font-family:MiSans,"Microsoft YaHei",system-ui,-apple-system,sans-serif;
  font-size:15.5px; line-height:1.78; -webkit-font-smoothing:antialiased; }
.shell { display:flex; align-items:flex-start; }
aside { width:266px; flex:0 0 266px; position:sticky; top:0; height:100vh; overflow-y:auto;
  border-right:1px solid var(--line); background:#fff; padding:26px 18px 60px; }
aside .brand { font-size:13px; letter-spacing:.08em; color:var(--mut); text-transform:uppercase; }
aside .brand b { display:block; font-size:17px; color:var(--ink); letter-spacing:0; margin-top:4px; }
aside a { display:block; color:var(--mut); text-decoration:none; font-size:13.5px;
  padding:3px 8px; border-radius:5px; border-left:2px solid transparent; }
aside a:hover { color:var(--acc); background:#f3f7ff; }
aside a.lv1 { color:var(--ink); font-weight:600; margin-top:14px; font-size:14px; }
aside a.lv2 { padding-left:16px; font-size:12.8px; line-height:1.5; }
main { flex:1; min-width:0; max-width:900px; padding:36px 44px 140px; }
h1 { font-size:30px; line-height:1.35; margin:64px 0 8px; letter-spacing:-.01em; }
h1.doctitle { font-size:36px; margin:10px 0 14px; }
h1:first-child { margin-top:0; }
h2 { font-size:21px; margin:38px 0 10px; padding-top:6px; letter-spacing:-.005em; }
h3 { font-size:16.5px; margin:26px 0 8px; color:#2c3a47; }
h2.lead { background:#f1f6ff; border:1px solid #d8e4fb; border-radius:9px;
  padding:8px 14px; font-size:17px; margin-top:30px; }
h2.sec { border-top:1px solid var(--line); padding-top:26px; }
p { margin:11px 0; }
b, strong { font-weight:600; }
a { color:var(--acc); text-decoration:none; border-bottom:1px solid #c9dbfb; }
code { background:#eff2f6; border-radius:4px; padding:1px 5px; font-size:13.2px;
  font-family:"Cascadia Mono",Consolas,"SF Mono",monospace; }
pre { background:#f6f8fa; border:1px solid var(--line); border-radius:8px;
  padding:13px 15px; overflow-x:auto; margin:14px 0; }
pre code { background:none; padding:0; font-size:12.6px; line-height:1.62; }
ul, ol { margin:11px 0; padding-left:24px; }
li { margin:5px 0; }
hr { border:none; border-top:1px solid var(--line); margin:34px 0; }
blockquote { margin:16px 0; padding:10px 16px; border-left:3px solid #c9dbfb;
  background:#f7faff; color:#3d4b59; }
blockquote p { margin:4px 0; }
.tw { overflow-x:auto; margin:16px 0; }
table { border-collapse:collapse; width:100%; font-size:13.6px; }
th, td { border:1px solid var(--line); padding:7px 10px; text-align:left; vertical-align:top; }
table.order th { background:#f6f8fb; font-weight:600; white-space:nowrap; }
table.order td:first-child { text-align:center; color:var(--acc); font-weight:600; width:40px; }
table.order td:nth-child(3) { white-space:nowrap; color:var(--mut); }
table.flow th { background:#f6f8fb; font-weight:600; white-space:nowrap; }
table.flow td:first-child { text-align:center; color:var(--acc); font-weight:600; width:34px; }
table.flow td:nth-child(3) { white-space:nowrap; }
table.flow td:nth-child(4) { white-space:nowrap; color:var(--mut); }
td:first-child { white-space:nowrap; }
th { background:#f4f7fa; font-weight:600; }
tbody tr:nth-child(even) { background:#fbfcfd; }
figure { margin:22px 0 26px; }
figure svg { display:block; background:#fff; border:1px solid var(--line); border-radius:10px; }
figcaption { font-size:12.8px; color:var(--mut); line-height:1.65; margin-top:9px; padding-left:2px; }
.kicker { font-size:12.5px; letter-spacing:.12em; color:var(--acc); font-weight:600; }
.lead-p { font-size:16.5px; color:#3a4753; }
.startbox { background:#f2f8f4; border:1px solid #cfe8db; border-radius:11px;
  padding:16px 18px 6px; margin:24px 0; }
.startbox .sb-title { font-size:15px; font-weight:600; color:#0d6b4f; margin-bottom:4px; }
.startbox pre { background:#fff; margin:10px 0 12px; }
.paths { display:flex; gap:14px; margin:22px 0 8px; flex-wrap:wrap; }
.path { flex:1 1 240px; border:1px solid var(--line); border-radius:10px; padding:13px 15px; background:#fff; }
.path .p-h { font-weight:600; font-size:14.5px; margin-bottom:6px; }
.path .p-h span { float:right; font-weight:400; font-size:12px; color:var(--acc);
  background:#f1f6ff; padding:1px 8px; border-radius:20px; }
.path p { font-size:13.6px; color:#44515e; margin:0; }
.tip { background:#fffaf0; border:1px solid #f0e0c2; border-radius:10px;
  padding:12px 16px; margin:22px 0; font-size:14px; color:#5b4a2c; }
.hero h2.sec:first-of-type { margin-top:40px; }
@media (max-width: 900px) {
  aside { display:none; }
  main { padding:24px 20px 100px; }
  h1.doctitle { font-size:28px; }
  .paths { flex-direction:column; }
}
"""


def main():
    figs = {
        ("00", "4. 第四步：Softmax，逐行归一化"): fig_hand(),
        ("01", "4. 反向传播逐项对照"): fig_chain(),
        ("01", "实测"): fig_scale(),
        ("02", "1. 完整维度账本"): fig_head(),
        ("03", "2. 正弦编码的定义"): fig_pe(),
        ("08", "3. 整体架构"): fig_overview(),
        ("04", "3. Pre-LN 与 Post-LN"): fig_ln(),
        ("04", "实测：残差流方差"): fig_var(),
        ("05", "2. 三种掩码"): fig_mask(),
        ("07", "2. 时间线：三代人的三个问题"): fig_eras(),
        ("09", "1. 三个问题，一条主线"): fig_seq(),
    }

    toc = []
    chapters = []
    for idx, (num, title) in enumerate(DOCS, 1):
        path = os.path.join(ROOT, "docs", "%s-%s.md" % (num, title))
        md = open(path, encoding="utf-8").read()
        body = parse(md, num, figs, toc)
        chapters.append("<article class='chapter' id='ch%s'>%s</article>" % (num, body))

    nav = ["<div class='brand'>Transformer 通读<b>九篇 + 一套实现</b></div>",
           "<a class='lv1' href='#start'>从这里开始</a>",
           "<a class='lv1' href='#order'>学习顺序</a>"]
    cur = None
    for lvl, t, hid in toc:
        if lvl == 1:
            nav.append("<a class='lv1' href='#%s'>%s</a>" % (hid, html.escape(t)))
        else:
            nav.append("<a class='lv2' href='#%s'>%s</a>" % (hid, html.escape(t)))

    start = START_HTML.replace("<FIGURE_OVERVIEW>", fig_overview()).replace(
        "<FIGURE_LOSS>", fig_loss()).replace(
        '<section class="hero">', '<section class="hero" id="start">')

    doc = ("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
           "<meta name='viewport' content='width=device-width,initial-scale=1'>"
           "<title>Transformer 结构通读</title><style>" + CSS + "</style></head><body>"
           "<div class='shell'><aside>" + "".join(nav) + "</aside><main>"
           + start + "".join(chapters) +
           "</main></div></body></html>")

    out = os.path.join(ROOT, "book.html")
    open(out, "w", encoding="utf-8").write(doc)
    print("written:", out, "%.1f KB" % (os.path.getsize(out) / 1024))
    print("chapters:", len(chapters), " toc:", len(toc), " figures:", len(figs))


if __name__ == "__main__":
    main()
