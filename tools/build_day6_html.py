"""生成 docs/day6.html：样式和脚本取自 docs/day1.html，正文是 tools/day6_body.html，
图（SVG）在本文件里画，训练输出取自 tools/day6_train_output.txt。

用法（在仓库根目录）：
    python train_day6.py --impl solutions.day6_solution > tools/day6_train_output.txt   # 训练输出变了才需要
    python tools/build_day6_html.py
"""
import html
import math
import re
from pathlib import Path

repo = str(Path(__file__).resolve().parent.parent)
body_path, out_txt = f"{repo}/tools/day6_body.html", f"{repo}/tools/day6_train_output.txt"
d1 = open(f"{repo}/docs/day1.html", encoding="utf-8").read()
head = d1[: d1.index("</style>")]
script = d1[d1.index("<script>"):]
head = re.sub(r"<title>.*?</title>", "<title>Day 6：组装与训练 · mini-transformer</title>", head)
head = head.replace("h2{break-after:avoid} pre,table,.pipe,.todo{break-inside:avoid}",
                    "h2{break-after:avoid} pre,table,.pipe,.todo,.fig,.mxrow{break-inside:avoid}")
EXTRA = """
/* ---- Day 6 additions ---- */
:root{--s1:#257de0;--s2:#f47230;--s3:#00b894}
@media (prefers-color-scheme: dark){:root{--s1:#338ced;--s2:#e76624;--s3:#00a888}}
.cap{font-size:13px;color:var(--faint);margin-top:4px}
.fig{margin:14px 0 4px;text-align:center}
.fig svg{max-width:100%;height:auto}
.timeline .s1{flex:16} .timeline .s2{flex:16} .timeline .s3{flex:3} .timeline .s4{flex:10}
svg .bx{fill:var(--panel);stroke:var(--border);stroke-width:1.5}
svg .bxn{fill:var(--accent-soft);stroke:var(--accent);stroke-width:1.5}
svg .bxw{fill:var(--warn-bg);stroke:var(--warn-bd);stroke-width:1.8}
svg .res{stroke:var(--faint);stroke-width:5;fill:none;stroke-linecap:round}
svg .ln{stroke:var(--muted);stroke-width:1.5;fill:none}
svg .ah{fill:var(--muted)}
svg .add{fill:var(--panel);stroke:var(--muted);stroke-width:1.5}
svg .axis{stroke:var(--border);stroke-width:1}
svg .grid{stroke:var(--border);stroke-width:1;stroke-dasharray:3 3}
svg .ref{stroke:var(--faint);stroke-width:1.3;stroke-dasharray:5 4;fill:none}
svg .tx{fill:var(--fg);font:13px "SF Mono",Menlo,Consolas,monospace}
svg .tm{fill:var(--faint);font:11px "SF Mono",Menlo,Consolas,monospace}
svg .tc{fill:var(--fg);font:13px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcb{fill:var(--fg);font:600 14px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcm{fill:var(--muted);font:12px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .l1{stroke:var(--s1);stroke-width:2;fill:none} svg .d1{fill:var(--s1);stroke:var(--panel);stroke-width:2}
svg .l2{stroke:var(--s2);stroke-width:2;fill:none} svg .d2{fill:var(--s2);stroke:var(--panel);stroke-width:2}
svg .l3{stroke:var(--s3);stroke-width:2;fill:none} svg .d3{fill:var(--s3);stroke:var(--panel);stroke-width:2}
svg .k1{fill:var(--s1)} svg .k2{fill:var(--s2)} svg .k3{fill:var(--s3)}
svg circle.d1:hover,svg circle.d2:hover,svg circle.d3:hover{r:6}
.mxrow{display:flex;flex-wrap:wrap;align-items:center;gap:10px 14px;margin:12px 0 16px}
.mxt{font-size:14px;color:var(--muted);flex-basis:100%;margin-bottom:-4px}
.mxi{display:flex;flex-direction:column;align-items:center;gap:6px}
.mxw{display:flex;align-items:center;gap:4px}
.mxl{font-size:13px;color:var(--muted);text-align:center;max-width:300px}
.mxop{font-size:15px;color:var(--muted)}
.mxb{position:relative;display:inline-block;padding:2px 6px}
.mxb::before,.mxb::after{content:"";position:absolute;top:0;bottom:0;width:6px;border:1.5px solid var(--fg)}
.mxb::before{left:0;border-right:0} .mxb::after{right:0;border-left:0}
table.mx{width:auto;margin:0;background:none;border:0;border-radius:0;overflow:visible;font:13px/1.6 "SF Mono",Menlo,Consolas,monospace;font-variant-numeric:tabular-nums}
table.mx td{padding:0 7px;border:0;text-align:right;white-space:nowrap;background:none;vertical-align:middle}
table.mx td.h{color:var(--accent);font-weight:700}
table.mxs td{color:var(--muted);padding:0 2px} table.mxs.l td{text-align:right} table.mxs.r td{text-align:left}
"""

esc = lambda t: html.escape(t, quote=False)


def sized(svg):
    """按 viewBox 的宽度给 SVG 一个固定宽度：宽屏上不会被放大，窄屏上仍按 max-width:100% 缩小。"""
    vbw = re.search(r'viewBox="0 0 (\d+) \d+"', svg).group(1)
    return svg.replace("<svg ", f'<svg width="{vbw}" ', 1)


def marker(mid, cls):
    return (f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path class="{cls}" d="M0,0 L10,5 L0,10 z"/></marker>')


# ---------------------------------------------------------------- 矩阵（1.1 节）
def fnum(v, nd=2, fixed=False):
    if isinstance(v, str):
        return v
    t = f"{v:.{nd}f}"
    if "." in t and not fixed:
        t = t.rstrip("0").rstrip(".")
    return "0" if t == "-0" else t.replace("-", "−")


def mx(rows, nd=2, lab="", hl=(), rlab=None, ann=None, fixed=False):
    """带方括号的矩阵；hl 是要标出来的 (行, 列)。"""
    def cell(i, j, v):
        t = fnum(v, nd, fixed)
        return f'<td class="h">{t}</td>' if (i, j) in hl else f"<td>{t}</td>"
    body = "".join("<tr>" + "".join(cell(i, j, v) for j, v in enumerate(r)) + "</tr>" for i, r in enumerate(rows))
    side = lambda labs, c: f'<table class="mx mxs {c}">' + "".join(f"<tr><td>{t or '&nbsp;'}</td></tr>" for t in labs) + "</table>"
    w = (side(rlab, "l") if rlab else "") + f'<span class="mxb"><table class="mx">{body}</table></span>' + (side(ann, "r") if ann else "")
    return f'<div class="mxi"><div class="mxw">{w}</div>' + (f'<div class="mxl">{lab}</div>' if lab else "") + "</div>"


def mxrow(*parts, title=""):
    out = f'<div class="mxt">{title}</div>' if title else ""
    for p_ in parts:
        out += p_ if p_.startswith("<div") else f'<div class="mxop">{p_}</div>'
    return f'<div class="mxrow">{out}</div>'


Z = [[0, 2, 1], [2, 1, 0], [1, 0, 0]]
ANS = [1, 0, 2]
PICK = {(i, a) for i, a in enumerate(ANS)}
M = [max(r) for r in Z]
ZM = [[z - m for z in r] for r, m in zip(Z, M)]
E = [[math.exp(v) for v in r] for r in ZM]
SUMS = [sum(r) for r in E]
LSE = [m + math.log(s) for m, s in zip(M, SUMS)]
PICKED = [Z[i][a] for i, a in enumerate(ANS)]
LOSS = [l - p for l, p in zip(LSE, PICKED)]
assert abs(sum(LOSS) / 3 - 0.789) < 5e-4


def mx_ce1():
    return mxrow(mx(Z, lab="logits Z：3 × 3，三列依次是 空格、o、y", hl=PICK,
                    rlab=['看到 "t"', '看到 "to"', '看到 "to "'],
                    ann=["答案 o（第 1 列）", "答案 空格（第 0 列）", "答案 y（第 2 列）"]),
                 title="第 1 步：logits Z（N × V = 3 × 3）和正确答案（标蓝的是答案那一格）")


def mx_ce2():
    return mxrow(mx([[m] for m in M], lab="m：每行最大"), mx(ZM, lab="Z − m：每行减掉自己的 m"), "e 的次方 →",
                 mx(E, nd=3, fixed=True, lab="e^(Z − m)"), "每行加起来 →", mx([[s] for s in SUMS], nd=3, fixed=True),
                 title="第 2 步：每行减掉最大值，再取 e 的次方、加起来")


def mx_ce3():
    return mxrow(mx([[v] for v in LSE], nd=3, fixed=True, lab="lse = m + ln(每行加起来)"), "−",
                 mx([[v] for v in PICKED], lab="picked：答案那一格"), "=",
                 mx([[v] for v in LOSS], nd=3, fixed=True, lab="每个位置的 loss"), "求平均 →",
                 mx([[sum(LOSS) / 3]], nd=3, fixed=True, lab="loss"),
                 title="第 3 步：lse − picked，再求平均")


# ---------------------------------------------------------------- 图 1：三种放法
def norm_svg():
    W, RH = 720, 92
    s = f'<defs>{marker("an6", "ah")}</defs>'

    def box(x0, x1, cy, text, cls):
        return (f'<rect class="{cls}" x="{x0}" y="{cy - 14}" width="{x1 - x0}" height="28" rx="6"/>'
                f'<text class="tc" x="{(x0 + x1) / 2}" y="{cy + 5}" text-anchor="middle">{text}</text>')

    def add(x, cy):
        return (f'<circle class="add" cx="{x}" cy="{cy}" r="11"/>'
                f'<text class="tcb" x="{x}" y="{cy + 5}" text-anchor="middle">+</text>')

    rows = [("Pre-Norm", [("Norm", "bxn"), ("F", "bx")], None, "x + F(Norm(x))", "残差流一路直通"),
            ("Post-Norm", [("F", "bx")], "Norm", "Norm(x + F(x))", "残差流每一半都要过 Norm"),
            ("OLMo 2", [("F", "bx"), ("Norm", "bxn")], None, "x + Norm(F(x))", "残差流一路直通")]
    for r, (name, branch, main_norm, formula, note) in enumerate(rows):
        cy = 34 + r * RH
        by = cy + 32
        s += f'<text class="tcb" x="8" y="{cy + 5}">{name}</text>'
        s += f'<text class="tx" x="104" y="{cy + 5}">x</text>'
        end = 520
        s += f'<path class="res" d="M120,{cy} L{end - 6},{cy}"/>'
        s += f'<path class="ln" d="M{end - 8},{cy} L{end},{cy}" marker-end="url(#an6)"/>'
        # 分支：从 x=150 拐下去，经过各个方框，再拐上来到加号
        x = 190
        boxes = []
        for text, cls in branch:
            w = 58 if text == "Norm" else 44
            boxes.append((x, x + w, text, cls))
            x += w + 30
        addx = 400 if main_norm is None else 300
        s += f'<path class="ln" d="M150,{cy} L150,{by} L{boxes[0][0]},{by}" marker-end="url(#an6)"/>'
        for k, (x0, x1, text, cls) in enumerate(boxes):
            s += box(x0, x1, by, text, cls)
            if k + 1 < len(boxes):
                s += f'<path class="ln" d="M{x1},{by} L{boxes[k + 1][0]},{by}" marker-end="url(#an6)"/>'
        s += f'<path class="ln" d="M{boxes[-1][1]},{by} L{addx},{by} L{addx},{cy + 11}" marker-end="url(#an6)"/>'
        s += add(addx, cy)
        if main_norm:
            s += box(370, 440, cy, main_norm, "bxw")
        s += f'<text class="tx" x="540" y="{cy - 2}">{formula}</text>'
        s += f'<text class="tcm" x="540" y="{cy + 17}">{note}</text>'
    H = 34 + 2 * RH + 56
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="三种归一化放法的数据流">{s}</svg>'


# ---------------------------------------------------------------- 图 2：学习率曲线
def lr(step, max_lr=1e-3, warmup=100, total=1000, min_lr=1e-4):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    prog = (step - warmup) / (total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * prog))


def lr_svg():
    W, H, L, R, T, B = 600, 250, 70, 20, 16, 44
    X = lambda st: L + st / 1000 * (W - L - R)
    Y = lambda v: T + (1 - v / 1.1e-3) * (H - T - B)
    s = ""
    for v, lab in [(0, "0"), (2.5e-4, "2.5e-4"), (5e-4, "5e-4"), (7.5e-4, "7.5e-4"), (1e-3, "1e-3")]:
        s += f'<line class="grid" x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}"/>'
        s += f'<text class="tm" x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{lab}</text>'
    s += f'<line class="axis" x1="{L}" y1="{Y(0):.1f}" x2="{W - R}" y2="{Y(0):.1f}"/>'
    for st in [0, 100, 250, 500, 750, 1000]:
        s += f'<text class="tm" x="{X(st):.1f}" y="{H - B + 16}" text-anchor="middle">{st}</text>'
    s += f'<text class="tcm" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">第几步 s</text>'
    s += f'<line class="ref" x1="{X(100):.1f}" y1="{T}" x2="{X(100):.1f}" y2="{Y(0):.1f}"/>'
    s += f'<text class="tcm" x="{X(100) + 6:.1f}" y="{T + 12}">warmup = 100：预热结束</text>'
    s += f'<line class="ref" x1="{L}" y1="{Y(1e-4):.1f}" x2="{W - R}" y2="{Y(1e-4):.1f}"/>'
    s += f'<text class="tcm" x="{X(140):.1f}" y="{Y(1e-4) - 6:.1f}">min_lr = 1e-4</text>'
    d = "M" + " L".join(f"{X(st):.1f},{Y(lr(st)):.1f}" for st in range(0, 1001, 5))
    s += f'<path class="l1" d="{d}"/>'
    for st in [0, 49, 99, 325, 550, 775, 999]:
        s += (f'<circle class="d1" cx="{X(st):.1f}" cy="{Y(lr(st)):.1f}" r="4.5">'
              f'<title>第 {st} 步：{lr(st):.3g}</title></circle>')
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="学习率曲线：预热 100 步，再余弦衰减到 1e-4">{s}</svg>'


# ---------------------------------------------------------------- 训练输出
out = open(out_txt, encoding="utf-8").read()


def section(start, end):
    i = out.index(start)
    j = out.index(end, i) if end else len(out)
    return out[i:j].strip("\n")


hand = section("0. 手算的例子", "\n\n1. 先背")
mem = section("1. 先背", "\n\n2. 叠 8 层")
norm = section("2. 叠 8 层", "\n\n3. 正式训练")
big = section("3. 正式训练", "\n\n总用时")

RMS = []
for line in norm.splitlines():
    m_ = re.match(r"^   (Embedding|第 \d 层)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$", line)
    if m_:
        RMS.append((m_.group(1), [float(m_.group(k)) for k in (2, 3, 4)]))
assert len(RMS) == 9, RMS
CURVE = [(int(a), None if b == "—" else float(b), float(c))
         for a, b, c in re.findall(r"\n   (\d+)\s+\S+\s+(\S+)\s+(\d\.\d+)\s+\S+\s+\d+s", big)]
assert len(CURVE) == 9, CURVE


# ---------------------------------------------------------------- 图 3：每层残差流的 RMS
def rms_svg():
    W, H, L, R, T, B = 640, 300, 56, 150, 40, 40
    lo, hi = math.log10(0.05), math.log10(150)
    X = lambda i: L + i / 8 * (W - L - R)
    Y = lambda v: T + (hi - math.log10(v)) / (hi - lo) * (H - T - B)
    s = ""
    for v in [0.1, 1, 10, 100]:
        s += f'<line class="grid" x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}"/>'
        s += f'<text class="tm" x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:g}</text>'
    for i, (name, _) in enumerate(RMS):
        lab = "Emb" if name == "Embedding" else name.replace("第 ", "").replace(" 层", "")
        s += f'<text class="tm" x="{X(i):.1f}" y="{H - B + 16}" text-anchor="middle">{lab}</text>'
    s += f'<text class="tcm" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">第几层的出口（Emb = Embedding 之后）</text>'
    names = ["Pre-Norm", "Post-Norm", "OLMo 2"]
    # 图例
    lx = L
    for k, nm in enumerate(names):
        s += f'<rect class="k{k + 1}" x="{lx}" y="10" width="14" height="4" rx="2"/>'
        s += f'<text class="tc" x="{lx + 20}" y="16">{nm}</text>'
        lx += 110
    for k, nm in enumerate(names):
        pts = [(X(i), Y(v[k])) for i, (_, v) in enumerate(RMS)]
        s += f'<path class="l{k + 1}" d="M' + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>'
        for (x, y), (lay, v) in zip(pts, RMS):
            s += f'<circle class="d{k + 1}" cx="{x:.1f}" cy="{y:.1f}" r="4.5"><title>{nm}，{lay}：{v[k]:.2f}</title></circle>'
        last = RMS[-1][1][k]
        s += f'<text class="tc" x="{W - R + 12}" y="{pts[-1][1] + 4:.1f}">{nm}：{last:g}</text>'
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="学习率 1e-2 训练 500 步后，三种放法每层出口的残差流 RMS">{s}</svg>'


# ---------------------------------------------------------------- 图 4：正式训练的 loss 曲线
def curve_svg():
    W, H, L, R, T, B = 640, 280, 56, 130, 40, 40
    lo, hi = 1.1, 2.3
    X = lambda st: L + (st - 250) / 1750 * (W - L - R)
    Y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    s = ""
    for v in [1.2, 1.4, 1.6, 1.8, 2.0, 2.2]:
        s += f'<line class="grid" x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}"/>'
        s += f'<text class="tm" x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>'
    for st in [250, 500, 1000, 1500, 2000]:
        s += f'<text class="tm" x="{X(st):.1f}" y="{H - B + 16}" text-anchor="middle">{st}</text>'
    s += f'<text class="tcm" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">第几步（从第 250 步画起）</text>'
    s += f'<line class="ref" x1="{L}" y1="{Y(1.824):.1f}" x2="{W - R}" y2="{Y(1.824):.1f}"/>'
    s += f'<text class="tcm" x="{W - R - 4}" y="{Y(1.824) - 6:.1f}" text-anchor="end">Day 5 的 1 层模型：1.82</text>'
    names = [("训练 loss", 1), ("验证 loss", 2)]
    lx = L
    for nm, k in names:
        s += f'<rect class="k{k}" x="{lx}" y="10" width="14" height="4" rx="2"/><text class="tc" x="{lx + 20}" y="16">{nm}</text>'
        lx += 110
    pts_tr = [(X(st), Y(tr), st, tr) for st, tr, _ in CURVE if tr is not None]
    pts_va = [(X(st), Y(va), st, va) for st, tr, va in CURVE if st >= 250]
    for pts, (nm, k) in zip([pts_tr, pts_va], names):
        s += f'<path class="l{k}" d="M' + " L".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts) + '"/>'
        for x, y, st, v in pts:
            s += f'<circle class="d{k}" cx="{x:.1f}" cy="{y:.1f}" r="4.5"><title>{nm}，第 {st} 步：{v:.3f}</title></circle>'
        s += f'<text class="tc" x="{W - R + 12}" y="{pts[-1][1] + 4:.1f}">{nm}：{pts[-1][3]:.3f}</text>'
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="正式训练的训练 loss 和验证 loss">{s}</svg>'


body = open(body_path, encoding="utf-8").read()
rep = {"{{MX_CE1}}": mx_ce1(), "{{MX_CE2}}": mx_ce2(), "{{MX_CE3}}": mx_ce3(),
       "{{NORM_SVG}}": sized(norm_svg()), "{{LR_SVG}}": sized(lr_svg()),
       "{{RMS_SVG}}": sized(rms_svg()), "{{CURVE_SVG}}": sized(curve_svg()),
       "{{OUT_HAND}}": esc(hand), "{{OUT_MEM}}": esc(mem), "{{OUT_NORM}}": esc(norm), "{{OUT_BIG}}": esc(big)}
for k, v in rep.items():
    assert k in body, k
    body = body.replace(k, v)
assert "{{" not in body, re.findall(r"\{\{[A-Z0-9_]+\}\}", body)
doc = head + EXTRA + "</style>\n</head>\n<body>\n\n" + body + "\n" + script
open(f"{repo}/docs/day6.html", "w", encoding="utf-8").write(doc)
print("wrote", len(doc), "bytes")
