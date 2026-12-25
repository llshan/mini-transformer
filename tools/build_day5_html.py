"""生成 docs/day5.html：样式和脚本取自 docs/day1.html，正文是 tools/day5_body.html，
图（SVG）在本文件里画，训练输出取自 tools/day5_train_output.txt。

用法（在仓库根目录）：
    python train_day5.py --impl solutions.day5_solution > tools/day5_train_output.txt   # 训练输出变了才需要
    python tools/build_day5_html.py
"""
import html
import math
import re
from pathlib import Path

repo = str(Path(__file__).resolve().parent.parent)
body_path, out_txt = f"{repo}/tools/day5_body.html", f"{repo}/tools/day5_train_output.txt"
d1 = open(f"{repo}/docs/day1.html", encoding="utf-8").read()
head = d1[: d1.index("</style>")]
script = d1[d1.index("<script>"):]
head = re.sub(r"<title>.*?</title>", "<title>Day 5：位置信息 RoPE · mini-transformer</title>", head)
head = head.replace("h2{break-after:avoid} pre,table,.pipe,.todo{break-inside:avoid}",
                    "h2{break-after:avoid} pre,table,.pipe,.todo,.ladder,.fig{break-inside:avoid}")
EXTRA = """
/* ---- Day 5 additions ---- */
.cap{font-size:13px;color:var(--faint);margin-top:4px}
.ladder{margin:12px 0 2px;background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:10px 14px}
.lrow{display:grid;grid-template-columns:150px 1fr 56px;gap:10px;align-items:center;padding:3px 0;font-size:14px}
.lrow .p{text-align:right;font-variant-numeric:tabular-nums;font-family:"SF Mono",Menlo,Consolas,monospace;font-size:13px}
.lbar{height:16px;border-radius:4px;background:var(--accent)}
.lbar.bad{background:var(--warn-bd)} .lbar.floor{background:var(--faint)}
.lrow.ceil{border-top:1px dashed var(--border);margin-top:4px;padding-top:7px;color:var(--muted)}
.fig{margin:14px 0;text-align:center}
.fig svg{max-width:100%;height:auto}
svg .bx{fill:var(--panel);stroke:var(--border);stroke-width:1.5}
svg .ln{stroke:var(--muted);stroke-width:1.5;fill:none}
svg .ah{fill:var(--muted)}
svg .tx{fill:var(--fg);font:13px "SF Mono",Menlo,Consolas,monospace}
svg .tm{fill:var(--faint);font:11px "SF Mono",Menlo,Consolas,monospace}
svg .axis{stroke:var(--border);stroke-width:1}
svg .grid{stroke:var(--border);stroke-width:1;stroke-dasharray:3 3}
svg .tc{fill:var(--fg);font:13px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcb{fill:var(--fg);font:600 14px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcm{fill:var(--muted);font:12px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .vq{stroke:var(--c2);stroke-width:2.5;fill:none} svg .aq{fill:var(--c2)} svg .tq{fill:var(--c2);font:600 13px -apple-system,BlinkMacSystemFont,sans-serif}
svg .vk{stroke:var(--c3);stroke-width:2.5;fill:none} svg .ak{fill:var(--c3)} svg .tk{fill:var(--c3);font:600 13px -apple-system,BlinkMacSystemFont,sans-serif}
svg .arc{stroke:var(--c4);stroke-width:2;fill:none} svg .tarc{fill:var(--c4);font:600 13px -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}
svg .dial{fill:var(--panel);stroke:var(--border);stroke-width:1.2}
svg .hand{stroke:var(--accent);stroke-width:2.2;stroke-linecap:round}
svg .heat{fill:var(--accent)}
svg .sbar{fill:var(--accent)} svg .sbarhi{fill:var(--warn-bd)}
svg .ref{stroke:var(--ok);stroke-width:1.5;stroke-dasharray:5 4}
.timeline .s1{flex:18} .timeline .s2{flex:17}
svg .ahd{fill:var(--accent)} svg .ao{fill:var(--muted)}
svg .vo{stroke:var(--muted);stroke-width:2;stroke-dasharray:5 4;fill:none} svg .vr{stroke:var(--accent);stroke-width:2.5;fill:none}
svg .to{fill:var(--muted);font:12px "SF Mono",Menlo,Consolas,monospace} svg .tr{fill:var(--accent);font:600 12px "SF Mono",Menlo,Consolas,monospace}
svg .tick{stroke:var(--border);stroke-width:1.5}
svg .qref{stroke:var(--c2);stroke-width:1.6;stroke-dasharray:3 3} svg .khand{stroke:var(--c3);stroke-width:2.4;stroke-linecap:round}
svg .bar0{fill:var(--accent)} svg .bar1{fill:var(--c3)}
svg .pick{fill:none;stroke:var(--ok);stroke-width:1.5;stroke-dasharray:5 4}
svg .p0{fill:var(--c2);fill-opacity:.16;stroke:var(--c2);stroke-width:1.5} svg .p1{fill:var(--c3);fill-opacity:.18;stroke:var(--c3);stroke-width:1.5}
svg .p2{fill:var(--c4);fill-opacity:.18;stroke:var(--c4);stroke-width:1.5} svg .p3{fill:var(--c1);fill-opacity:.2;stroke:var(--c1);stroke-width:1.5}
svg .ts{fill:var(--fg);font:12px "SF Mono",Menlo,Consolas,monospace}
td.dg0{background:rgba(47,111,235,.18)} td.dg1{background:rgba(86,163,122,.22)} td.dg2{background:rgba(208,139,60,.22)}
td.dg3{background:rgba(108,142,191,.24)} td.dg4{background:rgba(185,104,74,.2)} td.dg5{background:rgba(138,146,156,.24)} .timeline .s3{flex:3} .timeline .s4{flex:7}
details.more>summary{color:var(--accent);font-weight:600}
.mxrow{display:flex;flex-wrap:wrap;align-items:center;gap:10px 14px;margin:12px 0 16px}
.mxt{font-size:14px;color:var(--muted);flex-basis:100%;margin-bottom:-4px}
.mxi{display:flex;flex-direction:column;align-items:center;gap:6px}
.mxw{display:flex;align-items:center;gap:4px}
.mxl{font-size:13px;color:var(--muted);text-align:center;max-width:340px}
.mxop{font-size:17px;color:var(--muted)}
.mxb{position:relative;display:inline-block;padding:2px 6px}
.mxb::before,.mxb::after{content:"";position:absolute;top:0;bottom:0;width:6px;border:1.5px solid var(--fg)}
.mxb::before{left:0;border-right:0} .mxb::after{right:0;border-left:0}
table.mx{width:auto;margin:0;background:none;border:0;border-radius:0;overflow:visible;font:13px/1.6 "SF Mono",Menlo,Consolas,monospace;font-variant-numeric:tabular-nums}
table.mx td{padding:0 7px;border:0;text-align:right;white-space:nowrap;background:none;vertical-align:middle}
table.mx td.m,table.mx td.z{color:var(--faint)} table.mx td.m{text-align:center}
table.mx td.h{color:var(--accent);font-weight:700}
table.mxs td{color:var(--muted);padding:0 2px} table.mxs.l td{text-align:right} table.mxs.r td{text-align:left}
"""


def marker(mid, cls):
    return (f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path class="{cls}" d="M0,0 L10,5 L0,10 z"/></marker>')


def pt(cx, cy, r, deg):
    a = math.radians(deg)
    return cx + r * math.cos(a), cy - r * math.sin(a)


# ---------- 旋转：两个都往后挪，夹角不变 ----------
TH = 30  # 和白板上的手算一样，每个位置转 30°


def anchor(deg):
    """标签放在箭头外侧：箭头朝左就右对齐，朝右就左对齐。"""
    c = math.cos(math.radians(deg))
    return "end" if c < -0.2 else "start" if c > 0.2 else "middle"


def frame(cx, cy, title):
    s = f'<text class="tcb" x="{cx}" y="22" text-anchor="middle">{title}</text>'
    s += f'<line class="axis" x1="{cx - 110}" y1="{cy}" x2="{cx + 110}" y2="{cy}"/><line class="axis" x1="{cx}" y1="{cy + 30}" x2="{cx}" y2="{cy - 110}"/>'
    return s + f'<circle cx="{cx}" cy="{cy}" r="95" fill="none" class="grid"/>'


def arrow(cx, cy, deg, cls, r=95):
    x, y = pt(cx, cy, r, deg)
    return f'<line class="v{cls}" x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" marker-end="url(#a{cls})"/>'


def label(cx, cy, deg, cls, text, r=110):
    lx, ly = pt(cx, cy, r, deg)
    return f'<text class="t{cls}" x="{lx:.1f}" y="{ly + 4:.1f}" text-anchor="{anchor(deg)}">{text}</text>'


def arc(cx, cy, d1, d2, text, r=42):
    x1, y1 = pt(cx, cy, r, d1)
    x2, y2 = pt(cx, cy, r, d2)
    lx, ly = pt(cx, cy, r + 18, (d1 + d2) / 2)
    return (f'<path class="arc" d="M{x1:.1f},{y1:.1f} A{r},{r} 0 0 0 {x2:.1f},{y2:.1f}"/>'
            f'<text class="tarc" x="{lx:.1f}" y="{ly + 4:.1f}" text-anchor="middle">{text}</text>')


def rot_panel(cx, cy, m, n, title):
    s = frame(cx, cy, title)
    for deg, cls, lab in [(m * TH, "q", f"q 转了 {m * TH}°"), (n * TH, "k", f"k 转了 {n * TH}°")]:
        s += arrow(cx, cy, deg, cls) + label(cx, cy, deg, cls, lab)
    return s + arc(cx, cy, n * TH, m * TH, f"{(m - n) * TH}°")


ROT_SVG = (f'<svg viewBox="0 0 720 290" role="img" aria-label="每个位置转 30°。左：q 在位置 2 转了 60°，k 在位置 1 转了 30°，夹角 30°；'
           f'右：两个都往后挪 2 位，q 转了 120°，k 转了 90°，夹角还是 30°">'
           f'<defs>{marker("aq", "aq")}{marker("ak", "ak")}</defs>'
           f'{rot_panel(180, 175, 2, 1, "q 在位置 2，k 在位置 1")}'
           f'{rot_panel(540, 175, 4, 3, "都往后挪 2 位：q 在 4，k 在 3")}'
           f'<line class="axis" x1="360" y1="10" x2="360" y2="280"/></svg>')


# ---------- "to you"：q 比 k 少转一格，只和紧挨着的 'o' 对齐 ----------
def prev_svg():
    """1.3 节：① 没有位置 ② RoPE、q 不变 ③ RoPE、q 少拨一格。"""
    cy, W = 180, 340
    s = ""
    # ① 没有位置
    cx = W // 2
    s += frame(cx, cy, "① 没有位置：q = (4, 0)")
    s += arrow(cx, cy, 0, "q") + label(cx, cy, 0, "q", "'u' 的 q", r=100)
    s += arrow(cx, cy, 0, "k", r=55)
    s += f'<text class="tk" x="{cx + 28}" y="{cy + 22}" text-anchor="middle">两个 \'o\' 的 k 重合</text>'
    s += f'<text class="tcm" x="{cx}" y="{cy + 50}" text-anchor="middle">夹角都是 0°，打分都是 4</text>'
    # ② 和 ③：RoPE
    for k_, (title, q0, note1, note2) in enumerate([
            ("② RoPE，q 不变：(4, 0)", 0, "q 转完 150°：对准的是自己", "差 30° 得 3.46，差 120° 得 −2"),
            ("③ RoPE，q 少拨一格：(3.46, −2)", -TH, "q 转完 120°：和位置 4 重合", "重合得 4，差 90° 得 0")], 1):
        cx = W * k_ + W // 2
        q_deg = q0 + 5 * TH
        s += frame(cx, cy, title)
        s += arrow(cx, cy, 4 * TH, "k", r=60)
        x, y = pt(cx, cy, 60, 4 * TH)
        s += f'<text class="tk" x="{x + 10:.1f}" y="{y - 10:.1f}" text-anchor="start">k（位置 4）</text>'
        s += arrow(cx, cy, 1 * TH, "k", r=60) + label(cx, cy, 1 * TH, "k", "k（位置 1）", r=70)
        s += arrow(cx, cy, q_deg, "q") + label(cx, cy, q_deg, "q", "'u' 的 q", r=104)
        if q0 == 0:
            s += arc(cx, cy, 4 * TH, q_deg, "30°", r=34)
        else:
            s += arc(cx, cy, 1 * TH, q_deg, "90°", r=30)
        s += (f'<text class="tcm" x="{cx}" y="{cy + 50}" text-anchor="middle">{note1}</text>'
              f'<text class="tcm" x="{cx}" y="{cy + 68}" text-anchor="middle">{note2}</text>')
    s += "".join(f'<line class="axis" x1="{W * i}" y1="10" x2="{W * i}" y2="270"/>' for i in (1, 2))
    return (f'<svg viewBox="0 0 {3 * W} 270" role="img" aria-label="三格：没有位置时两个 o 的 k 重合；加上 RoPE、q 不变，'
            f'q 转到 150°，对准自己；q 少拨一格，转到 120°，和位置 4 的 o 的 k 重合，和位置 1 的差 90°">'
            f'<defs>{marker("aq2", "aq")}{marker("ak2", "ak")}</defs>'
            + s.replace("url(#aq)", "url(#aq2)").replace("url(#ak)", "url(#ak2)") + "</svg>")


# ---------- 一排钟面：位置 n 的指针拨 n 格 ----------
def clock_name(i):
    h = (3 - i) % 12
    return f"{12 if h == 0 else h} 点钟"


def dials_svg():
    s = f'<defs>{marker("ahd", "ahd")}</defs>'
    xs = [60 + i * 100 for i in range(7)]
    cy, r = 100, 34
    for i, cx in enumerate(xs):
        s += f'<text class="tc" x="{cx}" y="40" text-anchor="middle">位置 {i}</text>'
        s += f'<circle class="dial" cx="{cx}" cy="{cy}" r="{r}"/>'
        for h in range(12):
            x1, y1 = pt(cx, cy, r - 4, h * 30)
            x2, y2 = pt(cx, cy, r, h * 30)
            s += f'<line class="tick" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>'
        x, y = pt(cx, cy, r - 7, i * TH)
        s += f'<line class="hand" x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" marker-end="url(#ahd)"/>'
        s += f'<text class="tm" x="{cx}" y="{cy + r + 20}" text-anchor="middle">拨 {i} 格：{i * TH}°</text>'
        s += f'<text class="tcm" x="{cx}" y="{cy + r + 38}" text-anchor="middle">指向 {clock_name(i)}</text>'
    for a_, b_ in [(1, 2), (5, 6)]:
        y = cy + r + 58
        s += (f'<path class="arc" d="M{xs[a_]},{y - 6} L{xs[a_]},{y} L{xs[b_]},{y} L{xs[b_]},{y - 6}"/>'
              f'<text class="tarc" x="{(xs[a_] + xs[b_]) / 2}" y="{y + 18}" text-anchor="middle">差 1 格：夹角 30°</text>')
    return (f'<svg viewBox="0 0 720 250" role="img" aria-label="位置 0 到 6 的指针：每个位置多拨一格，30°。'
            f'位置 1 和 2、位置 5 和 6，夹角都是 30°">{s}</svg>')


# ---------- 手算两次旋转 ----------
def hand_svg():
    s = f'<defs>{marker("ao", "ao")}{marker("ahd2", "ahd")}</defs>'

    def panel(ox, oy, scale, v, deg, title, lab0, lab1, arc_r, left):
        out = f'<text class="tcb" x="{ox + 40}" y="22" text-anchor="middle">{title}</text>'
        out += (f'<line class="axis" x1="{ox - left}" y1="{oy}" x2="{ox + 160}" y2="{oy}"/>'
                f'<line class="axis" x1="{ox}" y1="{oy + 30}" x2="{ox}" y2="{oy - 165}"/>')
        a = math.radians(deg)
        w = (v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a))
        for vec, cls, mk, tcls, lab in [(v, "vo", "ao", "to", lab0), (w, "vr", "ahd2", "tr", lab1)]:
            x, y = ox + vec[0] * scale, oy - vec[1] * scale
            out += f'<line class="{cls}" x1="{ox}" y1="{oy}" x2="{x:.1f}" y2="{y:.1f}" marker-end="url(#{mk})"/>'
            anc = "start" if vec[0] > 0.3 else "end"
            out += f'<text class="{tcls}" x="{x + (8 if anc == "start" else -8):.1f}" y="{y - 6:.1f}" text-anchor="{anc}">{lab}</text>'
        d0 = math.degrees(math.atan2(v[1], v[0]))
        x1, y1 = pt(ox, oy, arc_r, d0)
        x2, y2 = pt(ox, oy, arc_r, d0 + deg)
        lx, ly = pt(ox, oy, arc_r + 18, d0 + deg / 2)
        out += (f'<path class="arc" d="M{x1:.1f},{y1:.1f} A{arc_r},{arc_r} 0 0 0 {x2:.1f},{y2:.1f}"/>'
                f'<text class="tarc" x="{lx:.1f}" y="{ly + 4:.1f}" text-anchor="middle">{deg}°</text>')
        return out

    s += panel(70, 215, 150, (1, 0), 30, "(1, 0) 转 30°", "(1, 0)", "(0.866, 0.5)", 50, 40)
    s += panel(610, 215, 28, (3, 4), 90, "(3, 4) 转 90°", "(3, 4)，长 5", "(−4, 3)，长 5", 40, 150)
    return (f'<svg viewBox="0 0 820 260" role="img" aria-label="左：(1, 0) 逆时针转 30° 得到 (0.866, 0.5)。'
            f'右：(3, 4) 逆时针转 90° 得到 (−4, 3)，长度都是 5">{s}'
            f'<line class="axis" x1="340" y1="10" x2="340" y2="250"/></svg>')


# ---------- 只看位置的头：玩具头和训练出来的头 ----------
def poshead_svg():
    def toy(start):                      # 'u' 在位置 5，每个字的 k = (2, 0)，q 长 4；返回隔 0..3 个字的权重
        sc = [4 * math.cos(math.radians(start + TH * 5 - TH * n)) for n in range(6)]
        e = [math.exp(v) for v in sc]
        return [e[5 - d] / sum(e) for d in range(4)]
    s = ""
    cols = ["自己", "前 1 个", "前 2 个", "前 3 个"]
    y0, H = 210, 150                     # 纵轴 0 到 0.6
    for k, (ox, title, toy_w, real_name, real_w) in enumerate([
            (40, "少拨一格（起点 −30°），对照头 6", toy(-30), "头 6", prof[6][1][:4]),
            (400, "少拨两格（起点 −60°），对照头 4", toy(-60), "头 4", prof[4][1][:4])]):
        s += f'<text class="tcb" x="{ox + 140}" y="22" text-anchor="middle">{title}</text>'
        s += f'<line class="axis" x1="{ox}" y1="{y0}" x2="{ox + 290}" y2="{y0}"/>'
        for j, c in enumerate(cols):
            gx = ox + 20 + j * 70
            for b, (v, cls) in enumerate([(toy_w[j], "bar0"), (real_w[j], "bar1")]):
                h = v / 0.6 * H
                s += f'<rect class="{cls}" x="{gx + b * 31}" y="{y0 - h:.1f}" width="28" height="{h:.1f}" rx="2"/>'
                s += f'<text class="tm" x="{gx + b * 31 + 14}" y="{y0 - h - 5:.1f}" text-anchor="middle">{v:.2f}</text>'
            s += f'<text class="tc" x="{gx + 29}" y="{y0 + 20}" text-anchor="middle">{c}</text>'
    s += ('<rect class="bar0" x="150" y="247" width="14" height="11" rx="2"/>'
          '<text class="tcm" x="170" y="257">白板上的玩具头（每个字的 k 都是 (2, 0)）</text>'
          '<rect class="bar1" x="440" y="247" width="14" height="11" rx="2"/>'
          '<text class="tcm" x="460" y="257">训练出来的头（第四部分实验 2）</text>')
    return (f'<svg viewBox="0 0 720 272" role="img" aria-label="只看位置的头分给自己、前 1 到 3 个字的权重。'
            f'少拨一格：玩具头 {toy(-30)[1]:.2f}，头 6 {prof[6][1][1]:.2f}，峰都在前 1 个；'
            f'少拨两格：玩具头 {toy(-60)[2]:.2f}，头 4 {prof[4][1][2]:.2f}，峰都在前 2 个">{s}</svg>')


# ---------- 快慢两根指针：隔 d 个字时 k 和 q 的夹角 ----------
def strip_svg():
    x0, cw, r = 170, 44, 16
    rows = [("快的一对", "每个位置 30°", 30, 78), ("慢的一对", "每个位置 3°", 3, 150)]
    s = ""
    for d in range(14):
        cx = x0 + d * cw
        s += f'<text class="tc" x="{cx}" y="36" text-anchor="middle">{d}</text>'
    s += f'<text class="tc" x="{x0 - 30}" y="36" text-anchor="end">隔几个字 d</text>'
    tot = [0.0] * 14
    for name, sub, step, cy in rows:
        s += f'<text class="tc" x="{x0 - 30}" y="{cy - 2}" text-anchor="end">{name}</text>'
        s += f'<text class="tm" x="{x0 - 30}" y="{cy + 13}" text-anchor="end">{sub}</text>'
        for d in range(14):
            cx = x0 + d * cw
            rel = -step * (d - 1)                     # k 比 q 少转的角度
            sc = 4 * math.cos(math.radians(rel))
            tot[d] += sc
            qx, qy = pt(cx, cy, r - 2, 90)
            kx, ky = pt(cx, cy, r - 2, 90 + rel)
            s += (f'<circle class="dial" cx="{cx}" cy="{cy}" r="{r}"/>'
                  f'<line class="qref" x1="{cx}" y1="{cy}" x2="{qx:.1f}" y2="{qy:.1f}"/>'
                  f'<line class="khand" x1="{cx}" y1="{cy}" x2="{kx:.1f}" y2="{ky:.1f}"/>'
                  f'<text class="tm" x="{cx}" y="{cy + r + 14}" text-anchor="middle">{sc:.1f}</text>'.replace("-0.0", "0.0"))
    s += f'<text class="tc" x="{x0 - 30}" y="216" text-anchor="end">加起来</text>'
    for d in range(14):
        s += f'<text class="tx" x="{x0 + d * cw}" y="216" text-anchor="middle">{tot[d]:.1f}</text>'.replace("-0.0", "0.0")
    for d in (1, 13):
        s += f'<rect class="pick" x="{x0 + d * cw - 21}" y="20" width="42" height="206" rx="6"/>'
    return (f'<svg viewBox="0 0 800 236" role="img" aria-label="隔 0 到 13 个字时，快的一对和慢的一对各自的打分。'
            f'隔 1 个和隔 13 个：快的一对都是 4，慢的一对是 4 和 3.2，加起来 8 和 7.2">{s}</svg>')


# ---------- 8 个数 = 4 根指针；rotate_half 怎么搬 ----------
def pair_svg():
    cw, ch, gap = 84, 30, 6
    xs = [180 + j * (cw + gap) + (22 if j >= 4 else 0) for j in range(8)]
    sub = "₀₁₂₃₄₅₆₇"
    rows = [("x", 50, [f"x{sub[j]}" for j in range(8)]),
            ("rotate_half(x)", 140, [f"−x{sub[j + 4]}" for j in range(4)] + [f"x{sub[j]}" for j in range(4)]),
            ("cos 表这一行", 190, [f"c{sub[j % 4]}" for j in range(8)]),
            ("sin 表这一行", 230, [f"s{sub[j % 4]}" for j in range(8)]),
            ("结果", 290, ["x₀c₀ − x₄s₀", "…", "…", "…", "x₄c₀ + x₀s₀", "…", "…", "…"])]
    s = f'<defs>{marker("ah5", "ah")}</defs>'
    s += (f'<text class="tcm" x="{(xs[0] + xs[3] + cw) / 2}" y="24" text-anchor="middle">前一半：第 0–3 维</text>'
          f'<text class="tcm" x="{(xs[4] + xs[7] + cw) / 2}" y="24" text-anchor="middle">后一半：第 4–7 维</text>')
    for lab, y, cells in rows:
        s += f'<text class="tc" x="{xs[0] - 14}" y="{y + ch / 2 + 5}" text-anchor="end">{lab}</text>'
        for j, t in enumerate(cells):
            cls = f"p{j % 4}" if t != "…" else "bx"
            s += f'<rect class="{cls}" x="{xs[j]}" y="{y}" width="{cw}" height="{ch}" rx="4"/>'
            s += f'<text class="{"ts" if len(t) > 4 else "tx"}" x="{xs[j] + cw / 2}" y="{y + ch / 2 + 5}" text-anchor="middle">{t}</text>'
    # rotate_half：第 0 对怎么搬
    for a_, b_, lab in [(4, 0, "取负号，搬到前面"), (0, 4, "搬到后面")]:
        x1, x2 = xs[a_] + cw / 2, xs[b_] + cw / 2
        s += f'<line class="ln" x1="{x1}" y1="{50 + ch + 2}" x2="{x2}" y2="{140 - 4}" marker-end="url(#ah5)"/>'
    s += f'<text class="tcm" x="{xs[5]}" y="{50 + ch + 34}">rotate_half：前后两半对调，前一半取负号</text>'
    s += (f'<text class="tcm" x="{xs[0]}" y="345">同一种颜色是同一根指针（同一对）。c₀ = cos(位置 × θ₀)，s₀ = sin(位置 × θ₀)。'
          f'第 0 对的两个坐标：x₀c₀ − x₄s₀ 和 x₄c₀ + x₀s₀，正是旋转公式</text>')
    return (f'<svg viewBox="0 0 950 360" role="img" aria-label="8 个数分成前后两半，第 i 维和第 i + 4 维是一对。'
            f'rotate_half 把前后两半对调、前一半取负号；cos、sin 表左右两半一样；结果的第 0 维是 x0 cos − x4 sin，第 4 维是 x4 cos + x0 sin">{s}</svg>')


# ---------- 4 对数，4 种速度：每个格子是一个钟面，指针指向这一对在这个位置上转到的角度 ----------
def clock_svg():
    pos = [0, 1, 2, 3, 8, 16, 32, 63]
    thetas = [1, 0.1, 0.01, 0.001]
    x0, cw, y0, rh, r = 190, 64, 58, 56, 19
    s = ""
    for j, p in enumerate(pos):
        s += f'<text class="tcm" x="{x0 + j * cw}" y="{y0 - 30}" text-anchor="middle">位置 {p}</text>'
    for i, th in enumerate(thetas):
        cy = y0 + i * rh
        s += f'<text class="tc" x="{x0 - 40}" y="{cy + 5}" text-anchor="end">第 {i} 对</text>'
        s += f'<text class="tm" x="{x0 - 40}" y="{cy + 19}" text-anchor="end">每位 {th:g} 弧度</text>'
        for j, p in enumerate(pos):
            cx = x0 + j * cw
            a = p * th
            hx, hy = cx + (r - 3) * math.cos(a), cy - (r - 3) * math.sin(a)
            s += f'<circle class="dial" cx="{cx}" cy="{cy}" r="{r}"/>'
            s += f'<line class="axis" x1="{cx}" y1="{cy}" x2="{cx + r}" y2="{cy}"/>'
            s += f'<line class="hand" x1="{cx}" y1="{cy}" x2="{hx:.1f}" y2="{hy:.1f}"/>'
    s += (f'<text class="tcm" x="{x0 + 3.5 * cw}" y="{y0 + 4 * rh - 8}" text-anchor="middle">'
          f'指针从 3 点钟方向开始，逆时针转。第 0 对像秒针，第 3 对在 64 个位置以内几乎不动</text>')
    return f'<svg viewBox="0 0 700 280" role="img" aria-label="4 对数在位置 0 到 63 上各自转到的角度：第 0 对每个位置转 1 弧度，转得最快；第 3 对每个位置只转 0.001 弧度">{s}</svg>'


# ---------- 训练输出 ----------
out = open(out_txt, encoding="utf-8").read()
esc = lambda s: html.escape(s, quote=False)


def section(start, end):
    i = out.index(start)
    j = out.index(end, i) if end else len(out)
    return out[i:j].strip("\n")


hand = section("0. 手算的例子", "\n\n1. 主实验")
main = section("1. 主实验", "\n\n2. 每个头看多远")
heads = section("2. 每个头看多远", "\n\n3. 顺序和长度")
order = section("3. 顺序和长度", "\n\n总用时")
final = dict(re.findall(r"([^：，]+?) (\d\.\d+)", next(l for l in out.splitlines() if l.startswith("最终 val loss")).split("：", 1)[1]))
V4, VPOS, V1, V8 = (float(final[k]) for k in ["Day4 无位置", "位置向量", "1 头 RoPE", "8 头 RoPE"])
FLOOR = 2.482
w = lambda v: f"{(v - 1.5) / 1.0 * 100:.1f}"

# 每个头看多远：解析出 9 行 × 6 列
prof = []
for line in heads.splitlines():
    mm = re.match(r"^   (8 头 RoPE：头 \d|1 头 RoPE)\s+((?:\d\.\d\d\s*){6})$", line)
    if mm:
        prof.append((mm.group(1), [float(t) for t in mm.group(2).split()]))
assert len(prof) == 9, prof


def dist_svg():
    cols = ["自己", "前 1 个", "前 2 个", "前 3 个", "前 4–7 个", "更远"]
    x0, cw, y0, ch = 150, 72, 40, 26
    s = "".join(f'<text class="tcm" x="{x0 + j * cw + cw / 2}" y="{y0 - 10}" text-anchor="middle">{c}</text>' for j, c in enumerate(cols))
    for i, (name, vals) in enumerate(prof):
        y = y0 + i * ch + (10 if i == 8 else 0)
        label = name.replace("8 头 RoPE：", "") if i < 8 else "1 头的模型"
        s += f'<text class="tc" x="{x0 - 12}" y="{y + 18}" text-anchor="end">{label}</text>'
        for j, v in enumerate(vals):
            op = 0.55 * min(v / 0.58, 1.0)   # 最深也只到 0.55，深色、浅色主题下字都看得清
            s += f'<rect class="bx" x="{x0 + j * cw}" y="{y}" width="{cw - 2}" height="{ch - 2}" rx="3"/>'
            s += f'<rect class="heat" x="{x0 + j * cw}" y="{y}" width="{cw - 2}" height="{ch - 2}" rx="3" fill-opacity="{op:.2f}"/>'
            s += f'<text class="tx" x="{x0 + j * cw + cw / 2 - 1}" y="{y + 17}" text-anchor="middle">{v:.2f}</text>'
    s += (f'<text class="tcm" x="{x0 + 3 * cw}" y="{y0 + 9 * ch + 34}" text-anchor="middle">'
          f'每一行加起来是 1；颜色越深，分到的注意力越多</text>')
    return (f'<svg viewBox="0 0 600 {y0 + 9 * ch + 44}" role="img" aria-label="8 头 RoPE 模型每个头把注意力分给多远的字：'
            f'头 6 给上一个字 {prof[6][1][1]:.2f}，头 4 给上上个字 {prof[4][1][2]:.2f}，头 0 到 3 很多给了 8 个字以外">{s}</svg>')


# 长度实验
lens = {}
for line in order.splitlines():
    mm = re.match(r"^   (8 头 RoPE(?:，只看最近 64 个字)?)\s+(\d\.\d+)\s+(\d\.\d+)\s+(\d\.\d+)$", line)
    if mm:
        lens[mm.group(1)] = [float(mm.group(k)) for k in (2, 3, 4)]
assert len(lens) == 2, lens


def len_svg():
    plain, win = lens["8 头 RoPE"], lens["8 头 RoPE，只看最近 64 个字"]
    x0, y0, H = 70, 200, 160               # 纵轴：1.5 到 3.0
    ys = lambda v: y0 - (v - 1.5) / 1.5 * H
    s = ""
    for t in [1.5, 2.0, 2.5, 3.0]:
        s += f'<line class="grid" x1="{x0}" y1="{ys(t):.1f}" x2="{x0 + 450}" y2="{ys(t):.1f}"/><text class="tm" x="{x0 - 8}" y="{ys(t) + 4:.1f}" text-anchor="end">{t:.1f}</text>'
    for g, T in enumerate([64, 128, 256]):
        gx = x0 + 40 + g * 150
        for b, (vals, cls) in enumerate([(plain, "sbarhi"), (win, "sbar")]):
            v = vals[g]
            x = gx + b * 46
            s += f'<rect class="{cls}" x="{x}" y="{ys(v):.1f}" width="40" height="{y0 - ys(v):.1f}" rx="3"/>'
            s += f'<text class="tm" x="{x + 20}" y="{ys(v) - 5:.1f}" text-anchor="middle">{v:.3f}</text>'
        s += f'<text class="tc" x="{gx + 43}" y="{y0 + 20}" text-anchor="middle">T = {T}</text>'
    s += f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0 + 450}" y2="{y0}"/>'
    s += f'<rect class="sbarhi" x="560" y="60" width="16" height="12" rx="2"/><text class="tcm" x="582" y="71">看全部前文</text>'
    s += f'<rect class="sbar" x="560" y="82" width="16" height="12" rx="2"/><text class="tcm" x="582" y="93">只看最近 64 个字</text>'
    s += f'<text class="tcm" x="{x0 + 225}" y="{y0 + 40}" text-anchor="middle">val loss（纵轴从 1.5 开始）；训练时每段 64 个字</text>'
    return f'<svg viewBox="0 0 700 250" role="img" aria-label="8 头 RoPE 在更长文本上的 loss：看全部前文时 {plain[0]}、{plain[1]}、{plain[2]}；只看最近 64 个字时 {win[0]}、{win[1]}、{win[2]}">{s}</svg>'


# ---------- 白板上"写成矩阵"的几段：数都在这里现算 ----------
def fnum(v, nd=2, fixed=False):
    if isinstance(v, str):
        return v
    t = f"{v:.{nd}f}"
    if "." in t and not fixed:
        t = t.rstrip("0").rstrip(".")
    return "0" if t == "-0" else t.replace("-", "−")


def mx(rows, nd=2, lab="", hl=(), rlab=None, ann=None, faint0=False, fixed=False):
    """带方括号的矩阵。rows 里 None 是挡住的位置（显示 ·）；hl 是要标出来的 (行, 列)。"""
    def cell(i, j, v):
        if v is None:
            return '<td class="m">·</td>'
        cls = "h" if (i, j) in hl else ("z" if faint0 and not isinstance(v, str) and abs(v) < 1e-9 else "")
        t = fnum(v, nd, fixed)
        return f'<td class="{cls}">{t}</td>' if cls else f"<td>{t}</td>"
    body = "".join("<tr>" + "".join(cell(i, j, v) for j, v in enumerate(r)) + "</tr>" for i, r in enumerate(rows))
    side = lambda labs, c: f'<table class="mx mxs {c}">' + "".join(f"<tr><td>{t or '&nbsp;'}</td></tr>" for t in labs) + "</table>"
    w = (side(rlab, "l") if rlab else "") + f'<span class="mxb"><table class="mx">{body}</table></span>' + (side(ann, "r") if ann else "")
    return f'<div class="mxi"><div class="mxw">{w}</div>' + (f'<div class="mxl">{lab}</div>' if lab else "") + "</div>"


def mxrow(*parts, title=""):
    out = f'<div class="mxt">{title}</div>' if title else ""
    for p_ in parts:
        out += p_ if p_.startswith("<div") else f'<div class="mxop">{p_}</div>'
    return f'<div class="mxrow">{out}</div>'


def R(d):
    a = math.radians(d)
    return [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]


def mm(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]


def turn(v, d):                       # 行向量 v 转 d 度
    a = math.radians(d)
    return [v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)]


def scores(Q, K):                     # S = Q K^T / 2，右上角挡住
    return [[sum(a * b for a, b in zip(Q[m], K[n])) / 2 if n <= m else None for n in range(len(K))] for m in range(len(Q))]


def softmax_rows(S):
    out = []
    for r in S:
        e = [math.exp(v) if v is not None else None for v in r]
        tot = sum(v for v in e if v is not None)
        out.append([v / tot if v is not None else None for v in e])
    return out


CH = ["t", "o", "空格", "y", "o", "u"]
POS = [f"{n}：{c}" for n, c in enumerate(CH)]
Q_UP = turn([4, 0], -30)              # (3.46, −2)：比 'o' 的 k 少拨一格


Q4 = [[0, 0, 0, 0]] * 5 + [[4, 0, 0, 0]]
K4 = [[2, 0, 0, 0] if c == "o" else [0, 0, 0, 0] for c in CH]
HK = {(i, 0) for i in (1, 4)}                 # 两个 'o' 的 k


X3 = [[0, 0, 1], [1, 0, 0], [0, 0, 1], [0, 0, 1], [1, 0, 0], [0, 1, 0]]
WQ = [[0, 0, 0, 0], [4, 0, 0, 0], [0, 0, 0, 0]]
WK = [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
WL = ["是 'o'", "是 'u'", "别的字"]
assert mm(X3, WQ) == Q4 and mm(X3, WK) == K4


def mx_xw():
    qa = ["", "", "", "", "", "← 'u' 的 q：我在找 'o'"]
    ka = ["", "← 'o' 的 k：我是 'o'", "", "", "← 'o' 的 k：我是 'o'", ""]
    return (mxrow(mx(X3, lab="X：6 × 3", rlab=POS, hl={(5, 1)}), "×", mx(WQ, lab="W<sub>q</sub>：3 × 4", rlab=WL, hl={(1, 0)}), "=",
                  mx(Q4, lab="Q：6 × 4", hl={(5, 0)}, ann=qa)) +
            mxrow(mx(X3, lab="X：6 × 3", rlab=POS, hl={(1, 0), (4, 0)}), "×", mx(WK, lab="W<sub>k</sub>：3 × 4", rlab=WL, hl={(0, 0)}), "=",
                  mx(K4, lab="K：6 × 4", hl=HK, ann=ka)))


def mx_qkt():
    KT = [list(r) for r in zip(*K4)]
    return mxrow(mx(Q4, lab="Q：6 × 4", rlab=POS, hl={(5, 0)}), "×", mx(KT, lab="K<sup>T</sup>：4 × 6，第 n 列是位置 n 的 k", hl={(0, 1), (0, 4)}), "=",
                 mx(mm(Q4, KT), lab="Q K<sup>T</sup>：6 × 6，第 m 行第 n 列 = 位置 m 的 q · 位置 n 的 k", hl={(5, 1), (5, 4)}))


def mx_posqk():
    XP = [r + [1 if j == n else 0 for j in range(6)] for n, r in enumerate(X3)]
    WQP = WQ + [[0, 0, 0, 0]] * 5 + [[0, 4, 0, 0]]
    WKP = WK + [[0, 0, 0, 0]] * 4 + [[0, 2, 0, 0], [0, 0, 0, 0]]
    Q, K = mm(XP, WQP), mm(XP, WKP)
    assert Q[5] == [4, 4, 0, 0] and K[4] == [2, 2, 0, 0] and K[1] == [2, 0, 0, 0]
    w = softmax_rows(scores(Q, K))[5]
    assert [round(v, 3) for v in w] == [0.0, 0.018, 0.0, 0.0, 0.981, 0.0], w
    return mxrow(mx(Q, lab="Q = (X + P) W<sub>q</sub>", rlab=POS, hl={(5, 0), (5, 1)}, ann=[""] * 5 + ["← 'u'，在位置 5"]),
                 mx(K, lab="K = (X + P) W<sub>k</sub>", hl={(1, 0), (4, 0), (4, 1)}, ann=["", "← 'o'，在位置 1", "", "", "← 'o'，在位置 4", ""]))


def mx_s():
    S = scores(Q4, K4)
    return mxrow(mx(S, lab="S = Q K<sup>T</sup> / 2：6 × 6，右上角挡住", rlab=POS, hl={(5, 1), (5, 4)}), "softmax →",
                 mx(softmax_rows(S), nd=3, fixed=True, lab="权重：每一行加起来是 1", hl={(5, 1), (5, 4)}))


def mx_rform():
    sym = mxrow(mx([["x′"], ["y′"]]), "=", mx([["cos θ", "−sin θ"], ["sin θ", "cos θ"]], lab="R(θ)"), mx([["x"], ["y"]]))
    return sym + mxrow(mx(R(30), nd=3, lab="R(30°)"), mx(R(90), nd=3, lab="R(90°)"))


def mx_rel():
    out = ""
    for m, n, title in [(2, 1, "q 在 2、k 在 1"), (4, 3, "q 在 4、k 在 3"), (40, 39, "q 在 40、k 在 39")]:
        A, B = R(-30 * m), R(30 * n)
        out += mxrow(mx(A, nd=3, lab=f"R(−{30 * m}°)"), "×", mx(B, nd=3, lab=f"R({30 * n}°)"), "=",
                     mx(mm(A, B), nd=3, lab="R(−30°)：往回转 30°"), title=title + "：")
    return out


def mx_qrot():
    rows = [turn([1, 0], 30 * n) for n in range(6)]
    return mxrow(mx(rows, nd=3, lab="Q<sub>rot</sub> = K<sub>rot</sub>", rlab=[f"位置 {n}" for n in range(6)],
                    ann=[f"转 {30 * n}°" for n in range(6)]))


def mx_dot():
    QR = [turn([1, 0], 30 * n) for n in range(6)]
    KRT = [list(r) for r in zip(*QR)]
    return (mxrow(mx(QR, nd=3, lab="Q<sub>rot</sub>：6 × 2", rlab=[f"位置 {n}" for n in range(6)], hl={(2, 0), (2, 1)}), "×",
                  mx(KRT, nd=3, lab="K<sub>rot</sub><sup>T</sup>：2 × 6，第 n 列是位置 n 的 k", hl={(0, 1), (1, 1)})) +
            mxrow("=", mx(mm(QR, KRT), nd=3, lab="Q<sub>rot</sub> K<sub>rot</sub><sup>T</sup>：6 × 6，第 m 行第 n 列 = 位置 m 的 q · 位置 n 的 k",
                          rlab=[f"q 在 {n}" for n in range(6)], hl={(2, 1)})))


def mx_toyou_rope():
    Q = [[0, 0, 0, 0]] * 5 + [Q_UP + [0, 0]]
    rot = lambda M: [turn(v[:2], 30 * n) + v[2:] for n, v in enumerate(M)]   # 第二对是 0，转完还是 0
    Qr, Kr = rot(Q), rot(K4)
    S = scores(Qr, Kr)
    hq = {(5, 0), (5, 1)}
    hk = {(i, j) for i in (1, 4) for j in (0, 1)}
    return (mxrow(mx(Q, lab="Q = X W<sub>q</sub>", rlab=POS, hl=hq), "第 n 行转 n × 30° →",
                  mx(Qr, lab="Q<sub>rot</sub>", hl=hq, ann=["", "", "", "", "", "转 150°"])) +
            mxrow(mx(K4, lab="K = X W<sub>k</sub>", rlab=POS, hl=HK), "第 n 行转 n × 30° →",
                  mx(Kr, lab="K<sub>rot</sub>", hl=hk, ann=["", "转 30°", "", "", "转 120°", ""])) +
            mxrow(mx(S, lab="S = Q<sub>rot</sub> K<sub>rot</sub><sup>T</sup> / 2，右上角挡住", rlab=POS, hl={(5, 4)}), "softmax →",
                  mx(softmax_rows(S), nd=3, fixed=True, lab="权重", hl={(5, 4)})))


def mx_poshead():
    Qr = [turn(Q_UP, 30 * n) for n in range(6)]
    Kr = [turn([2, 0], 30 * n) for n in range(6)]
    S = scores(Qr, Kr)
    pk = {(0, 0)} | {(m, m - 1) for m in range(1, 6)}
    lab = [f"位置 {n}" for n in range(6)]
    return (mxrow(mx(Qr, lab="Q<sub>rot</sub>：起点 −30°，第 n 行转 n × 30°", rlab=lab),
                  mx(Kr, lab="K<sub>rot</sub>：起点 0°，第 n 行转 n × 30°")) +
            mxrow(mx(S, lab="S = Q<sub>rot</sub> K<sub>rot</sub><sup>T</sup> / 2", rlab=lab, hl=pk), "softmax →",
                  mx(softmax_rows(S), nd=3, fixed=True, lab="权重：每一行最大的标出来了", hl=pk)))


def block_rot(n):                     # 位置 n 上的 4 × 4 旋转矩阵：快的一对 30°、慢的一对 3°
    a, b = R(30 * n), R(3 * n)
    return [a[0] + [0, 0], a[1] + [0, 0], [0, 0] + b[0], [0, 0] + b[1]]


def mx_block_mul(n, hl_row=0):
    M, k = block_rot(n), [[2], [0], [2], [0]]
    out = mm(M, k)
    return mxrow(mx(M, nd=3, lab=f"位置 {n} 上的矩阵", faint0=True, hl={(hl_row, j) for j in range(4)},
                    rlab=[f"快的一对 R({30 * n}°)", "", f"慢的一对 R({3 * n}°)", ""]), "×",
                 mx(k, lab="'o' 的 k"), "=",
                 mx(out, nd=2, fixed=True, lab="转完", hl={(hl_row, 0)}))


THETA = [10000 ** (-i / 4) for i in range(4)]


def rope_vec(x, t):
    out = [0.0] * 8
    for i in range(4):
        c, s_ = math.cos(t * THETA[i]), math.sin(t * THETA[i])
        out[i], out[i + 4] = x[i] * c - x[i + 4] * s_, x[i + 4] * c + x[i] * s_
    return out


def tab_m8():
    c = [math.cos(THETA[i]) for i in range(4)]
    s_ = [math.sin(THETA[i]) for i in range(4)]
    M = [[0.0] * 8 for _ in range(8)]
    for i in range(4):
        M[i][i], M[i][i + 4], M[i + 4][i], M[i + 4][i + 4] = c[i], -s_[i], s_[i], c[i]
    assert all(abs(a - b) < 1e-9 for a, b in zip([sum(M[r][k] * (k + 1) for k in range(8)) for r in range(8)], rope_vec(range(1, 9), 1)))
    sub = "₀₁₂₃₄₅₆₇"
    h = "<table>\n  <tr><th>M</th>" + "".join(f'<th class="num">x{sub[j]}</th>' for j in range(8)) + "</tr>\n"
    for r in range(8):
        cells = ""
        for j in range(8):
            v = M[r][j]
            t = "" if abs(v) < 1e-12 else f"{v:.3f}".replace("-", "−")
            cells += f'<td class="num"><strong>{t}</strong></td>' if t and r in (0, 4) and j in (0, 4) else f'<td class="num">{t}</td>'
        h += f"  <tr><td>第 {r} 维</td>{cells}</tr>\n"
    return h + "</table>"


def tab_seq():
    h = ('<table>\n  <tr><th>apply_rope(X)</th><th class="num">第 0 维</th><th class="num">1</th><th class="num">2</th><th class="num">3</th>'
         '<th class="num">第 4 维</th><th class="num">5</th><th class="num">6</th><th class="num">7</th></tr>\n')
    for t in range(4):
        v = rope_vec(range(1, 9), t)
        cells = "".join(f'<td class="num">{"<strong>" if j in (0, 4) else ""}{v[j]:.3f}{"</strong>" if j in (0, 4) else ""}</td>'
                        .replace("-", "−") for j in range(8))
        h += f"  <tr><td>位置 {t}</td>{cells}</tr>\n"
    return h + "</table>"


def sized(svg):
    """按 viewBox 的宽度给 SVG 一个固定宽度：宽屏上不会被放大，窄屏上仍按 max-width:100% 缩小。"""
    vbw = re.search(r'viewBox="0 0 (\d+) \d+"', svg).group(1)
    return svg.replace("<svg ", f'<svg width="{vbw}" ', 1)


(ROT_SVG, PREV_SVG, CLOCK_SVG, DIST_SVG, LEN_SVG, DIALS_SVG, HAND_SVG, POSHEAD_SVG, STRIP_SVG, PAIR_SVG) = map(
    sized, [ROT_SVG, prev_svg(), clock_svg(), dist_svg(), len_svg(), dials_svg(), hand_svg(), poshead_svg(), strip_svg(), pair_svg()])
flow = open(f"{repo}/docs/day5.md", encoding="utf-8").read()
flow = flow[flow.index("x ─┬─ q_proj ─► q_norm ─► split_heads ─► apply_rope"):]
flow = flow[: flow.index("\n```")]

body = open(body_path, encoding="utf-8").read()
rep = {"{{ROT_SVG}}": ROT_SVG, "{{PREV_SVG}}": PREV_SVG, "{{DIALS_SVG}}": DIALS_SVG, "{{HAND_SVG}}": HAND_SVG,
       "{{POSHEAD_SVG}}": POSHEAD_SVG, "{{STRIP_SVG}}": STRIP_SVG, "{{PAIR_SVG}}": PAIR_SVG, "{{CLOCK_SVG}}": CLOCK_SVG, "{{DIST_SVG}}": DIST_SVG, "{{LEN_SVG}}": LEN_SVG,
       "{{MX_XW}}": mx_xw(), "{{MX_POSQK}}": mx_posqk(), "{{MX_QKT}}": mx_qkt(), "{{MX_S}}": mx_s(), "{{MX_RFORM}}": mx_rform(), "{{MX_REL}}": mx_rel(), "{{MX_QROT}}": mx_qrot(), "{{MX_DOT}}": mx_dot(),
       "{{MX_TOYOU_ROPE}}": mx_toyou_rope(), "{{MX_POSHEAD}}": mx_poshead(), "{{MX_BLOCK_MUL}}": mx_block_mul(1), "{{MX_BLOCK7}}": mx_block_mul(7),
       "{{TAB_M8}}": tab_m8(), "{{TAB_SEQ}}": tab_seq(),
       "{{FLOW}}": esc(flow),
       "{{OUT_HAND}}": esc(hand), "{{OUT_MAIN}}": esc(main), "{{OUT_HEADS}}": esc(heads), "{{OUT_ORDER}}": esc(order),
       "{{W_D4}}": w(V4), "{{W_POS}}": w(VPOS), "{{W_1H}}": w(V1), "{{W_8H}}": w(V8), "{{W_FLOOR}}": w(FLOOR),
       "{{V_D4}}": f"{V4:.3f}", "{{V_POS}}": f"{VPOS:.3f}", "{{V_1H}}": f"{V1:.3f}", "{{V_8H}}": f"{V8:.3f}",
       "{{V_FLOOR}}": f"{FLOOR:.3f}"}
for k, v in rep.items():
    assert k in body, k
    body = body.replace(k, v)
assert "{{" not in body
doc = head + EXTRA + "</style>\n</head>\n<body>\n\n" + body + "\n" + script
open(f"{repo}/docs/day5.html", "w", encoding="utf-8").write(doc)
print("wrote", len(doc), "bytes")
