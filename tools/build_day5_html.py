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
.timeline .s1{flex:16} .timeline .s2{flex:19} .timeline .s3{flex:3} .timeline .s4{flex:7}
details.more>summary{color:var(--accent);font-weight:600}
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
    cx, cy = 180, 175
    s = frame(cx, cy, "没有位置：q = (4, 0)")
    s += arrow(cx, cy, 0, "q") + label(cx, cy, 0, "q", "'u' 的 q", r=100)
    s += arrow(cx, cy, 0, "k", r=55)
    s += f'<text class="tk" x="{cx + 28}" y="{cy + 22}" text-anchor="middle">两个 \'o\' 的 k 重合</text>'
    s += f'<text class="tcm" x="{cx}" y="{cy + 50}" text-anchor="middle">夹角都是 0°，打分都是 4</text>'
    cx = 540
    q_deg = -TH + 5 * TH
    s += frame(cx, cy, "RoPE：q = (3.46, −2)，每个位置转 30°")
    s += arrow(cx, cy, q_deg, "q") + label(cx, cy, q_deg, "q", "'u' 的 q（位置 5）")
    s += arrow(cx, cy, 4 * TH, "k", r=58)
    x, y = pt(cx, cy, 40, 4 * TH)
    s += f'<text class="tk" x="{x - 14:.1f}" y="{y + 16:.1f}" text-anchor="end">\'o\' 的 k（位置 4）</text>'
    s += arrow(cx, cy, 1 * TH, "k", r=58) + label(cx, cy, 1 * TH, "k", "\'o\' 的 k（位置 1）", r=66)
    s += arc(cx, cy, 1 * TH, q_deg, "90°", r=30)
    return (f'<svg viewBox="0 0 720 290" role="img" aria-label="左：没有位置时，q 和两个 o 的 k 都指向 0°，打分一样。'
            f'右：加上 RoPE，u 的 q 转到 120°，和位置 4 的 o 的 k 同向，和位置 1 的 o 的 k 差 90°">'
            f'<defs>{marker("aq2", "aq")}{marker("ak2", "ak")}</defs>'
            + s.replace("url(#aq)", "url(#aq2)").replace("url(#ak)", "url(#ak2)")
            + '<line class="axis" x1="360" y1="10" x2="360" y2="280"/></svg>')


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


def sized(svg):
    """按 viewBox 的宽度给 SVG 一个固定宽度：宽屏上不会被放大，窄屏上仍按 max-width:100% 缩小。"""
    vbw = re.search(r'viewBox="0 0 (\d+) \d+"', svg).group(1)
    return svg.replace("<svg ", f'<svg width="{vbw}" ', 1)


ROT_SVG, PREV_SVG, CLOCK_SVG, DIST_SVG, LEN_SVG = map(sized, [ROT_SVG, prev_svg(), clock_svg(), dist_svg(), len_svg()])
flow = open(f"{repo}/docs/day5.md", encoding="utf-8").read()
flow = flow[flow.index("x ─┬─ q_proj ─► q_norm ─► split_heads ─► apply_rope"):]
flow = flow[: flow.index("\n```")]

body = open(body_path, encoding="utf-8").read()
rep = {"{{ROT_SVG}}": ROT_SVG, "{{PREV_SVG}}": PREV_SVG, "{{CLOCK_SVG}}": CLOCK_SVG, "{{DIST_SVG}}": DIST_SVG, "{{LEN_SVG}}": LEN_SVG,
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
