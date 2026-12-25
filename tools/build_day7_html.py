"""生成 docs/day7.html：样式和脚本取自 docs/day1.html，正文是 tools/day7_body.html，
图（SVG）在本文件里画，实验输出取自 tools/day7_run_output.txt。

用法（在仓库根目录）：
    python run_day7.py --impl solutions.day7_solution > tools/day7_run_output.txt   # 实验输出变了才需要
    python tools/build_day7_html.py
"""
import html
import math
import re
from pathlib import Path

repo = str(Path(__file__).resolve().parent.parent)
body_path, out_txt = f"{repo}/tools/day7_body.html", f"{repo}/tools/day7_run_output.txt"
d1 = open(f"{repo}/docs/day1.html", encoding="utf-8").read()
head = d1[: d1.index("</style>")]
script = d1[d1.index("<script>"):]
head = re.sub(r"<title>.*?</title>", "<title>Day 7：推理与可解释性 · mini-transformer</title>", head)
head = head.replace("h2{break-after:avoid} pre,table,.pipe,.todo{break-inside:avoid}",
                    "h2{break-after:avoid} pre,table,.pipe,.todo,.fig{break-inside:avoid}")
EXTRA = """
/* ---- Day 7 additions ---- */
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
svg .cc{fill:var(--accent-soft);stroke:var(--accent);stroke-width:1.5}
svg .ck{fill:var(--code-bg);stroke:var(--faint);stroke-width:1;stroke-dasharray:3 2}
svg .tk{fill:var(--faint);font:12px "SF Mono",Menlo,Consolas,monospace}
svg .bar1{fill:var(--s1)} svg .bar2{fill:var(--s2)}
"""

esc = lambda t: html.escape(t, quote=False)


def sized(svg):
    """按 viewBox 的宽度给 SVG 一个固定宽度：宽屏上不会被放大，窄屏上仍按 max-width:100% 缩小。"""
    vbw = re.search(r'viewBox="0 0 (\d+) \d+"', svg).group(1)
    return svg.replace("<svg ", f'<svg width="{vbw}" ', 1)


def marker(mid, cls):
    return (f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path class="{cls}" d="M0,0 L10,5 L0,10 z"/></marker>')



out = open(out_txt, encoding="utf-8").read()


def section(start, end):
    i = out.index(start)
    j = out.index(end, i) if end else len(out)
    return out[i:j].strip("\n")


OUT = [section("0. 手算的例子", "\n\n1. "), section("1. 有缓存和没缓存", "\n\n2. "), section("2. 快多少", "\n\n3. "),
       section("3. 读残差流", "\n\n4. "), section("4. 改残差流", None)]

# 实验 2：CPU 上的秒数
SPEED = []
cpu = OUT[2][OUT[2].index("设备：cpu"):]
for n_, t1, t2 in re.findall(r"\n     (\d+)\s+([\d.]+) 秒\s+([\d.]+) 秒", cpu)[:3]:
    SPEED.append((int(n_), float(t1), float(t2)))
assert [n_ for n_, _, _ in SPEED] == [100, 500, 1000], SPEED

# 实验 3：每个例子每一层给正确答案的概率
LENS = []
for block in OUT[3].split("\n   '")[1:]:
    lines = block.splitlines()
    ans = re.search(r"正确答案 '(.)'", lines[0]).group(1)
    probs = [float(x) for x in re.findall(r"P\(.\) = ([\d.]+)", block)]
    assert len(probs) == 7, block
    LENS.append((lines[0].split("' 的下一个字")[0], ans, probs))
assert len(LENS) == 3, LENS

# 实验 4：α = 0 和 1.5 时最可能的 5 个字
STEER = {}
for a, rest in re.findall(r"\n     ([\d.]+)\s+[\d.]+   (.*)", OUT[4]):
    STEER[a] = [(c, float(p)) for c, p in re.findall(r"(\S+) (\d\.\d\d)", rest)]
assert len(STEER["0"]) == 5 and len(STEER["1.5"]) == 5, STEER


def show(c):
    return {"\\n": "↵", "␣": "␣"}.get(c, c)


# ---------------------------------------------------------------- 图 1：每一步算哪些位置
def cache_svg():
    chars = ["R", "O", "M", "E", "O", ":", "↵", "T", "h", "y", "␣"]
    C, G, X0, Y0, steps = 26, 3, 70, 66, 5
    PW = len(chars) * (C + G)
    s = ""
    # 图例
    s += f'<rect class="cc" x="{X0}" y="8" width="14" height="14" rx="3"/><text class="tc" x="{X0 + 20}" y="20">这一步要算</text>'
    s += f'<rect class="ck" x="{X0 + 120}" y="8" width="14" height="14" rx="3"/><text class="tc" x="{X0 + 140}" y="20">在缓存里，直接用</text>'
    totals = []
    for p, (title, cached) in enumerate([("不用缓存", False), ("用缓存", True)]):
        ox = X0 + p * (PW + 120)
        s += f'<text class="tcb" x="{ox + PW / 2}" y="44" text-anchor="middle">{title}</text>'
        for j, ch in enumerate(chars):
            s += f'<text class="tk" x="{ox + j * (C + G) + C / 2}" y="{Y0 - 6}" text-anchor="middle">{esc(ch)}</text>'
        tot = 0
        for r in range(steps):
            y = Y0 + r * (C + G)
            if p == 0:
                s += f'<text class="tc" x="{ox - 10}" y="{y + C / 2 + 5}" text-anchor="end">第 {r + 1} 步</text>'
            n = 7 + r
            for j in range(n):
                new = (not cached) or r == 0 or j == n - 1
                cls = "cc" if new else "ck"
                s += f'<rect class="{cls}" x="{ox + j * (C + G)}" y="{y}" width="{C}" height="{C}" rx="4"><title>第 {r + 1} 步，位置 {j}（{esc(chars[j])}）：{"要算" if new else "缓存里有"}</title></rect>'
            k = n if (not cached or r == 0) else 1
            tot += k
            s += f'<text class="tcm" x="{ox + PW + 6}" y="{y + C / 2 + 5}">算 {k} 个</text>'
        totals.append(tot)
        s += f'<text class="tc" x="{ox + PW / 2}" y="{Y0 + steps * (C + G) + 22}" text-anchor="middle">5 步一共算 {tot} 个位置</text>'
    W = X0 + 2 * PW + 120 + 40
    H = Y0 + steps * (C + G) + 34
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="不用缓存和用缓存，每一步要算哪些位置">{s}</svg>'


# ---------------------------------------------------------------- 图 2：残差流、读和写
def hook_svg():
    W, cy = 800, 92
    s = f'<defs>{marker("an7", "ah")}{marker("an7w", "ah")}</defs>'
    names = ["Embedding", "第 1 层", "第 2 层", "第 3 层", "第 4 层", "第 5 层", "第 6 层", "RMSNorm", "LM Head"]
    xs, x = [], 14
    for nm in names:
        w = 84 if nm == "Embedding" else (78 if nm in ("RMSNorm", "LM Head") else 58)
        xs.append((x, x + w, nm))
        x += w + 24
    s += f'<path class="res" d="M{xs[0][1]},{cy} L{xs[-1][0]},{cy}"/>'
    for k, (x0, x1, nm) in enumerate(xs):
        cls = "bxn" if nm in ("RMSNorm", "LM Head") else "bx"
        s += f'<rect class="{cls}" x="{x0}" y="{cy - 16}" width="{x1 - x0}" height="32" rx="6"/>'
        s += f'<text class="tc" x="{(x0 + x1) / 2}" y="{cy + 5}" text-anchor="middle">{nm}</text>'
        if k < 7:   # 出口挂一个读的 hook
            tx = x1 + 12
            s += f'<circle class="d1" cx="{tx}" cy="{cy}" r="5"><title>hook：记下{"Embedding 出来的" if k == 0 else nm + "出口的"}残差流 x{k}</title></circle>'
            s += f'<path class="ln" d="M{tx},{cy + 6} L{tx},{cy + 34}" marker-end="url(#an7)"/>'
            s += f'<text class="tx" x="{tx}" y="{cy + 52}" text-anchor="middle">x{k}</text>'
    s += f'<text class="tcm" x="{xs[0][0]}" y="{cy + 78}">读（1.4 节）：每个出口挂一个 hook，记下 7 个残差流；每一个都可以接上 RMSNorm 和 LM Head，看它猜哪个字</text>'
    wx = xs[2][1] + 12
    s += f'<rect class="bxw" x="{wx - 34}" y="14" width="68" height="28" rx="6"/>'
    s += f'<text class="tx" x="{wx}" y="33" text-anchor="middle">+ α·v</text>'
    s += f'<path class="ln" d="M{wx},42 L{wx},{cy - 8}" marker-end="url(#an7w)"/>'
    s += f'<text class="tcm" x="{wx + 44}" y="33">写（1.5 节）：第 2 层出口每个位置都加上 α × v</text>'
    H = cy + 92
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="残差流上挂 hook：每层出口读，第 2 层出口写">{s}</svg>'


def legend(items, x, y=10):
    s = ""
    for nm, k in items:
        s += f'<rect class="k{k}" x="{x}" y="{y}" width="14" height="4" rx="2"/><text class="tc" x="{x + 20}" y="{y + 6}">{nm}</text>'
        x += 20 + 9 * len(nm) + 30
    return s


# ---------------------------------------------------------------- 图 3：生成 N 个字的秒数（CPU）
def speed_svg():
    W, H, L, R, T, B = 640, 290, 56, 170, 40, 40
    hi = 45
    X = lambda n_: L + n_ / 1000 * (W - L - R)
    Y = lambda v: T + (hi - v) / hi * (H - T - B)
    s = ""
    for v in [0, 10, 20, 30, 40]:
        s += f'<line class="{"axis" if v == 0 else "grid"}" x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}"/>'
        s += f'<text class="tm" x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v}</text>'
    for n_ in [0, 100, 500, 1000]:
        s += f'<text class="tm" x="{X(n_):.1f}" y="{H - B + 16}" text-anchor="middle">{n_}</text>'
    s += f'<text class="tcm" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">生成多少个字（N）</text>'
    s += f'<text class="tcm" x="{L - 6}" y="{T - 12}" text-anchor="end">秒</text>'
    names = [("不用缓存", 2, 1), ("用缓存", 1, 2)]
    s += legend([(nm, k) for nm, k, _ in names], L + 10)
    for nm, k, col in names:
        pts = [(X(0), Y(0), 0, 0.0)] + [(X(r[0]), Y(r[col]), r[0], r[col]) for r in SPEED]
        s += f'<path class="l{k}" d="M' + " L".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts) + '"/>'
        for x, y, n_, v in pts[1:]:
            s += f'<circle class="d{k}" cx="{x:.1f}" cy="{y:.1f}" r="4.5"><title>{nm}，生成 {n_} 个字：{v:.2f} 秒</title></circle>'
        s += f'<text class="tc" x="{W - R + 12}" y="{pts[-1][1] + 4:.1f}">{nm}：{pts[-1][3]:.1f} 秒</text>'
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="CPU 上生成 100、500、1000 个字，不用缓存和用缓存各用多少秒">{s}</svg>'


# ---------------------------------------------------------------- 图 4：逐层读残差流
def lens_svg():
    W, H, L, R, T, B = 640, 300, 56, 170, 44, 40
    X = lambda i: L + i / 6 * (W - L - R)
    Y = lambda v: T + (1 - v) * (H - T - B)
    s = ""
    for v in [0, 0.25, 0.5, 0.75, 1]:
        s += f'<line class="{"axis" if v == 0 else "grid"}" x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}"/>'
        s += f'<text class="tm" x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:g}</text>'
    for i in range(7):
        s += f'<text class="tm" x="{X(i):.1f}" y="{H - B + 16}" text-anchor="middle">{"Emb" if i == 0 else i}</text>'
    s += f'<text class="tcm" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">读第几层的出口（Emb = Embedding 之后）</text>'
    s += f'<text class="tcm" x="4" y="{T - 14}">P(正确答案)</text>'
    names = []
    for k, (ctx, ans, probs) in enumerate(LENS):
        names.append((f"{ctx.replace(chr(92) + 'n', '↵')[-4:]} → {'␣' if ans == ' ' else ans}", k + 1))
    s += legend(names, L + 10)
    for (nm, k), (_, _, probs) in zip(names, LENS):
        pts = [(X(i), Y(v), i, v) for i, v in enumerate(probs)]
        s += f'<path class="l{k}" d="M' + " L".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts) + '"/>'
        for x, y, i, v in pts:
            s += f'<circle class="d{k}" cx="{x:.1f}" cy="{y:.1f}" r="4.5"><title>{esc(nm)}，{"Embedding" if i == 0 else f"第 {i} 层"}：{v:.2f}</title></circle>'
    # 右端标签：按 y 排开，避免重叠
    ends = sorted([(Y(probs[-1]), nm, probs[-1]) for (nm, _), (_, _, probs) in zip(names, LENS)])
    last = -99
    for y, nm, v in ends:
        y = max(y, last + 16)
        s += f'<text class="tc" x="{W - R + 12}" y="{y + 4:.1f}">{esc(nm)}：{v:.2f}</text>'
        last = y
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="三个例子，逐层读残差流时给正确答案的概率">{s}</svg>'


# ---------------------------------------------------------------- 图 5：注入前后最可能的 5 个字
def steer_svg():
    W, PW, L, T, RH = 640, 270, 40, 52, 30
    s = ""
    for p, (a, k, title) in enumerate([("0", 1, "α = 0（不加）"), ("1.5", 2, "α = 1.5")]):
        ox = 20 + p * (PW + 60)
        s += f'<text class="tcb" x="{ox + L}" y="24">{title}</text>'
        s += f'<line class="axis" x1="{ox + L}" y1="{T - 8}" x2="{ox + L}" y2="{T + 5 * RH - 4}"/>'
        for r, (c, v) in enumerate(STEER[a]):
            y = T + r * RH
            w = v * (PW - L - 50)
            s += f'<text class="tx" x="{ox + L - 10}" y="{y + 14}" text-anchor="end">{esc(show(c))}</text>'
            s += f'<rect class="bar{k}" x="{ox + L}" y="{y}" width="{max(w, 1):.1f}" height="20" rx="4"><title>{title}：{esc(show(c))} 的概率 {v:.2f}</title></rect>'
            s += f'<text class="tm" x="{ox + L + w + 6:.1f}" y="{y + 14}">{v:.2f}</text>'
    H = T + 5 * RH + 6
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="注入人名方向前后，下一个字最可能的 5 个">{s}</svg>'


body = open(body_path, encoding="utf-8").read()
rep = {"{{CACHE_SVG}}": sized(cache_svg()), "{{HOOK_SVG}}": sized(hook_svg()), "{{SPEED_SVG}}": sized(speed_svg()),
       "{{LENS_SVG}}": sized(lens_svg()), "{{STEER_SVG}}": sized(steer_svg())}
rep.update({f"{{{{OUT{i}}}}}": esc(o) for i, o in enumerate(OUT)})
for k, v in rep.items():
    assert k in body, k
    body = body.replace(k, v)
assert "{{" not in body, re.findall(r"\{\{[A-Z0-9_]+\}\}", body)
doc = head + EXTRA + "</style>\n</head>\n<body>\n\n" + body + "\n" + script
open(f"{repo}/docs/day7.html", "w", encoding="utf-8").write(doc)
print("wrote", len(doc), "bytes")
