"""生成 docs/day7.html：样式和脚本取自 docs/day1.html，正文是 tools/day7_body.html，
图（SVG）在本文件里画，实验输出取自 tools/day7_run_output.txt，
白板 1.5 节"多讲一点"的图取自 tools/day7_extra_output.txt。

用法（在仓库根目录）：
    python run_day7.py --impl solutions.day7_solution > tools/day7_run_output.txt   # 实验输出变了才需要
    python tools/day7_extra.py > tools/day7_extra_output.txt                         # 同上
    python tools/build_day7_html.py
"""
import html
import math
import re
from pathlib import Path

repo = str(Path(__file__).resolve().parent.parent)
body_path, out_txt = f"{repo}/tools/day7_body.html", f"{repo}/tools/day7_run_output.txt"
extra_txt = f"{repo}/tools/day7_extra_output.txt"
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
svg .bar3{fill:var(--s3)}
svg .pt0{fill:var(--panel);stroke:var(--fg);stroke-width:1.8}
svg .cdot{fill:var(--fg)}
svg .drop{stroke:var(--muted);stroke-width:1.3;stroke-dasharray:2 3}
svg .vec{stroke:var(--fg);stroke-width:2.2;fill:none}
svg .ahf{fill:var(--fg)}
svg .w1{stroke:var(--s1);stroke-width:2} svg .w2{stroke:var(--s2);stroke-width:2} svg .w3{stroke:var(--s3);stroke-width:2}
svg .med{stroke:var(--panel);stroke-width:2.5}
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


# ---------------------------------------------------------------- 图 6：1.5 节手算的 2 维例子
def dirtoy_svg():
    S, X0, Y0 = 44, 40 + 3 * 44, 24 + 5 * 44            # 每格 44 像素；原点 (0, 0) 在画布上的位置
    P = lambda x, y: (X0 + x * S, Y0 - y * S)
    A, B, ma, mb = [(2, 4), (4, 2)], [(-2, 1), (0, -1)], (3, 3), (-1, 0)
    c, u, d = (1, 1.5), (0.8, 0.6), (-0.6, 0.8)          # 中点、v 的单位向量、和 v 垂直的方向
    at = lambda t, base=c, dirn=u: (base[0] + t * dirn[0], base[1] + t * dirn[1])
    s = f'<defs>{marker("av", "ahf")}</defs>'
    for x in range(-3, 6):
        s += f'<line class="grid" x1="{P(x, -2)[0]}" y1="{P(x, -2)[1]}" x2="{P(x, 5)[0]}" y2="{P(x, 5)[1]}"/>'
        s += f'<text class="tm" x="{P(x, 0)[0]}" y="{Y0 + 14}" text-anchor="middle">{x if x else ""}</text>'
    for y in range(-2, 6):
        s += f'<line class="grid" x1="{P(-3, y)[0]}" y1="{P(-3, y)[1]}" x2="{P(5.5, y)[0]}" y2="{P(5.5, y)[1]}"/>'
        s += f'<text class="tm" x="{X0 - 6}" y="{P(0, y)[1] + 4}" text-anchor="end">{y if y else "0"}</text>'
    s += f'<line class="axis" x1="{P(-3, 0)[0]}" y1="{Y0}" x2="{P(5.5, 0)[0]}" y2="{Y0}"/>'
    s += f'<line class="axis" x1="{X0}" y1="{P(0, -2)[1]}" x2="{X0}" y2="{P(0, 5)[1]}"/>'
    # 投影 = 0 的分界线：过中点、和 v 垂直
    (x1, y1), (x2, y2) = P(*at(-2.3, c, d)), P(*at(4.2, c, d))
    s += f'<line class="ref" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>'
    s += f'<text class="tcm" x="{x2 - 6:.1f}" y="{y2 + 4:.1f}" text-anchor="end">投影 = 0</text>'
    # 新点到投影轴的垂线
    for q, t in [((3, 0), 0.7), ((-1, 2), -1.3)]:
        (qx, qy), (fx, fy) = P(*q), P(*at(t))
        s += f'<line class="drop" x1="{qx:.1f}" y1="{qy:.1f}" x2="{fx:.1f}" y2="{fy:.1f}"/>'
    # v：从 B 的平均指到 A 的平均
    (bx, by), (ax, ay) = P(*mb), P(*ma)
    s += f'<line class="vec" x1="{bx:.1f}" y1="{by:.1f}" x2="{ax - 8:.1f}" y2="{ay + 6:.1f}" marker-end="url(#av)"/>'
    vx, vy = P(*at(0.45, at(1.4), d))
    s += f'<text class="tcb" x="{vx:.1f}" y="{vy:.1f}" text-anchor="middle">v</text>'
    for pts, k, nm in [(A, 1, "A 组"), (B, 2, "B 组")]:
        for x, y in pts:
            px, py = P(x, y)
            s += f'<circle class="d{k}" cx="{px}" cy="{py}" r="6"><title>{nm}的点 ({x}, {y})</title></circle>'
    for (x, y), k, nm, dx, dy, anc in [(ma, 1, "A 组平均", 14, 5, "start"), (mb, 2, "B 组平均", -6, 26, "end")]:
        px, py = P(x, y)
        s += f'<circle class="l{k}" cx="{px}" cy="{py}" r="9"/><circle class="k{k}" cx="{px}" cy="{py}" r="3"/>'
        lab = f"{nm} ({x}, {y})".replace("-", "−")
        s += f'<text class="tc" x="{px + dx}" y="{py + dy}" text-anchor="{anc}">{lab}</text>'
    cx, cy = P(*c)
    s += f'<circle class="cdot" cx="{cx}" cy="{cy}" r="3.5"/><text class="tc" x="{cx + 9}" y="{cy + 16}">中点 c</text>'
    for (x, y), lab, dx, anc in [((3, 0), "(3, 0)：+0.7", 10, "start"), ((-1, 2), "(−1, 2)：−1.3", -10, "end")]:
        px, py = P(x, y)
        s += f'<circle class="pt0" cx="{px}" cy="{py}" r="5.5"><title>新点 {lab}</title></circle>'
        s += f'<text class="tc" x="{px + dx}" y="{py - 9}" text-anchor="{anc}">{lab}</text>'
    # 右边：图例和算式
    rx, ry = P(5.5, 0)[0] + 34, 40
    for i, (cls, nm) in enumerate([("d1", "A 组的点"), ("d2", "B 组的点"), ("pt0", "要读的新点")]):
        s += f'<circle class="{cls}" cx="{rx + 6}" cy="{ry + i * 24 - 4}" r="5.5"/><text class="tc" x="{rx + 18}" y="{ry + i * 24}">{nm}</text>'
    lines = ["v = (3, 3) − (−1, 0) = (4, 3)", "u = v ÷ 5 = (0.8, 0.6)", "c = (1, 1.5)", "",
             "读：(点 − c) · u", "(3, 0)：+0.7，像 A", "(−1, 2)：−1.3，像 B", "", "改：B 组平均 + 1 × v", "= A 组平均"]
    for i, t in enumerate(lines):
        s += f'<text class="tc" x="{rx}" y="{ry + 92 + i * 21}">{t}</text>'
    H = P(0, -2)[1] + 14
    return f'<svg viewBox="0 0 640 {H}" role="img" aria-label="2 维的例子：两组点、它们的平均、方向 v、中点 c 和投影为 0 的分界线">{s}</svg>'


# ---------------------------------------------------------------- 图 7：第 0 层、第 2 层，各组字投影到 v 上
extra = open(extra_txt, encoding="utf-8").read()
PROJ = {}
for layer in (0, 2):
    blk = extra[extra.index(f"   第 {layer} 层："):]
    blk = blk[blk.index("\n") + 1:]
    rows = []
    for ln in blk.splitlines():
        mt = re.match(r"\s+(\S.*?)  ([\d,]+)  ([\d.]+)%  ((?:[+-]\d+\.\d+ ?){5})$", ln)
        if not mt:
            break
        rows.append((mt.group(1), mt.group(2), float(mt.group(3)), [float(t) for t in mt.group(4).split()]))
    assert len(rows) == 5, rows
    PROJ[layer] = rows


def proj_svg():
    W, LW, PW, GAP, T, RH = 640, 196, 168, 52, 74, 30
    names = [r[0] for r in PROJ[0]]
    kind = lambda nm: 1 if "A 组" in nm else 2 if "B 组" in nm else 3
    s, x = "", LW
    for nm, k in [("A 组", 1), ("B 组", 2), ("别的字（只拿来投影，不参与找方向）", 3)]:
        s += f'<rect class="k{k}" x="{x}" y="8" width="14" height="4" rx="2"/><text class="tc" x="{x + 20}" y="14">{nm}</text>'
        x += 20 + sum(13 if ord(ch) > 255 else 7.5 for ch in nm) + 24
    for r, nm in enumerate(names):
        s += f'<text class="tc" x="{LW - 12}" y="{T + r * RH + 5}" text-anchor="end">{esc(nm)}</text>'
    for p_, (layer, lo, hi, ticks, title) in enumerate([(0, -0.8, 0.8, [-0.5, 0, 0.5], "第 0 层（Embedding）"),
                                                       (2, -6, 6, [-5, 0, 5], "第 2 层")]):
        ox = LW + p_ * (PW + GAP)
        X = lambda v: ox + (v - lo) / (hi - lo) * PW
        s += f'<text class="tcb" x="{ox + PW / 2}" y="{T - 30}" text-anchor="middle">{title}</text>'
        s += f'<text class="tcm" x="{ox + PW + 24}" y="{T - 30}" text-anchor="middle">正的</text>'
        y0, y1 = T - 16, T + 4 * RH + 16
        s += f'<line class="axis" x1="{ox}" y1="{y1}" x2="{ox + PW}" y2="{y1}"/>'
        for t in ticks:
            s += f'<line class="{"ref" if t == 0 else "grid"}" x1="{X(t):.1f}" y1="{y0}" x2="{X(t):.1f}" y2="{y1}"/>'
            lab = "0" if t == 0 else f"{t:+g}".replace("-", "−")
            s += f'<text class="tm" x="{X(t):.1f}" y="{y1 + 15}" text-anchor="middle">{lab}</text>'
        for r, (nm, cnt, pos, q) in enumerate(PROJ[layer]):
            k, y = kind(nm), T + r * RH
            q10, q25, q50, q75, q90 = (X(v) for v in q)
            tip = f"{esc(nm)}，第 {layer} 层：{cnt} 个，{pos:g}% 是正的；10%–90% 分位 {q[0]:+.2f} 到 {q[4]:+.2f}，中位数 {q[2]:+.2f}"
            s += f'<g><title>{tip}</title><line class="w{k}" x1="{q10:.1f}" y1="{y}" x2="{q90:.1f}" y2="{y}"/>'
            bw = max(q75 - q25, 4)
            s += f'<rect class="bar{k}" x="{(q25 + q75) / 2 - bw / 2:.1f}" y="{y - 7}" width="{bw:.1f}" height="14" rx="3"/>'
            if q75 - q25 > 6:
                s += f'<line class="med" x1="{q50:.1f}" y1="{y - 7}" x2="{q50:.1f}" y2="{y + 7}"/>'
            s += "</g>"
            s += f'<text class="tm" x="{ox + PW + 40}" y="{y + 4}" text-anchor="end">{pos:g}%</text>'
    H = T + 4 * RH + 16 + 40
    s += f'<text class="tcm" x="{LW + PW + GAP / 2}" y="{H - 6}" text-anchor="middle">投影：减掉中点 c，再点乘 u。0 的右边像人名，左边像台词</text>'
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="第 0 层和第 2 层，五组字投影到人名方向上的分布">{s}</svg>'


body = open(body_path, encoding="utf-8").read()
rep = {"{{CACHE_SVG}}": sized(cache_svg()), "{{HOOK_SVG}}": sized(hook_svg()), "{{SPEED_SVG}}": sized(speed_svg()),
       "{{LENS_SVG}}": sized(lens_svg()), "{{STEER_SVG}}": sized(steer_svg()),
       "{{DIRTOY_SVG}}": sized(dirtoy_svg()), "{{PROJ_SVG}}": sized(proj_svg())}
rep.update({f"{{{{OUT{i}}}}}": esc(o) for i, o in enumerate(OUT)})
for k, v in rep.items():
    assert k in body, k
    body = body.replace(k, v)
assert "{{" not in body, re.findall(r"\{\{[A-Z0-9_]+\}\}", body)
doc = head + EXTRA + "</style>\n</head>\n<body>\n\n" + body + "\n" + script
open(f"{repo}/docs/day7.html", "w", encoding="utf-8").write(doc)
print("wrote", len(doc), "bytes")
