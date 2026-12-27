"""生成 docs/optim.html：样式和脚本取自 docs/day1.html，正文是 tools/optim_body.html，
图（SVG）在本文件里画，训练输出取自 tools/optim_train_output.txt。

用法（在仓库根目录）：
    python train_optim.py --impl solutions.optim_solution > tools/optim_train_output.txt   # 训练输出变了才需要
    python tools/build_optim_html.py
"""
import html
import math
import re
from pathlib import Path

repo = str(Path(__file__).resolve().parent.parent)
body_path, out_txt = f"{repo}/tools/optim_body.html", f"{repo}/tools/optim_train_output.txt"
d1 = open(f"{repo}/docs/day1.html", encoding="utf-8").read()
head = d1[: d1.index("</style>")]
script = d1[d1.index("<script>"):]
head = re.sub(r"<title>.*?</title>", "<title>加餐：优化器与学习率 · mini-transformer</title>", head)
head = head.replace("h2{break-after:avoid} pre,table,.pipe,.todo{break-inside:avoid}",
                    "h2{break-after:avoid} pre,table,.pipe,.todo,.fig{break-inside:avoid}")
# 4 种优化器的颜色：参考调色板的前 4 个（蓝、橙、青、黄），浅色、深色各一套；图里每条线都写着名字，不只靠颜色
EXTRA = """
/* ---- optim additions ---- */
:root{--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600}
@media (prefers-color-scheme: dark){:root{--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05}}
.cap{font-size:13px;color:var(--faint);margin-top:4px}
.fig{margin:14px 0 4px;text-align:center}
.fig svg{max-width:100%;height:auto}
.timeline .s1{flex:18} .timeline .s2{flex:14} .timeline .s3{flex:3} .timeline .s4{flex:10}
svg .ln{stroke:var(--muted);stroke-width:1.5;fill:none}
svg .ah{fill:var(--muted)}
svg .axis{stroke:var(--border);stroke-width:1}
svg .grid{stroke:var(--border);stroke-width:1;stroke-dasharray:3 3}
svg .ctr{stroke:var(--border);stroke-width:1.2;fill:none}
svg .band{fill:var(--accent-soft)}
svg .ref{stroke:var(--faint);stroke-width:1.3;stroke-dasharray:5 4;fill:none}
svg .frame{fill:none;stroke:var(--border);stroke-width:1}
svg .tx{fill:var(--fg);font:13px "SF Mono",Menlo,Consolas,monospace}
svg .tm{fill:var(--faint);font:11px "SF Mono",Menlo,Consolas,monospace}
svg .tc{fill:var(--fg);font:13px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcb{fill:var(--fg);font:600 14px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcm{fill:var(--muted);font:12px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcf{fill:var(--faint);font:12px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .l1{stroke:var(--s1);stroke-width:2;fill:none} svg .d1{fill:var(--s1);stroke:var(--panel);stroke-width:1.5}
svg .l2{stroke:var(--s2);stroke-width:2;fill:none} svg .d2{fill:var(--s2);stroke:var(--panel);stroke-width:1.5}
svg .l3{stroke:var(--s3);stroke-width:2;fill:none} svg .d3{fill:var(--s3);stroke:var(--panel);stroke-width:1.5}
svg .l4{stroke:var(--s4);stroke-width:2;fill:none} svg .d4{fill:var(--s4);stroke:var(--panel);stroke-width:1.5}
svg .k1{fill:var(--s1)} svg .k2{fill:var(--s2)} svg .k3{fill:var(--s3)} svg .k4{fill:var(--s4)}
svg .goal{fill:var(--fg)}
svg circle.d1:hover,svg circle.d2:hover,svg circle.d3:hover,svg circle.d4:hover{r:6}
"""

esc = lambda t: html.escape(t, quote=False)  # noqa: E731


def sized(svg):
    """按 viewBox 的宽度给 SVG 一个固定宽度：宽屏上不会被放大，窄屏上仍按 max-width:100% 缩小。"""
    vbw = re.search(r'viewBox="0 0 (\d+) \d+"', svg).group(1)
    return svg.replace("<svg ", f'<svg width="{vbw}" ', 1)


def legend(items, x, y=10):
    s = ""
    for nm, k in items:
        s += f'<rect class="k{k}" x="{x}" y="{y}" width="14" height="4" rx="2"/><text class="tc" x="{x + 20}" y="{y + 6}">{nm}</text>'
        x += 20 + 8 * len(nm.encode("gbk")) + 26
    return s


def spread(ys, gap=15, limit=None):
    """直接标注的纵坐标：按顺序往下推，两两至少隔 gap，不重叠；给了 limit，最下面的不超过它（整串往上推）。"""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    if limit is not None and out[order[-1]] > limit:
        out[order[-1]] = limit
        for a, b in zip(order[::-1][1:], order[::-1]):
            out[a] = min(out[a], out[b] - gap)
    return out


def poly(pts):
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)


# ---------------------------------------------------------------- 图 1：山谷（实验 1）
H_V, START = (1.0, 50.0), (-9.0, 1.5)
VALLEY = [("梯度下降", 0.038, 4), ("梯度下降", 0.042, 4), ("动量", 0.01, 2), ("Adam", 0.3, 1)]   # 名字、学习率、颜色


def valley_path(kind, lr, steps=40):
    """和 train_optim.py 的实验 1 一样：从 START 出发走 steps 步，返回每一步的位置和 f。"""
    x, m, v = list(START), [0.0, 0.0], [0.0, 0.0]
    path = [tuple(x)]
    for t in range(1, steps + 1):
        for i in range(2):
            g = H_V[i] * x[i]
            if kind == "梯度下降":
                x[i] -= lr * g
            elif kind == "动量":
                m[i] = 0.9 * m[i] + g
                x[i] -= lr * m[i]
            else:
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                x[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (math.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        path.append(tuple(x))
    return path


def f_v(p):
    return 0.5 * (H_V[0] * p[0] ** 2 + H_V[1] * p[1] ** 2)


def valley_svg():
    PW, PH, GX, GY, S = 350, 120, 30, 66, 26          # 每格宽、高；格子间距；1 个单位 = S 像素（x、y 一样，不变形）
    X0, Y0 = 20, 34
    W, H = X0 * 2 + PW * 2 + GX, Y0 + (PH + GY) * 2 - 10
    s = '<defs>' + "".join(f'<clipPath id="vc{i}"><rect x="0" y="0" width="{PW}" height="{PH}"/></clipPath>' for i in range(4)) + '</defs>'
    for i, (kind, lr, k) in enumerate(VALLEY):
        ox, oy = X0 + (i % 2) * (PW + GX), Y0 + (i // 2) * (PH + GY)
        cx, cy = ox + 10.5 * S, oy + PH / 2                     # 谷底 (0, 0) 在格子里的位置：x 从 −10.5 到 3
        P = lambda p: (cx + p[0] * S - ox, cy - p[1] * S - oy)  # noqa: E731   格子里的坐标
        path = valley_path(kind, lr)
        fs = [f_v(p) for p in path]
        inner = ""
        for c in [0.5, 4, 16, 48, f_v(START)]:
            inner += f'<ellipse class="ctr" cx="{cx - ox:.1f}" cy="{cy - oy:.1f}" rx="{math.sqrt(2 * c) * S:.1f}" ry="{math.sqrt(2 * c / 50) * S:.1f}"/>'
        inner += f'<circle class="goal" cx="{cx - ox:.1f}" cy="{cy - oy:.1f}" r="3"/>'
        pts = [P(p) for p in path]
        out = next((j for j, (x, y) in enumerate(pts) if not (-5 < y < PH + 5)), None)
        if out is not None:                                   # 炸了：只画到跳出画面那一步
            pts = pts[: out + 1]
        inner += f'<path class="l{k}" d="{poly(pts)}" stroke-width="1.6"/>'
        for j, (x, y) in enumerate(pts):
            if -20 < x < PW + 20 and -20 < y < PH + 20:
                inner += f'<circle class="d{k}" cx="{x:.1f}" cy="{y:.1f}" r="{3.2 if j in (0, 40) else 2.2}"><title>第 {j} 步：({path[j][0]:.2f}, {path[j][1]:.2f})，f = {fs[j]:.3g}</title></circle>'
        s += f'<g transform="translate({ox},{oy})"><g clip-path="url(#vc{i})">{inner}</g><rect class="frame" x="0" y="0" width="{PW}" height="{PH}" rx="4"/></g>'
        s += f'<rect class="k{k}" x="{ox}" y="{oy - 15}" width="14" height="4" rx="2"/><text class="tcb" x="{ox + 20}" y="{oy - 9}">{kind}，学习率 {lr:g}</text>'
        end = path[-1]
        note = (f"40 步后 f = {fs[-1]:.3g}，停在 ({end[0]:.2f}, {end[1]:.2f})" if fs[-1] < 1e3
                else f"y 每步乘 −1.1，第 {next(j for j, (_, y) in enumerate(P(q) for q in path) if not 0 <= y <= PH)} 步就跳出了画面；40 步后 f = {fs[-1]:.2g}")
        s += f'<text class="tcm" x="{ox}" y="{oy + PH + 17}">{note}</text>'
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="窄山谷 f = (x² + 50y²)/2 里，梯度下降（学习率 0.038 和 0.042）、'
            f'动量、Adam 各走 40 步的路径">{s}</svg>')


# ---------------------------------------------------------------- 图 1b：动量把同向的梯度攒大、反向的抵消（1.2 节）
def mom_svg(n=20):
    W, H, L, PW, GAP, T, B = 690, 268, 46, 262, 76, 62, 44
    panels = [("梯度一直是 1", [1.0] * n, -0.5, 11, [0, 2, 4, 6, 8, 10], [10]),
              ("梯度 1、−1、1、−1……", [(-1.0) ** j for j in range(n)], -1.3, 1.5, [-1, -0.5, 0, 0.5, 1], [1 / 1.9, -1 / 1.9])]
    s = legend([("梯度下降：每步走 lr × g", 4), ("动量：每步走 lr × m", 2)], L, 8)
    for i, (title, gs, lo, hi, ticks, refs) in enumerate(panels):
        ox = L + i * (PW + GAP)
        X = lambda j: ox + (j - 1) / (n - 1) * PW                    # noqa: E731
        Y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)          # noqa: E731
        m, ms = 0.0, []
        for g in gs:
            m = 0.9 * m + g
            ms.append(m)
        s += f'<text class="tcb" x="{ox}" y="{T - 16}">{title}</text>'
        for v in ticks:
            s += (f'<line class="grid" x1="{ox}" y1="{Y(v):.1f}" x2="{ox + PW}" y2="{Y(v):.1f}"/>'
                  f'<text class="tm" x="{ox - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:g}</text>')
        for j in [1, 5, 10, 15, n]:
            s += f'<text class="tm" x="{X(j):.1f}" y="{H - B + 16}" text-anchor="middle">{j}</text>'
        s += f'<text class="tcm" x="{ox + PW / 2}" y="{H - 8}" text-anchor="middle">第几步</text>'
        for r in refs:
            s += f'<line class="ref" x1="{ox}" y1="{Y(r):.1f}" x2="{ox + PW}" y2="{Y(r):.1f}"/>'
        if i == 0:
            s += f'<text class="tcf" x="{ox + 6}" y="{Y(10) - 6:.1f}">最多到 1 ÷ (1 − 0.9) = 10</text>'
        else:
            s += f'<text class="tcf" x="{ox + PW}" y="{Y(1.5) + 12:.1f}" text-anchor="end">虚线：±0.53</text>'
        for k, vals, nm in [(4, gs, "梯度下降"), (2, ms, "动量")]:
            pts = [(X(j + 1), Y(v)) for j, v in enumerate(vals)]
            s += f'<path class="l{k}" d="{poly(pts)}" stroke-width="1.6"/>'
            for j, ((x, y), v) in enumerate(zip(pts, vals)):
                s += f'<circle class="d{k}" cx="{x:.1f}" cy="{y:.1f}" r="2.4"><title>{nm}，第 {j + 1} 步：梯度 {gs[j]:g}，走 {v:.3g} 个 lr</title></circle>'
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="梯度一直是 1 时，动量每步走的距离从 1 涨到 8.8，越来越接近 10，梯度下降一直是 1；'
            f'梯度一正一负时，梯度下降每步在 +1 和 −1 之间跳，动量前后抵消，最后在 +0.53 和 −0.53 之间来回">{s}</svg>')


# ---------------------------------------------------------------- 图 2：Newton–Schulz 把奇异值推到 1 附近（1.4 节）
NS = (3.4445, -4.7750, 2.0315)


def ns_map(s, n):
    a, b, c = NS
    for _ in range(n):
        s = a * s + b * s ** 3 + c * s ** 5
    return s


def ns_svg():
    W, H, L, R, T, B = 640, 280, 56, 210, 34, 46
    X = lambda i: L + i / 5 * (W - L - R)               # noqa: E731
    Y = lambda v: T + (1.25 - v) / 1.25 * (H - T - B)  # noqa: E731
    s = f'<rect class="band" x="{L}" y="{Y(1.13):.1f}" width="{W - L - R}" height="{Y(0.68) - Y(1.13):.1f}"/>'
    s += f'<text class="tcf" x="{L + 6}" y="{Y(1.13) - 6:.1f}">0.68 – 1.13</text>'
    for v in [0, 0.25, 0.5, 0.75, 1.0, 1.25]:
        s += f'<line class="grid" x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}"/><text class="tm" x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:g}</text>'
    for i in range(6):
        s += f'<text class="tm" x="{X(i):.1f}" y="{H - B + 16}" text-anchor="middle">{i}</text>'
    s += f'<text class="tcm" x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle">迭代第几轮</text>'
    starts = [(3 / math.sqrt(9.01), "s1（白板）", 1), (0.1 / math.sqrt(9.01), "s2（白板）", 2), (0.3, "从 0.3 开始", 3), (0.001, "从 0.001 开始", 4)]
    ends = []
    for s0, nm, k in starts:
        vals = [ns_map(s0, n) for n in range(6)]
        pts = [(X(i), Y(v)) for i, v in enumerate(vals)]
        s += f'<path class="l{k}" d="{poly(pts)}"/>'
        for i, ((x, y), v) in enumerate(zip(pts, vals)):
            s += f'<circle class="d{k}" cx="{x:.1f}" cy="{y:.1f}" r="4"><title>{nm}，第 {i} 轮：{v:.4f}</title></circle>'
        ends.append((pts[-1][1] + 4, f"{nm}：{s0:.4g} → {vals[-1]:.3f}"))
    for y, (_, txt) in zip(spread([e[0] for e in ends], 16), ends):
        s += f'<text class="tc" x="{W - R + 12}" y="{y:.1f}">{txt}</text>'
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Newton–Schulz 迭代 5 轮，几个奇异值一轮一轮怎么变：'
            f'大的压回 1 附近，小的每轮放大约 3.4 倍；从 0.001 开始的，5 轮后才到 0.47">{s}</svg>')


# ---------------------------------------------------------------- 图 3：余弦和 WSD 学习率表（1.5 节）
def lr_cos(st, mx=3e-3, warm=100, total=1000, mn=3e-4):
    if st < warm:
        return mx * (st + 1) / warm
    if st >= total:
        return mn
    return mn + 0.5 * (mx - mn) * (1 + math.cos(math.pi * (st - warm) / (total - warm)))


def lr_wsd(st, mx=3e-3, warm=100, total=1000, dec=200, mn=3e-4):
    if st < warm:
        return mx * (st + 1) / warm
    if st >= total:
        return mn
    return mx if st < total - dec else mx + (mn - mx) * (st - total + dec) / dec


def lr_svg():
    W, H, L, R, T, B = 640, 250, 64, 90, 34, 46
    X = lambda st: L + st / 1000 * (W - L - R)          # noqa: E731
    Y = lambda v: T + (3.2e-3 - v) / 3.2e-3 * (H - T - B)  # noqa: E731
    s = legend([("余弦（Day 6）", 1), ("WSD", 2)], L, 8)
    for v, lab in [(0, "0"), (1e-3, "1e-3"), (2e-3, "2e-3"), (3e-3, "3e-3")]:
        s += f'<line class="grid" x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}"/><text class="tm" x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{lab}</text>'
    for st in [0, 100, 200, 400, 600, 800, 1000]:
        s += f'<text class="tm" x="{X(st):.1f}" y="{H - B + 16}" text-anchor="middle">{st}</text>'
    s += f'<text class="tcm" x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle">第几步</text>'
    for nm, (a, b) in [("预热", (0, 100)), ("平台", (100, 800)), ("降", (800, 1000))]:
        s += f'<text class="tcf" x="{X((a + b) / 2):.1f}" y="{Y(3e-3) - 8:.1f}" text-anchor="middle">{nm}</text>'
    s += f'<line class="ref" x1="{X(800):.1f}" y1="{Y(3.1e-3):.1f}" x2="{X(800):.1f}" y2="{Y(0):.1f}"/>'
    for f, k in [(lr_cos, 1), (lr_wsd, 2)]:
        s += f'<path class="l{k}" d="{poly([(X(st), Y(f(st))) for st in range(0, 1001, 5)])}"/>'
    s += f'<text class="tc" x="{W - R + 8}" y="{Y(3e-4) + 4:.1f}">3e-4</text>'
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="余弦和 WSD 两种学习率表：都先预热 100 步；余弦一路慢慢降，WSD 平台到第 800 步再线性降">{s}</svg>'


# ---------------------------------------------------------------- 训练输出：tools/optim_train_output.txt
OPTS = [("SGD", 4), ("SGD + 动量", 2), ("AdamW", 1), ("Muon", 3)]   # 名字、颜色；和山谷那张图一样：梯度下降黄、动量橙、Adam 蓝


def parse(out):
    def section(start, end):
        i = out.index(start)
        j = out.index(end, i) if end else len(out)
        return out[i:j].strip("\n")

    sec = {"hand": section("0. 手算的例子", "\n\n1. 山谷"), "valley": section("1. 山谷", "\n\n2. 换优化器"),
           "opt": section("2. 换优化器", "\n\n3. 学习率扫一遍"), "sweep": section("3. 学习率扫一遍", "\n\n4. WSD"),
           "wsd": section("4. WSD", "\n\n总用时")}
    line = r"\s+(\d+)\s+学习率 × [\d.]+\s+训练\s+\S+\s+验证 (\d+\.\d+)\s+\d+s$"
    curves = {nm: [(int(a), float(b)) for a, b in re.findall(rf"^   {re.escape(nm)}{line}", sec["opt"], re.M)] for nm, _ in OPTS}
    assert all(len(c) >= 5 for c in curves.values()), {k: len(v) for k, v in curves.items()}
    final = {nm: (float(a), float(b), int(c)) for nm, a, b, c in
             re.findall(r"^   (SGD \+ 动量|SGD|AdamW|Muon)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+) 秒$", sec["opt"], re.M)}
    assert len(final) == 4, final
    spec = {}
    for key, nm in [("梯度", "grad"), ("Muon 的更新", "muon")]:
        m = re.search(rf"^       {key}\s+((?:[\d.e+-]+ ?)+)$", sec["opt"], re.M)
        if m:
            spec[nm] = [float(v) for v in m.group(1).split()]
    lrs = [float(v) for v in re.search(r"^   最大学习率\s+(.*)$", sec["sweep"], re.M).group(1).split()]
    vals = re.search(r"^   验证集 loss\s+(.*)$", sec["sweep"], re.M).group(1).split()
    sweep = [(lr, float(v) if re.match(r"^\d", v) else None) for lr, v in zip(lrs, vals)]
    blown = {float(lr): float(v) for lr, v in re.findall(r"^   AdamW (\S+)\s+\d+\s+学习率 × [\d.]+\s+训练\s+\S+\s+验证 (\d+\.\d+)\s+\d+s$", sec["sweep"], re.M)}
    wsd = [(int(a), float(b)) for a, b in re.findall(rf"^   AdamW WSD{line}", sec["wsd"], re.M)]
    assert len(wsd) >= 10, wsd
    return sec, curves, final, spec, sweep, blown, wsd


def axes(s, L, R, T, B, W, H, lo, hi, step, fmt, Y):
    for i in range(int(round((hi - lo) / step)) + 1):
        v = lo + i * step
        s += f'<line class="grid" x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}"/><text class="tm" x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{fmt(v)}</text>'
    return s


# ---------------------------------------------------------------- 图 4：四种优化器的验证 loss
def curve_svg(curves):
    W, H, L, R, T, B = 640, 300, 50, 150, 40, 44
    st0 = sorted({st for c in curves.values() for st, _ in c if st > 0})[0]
    st1 = max(st for c in curves.values() for st, _ in c)
    vals = [v for c in curves.values() for st, v in c if st >= st0]
    lo, hi = math.floor(min(vals) * 10) / 10, math.ceil(max(vals) * 10) / 10
    X = lambda st: L + (st - st0) / (st1 - st0) * (W - L - R)  # noqa: E731
    Y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)       # noqa: E731
    s = axes("", L, R, T, B, W, H, lo, hi, 0.25 if hi - lo > 1.2 else 0.1, lambda v: f"{v:.2f}", Y)
    for st in range(st0, st1 + 1, st0):
        if st in (st0, st1) or st % (2 * st0) == 0:
            s += f'<text class="tm" x="{X(st):.1f}" y="{H - B + 16}" text-anchor="middle">{st}</text>'
    s += f'<text class="tcm" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">第几步（从第 {st0} 步画起）</text>'
    s += legend(OPTS, L)
    ends = []
    for nm, k in OPTS:
        pts = [(X(st), Y(v), st, v) for st, v in curves[nm] if st >= st0]
        s += f'<path class="l{k}" d="{poly([(x, y) for x, y, _, _ in pts])}"/>'
        for x, y, st, v in pts:
            s += f'<circle class="d{k}" cx="{x:.1f}" cy="{y:.1f}" r="4"><title>{nm}，第 {st} 步：验证 loss {v:.3f}</title></circle>'
        ends.append((pts[-1][1] + 4, f"{nm}：{pts[-1][3]:.3f}"))
    for y, (_, txt) in zip(spread([e[0] for e in ends], gap=19, limit=H - B - 4), ends):
        s += f'<text class="tc" x="{W - R + 12}" y="{y:.1f}">{txt}</text>'
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="四种优化器训练 Day 6 模型的验证 loss：'
            + "，".join(t for _, t in ends) + f'">{s}</svg>')


# ---------------------------------------------------------------- 图 5：梯度矩阵和 Muon 更新的奇异值
def spec_svg(spec):
    W, H, L, R, T, B = 640, 240, 56, 150, 40, 44
    n = len(spec["grad"])
    idx = list(range(1, 128, 16)) + [128]
    assert len(idx) == n, (len(idx), n)
    lo, hi = math.floor(math.log10(min(spec["grad"][-1] / spec["grad"][0], spec["muon"][-1] / spec["muon"][0]))), 0
    X = lambda i: L + (i - 1) / 127 * (W - L - R)                     # noqa: E731
    Y = lambda v: T + (hi - math.log10(v)) / (hi - lo) * (H - T - B)  # noqa: E731
    s = ""
    for e in range(lo, hi + 1):
        s += f'<line class="grid" x1="{L}" y1="{Y(10 ** e):.1f}" x2="{W - R}" y2="{Y(10 ** e):.1f}"/><text class="tm" x="{L - 6}" y="{Y(10 ** e) + 4:.1f}" text-anchor="end">{10 ** e:g}</text>'
    for i in [1, 32, 64, 96, 128]:
        s += f'<text class="tm" x="{X(i):.1f}" y="{H - B + 16}" text-anchor="middle">{i}</text>'
    s += f'<text class="tcm" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">第几个奇异值（从大到小，一共 128 个）</text>'
    s += f'<text class="tcm" x="{L}" y="18">纵轴：是最大的那个的几倍（每格差 10 倍）</text>'
    for key, nm, k in [("grad", "梯度", 4), ("muon", "Muon 的更新", 3)]:
        vs = [v / spec[key][0] for v in spec[key]]
        pts = [(X(i), Y(v)) for i, v in zip(idx, vs)]
        s += f'<path class="l{k}" d="{poly(pts)}"/>'
        for (x, y), i, v in zip(pts, idx, vs):
            s += f'<circle class="d{k}" cx="{x:.1f}" cy="{y:.1f}" r="3.5"><title>{nm}，第 {i} 个：最大的 {v:.3g} 倍</title></circle>'
        s += f'<text class="tc" x="{W - R + 12}" y="{pts[-1][1] + 4:.1f}">{nm}：{vs[-1]:.2g} 倍</text>'
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="第 3 层 up_proj 的梯度矩阵的 128 个奇异值，从大到小，除以最大的：'
            f'梯度最小的是最大的 {spec["grad"][-1] / spec["grad"][0]:.2g} 倍，Muon 正交化以后是 {spec["muon"][-1] / spec["muon"][0]:.2g} 倍">{s}</svg>')


# ---------------------------------------------------------------- 图 6：学习率扫一遍
def sweep_svg(sweep, blown):
    W, H, L, R, T, B = 640, 270, 56, 40, 40, 44
    ok = [v for _, v in sweep if v is not None and v < 3.5]
    lo, hi = math.floor(min(ok) * 4) / 4 - 0.25, 3.0
    lg = [math.log10(lr) for lr, _ in sweep]
    X = lambda lr: L + (math.log10(lr) - min(lg)) / (max(lg) - min(lg)) * (W - L - R)  # noqa: E731
    Y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)                               # noqa: E731
    s = axes("", L, R, T, B, W, H, lo, hi, 0.25, lambda v: f"{v:.2f}", Y)
    for lr, _ in sweep:
        s += f'<text class="tm" x="{X(lr):.1f}" y="{H - B + 16}" text-anchor="middle">{lr:g}</text>'
    s += f'<text class="tcm" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">AdamW 的最大学习率（横轴是对数）</text>'
    pts = [(X(lr), Y(v), lr, v) for lr, v in sweep if v is not None and v <= hi]
    s += f'<path class="l1" d="{poly([(x, y) for x, y, _, _ in pts])}"/>'
    best = min(pts, key=lambda p: p[3])
    for x, y, lr, v in pts:
        s += f'<circle class="d1" cx="{x:.1f}" cy="{y:.1f}" r="5"><title>学习率 {lr:g}：验证 loss {v:.3f}</title></circle>'
        s += f'<text class="tm" x="{x:.1f}" y="{y - 10:.1f}" text-anchor="middle">{v:.3f}</text>'
    s += f'<text class="tcm" x="{best[0]:.1f}" y="{best[1] + 22:.1f}" text-anchor="middle">最好</text>'
    for lr, v in sweep:
        if v is None or v > hi:
            got = blown.get(lr, v)
            x = X(lr)
            s += f'<line class="ref" x1="{x:.1f}" y1="{Y(hi):.1f}" x2="{x:.1f}" y2="{H - B:.1f}"/>'
            s += f'<text class="tc" x="{x - 6:.1f}" y="{Y(hi) + 16:.1f}" text-anchor="end">炸了{f"：{got:.1f}" if got else ""}</text>'
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="AdamW 不同学习率训练 300 步的验证 loss：太小、太大都不好">{s}</svg>'


# ---------------------------------------------------------------- 图 7：WSD 和余弦
def wsd_svg(cos, wsd, decay_start):
    W, H, L, R, T, B = 640, 290, 50, 150, 40, 44
    st0 = cos[2][0]
    st1 = cos[-1][0]
    vals = [v for st, v in cos + wsd if st >= st0]
    lo, hi = math.floor(min(vals) * 10) / 10, math.ceil(max(vals) * 10) / 10
    X = lambda st: L + (st - st0) / (st1 - st0) * (W - L - R)  # noqa: E731
    Y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)       # noqa: E731
    s = axes("", L, R, T, B, W, H, lo, hi, 0.1, lambda v: f"{v:.2f}", Y)
    for st in range(st0, st1 + 1, 100):
        s += f'<text class="tm" x="{X(st):.1f}" y="{H - B + 16}" text-anchor="middle">{st}</text>'
    s += f'<text class="tcm" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">第几步（从第 {st0} 步画起）</text>'
    s += f'<line class="ref" x1="{X(decay_start):.1f}" y1="{T - 4}" x2="{X(decay_start):.1f}" y2="{H - B}"/>'
    s += f'<text class="tcm" x="{X(decay_start) - 6:.1f}" y="{T + 8}" text-anchor="end">WSD 从这里开始降学习率</text>'
    s += legend([("余弦（Day 6）", 1), ("WSD", 2)], L)
    ends = []
    for nm, k, c in [("余弦", 1, cos), ("WSD", 2, wsd)]:
        pts = [(X(st), Y(v), st, v) for st, v in c if st >= st0]
        s += f'<path class="l{k}" d="{poly([(x, y) for x, y, _, _ in pts])}"/>'
        for x, y, st, v in pts:
            s += f'<circle class="d{k}" cx="{x:.1f}" cy="{y:.1f}" r="3.5"><title>{nm}，第 {st} 步：验证 loss {v:.3f}</title></circle>'
        ends.append((pts[-1][1] + 4, f"{nm}：{pts[-1][3]:.3f}"))
    for y, (_, txt) in zip(spread([e[0] for e in ends], gap=19, limit=H - B - 4), ends):
        s += f'<text class="tc" x="{W - R + 12}" y="{y:.1f}">{txt}</text>'
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="AdamW 用余弦和 WSD 两种学习率表的验证 loss：'
            + "，".join(t for _, t in ends) + f'">{s}</svg>')


if __name__ == "__main__":
    import sys
    figs = {"{{VALLEY_SVG}}": valley_svg(), "{{MOM_SVG}}": mom_svg(), "{{NS_SVG}}": ns_svg(), "{{LR_SVG}}": lr_svg()}
    src = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else out_txt
    sec = None
    if Path(src).exists():
        out = open(src, encoding="utf-8").read()
        sec, curves, final, spec, sweep, blown, wsd = parse(out)
        decay_start = int(re.search(r"平台到第 (\d+) 步", sec["wsd"]).group(1))
        figs.update({"{{CURVE_SVG}}": curve_svg(curves), "{{SWEEP_SVG}}": sweep_svg(sweep, blown),
                     "{{WSD_SVG}}": wsd_svg(curves["AdamW"], wsd, decay_start)})
        if spec:
            figs["{{SPEC_SVG}}"] = spec_svg(spec)
    if "--preview" in sys.argv:   # 只把图拼成一页，用来看图：--preview 存到哪里
        body = "".join(f'<h3>{k.strip("{}")}</h3><div class="fig">{sized(v)}</div>' for k, v in figs.items())
        dest = sys.argv[sys.argv.index("--preview") + 1]
    else:
        body = open(body_path, encoding="utf-8").read()
        rep = {k: sized(v) for k, v in figs.items()}
        rep.update({"{{OUT_HAND}}": esc(sec["hand"]), "{{OUT_VALLEY}}": esc(sec["valley"]), "{{OUT_OPT}}": esc(sec["opt"]),
                    "{{OUT_SWEEP}}": esc(sec["sweep"]), "{{OUT_WSD}}": esc(sec["wsd"])})
        for k, v in rep.items():
            assert k in body, k
            body = body.replace(k, v)
        dest = f"{repo}/docs/optim.html"
    assert "{{" not in body, re.findall(r"\{\{[A-Z0-9_]+\}\}", body)
    doc = head + EXTRA + "</style>\n</head>\n<body>\n\n" + body + "\n" + script
    open(dest, "w", encoding="utf-8").write(doc)
    print("wrote", dest, len(doc), "bytes")
