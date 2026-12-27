"""生成 docs/moe.html：样式和脚本取自 docs/day1.html，正文是 tools/moe_body.html，
图（SVG）在本文件里画，训练输出取自 tools/moe_train_output.txt。

用法（在仓库根目录）：
    python train_moe.py --impl solutions.moe_solution > tools/moe_train_output.txt   # 训练输出变了才需要
    python tools/build_moe_html.py
"""
import html
import math
import re
from pathlib import Path

repo = str(Path(__file__).resolve().parent.parent)
body_path, out_txt = f"{repo}/tools/moe_body.html", f"{repo}/tools/moe_train_output.txt"
d1 = open(f"{repo}/docs/day1.html", encoding="utf-8").read()
head = d1[: d1.index("</style>")]
script = d1[d1.index("<script>"):]
head = re.sub(r"<title>.*?</title>", "<title>加餐：混合专家（MoE） · mini-transformer</title>", head)
head = head.replace("h2{break-after:avoid} pre,table,.pipe,.todo{break-inside:avoid}",
                    "h2{break-after:avoid} pre,table,.pipe,.todo,.fig{break-inside:avoid}")
# 4 个专家的颜色：参考调色板的前 4 个（蓝、橙、青、黄），浅色、深色各一套；图里每个专家都写着名字，不只靠颜色
EXTRA = """
/* ---- MoE additions ---- */
:root{--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600}
@media (prefers-color-scheme: dark){:root{--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05}}
.cap{font-size:13px;color:var(--faint);margin-top:4px}
.fig{margin:14px 0 4px;text-align:center}
.fig svg{max-width:100%;height:auto}
.timeline .s1{flex:14} .timeline .s2{flex:18} .timeline .s3{flex:3} .timeline .s4{flex:10}
svg .bx{fill:var(--panel);stroke:var(--border);stroke-width:1.5}
svg .bxn{fill:var(--accent-soft);stroke:var(--accent);stroke-width:1.5}
svg .off{fill:var(--panel);stroke:var(--border);stroke-width:1.2;stroke-dasharray:4 3}
svg .ln{stroke:var(--muted);stroke-width:1.5;fill:none}
svg .lnf{stroke:var(--border);stroke-width:1.2;fill:none;stroke-dasharray:3 3}
svg .lnd{stroke:var(--muted);stroke-width:1.5;fill:none;stroke-dasharray:5 4}
svg .ah{fill:var(--muted)}
svg .add{fill:var(--panel);stroke:var(--muted);stroke-width:1.5}
svg .axis{stroke:var(--border);stroke-width:1}
svg .grid{stroke:var(--border);stroke-width:1;stroke-dasharray:3 3}
svg .ref{stroke:var(--faint);stroke-width:1.3;stroke-dasharray:5 4;fill:none}
svg .tx{fill:var(--fg);font:13px "SF Mono",Menlo,Consolas,monospace}
svg .txb{fill:var(--fg);font:600 15px "SF Mono",Menlo,Consolas,monospace}
svg .tm{fill:var(--faint);font:11px "SF Mono",Menlo,Consolas,monospace}
svg .tc{fill:var(--fg);font:13px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcb{fill:var(--fg);font:600 14px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcm{fill:var(--muted);font:12px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcf{fill:var(--faint);font:12px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .e0{fill:var(--s1)} svg .e1{fill:var(--s2)} svg .e2{fill:var(--s3)} svg .e3{fill:var(--s4)}
svg .eb0{fill:color-mix(in srgb,var(--s1) 14%,var(--panel));stroke:var(--s1);stroke-width:1.8}
svg .eb1{fill:color-mix(in srgb,var(--s2) 14%,var(--panel));stroke:var(--s2);stroke-width:1.8}
svg .eb2{fill:color-mix(in srgb,var(--s3) 14%,var(--panel));stroke:var(--s3);stroke-width:1.8}
svg .eb3{fill:color-mix(in srgb,var(--s4) 14%,var(--panel));stroke:var(--s4);stroke-width:1.8}
svg .cell{fill:var(--panel);stroke:var(--border);stroke-width:1}
svg .l1{stroke:var(--s1);stroke-width:2;fill:none} svg .d1{fill:var(--s1);stroke:var(--panel);stroke-width:2}
svg .l2{stroke:var(--s2);stroke-width:2;fill:none} svg .d2{fill:var(--s2);stroke:var(--panel);stroke-width:2}
svg .l3{stroke:var(--s3);stroke-width:2;fill:none} svg .d3{fill:var(--s3);stroke:var(--panel);stroke-width:2}
svg .k1{fill:var(--s1)} svg .k2{fill:var(--s2)} svg .k3{fill:var(--s3)}
svg circle.d1:hover,svg circle.d2:hover,svg circle.d3:hover{r:6}
"""

esc = lambda t: html.escape(t, quote=False)
EXPERT = ["专家 0", "专家 1", "专家 2", "专家 3"]


def sized(svg):
    """按 viewBox 的宽度给 SVG 一个固定宽度：宽屏上不会被放大，窄屏上仍按 max-width:100% 缩小。"""
    vbw = re.search(r'viewBox="0 0 (\d+) \d+"', svg).group(1)
    return svg.replace("<svg ", f'<svg width="{vbw}" ', 1)


def marker(mid, cls):
    return (f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path class="{cls}" d="M0,0 L10,5 L0,10 z"/></marker>')


# ---------------------------------------------------------------- 白板 1.2、1.3 节的手算
W_R = [[2, 0, 0, 0.5], [0, 2, 0, 0.5], [0, 0, 2, 0], [0, 0, 0, 2]]
FEAT = {"T": [0, 1, 0, 1], "o": [1, 0, 0, 0], " ": [0, 0, 1, 0], "b": [0, 1, 0, 0], "e": [1, 0, 0, 0]}


def route(c):
    z = [sum(w * v for w, v in zip(row, FEAT[c])) for row in W_R]
    ex = [math.exp(v) for v in z]
    return z, [v / sum(ex) for v in ex]


Z_T, P_T = route("T")
assert [round(p, 3) for p in P_T] == [0.074, 0.548, 0.045, 0.333], P_T
TOBE = [(c, *route(c)) for c in "To be"]
PICK = [max(range(4), key=lambda e: p[e]) for _, _, p in TOBE]
assert PICK == [1, 0, 2, 1, 0], PICK


def show(c):
    return "␣" if c == " " else c


# ---------------------------------------------------------------- 图 1：通道（1.1 节）
def channel_svg():
    """上：Day 6 的 SwiGLU，每个字点亮全部通道。下：4 个专家，每个字只点亮一组。"""
    C, G, NG, PER = 13, 3, 4, 8          # 每组画 8 个格子代表 H 个通道
    X0, W = 150, 720
    s = ""
    gw = PER * (C + G)
    # 上：dense
    y = 34
    s += f'<text class="tcb" x="10" y="{y + 10}">Day 6</text><text class="tcm" x="10" y="{y + 28}">1 个 SwiGLU</text>'
    for j in range(PER * 2):
        s += f'<rect class="eb0" x="{X0 + j * (C + G)}" y="{y}" width="{C}" height="{C * 2}" rx="2"/>'
    s += f'<text class="tcm" x="{X0 + PER * 2 * (C + G) + 10}" y="{y + 18}">H 个通道，每个字全部点亮</text>'
    # 下：MoE，两个字各一行
    y0 = 104
    s += f'<text class="tcb" x="10" y="{y0 + 10}">MoE</text><text class="tcm" x="10" y="{y0 + 28}">4 个专家，挑 1 个</text>'
    for g in range(NG):
        gx = X0 + g * (gw + 18)
        s += f'<text class="tc" x="{gx + gw / 2 - 4}" y="{y0 - 8}" text-anchor="middle">{EXPERT[g]}</text>'
    for r, (ch, lit) in enumerate([("T", 1), ("o", 0)]):
        y = y0 + r * 40
        s += f'<text class="txb" x="{X0 - 14}" y="{y + 19}" text-anchor="end">{ch}</text>'
        for g in range(NG):
            gx = X0 + g * (gw + 18)
            for j in range(PER):
                cls = f"eb{g}" if g == lit else "cell"
                s += f'<rect class="{cls}" x="{gx + j * (C + G)}" y="{y}" width="{C}" height="{C * 2}" rx="2"/>'
    s += f'<text class="tcm" x="{X0}" y="{y0 + 96}">4 × H 个通道分成 4 组；"T" 只点亮专家 1 那一组，"o" 只点亮专家 0 那一组。灰的一个乘法也不做</text>'
    H = y0 + 110
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Day 6 的 SwiGLU 每个字点亮全部通道；MoE 把通道分成 4 组，每个字只点亮一组">{s}</svg>'


# ---------------------------------------------------------------- 图 2：路由一个字（1.2 节）
def route_svg():
    W, H = 760, 280
    s = f'<defs>{marker("am1", "ah")}</defs>'
    # 左：x
    s += '<text class="tcm" x="20" y="24">字 "T" 的 x</text>'
    s += '<text class="tx" x="20" y="54">[0, 1, 0, 1]</text>'
    s += '<text class="tcf" x="20" y="74">元音 辅音 空格 大写</text>'
    s += '<rect class="bxn" x="40" y="104" width="76" height="32" rx="6"/><text class="tc" x="78" y="125" text-anchor="middle">路由器</text>'
    s += '<text class="tcf" x="78" y="152" text-anchor="middle">W_r · x，softmax</text>'
    s += '<path class="ln" d="M60,82 L60,100" marker-end="url(#am1)"/>'
    # 中：概率条
    BX, BW, RH = 210, 150, 46
    s += f'<text class="tcm" x="{BX}" y="24">4 个专家的概率</text>'
    for e in range(4):
        y = 40 + e * RH
        w = P_T[e] * BW / 0.6
        chosen = e == 1
        s += f'<rect class="e{e}" x="{BX}" y="{y + 2}" width="{max(w, 2):.1f}" height="18" rx="3" opacity="{1 if e in (1, 3) else 0.45}"><title>{EXPERT[e]}：{P_T[e]:.3f}</title></rect>'
        s += f'<text class="tx" x="{BX + w + 6:.1f}" y="{y + 16}">{P_T[e]:.3f}</text>'
        s += f'<path class="{"ln" if chosen else "lnf"}" d="M{BX + BW + 50},{y + 11} L{BX + BW + 108},{y + 11}"' + (' marker-end="url(#am1)"' if chosen else "") + "/>"
        if chosen:
            s += f'<text class="tcm" x="{BX + BW + 79}" y="{y + 3}" text-anchor="middle">× {P_T[e]:.3f}</text>'
    s += '<path class="ln" d="M120,120 L190,120 L190,62 L204,62" marker-end="url(#am1)"/>'
    # 右：专家
    EX = BX + BW + 114
    for e in range(4):
        y = 40 + e * RH
        on = e == 1
        s += f'<rect class="{f"eb{e}" if on else "off"}" x="{EX}" y="{y - 4}" width="92" height="30" rx="6"/>'
        s += f'<text class="{"tc" if on else "tcf"}" x="{EX + 46}" y="{y + 15}" text-anchor="middle">{EXPERT[e]}</text>'
        s += f'<text class="{"tcm" if on else "tcf"}" x="{EX + 102}" y="{y + 15}">{"算：SwiGLU(x)" if on else "不算"}</text>'
    s += f'<path class="ln" d="M{EX + 196},{40 + RH + 11} L{EX + 230},{40 + RH + 11}" marker-end="url(#am1)"/>'
    s += f'<text class="tx" x="{EX + 236}" y="{40 + RH + 16}">输出</text>'
    s += f'<text class="tcm" x="20" y="{H - 34}">挑 1 个：输出 = 0.548 × 专家₁(x)，只算专家 1。</text>'
    s += f'<text class="tcm" x="20" y="{H - 14}">挑 2 个：再加上 0.333 × 专家₃(x)，算专家 1 和 3。浅色的两个专家（0.074、0.045）怎么都不算。</text>'
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="字 T 经过路由器，4 个专家的概率是 0.074、0.548、0.045、0.333；挑 1 个时只算专家 1">{s}</svg>'


# ---------------------------------------------------------------- 图 3：按专家分组（1.3 节）
def dispatch_svg():
    W, H = 760, 270
    s = f'<defs>{marker("am2", "ah")}</defs>'
    C = 40
    def tok(x, y, ch, e, sub=None):
        out = f'<rect class="eb{e}" x="{x}" y="{y}" width="{C}" height="{C}" rx="6"><title>"{esc(show(ch))}" 挑中{EXPERT[e]}</title></rect>'
        out += f'<text class="txb" x="{x + C / 2}" y="{y + 26}" text-anchor="middle">{esc(show(ch))}</text>'
        if sub is not None:
            out += f'<text class="tm" x="{x + C / 2}" y="{y + C + 14}" text-anchor="middle">{sub}</text>'
        return out
    # 上：原来的顺序
    X0 = 150
    s += '<text class="tcm" x="10" y="44">原来的顺序</text><text class="tcf" x="10" y="62">x：[N, D]</text>'
    for i, (ch, _, _) in enumerate(TOBE):
        s += tok(X0 + i * (C + 14), 24, ch, PICK[i], f"位置 {i}")
    # 中：按专家分组
    s += '<text class="tcm" x="10" y="140">按专家分组</text><text class="tcf" x="10" y="158">x[rows]</text>'
    gx = X0
    for e in range(4):
        rows = [i for i in range(5) if PICK[i] == e]
        n = max(len(rows), 1)
        gw = n * (C + 6) + 14
        s += f'<rect class="{f"eb{e}" if rows else "off"}" x="{gx}" y="112" width="{gw}" height="{C + 16}" rx="8" fill-opacity="0.25"/>'
        for j, i in enumerate(rows):
            s += tok(gx + 7 + j * (C + 6), 120, TOBE[i][0], e)
        if not rows:
            s += f'<text class="tcf" x="{gx + gw / 2}" y="{144}" text-anchor="middle">空</text>'
        s += f'<text class="tc" x="{gx + gw / 2}" y="{112 + C + 36}" text-anchor="middle">{EXPERT[e]}</text>'
        s += f'<text class="tm" x="{gx + gw / 2}" y="{112 + C + 52}" text-anchor="middle">rows = {rows}</text>'
        gx += gw + 26
    s += f'<text class="tcm" x="10" y="{H - 14}">每个专家把分到的字摞成一个矩阵，一次算完；算完乘上权重，用 index_add_ 加回 out 的第 rows 行。专家 3 这一步什么都不算。</text>'
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="To be 5 个字按挑中的专家分组：专家 0 是 o 和 e，专家 1 是 T 和 b，专家 2 是空格，专家 3 没有字">{s}</svg>'


# ---------------------------------------------------------------- 图 4：一层 MoE 加上 loss 的整条链路（1.4 节）
def flow_svg():
    """上面一条是输出：x 分给专家，乘上 weights 加回去，最后到交叉熵。下面一条是 aux：P 和 f 乘起来。
    实线有梯度，虚线没有（idx 是挑出来的编号，f 是数出来的）。"""
    W, H, BH = 790, 428, 44
    s = f'<defs>{marker("am4", "ah")}</defs>'

    def box(x, y, w, top, sub, cls="bx", mono=True):
        out = f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{BH}" rx="6"/>'
        out += f'<text class="{"tx" if mono else "tc"}" x="{x + w / 2}" y="{y + 19}" text-anchor="middle">{top}</text>'
        return out + f'<text class="tm" x="{x + w / 2}" y="{y + 35}" text-anchor="middle">{sub}</text>'

    def arrow(d, dashed=False):
        return f'<path class="{"lnd" if dashed else "ln"}" d="{d}" marker-end="url(#am4)"/>'

    A, B, C, D = 24, 124, 214, 294                 # 四排的上沿
    R0, RW = 640, 140                              # 右边一列：out、交叉熵、loss
    s += box(10, B, 70, "x", "[N, D]")
    s += box(108, B, 120, "路由器", "W_r·x → softmax", cls="bxn", mono=False)
    s += box(256, B, 80, "probs", "[N, E]")
    s += box(364, B, 80, "topk", "挑 k 个")
    s += box(472, B, 130, "weights、idx", "[N, k]")
    s += box(472, A, 130, "专家", "只算挑中的", mono=False)
    s += box(R0, A, RW, "out", "[N, D]")
    s += box(R0, B, RW, "交叉熵", "过完后面几层", mono=False)
    s += box(256, C, 80, "P", "[E]")
    s += box(364, C, 80, "aux", "E·Σ f·P")
    s += box(472, C, 130, "f", "[E]")
    s += box(R0, D, RW, "loss", "CE + 0.01 × Σ aux")
    m = BH / 2
    # 输出这条路
    s += arrow(f"M80,{B + m} L104,{B + m}") + arrow(f"M228,{B + m} L252,{B + m}")
    s += arrow(f"M336,{B + m} L360,{B + m}") + arrow(f"M444,{B + m} L468,{B + m}")
    s += arrow(f"M45,{B} L45,{A + m} L468,{A + m}")
    s += f'<text class="tcf" x="258" y="{A + m - 7}" text-anchor="middle">x[rows]：每个专家只拿分到它的那几行</text>'
    s += arrow(f"M537,{B} L537,{A + BH + 4}")
    s += f'<text class="tcm" x="529" y="{B - 22}" text-anchor="end">① 按 idx 分组，输出乘上 weights</text>'
    s += arrow(f"M602,{A + m} L636,{A + m}")
    s += arrow(f"M{R0 + RW / 2},{A + BH} L{R0 + RW / 2},{B - 4}")
    s += f'<text class="tcf" x="{R0 + RW / 2 + 8}" y="{B - 22}">加回残差流</text>'
    # aux 这条路
    s += arrow(f"M296,{B + BH} L296,{C - 4}")
    s += f'<text class="tcm" x="288" y="{C - 14}" text-anchor="end">② 按字平均</text>'
    s += arrow(f"M537,{B + BH} L537,{C - 4}", dashed=True)
    s += f'<text class="tcf" x="545" y="{C - 14}">idx 数一数，÷ N·k</text>'
    s += arrow(f"M336,{C + m} L360,{C + m}") + arrow(f"M472,{C + m} L448,{C + m}", dashed=True)
    s += arrow(f"M404,{C + BH} L404,{D + m} L{R0 - 4},{D + m}")
    s += f'<text class="tcf" x="522" y="{D + m - 8}" text-anchor="middle">6 层的 aux 加起来</text>'
    s += arrow(f"M{R0 + RW / 2},{B + BH} L{R0 + RW / 2},{D - 4}")
    # 图例和说明
    y = D + BH + 34
    s += f'<path class="ln" d="M10,{y - 4} L44,{y - 4}"/><text class="tcm" x="52" y="{y}">有梯度</text>'
    s += f'<path class="lnd" d="M120,{y - 4} L154,{y - 4}"/><text class="tcm" x="162" y="{y}">没有梯度：idx 是挑出来的编号，f 是数出来的</text>'
    s += f'<text class="tcm" x="10" y="{y + 24}">路由器的梯度有两条路：① 交叉熵经过 weights 回来，教它挑合适的专家；</text>'
    s += f'<text class="tcm" x="10" y="{y + 44}">② aux 经过 P 回来，教它分得平均。只有 ②、没有 ①（比如 weights.detach()），路由器只会"分平均"。</text>'
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="一层 MoE 和 loss 的整条链路：x 经过路由器得到 probs，topk 挑出 weights 和 idx；'
            f'专家只算分到的字，输出乘上 weights 加回残差流，最后算交叉熵；probs 按字平均得到 P，idx 数一数得到 f，'
            f'aux 等于 E 乘 f 和 P 的点积；loss 等于交叉熵加 0.01 乘 6 层 aux 的和">{s}</svg>')


# ---------------------------------------------------------------- 训练输出：tools/moe_train_output.txt
def parse(out):
    def section(start, end):
        i = out.index(start)
        j = out.index(end, i) if end else len(out)
        return out[i:j].strip("\n")

    sec = {"hand": section("0. 手算的例子", "\n\n1. 正式训练"), "big": section("1. 正式训练", "\n\n2. 不加"),
           "noaux": section("2. 不加", "\n\n3. 专家分工"), "spec": section("3. 专家分工", "\n\n总用时")}
    curves = {"小 dense": [], "MoE": []}
    for nm, st, va in re.findall(r"^   (小 dense|MoE)\s+(\d+)\s+训练\s+\S+\s+验证 (\d\.\d+)\s+\d+s$", sec["big"], re.M):
        curves[nm].append((int(st), float(va)))
    assert len(curves["小 dense"]) == len(curves["MoE"]) >= 5, curves
    final = {nm: (float(a), float(b)) for nm, a, b in
             re.findall(r"^     (小 dense|MoE|Day 6)\s+(\d\.\d+)\s+(\d\.\d+)\s+-?\d\.\d+$", sec["big"], re.M)}
    assert len(final) == 3, final
    vec = lambda t: [float(v) for v in t.split(",")]
    loads = [(vec(a), vec(b)) for _, a, b in re.findall(r"^   第 (\d) 层 \[(.*?)\]\s+\[(.*?)\]", sec["noaux"], re.M)]
    assert len(loads) == 6, loads
    spec = {}
    for blk in re.split(r"\n   (?=第 \d 层：)", sec["spec"])[1:]:
        layer = int(re.match(r"第 (\d) 层", blk).group(1))
        rows = [(g, [int(v) / 100 for v in re.findall(r"(\d+)%", rest)])
                for g, rest in re.findall(r"^     (\S+)((?:\s+\d+%)+)$", blk, re.M)]
        tops = re.findall(r"^       专家 (\d)（(\d+)%）：(.*)$", blk, re.M)
        spec[layer] = (rows, tops)
    assert sorted(spec) == [1, 6] and all(len(r) == 6 for r, _ in spec.values()), spec
    return sec, curves, final, loads, spec


def day6_curve():
    """Day 6 的训练记录（tools/day6_train_output.txt）：每 250 步一次的验证 loss，和这里一样每段 128 个字。"""
    t = open(f"{repo}/tools/day6_train_output.txt", encoding="utf-8").read()
    big = t[t.index("3. 正式训练"):]
    pts = [(int(a), float(c)) for a, b, c in re.findall(r"\n   (\d+)\s+\S+\s+(\S+)\s+(\d\.\d+)\s+\S+\s+\d+s", big)]
    assert len(pts) == 9, pts
    return pts


def nice_step(span, n=6):
    """刻度间隔：0.02、0.05、0.1、0.2、0.5……里，让刻度不超过 n 个的最小一个。"""
    for st in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
        if span / st <= n:
            return st
    return 2.0


def spread(ys, gap=15):
    """直接标注的纵坐标：按顺序往下推，两两至少隔 gap，不重叠。"""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    return out


def legend(items, x, y=10):
    s = ""
    for nm, k in items:
        s += f'<rect class="k{k}" x="{x}" y="{y}" width="14" height="4" rx="2"/><text class="tc" x="{x + 20}" y="{y + 6}">{nm}</text>'
        x += 20 + 8 * len(nm.encode("gbk")) + 26
    return s


MODELS = [("小 dense", 3), ("MoE", 1), ("Day 6", 2)]   # 名字、颜色（l1–l3）


# ---------------------------------------------------------------- 图 4：三个模型的验证 loss 曲线
def curve_svg(curves, d6pts):
    W, H, L, R, T, B = 640, 290, 56, 150, 40, 40
    data = {"小 dense": curves["小 dense"], "MoE": curves["MoE"], "Day 6": d6pts}
    steps = sorted({st for pts in data.values() for st, _ in pts if st > 0})
    st0, st1 = steps[0], steps[-1]
    vals = [v for pts in data.values() for st, v in pts if st >= st0]
    lo, hi = math.floor(min(vals) * 20) / 20 - 0.02, math.ceil(max(vals) * 20) / 20
    X = lambda st: L + (st - st0) / (st1 - st0) * (W - L - R)
    Y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    s = ""
    st_ = nice_step(hi - lo)
    lo = math.floor(lo / st_) * st_
    for i in range(int(round((hi - lo) / st_)) + 1):
        v = lo + i * st_
        s += f'<line class="grid" x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}"/>'
        s += f'<text class="tm" x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.2f}</text>'
    for st in steps:
        if st in (st0, st1) or st % 500 == 0:
            s += f'<text class="tm" x="{X(st):.1f}" y="{H - B + 16}" text-anchor="middle">{st}</text>'
    s += f'<text class="tcm" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">第几步（从第 {st0} 步画起）</text>'
    s += legend(MODELS, L)
    ends = {}
    for nm, k in MODELS:
        pts = [(X(st), Y(v), st, v) for st, v in data[nm] if st >= st0]
        s += f'<path class="l{k}" d="M' + " L".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts) + '"/>'
        for x, y, st, v in pts:
            s += f'<circle class="d{k}" cx="{x:.1f}" cy="{y:.1f}" r="4.5"><title>{nm}，第 {st} 步：验证 loss {v:.3f}</title></circle>'
        ends[nm] = (pts[-1][1], pts[-1][3])
    ys = spread([ends[nm][0] + 4 for nm, _ in MODELS])
    for (nm, k), y in zip(MODELS, ys):
        s += f'<text class="tc" x="{W - R + 12}" y="{y:.1f}">{nm}：{ends[nm][1]:.3f}</text>'
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="小 dense、MoE、Day 6 三个模型训练时的验证 loss，'
            f'最后分别是 {ends["小 dense"][1]:.3f}、{ends["MoE"][1]:.3f}、{ends["Day 6"][1]:.3f}">{s}</svg>')


# ---------------------------------------------------------------- 图 5：训练集、验证集 loss，中间的线是差
def gap_svg(final):
    W, L, R, T, RH = 640, 100, 30, 46, 44
    H = T + RH * 3 + 34
    vals = [v for pair in final.values() for v in pair]
    st_ = nice_step(max(vals) - min(vals) + 0.1, 8)
    lo, hi = math.floor((min(vals) - 0.6 * st_) / st_) * st_, math.ceil((max(vals) + 0.6 * st_) / st_) * st_   # 两头留出写数字的地方
    X = lambda v: L + (v - lo) / (hi - lo) * (W - L - R)
    s = ""
    for i in range(int(round((hi - lo) / st_)) + 1):
        v = lo + i * st_
        s += f'<line class="grid" x1="{X(v):.1f}" y1="{T - 6}" x2="{X(v):.1f}" y2="{T + RH * 3}"/>'
        s += f'<text class="tm" x="{X(v):.1f}" y="{T + RH * 3 + 16}" text-anchor="middle">{v:.2f}</text>'
    s += f'<text class="tcm" x="{(L + W - R) / 2}" y="{H - 4}" text-anchor="middle">loss（越往左越好）</text>'
    s += ('<circle class="dot0" cx="66" cy="16" r="5"/><text class="tc" x="76" y="21">训练集</text>'
          '<circle class="dot1" cx="150" cy="16" r="5"/><text class="tc" x="160" y="21">验证集</text>'
          '<text class="tcm" x="226" y="21">两点之间的距离 = 背书背了多少</text>')
    for i, (nm, k) in enumerate(MODELS):
        y = T + RH * i + RH / 2
        tr, va = final[nm]
        s += f'<text class="tc" x="{L - 12}" y="{y + 5:.1f}" text-anchor="end">{nm}</text>'
        s += f'<line class="l{k}" x1="{X(tr):.1f}" y1="{y:.1f}" x2="{X(va):.1f}" y2="{y:.1f}"/>'
        s += f'<circle class="d{k}" cx="{X(tr):.1f}" cy="{y:.1f}" r="5.5"><title>{nm}：训练集 {tr:.3f}</title></circle>'
        s += f'<circle class="h{k}" cx="{X(va):.1f}" cy="{y:.1f}" r="5.5"><title>{nm}：验证集 {va:.3f}</title></circle>'
        s += f'<text class="tm" x="{X(min(tr, va)) - 10:.1f}" y="{y + 4:.1f}" text-anchor="end">{min(tr, va):.3f}</text>'
        s += f'<text class="tm" x="{X(max(tr, va)) + 10:.1f}" y="{y + 4:.1f}">{max(tr, va):.3f}</text>'
    return f'<svg viewBox="0 0 {W} {H:.0f}" role="img" aria-label="三个模型训练完在训练集和验证集上的 loss">{s}</svg>'


def stack(x0, y, w, h, shares, tip):
    """一条 100% 的横条，按专家上色，块之间留 2px 的缝。"""
    s, x = "", x0
    for e, v in enumerate(shares):
        seg = v * w
        if seg >= 0.5:
            s += (f'<rect class="e{e}" x="{x + 1:.1f}" y="{y}" width="{max(seg - 2, 0.8):.1f}" height="{h}" rx="2">'
                  f'<title>{tip}，{EXPERT[e]}：{v:.0%}</title></rect>')
        x += seg
    top = max(range(len(shares)), key=lambda e: shares[e])
    s += f'<rect class="e{top}" x="{x0 + w + 6:.1f}" y="{y + h / 2 - 4:.1f}" width="8" height="8" rx="2"/>'
    s += f'<text class="tm" x="{x0 + w + 18:.1f}" y="{y + h / 2 + 4:.1f}">最多 {shares[top]:.0%}</text>'
    return s


def expert_legend(x, y):
    s = ""
    for e in range(4):
        s += f'<rect class="e{e}" x="{x}" y="{y}" width="12" height="12" rx="2"/><text class="tc" x="{x + 18}" y="{y + 11}">{EXPERT[e]}</text>'
        x += 86
    return s


# ---------------------------------------------------------------- 图 6：每一层的负载，加不加负载均衡
def load_svg(loads, steps_on, steps_off):
    W, L, T, RH, BH, GAP = 640, 64, 62, 30, 20, 86
    bw = (W - L - GAP - 80) / 2
    H = T + RH * len(loads) + 10
    s = expert_legend(L, 8)
    s += f'<text class="tcb" x="{L + bw / 2:.1f}" y="{T - 12}" text-anchor="middle">加负载均衡（{steps_on} 步）</text>'
    s += f'<text class="tcb" x="{L + bw + GAP + bw / 2:.1f}" y="{T - 12}" text-anchor="middle">不加（{steps_off} 步）</text>'
    for i, (on, off) in enumerate(loads):
        y = T + RH * i
        s += f'<text class="tc" x="{L - 10}" y="{y + BH / 2 + 5}" text-anchor="end">第 {i + 1} 层</text>'
        s += stack(L, y, bw, BH, on, f"加负载均衡，第 {i + 1} 层")
        s += stack(L + bw + GAP, y, bw, BH, off, f"不加，第 {i + 1} 层")
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="每一层每个专家分到几成的字：加负载均衡时大致平均，不加时挤到一个专家">{s}</svg>'


# ---------------------------------------------------------------- 图 7：每一类字分到哪个专家
def spec_svg(spec):
    W, L, T, RH, BH, GAP = 640, 80, 62, 28, 18, 86
    bw = (W - L - GAP - 80) / 2
    rows1, rows6 = spec[1][0], spec[6][0]
    H = T + RH * len(rows1) + 10
    s = expert_legend(L, 8)
    s += f'<text class="tcb" x="{L + bw / 2:.1f}" y="{T - 12}" text-anchor="middle">第 1 层</text>'
    s += f'<text class="tcb" x="{L + bw + GAP + bw / 2:.1f}" y="{T - 12}" text-anchor="middle">第 6 层</text>'
    for i, ((g, a), (_, b)) in enumerate(zip(rows1, rows6)):
        y = T + RH * i
        s += f'<text class="tc" x="{L - 10}" y="{y + BH / 2 + 5}" text-anchor="end">{g}</text>'
        s += stack(L, y, bw, BH, a, f"第 1 层，{g}")
        s += stack(L + bw + GAP, y, bw, BH, b, f"第 6 层，{g}")
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="验证集上每一类字分到各个专家的比例，第 1 层和第 6 层">{s}</svg>'


EXTRA += """
svg .dot0{fill:var(--muted)} svg .dot1{fill:var(--panel);stroke:var(--muted);stroke-width:2}
svg .h1{fill:var(--panel);stroke:var(--s1);stroke-width:2.2} svg .h2{fill:var(--panel);stroke:var(--s2);stroke-width:2.2}
svg .h3{fill:var(--panel);stroke:var(--s3);stroke-width:2.2}
svg rect.e0:hover,svg rect.e1:hover,svg rect.e2:hover,svg rect.e3:hover{opacity:.8}
"""


if __name__ == "__main__":
    import sys
    out = open(sys.argv[1] if len(sys.argv) > 1 else out_txt, encoding="utf-8").read()
    sec, curves, final, loads, spec = parse(out)
    steps_on = curves["MoE"][-1][0]
    steps_off = int(re.search(r"训练 (\d+) 步。", sec["noaux"]).group(1))
    figs = {"{{CHANNEL_SVG}}": channel_svg(), "{{ROUTE_SVG}}": route_svg(), "{{DISPATCH_SVG}}": dispatch_svg(), "{{FLOW_SVG}}": flow_svg(),
            "{{CURVE_SVG}}": curve_svg(curves, day6_curve()), "{{GAP_SVG}}": gap_svg(final),
            "{{LOAD_SVG}}": load_svg(loads, steps_on, steps_off), "{{SPEC_SVG}}": spec_svg(spec)}
    if not Path(body_path).exists() or "--preview" in sys.argv:   # 没有正文时：只把图拼成一页，用来看图
        body = "".join(f'<h3>{k.strip("{}")}</h3><div class="fig">{sized(v)}</div>' for k, v in figs.items())
        dest = sys.argv[sys.argv.index("--preview") + 1] if "--preview" in sys.argv else f"{repo}/docs/moe_figs_preview.html"
    else:
        body = open(body_path, encoding="utf-8").read()
        rep = {k: sized(v) for k, v in figs.items()}
        rep.update({"{{OUT_HAND}}": esc(sec["hand"]), "{{OUT_BIG}}": esc(sec["big"]),
                    "{{OUT_NOAUX}}": esc(sec["noaux"]), "{{OUT_SPEC}}": esc(sec["spec"])})
        for k, v in rep.items():
            assert k in body, k
            body = body.replace(k, v)
        dest = f"{repo}/docs/moe.html"
    assert "{{" not in body, re.findall(r"\{\{[A-Z0-9_]+\}\}", body)
    doc = head + EXTRA + "</style>\n</head>\n<body>\n\n" + body + "\n" + script
    open(dest, "w", encoding="utf-8").write(doc)
    print("wrote", dest, len(doc), "bytes")
