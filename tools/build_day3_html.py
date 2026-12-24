"""生成 docs/day3.html：样式和脚本取自 docs/day1.html，正文是 tools/day3_body.html，
图（SVG）在本文件里画，训练输出取自 tools/day3_train_output.txt。

用法（在仓库根目录）：
    python train_day3.py --impl solutions.day3_solution > tools/day3_train_output.txt   # 训练输出变了才需要
    python tools/build_day3_html.py
"""
import html
import math
import random
import re
from pathlib import Path

repo = str(Path(__file__).resolve().parent.parent)
body_path, out_txt = f"{repo}/tools/day3_body.html", f"{repo}/tools/day3_train_output.txt"
d1 = open(f"{repo}/docs/day1.html", encoding="utf-8").read()
head = d1[: d1.index("</style>")]
script = d1[d1.index("<script>"):]
head = re.sub(r"<title>.*?</title>", "<title>Day 3：因果自注意力（单头） · mini-transformer</title>", head)
head = head.replace("h2{break-after:avoid} pre,table,.pipe,.todo{break-inside:avoid}",
                    "h2{break-after:avoid} pre,table,.pipe,.todo,.ladder,.fig{break-inside:avoid}")
EXTRA = """
/* ---- Day 3 additions ---- */
.cap{font-size:13px;color:var(--faint);margin-top:4px}
.ladder{margin:12px 0 2px;background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:10px 14px}
.lrow{display:grid;grid-template-columns:150px 1fr 56px;gap:10px;align-items:center;padding:3px 0;font-size:14px}
.lrow .p{text-align:right;font-variant-numeric:tabular-nums;font-family:"SF Mono",Menlo,Consolas,monospace;font-size:13px}
.lbar{height:16px;border-radius:4px;background:var(--accent)}
.lbar.bad{background:var(--warn-bd)} .lbar.floor{background:var(--faint)}
.lbar.next{background:repeating-linear-gradient(45deg,var(--accent-soft),var(--accent-soft) 6px,var(--border) 6px,var(--border) 12px);border:1px dashed var(--accent)}
.lrow.ceil{border-top:1px dashed var(--border);margin-top:4px;padding-top:7px;color:var(--muted)}
.ok{color:var(--ok);font-weight:700} .bad{color:var(--warn-bd);font-weight:700}
.fig{margin:14px 0;text-align:center}
.fig svg{max-width:100%;height:auto}
svg .bx{fill:var(--panel);stroke:var(--border);stroke-width:1.5}
svg .bxa{fill:var(--accent-soft);stroke:var(--accent);stroke-width:1.5}
svg .ln{stroke:var(--muted);stroke-width:1.5;fill:none}
svg .ah{fill:var(--muted)}
svg .tx{fill:var(--fg);font:13px "SF Mono",Menlo,Consolas,monospace}
svg .tm{fill:var(--faint);font:11px "SF Mono",Menlo,Consolas,monospace}
svg .axis{stroke:var(--border);stroke-width:1}
svg .fut{fill:none;stroke:var(--faint);stroke-width:1.5;stroke-dasharray:5 4}
svg .hlbox{fill:var(--accent-soft);stroke:var(--accent);stroke-width:2.5}
svg .stream{stroke:var(--accent);stroke-width:6;stroke-linecap:round}
svg .frame{fill:none;stroke:var(--muted);stroke-width:1.2;stroke-dasharray:6 5}
svg .plus{fill:var(--panel);stroke:var(--accent);stroke-width:2}
svg .tc{fill:var(--fg);font:13px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcb{fill:var(--fg);font:600 14px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcm{fill:var(--muted);font:12px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .today{fill:var(--accent);font:600 12px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .att{stroke:var(--c4);stroke-width:2;fill:none}
svg .aho{fill:var(--c4)}
svg .cell{fill:var(--accent)}
svg .cellbg{fill:var(--panel);stroke:var(--border);stroke-width:1}
svg .blocked{fill:var(--border);opacity:.55}
svg .sbar{fill:var(--accent)}
svg .sbarhi{fill:var(--warn-bd)}
h4{font-size:17px;margin:28px 0 8px}
.timeline .s1{flex:12} .timeline .s2{flex:23} .timeline .s3{flex:3} .timeline .s4{flex:7}
details.more>summary{color:var(--accent);font-weight:600}
nav.toc a.sub2{padding-left:36px;font-size:12px}
"""


def marker(mid, cls):
    return (f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path class="{cls}" d="M0,0 L10,5 L0,10 z"/></marker>')


def plus(cx, cy):
    return (f'<circle class="plus" cx="{cx}" cy="{cy}" r="13"/>'
            f'<text class="today" x="{cx}" y="{cy + 5}" text-anchor="middle" style="font-size:17px">+</text>')


def sublayer(y, label2, cls2, cap2, tag, tag_cls):
    """从残差流在高度 y 处分出一支：RMSNorm -> 子层 -> 加回残差流。"""
    bold = cls2 == "hlbox"
    return f"""
<path class="ln" d="M150,{y} H198" marker-end="url(#ahA)"/>
<rect class="bx" x="200" y="{y - 17}" width="100" height="34" rx="6"/><text class="tx" x="250" y="{y + 5}" text-anchor="middle">RMSNorm</text>
<path class="ln" d="M300,{y} H328" marker-end="url(#ahA)"/>
<rect class="{cls2}" x="330" y="{y - 17}" width="150" height="34" rx="6"/><text class="{'tcb' if bold else 'tc'}" x="405" y="{y + 5}" text-anchor="middle">{label2}</text>
<text class="tcm" x="405" y="{y + 36}" text-anchor="middle">{cap2}</text>
<path class="ln" d="M480,{y} H505 V{y + 62} H166" marker-end="url(#ahA)"/>
{plus(150, y + 62)}
<text class="{tag_cls}" x="614" y="{y + 5}">{tag}</text>"""


ARCH_SVG = f"""<svg viewBox="0 0 690 590" role="img" aria-label="今天的模型：Embedding，一个 block（RMSNorm 加因果自注意力、RMSNorm 加 SwiGLU，各自加回残差流），最后 RMSNorm 和 LM Head。今天写的是注意力子层">
<defs>{marker("ahA", "ah")}</defs>
<text class="tx" x="150" y="20" text-anchor="middle">idx [B, T]</text>
<path class="ln" d="M150,26 V42" marker-end="url(#ahA)"/>
<rect class="bx" x="85" y="44" width="130" height="34" rx="6"/><text class="tx" x="150" y="66" text-anchor="middle">Embedding</text>
<text class="tcm" x="614" y="66">Day 1</text>
<line class="stream" x1="150" y1="82" x2="150" y2="428"/>
<text class="tcm" x="162" y="106">残差流 x  [B, T, D]</text>
<rect class="frame" x="40" y="120" width="560" height="258" rx="12"/>
{sublayer(152, "因果自注意力", "hlbox", "位置之间搬运信息", "今天", "today")}
{sublayer(262, "SwiGLU（MLP）", "bx", "每个位置内部加工", "Day 2", "tcm")}
<text class="tcm" x="168" y="366">以上是 1 个 block。今天只用 1 层</text>
<rect class="bx" x="70" y="432" width="160" height="34" rx="6"/><text class="tc" x="150" y="454" text-anchor="middle">RMSNorm（norm_f）</text>
<text class="tcm" x="614" y="454">Day 2</text>
<path class="ln" d="M150,466 V484" marker-end="url(#ahA)"/>
<rect class="bx" x="85" y="486" width="130" height="34" rx="6"/><text class="tx" x="150" y="508" text-anchor="middle">LM Head</text>
<text class="tcm" x="614" y="508">Day 1</text>
<path class="ln" d="M150,520 V538" marker-end="url(#ahA)"/>
<text class="tx" x="150" y="556" text-anchor="middle">logits [B, T, V]</text>
<rect class="hlbox" x="40" y="572" width="18" height="12" rx="3"/><text class="tcm" x="64" y="583">今天写的</text>
<rect class="bx" x="140" y="572" width="18" height="12" rx="3"/><text class="tcm" x="164" y="583">前两天写好的</text>
</svg>"""


def pos_panel(x0, title, attention):
    cols = [x0 + 70, x0 + 165, x0 + 260]
    seen = ["c", "c a", "c a t"] if attention else ["c", "a", "t"]
    out = f'<text class="tcb" x="{x0 + 165}" y="22" text-anchor="middle">{title}</text>'
    for j, (cx, tokc) in enumerate(zip(cols, "cat")):
        out += (f'<text class="tc" x="{cx}" y="58" text-anchor="middle">{"看到 " if attention else "只看到 "}{seen[j]}</text>'
                f'<path class="ln" d="M{cx},108 V70" marker-end="url(#ahP)"/>'
                f'<rect class="{"hlbox" if attention else "bx"}" x="{cx - 35}" y="110" width="70" height="32" rx="6"/>'
                f'<text class="tx" x="{cx}" y="131" text-anchor="middle">{"注意力" if attention else "MLP"}</text>'
                f'<path class="ln" d="M{cx},200 V146" marker-end="url(#ahP)"/>'
                f'<rect class="bx" x="{cx - 20}" y="200" width="40" height="30" rx="6"/><text class="tx" x="{cx}" y="220" text-anchor="middle">{tokc}</text>')
        if attention:
            for i in range(j):
                out += f'<path class="att" d="M{cols[i] + 6 + 10 * (j - i - 1)},200 L{cx - 10 - 14 * (j - i - 1)},148" marker-end="url(#ahO)"/>'
    cap = "橙色斜线：后面的位置从前面搬信息，从不反过来" if attention else "每一列各算各的，列与列之间没有连线"
    out += f'<text class="tcm" x="{x0 + 165}" y="258" text-anchor="middle">{cap}</text>'
    return out


POS_SVG = f"""<svg viewBox="0 0 700 270" role="img" aria-label="左：Day 2 只有 MLP，每个位置只看得到自己；右：今天加了注意力，后面的位置能看到前面">
<defs>{marker("ahP", "ah")}{marker("ahO", "aho")}</defs>
{pos_panel(0, "Day 2：只有 MLP", False)}
<line class="axis" x1="350" y1="10" x2="350" y2="262"/>
{pos_panel(370, "今天：先注意力，再 MLP", True)}
</svg>"""


def grid(x0, y0, rows, cols, vals, cw=64, ch=40, label_rows=None, label_cols=None, blocked_text="挡住"):
    """权重矩阵热图：vals[i][j] 为 None 表示被 mask 挡住。"""
    out = ""
    if label_cols:
        for j, c in enumerate(label_cols):
            out += f'<text class="tcm" x="{x0 + j * cw + cw / 2}" y="{y0 - 8}" text-anchor="middle">{c}</text>'
    for i in range(rows):
        if label_rows:
            out += f'<text class="tc" x="{x0 - 10}" y="{y0 + i * ch + ch / 2 + 5}" text-anchor="end">{label_rows[i]}</text>'
        for j in range(cols):
            x, y, v = x0 + j * cw, y0 + i * ch, vals[i][j]
            out += f'<rect class="cellbg" x="{x}" y="{y}" width="{cw}" height="{ch}"/>'
            if v is None:
                out += (f'<rect class="blocked" x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}"/>'
                        f'<text class="tm" x="{x + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle">{blocked_text}</text>')
            else:
                num, txt = v
                out += (f'<rect class="cell" x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" opacity="{0.12 + 0.75 * num:.2f}"/>'
                        f'<text class="tx" x="{x + cw / 2}" y="{y + ch / 2 + 5}" text-anchor="middle">{txt}</text>')
    return out


def column(x0, y0, vals, cw=64, ch=40, title=""):
    out = f'<text class="tcm" x="{x0 + cw / 2}" y="{y0 - 8}" text-anchor="middle">{title}</text>' if title else ""
    for i, t in enumerate(vals):
        out += (f'<rect class="bx" x="{x0}" y="{y0 + i * ch}" width="{cw}" height="{ch}"/>'
                f'<text class="tx" x="{x0 + cw / 2}" y="{y0 + i * ch + ch / 2 + 5}" text-anchor="middle">{t}</text>')
    return out


AVG_SVG = f"""<svg viewBox="0 0 620 180" role="img" aria-label="求平均的权重矩阵是下三角的：第一行 1，第二行一半一半，第三行各三分之一；乘以 v = 3, 6, 9 得到 3, 4.5, 6">
{grid(90, 30, 3, 3, [[(1, "1"), None, None], [(0.5, "1/2"), (0.5, "1/2"), None], [(1 / 3, "1/3"), (1 / 3, "1/3"), (1 / 3, "1/3")]],
      label_rows=["位置 0", "位置 1", "位置 2"], label_cols=["看 0", "看 1", "看 2"], blocked_text="0")}
<text class="tx" x="300" y="95" text-anchor="middle" style="font-size:18px">@</text>
{column(320, 30, ["3", "6", "9"], title="v")}
<text class="tx" x="410" y="95" text-anchor="middle" style="font-size:18px">=</text>
{column(430, 30, ["3", "4.5", "6"], title="输出")}
<text class="tcm" x="510" y="55">只有自己</text>
<text class="tcm" x="510" y="95">(3 + 6) / 2</text>
<text class="tcm" x="510" y="135">(3 + 6 + 9) / 3</text>
<text class="tcm" x="186" y="168" text-anchor="middle">权重 W：下三角，每行加起来是 1</text>
</svg>"""

MASK_SVG = f"""<svg viewBox="0 0 520 250" role="img" aria-label="因果 mask：4 乘 4 的格子，下三角（含对角线）可以看，右上角挡住">
{grid(140, 40, 4, 4, [[(0.9 if j <= i else 0, "✓") if j <= i else None for j in range(4)] for i in range(4)],
      cw=56, ch=44, label_rows=["当前 c", "当前 a", "当前 t", "当前 s"], label_cols=["看 c", "看 a", "看 t", "看 s"], blocked_text="−∞")}
<text class="tcm" x="380" y="70">第 0 位：只能看自己</text>
<text class="tcm" x="380" y="202">最后一位：能看全部</text>
<text class="tcm" x="252" y="236" text-anchor="middle">灰色格子的分数在 softmax 之前换成 −∞，权重正好变成 0</text>
</svg>"""

MJ_ROWS = [[(1.0, "1.000"), None, None], [(0.982, "0.982"), (0.018, "0.018"), None], [(0.495, "0.495"), (0.495, "0.495"), (0.009, "0.009")]]
MJ_SVG = f"""<svg viewBox="0 0 700 200" role="img" aria-label="Michael Jordan plays 的注意力权重：Jordan 把 98% 的注意力给了 Michael，plays 一半给 Michael 一半给 Jordan">
{grid(110, 40, 3, 3, MJ_ROWS, cw=80, ch=42, label_rows=["Michael", "Jordan", "plays"], label_cols=["看 Michael", "看 Jordan", "看 plays"])}
<text class="tx" x="372" y="107" text-anchor="middle" style="font-size:18px">→</text>
{column(400, 40, ["[1, 0, 0]", "[0.98, 0.02, 0]", "[0.50, 0.50, 0]"], cw=150, ch=42, title="输出 = 权重 × v")}
<text class="tcm" x="562" y="65">只能看自己</text>
<text class="tcm" x="562" y="107">拿到"名是 Michael"</text>
<text class="tcm" x="562" y="149">名和姓各一半</text>
<text class="tcm" x="230" y="190" text-anchor="middle">格子越深，权重越大；每一行加起来是 1</text>
</svg>"""


def flow():
    b = lambda x, y, w, t, cls="bxa": (f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="34" rx="6"/>'
                                       f'<text class="tx" x="{x + w / 2}" y="{y + 22}" text-anchor="middle">{t}</text>')
    s = f'<defs>{marker("ahF", "ah")}</defs>'
    s += b(10, 83, 70, "x", "bx") + '<text class="tm" x="45" y="134" text-anchor="middle">[B,T,D]</text>'
    for y, name in [(20, "q_proj"), (83, "k_proj"), (146, "v_proj")]:
        s += b(120, y, 90, name)
        s += f'<path class="ln" d="M80,100 H100 V{y + 17} H118" marker-end="url(#ahF)"/>'
    s += '<text class="tcm" x="165" y="14" text-anchor="middle">我在找什么</text>'
    s += '<text class="tcm" x="165" y="78" text-anchor="middle">我是什么</text>'
    s += '<text class="tcm" x="165" y="197" text-anchor="middle">我能提供什么</text>'
    s += b(250, 50, 120, "q·kᵀ / √d", "bx")
    s += '<path class="ln" d="M210,37 H230 V60 H248" marker-end="url(#ahF)"/><path class="ln" d="M210,100 H230 V75 H248" marker-end="url(#ahF)"/>'
    s += '<text class="tm" x="310" y="104" text-anchor="middle">scores [B,T,T]</text>'
    s += b(400, 50, 110, "挡住右上角", "hlbox")
    s += '<path class="ln" d="M370,67 H398" marker-end="url(#ahF)"/>'
    s += b(540, 50, 90, "softmax", "bx")
    s += '<path class="ln" d="M510,67 H538" marker-end="url(#ahF)"/>'
    s += '<text class="tm" x="594" y="104">weights [B,T,T]</text>'
    s += '<circle class="bx" cx="585" cy="163" r="17"/><text class="tx" x="585" y="168" text-anchor="middle">@</text>'
    s += '<path class="ln" d="M585,84 V112"/><path class="ln" d="M585,118 V144" marker-end="url(#ahF)"/>'
    s += '<path class="ln" d="M210,163 H566" marker-end="url(#ahF)"/>'
    s += '<text class="tm" x="390" y="157" text-anchor="middle">v [B,T,D]</text>'
    s += b(640, 146, 90, "o_proj")
    s += '<path class="ln" d="M602,163 H638" marker-end="url(#ahF)"/>'
    s += '<text class="tm" x="685" y="197" text-anchor="middle">[B,T,D]</text>'
    return f'<svg viewBox="0 0 740 205" role="img" aria-label="注意力的数据流：x 经 q_proj、k_proj、v_proj 得到 q、k、v；q 乘 k 的转置除以根号 d 得到打分，挡住右上角，softmax 得到权重，乘 v，再经 o_proj">{s}</svg>'


QKV_SVG = flow()


def softmax(z):
    mx = max(z)
    e = [math.exp(x - mx) for x in z]
    t = sum(e)
    return [x / t for x in e]


# √d 的例子：随机的 q 和 64 个随机的 k（d = 64），同一组数，除不除 √d 各算一次 softmax
_r = random.Random(1)
_q = [_r.gauss(0, 1) for _ in range(64)]
_s = [sum(a * _r.gauss(0, 1) for a in _q) for _ in range(64)]
W_SCALED, W_RAW = softmax([x / 8 for x in _s]), softmax(_s)


def bars(x0, title, w):
    out = f'<text class="tcb" x="{x0 + 160}" y="20" text-anchor="middle">{title}</text>'
    out += f'<line class="axis" x1="{x0}" y1="160" x2="{x0 + 320}" y2="160"/>'
    out += f'<line class="axis" x1="{x0}" y1="40" x2="{x0}" y2="160"/>'
    out += f'<text class="tm" x="{x0 - 4}" y="44" text-anchor="end">1</text><text class="tm" x="{x0 - 4}" y="163" text-anchor="end">0</text>'
    top = max(range(64), key=lambda i: w[i])
    for i, v in enumerate(w):
        h = 120 * v
        out += f'<rect class="{"sbarhi" if i == top else "sbar"}" x="{x0 + 2 + i * 5:.1f}" y="{160 - h:.1f}" width="4" height="{max(h, 0.6):.1f}"/>'
    out += f'<text class="tm" x="{x0 + 160}" y="178" text-anchor="middle">64 个位置的权重（最大的一个：{max(w):.2f}）</text>'
    return out


SCALE_SVG = f"""<svg viewBox="0 0 740 190" role="img" aria-label="同一组随机打分：除以根号 d 时 64 个位置都分到一点权重；不除时一个位置就拿走大部分">
{bars(30, "除以 √d", W_SCALED)}
{bars(400, "不除", W_RAW)}
</svg>"""

# ---------- 训练输出 ----------
out = open(out_txt, encoding="utf-8").read()
esc = lambda s: html.escape(s, quote=False)


def section(start, end):
    i = out.index(start)
    j = out.index(end, i) if end else len(out)
    return out[i:j].strip("\n")


hand = section("0. 手算的例子", "\n\n1. 主实验")
main = section("   验证集 loss", "\n\n2. 注意力学到了什么")
affinity = section("2. 注意力学到了什么", "\n\n3. 只认字")
shuffle = section("3. 只认字", "\n\n4. 预告")
pos = section("4. 预告", "\n\n5. 偷看答案")
cheat = section("5. 偷看答案", "\n\n总用时")
cheat = cheat[cheat.index("   验证集 loss"):]
final = dict(re.findall(r"(Day\d [^\s，]+) (\d\.\d+)", next(l for l in out.splitlines() if l.startswith("最终 val loss"))))
floor = float(re.search(r"Bigram 天花板 = (\d\.\d+)", out).group(1))
v_d2, v_d3 = float(final["Day2 无注意力"]), float(final["Day3 有注意力"])
v_pos = float(re.search(r"加位置向量 (\d\.\d+)", out).group(1))
w = lambda v: f"{(v - 1.6) / 1.0 * 100:.1f}"

def sized(svg):
    """按 viewBox 的宽度给 SVG 一个固定宽度：宽屏上不会被放大，窄屏上仍按 max-width:100% 缩小。"""
    vbw = re.search(r'viewBox="0 0 (\d+) \d+"', svg).group(1)
    return svg.replace("<svg ", f'<svg width="{vbw}" ', 1)


ARCH_SVG, POS_SVG, AVG_SVG, MASK_SVG, MJ_SVG, QKV_SVG, SCALE_SVG = map(
    sized, [ARCH_SVG, POS_SVG, AVG_SVG, MASK_SVG, MJ_SVG, QKV_SVG, SCALE_SVG])

body = open(body_path, encoding="utf-8").read()
rep = {"{{ARCH_SVG}}": ARCH_SVG, "{{POS_SVG}}": POS_SVG, "{{AVG_SVG}}": AVG_SVG, "{{MASK_SVG}}": MASK_SVG,
       "{{MJ_SVG}}": MJ_SVG, "{{QKV_SVG}}": QKV_SVG, "{{SCALE_SVG}}": SCALE_SVG,
       "{{OUT_HAND}}": esc(hand), "{{OUT_MAIN}}": esc(main), "{{OUT_AFFINITY}}": esc(affinity),
       "{{OUT_SHUFFLE}}": esc(shuffle), "{{OUT_POS}}": esc(pos), "{{OUT_CHEAT}}": esc(cheat),
       "{{W_D2}}": w(v_d2), "{{W_D3}}": w(v_d3), "{{W_FLOOR}}": w(floor), "{{W_POS}}": w(v_pos),
       "{{V_D2}}": f"{v_d2:.3f}", "{{V_D3}}": f"{v_d3:.3f}", "{{V_FLOOR}}": f"{floor:.3f}", "{{V_POS}}": f"{v_pos:.3f}"}
for k, v in rep.items():
    assert k in body, k
    body = body.replace(k, v)
assert "{{" not in body
doc = head + EXTRA + "</style>\n</head>\n<body>\n\n" + body + "\n" + script
open(f"{repo}/docs/day3.html", "w", encoding="utf-8").write(doc)
print("wrote", len(doc), "bytes")
