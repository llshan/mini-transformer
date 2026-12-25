"""生成 docs/day2.html：样式和脚本取自 docs/day1.html，正文是 tools/day2_body.html，
图（SVG）在本文件里画，训练输出取自 tools/day2_train_output.txt。

用法（在仓库根目录）：
    python train_day2.py --impl solutions.day2_solution > tools/day2_train_output.txt   # 训练输出变了才需要
    python tools/build_day2_html.py
"""
import html, math, re, sys
from pathlib import Path

repo = str(Path(__file__).resolve().parent.parent)
body_path, out_txt = f"{repo}/tools/day2_body.html", f"{repo}/tools/day2_train_output.txt"
d1 = open(f"{repo}/docs/day1.html", encoding="utf-8").read()
head = d1[: d1.index("</style>")]
script = d1[d1.index("<script>"):]
head = re.sub(r"<title>.*?</title>", "<title>Day 2：残差流与逐位置的 MLP · mini-transformer</title>", head)
head = head.replace("h2{break-after:avoid} pre,table,.pipe,.todo{break-inside:avoid}",
                    "h2{break-after:avoid} pre,table,.pipe,.todo,.stream,.ladder,.fig,.lens{break-inside:avoid}")
EXTRA = """
/* ---- Day 2 additions ---- */
.stream{position:relative;margin:14px 0;padding:12px 16px 12px 56px;background:var(--panel);border:1px solid var(--border);border-radius:10px}
.stream::before{content:"";position:absolute;left:28px;top:30px;bottom:30px;width:4px;border-radius:2px;background:var(--accent)}
.srow{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:6px 0;position:relative}
.srow::before{content:"";position:absolute;left:-33px;top:50%;width:14px;height:14px;margin-top:-7px;border-radius:50%;background:var(--accent);border:2px solid var(--panel)}
.srow.end::before{background:var(--c3)}
.snode{font-size:15px}
.sblk{position:relative;padding:5px 0}
.sblk .plus{position:absolute;left:-37px;top:50%;transform:translateY(-50%);width:22px;height:22px;border-radius:50%;background:var(--panel);border:2px solid var(--accent);color:var(--accent);font-weight:700;display:flex;align-items:center;justify-content:center;font-size:15px;line-height:1}
.scard{margin-left:18px;border:1px dashed var(--accent);border-radius:8px;padding:6px 12px;font-size:14px;background:var(--accent-soft)}
.stream .shape{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:13px;background:var(--accent-soft);color:var(--accent);padding:2px 8px;border-radius:6px;white-space:nowrap}
.scale{display:grid;grid-template-columns:64px 1fr 64px;gap:6px 10px;align-items:center;margin:8px 0 2px;font-size:14px}
.scale>span:nth-child(-n+3){font-size:12px;color:var(--faint)}
.scale .p,.lrow .p{text-align:right;font-variant-numeric:tabular-nums;font-family:"SF Mono",Menlo,Consolas,monospace;font-size:13px}
.warnbar{background:var(--warn-bd)}
.cap{font-size:13px;color:var(--faint);margin-top:4px}
.ladder{margin:12px 0 2px;background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:10px 14px}
.lrow{display:grid;grid-template-columns:116px 1fr 56px;gap:10px;align-items:center;padding:3px 0;font-size:14px}
.lbar{height:16px;border-radius:4px;background:var(--accent)}
.lbar.bad{background:var(--warn-bd)} .lbar.floor{background:var(--faint)}
.lrow.ceil{border-top:1px dashed var(--border);margin-top:4px;padding-top:7px;color:var(--muted)}
.ok{color:var(--ok);font-weight:700} .bad{color:var(--warn-bd);font-weight:700}
.seeds{display:grid;gap:8px;margin:10px 0}
.seeds>div{display:flex;align-items:center;gap:6px;font-size:14px}
.seeds .lab{width:116px;color:var(--muted)}
.seeds .dot{width:18px;height:18px;border-radius:50%;background:var(--ok);opacity:.85}
.seeds .dot.x{background:var(--warn-bd);opacity:1}
.seeds .cnt{margin-left:10px;font-family:"SF Mono",Menlo,Consolas,monospace;font-size:13px}
.fig{margin:14px 0;text-align:center}
.fig svg{max-width:100%;height:auto}
.twocol{display:grid;grid-template-columns:1fr 1fr;gap:18px;align-items:center}
@media (max-width:640px){.twocol{grid-template-columns:1fr}}
svg .bx{fill:var(--panel);stroke:var(--border);stroke-width:1.5}
svg .bxa{fill:var(--accent-soft);stroke:var(--accent);stroke-width:1.5}
svg .ln{stroke:var(--muted);stroke-width:1.5;fill:none}
svg .ah{fill:var(--muted)}
svg .tx{fill:var(--fg);font:13px "SF Mono",Menlo,Consolas,monospace}
svg .tm{fill:var(--faint);font:11px "SF Mono",Menlo,Consolas,monospace}
svg .curve{stroke:var(--accent);stroke-width:2.5;fill:none}
svg .relu{stroke:var(--faint);stroke-width:1.5;stroke-dasharray:5 4;fill:none}
svg .axis{stroke:var(--border);stroke-width:1}
svg .pt{fill:var(--accent)}
svg .fut{fill:none;stroke:var(--faint);stroke-width:1.5;stroke-dasharray:5 4}
svg .hlbox{fill:var(--accent-soft);stroke:var(--accent);stroke-width:2.5}
svg .stream{stroke:var(--accent);stroke-width:6;stroke-linecap:round}
svg .frame{fill:none;stroke:var(--muted);stroke-width:1.2;stroke-dasharray:6 5}
svg .plus{fill:var(--panel);stroke:var(--accent);stroke-width:2}
svg .tc{fill:var(--fg);font:13px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcb{fill:var(--fg);font:600 14px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcm{fill:var(--muted);font:12px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcf{fill:var(--faint);font:13px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .today{fill:var(--accent);font:600 12px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .att{stroke:var(--c4);stroke-width:2;fill:none}
svg .ahc{fill:var(--accent)} svg .aho{fill:var(--c4)}
svg .vec{stroke:var(--accent);stroke-width:2.5;fill:none}
h4{font-size:17px;margin:28px 0 8px}
.timeline .s1{flex:12} .timeline .s2{flex:23} .timeline .s3{flex:3} .timeline .s4{flex:7}
details.more>summary{color:var(--accent);font-weight:600}
.ibar{display:inline-block;height:12px;border-radius:3px;background:var(--accent);vertical-align:middle;margin-right:8px}
nav.toc a.sub2{padding-left:36px;font-size:12px}
.lens{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:12px 0 4px}
.lcard{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:10px 14px}
.lh{font-weight:650}
.lsub{font-size:13px;color:var(--muted);margin-top:8px}
.bar.before{background:var(--faint)}
@media (max-width:640px){.lens{grid-template-columns:1fr}}
svg .k0{fill:var(--panel);stroke:var(--border);stroke-width:1.2}
svg .k1{fill:var(--accent-soft);stroke:var(--accent);stroke-width:1.6}
svg .k2{fill:color-mix(in srgb,var(--c4) 18%,var(--panel));stroke:var(--c4);stroke-width:1.6}
svg .num{fill:var(--fg);font:600 14px "SF Mono",Menlo,Consolas,monospace}
svg .kt1{fill:var(--accent);font:600 13px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .kt2{fill:var(--c4);font:600 13px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .brk{stroke:var(--fg);stroke-width:1.5;fill:none}
svg .op{fill:var(--muted);font:20px -apple-system,BlinkMacSystemFont,sans-serif}
svg .e1{stroke:var(--accent);stroke-width:2.4;fill:none} svg .e2{stroke:var(--c4);stroke-width:2.4;fill:none}
svg .e1z{stroke:var(--accent);stroke-width:1.2;stroke-dasharray:4 4;opacity:.45;fill:none}
svg .e2z{stroke:var(--c4);stroke-width:1.2;stroke-dasharray:4 4;opacity:.45;fill:none}
svg .lbg{fill:var(--bg)}
svg .bRow{fill:var(--accent)} svg .bUp{fill:var(--accent-soft);stroke:var(--accent);stroke-width:1} svg .bCol{fill:var(--muted)}
"""

SWIGLU = """<svg viewBox="0 0 680 170" role="img" aria-label="SwiGLU 结构图：x 分两路，gate_proj 后接 SiLU，与 up_proj 的结果逐元素相乘，再经 down_proj 回到 D 维">
<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect class="bx" x="10" y="62" width="80" height="40" rx="6"/><text class="tx" x="50" y="87" text-anchor="middle">x</text>
<text class="tm" x="50" y="120" text-anchor="middle">[B,T,D]</text>
<rect class="bxa" x="140" y="14" width="110" height="36" rx="6"/><text class="tx" x="195" y="37" text-anchor="middle">gate_proj</text>
<rect class="bx" x="290" y="14" width="70" height="36" rx="6"/><text class="tx" x="325" y="37" text-anchor="middle">SiLU</text>
<rect class="bxa" x="140" y="114" width="110" height="36" rx="6"/><text class="tx" x="195" y="137" text-anchor="middle">up_proj</text>
<circle class="bx" cx="410" cy="82" r="17"/><text class="tx" x="410" y="87" text-anchor="middle" style="font-size:16px">×</text>
<rect class="bxa" x="460" y="64" width="110" height="36" rx="6"/><text class="tx" x="515" y="87" text-anchor="middle">down_proj</text>
<rect class="bx" x="605" y="62" width="65" height="40" rx="6"/><text class="tx" x="637" y="87" text-anchor="middle">out</text>
<text class="tm" x="637" y="120" text-anchor="middle">[B,T,D]</text>
<path class="ln" d="M90,82 H115 V32 H136" marker-end="url(#ah)"/>
<path class="ln" d="M115,82 V132 H136" marker-end="url(#ah)"/>
<path class="ln" d="M250,32 H286" marker-end="url(#ah)"/>
<path class="ln" d="M360,32 H410 V61" marker-end="url(#ah)"/>
<path class="ln" d="M250,132 H410 V103" marker-end="url(#ah)"/>
<path class="ln" d="M427,82 H456" marker-end="url(#ah)"/>
<path class="ln" d="M570,82 H601" marker-end="url(#ah)"/>
<text class="tm" x="385" y="24" text-anchor="middle">[B,T,H]</text>
<text class="tm" x="330" y="125" text-anchor="middle">[B,T,H]</text>
<text class="tm" x="388" y="86" text-anchor="end">逐元素相乘</text>
</svg>"""

def sx(x): return 40 + (x + 4) / 8 * 300
def sy(y): return 200 - (y + 1) / 5 * 180
pts = " ".join(f"{sx(x):.1f},{sy(x / (1 + math.exp(-x))):.1f}" for x in [i / 10 for i in range(-40, 41)])
marks = ""
for x, lab, dx, dy in [(-2, "(−2, −0.24)", 0, 24), (0, "(0, 0)", -26, -10), (2, "(2, 1.76)", 34, 16)]:
    y = x / (1 + math.exp(-x))
    marks += f'<circle class="pt" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4"/><text class="tm" x="{sx(x) + dx:.1f}" y="{sy(y) + dy:.1f}" text-anchor="middle">{lab}</text>'
ticks = "".join(f'<text class="tm" x="{sx(v):.1f}" y="{sy(0) + 16:.1f}" text-anchor="middle">{v}</text>' for v in (-4, 2, 4))
ticks += "".join(f'<text class="tm" x="{sx(0) - 8:.1f}" y="{sy(v) + 4:.1f}" text-anchor="end">{v}</text>' for v in (2, 4))
SILU = f"""<svg viewBox="0 0 360 215" role="img" aria-label="SiLU 与 ReLU 的曲线对比">
<line class="axis" x1="40" y1="{sy(0):.1f}" x2="340" y2="{sy(0):.1f}"/><line class="axis" x1="{sx(0):.1f}" y1="20" x2="{sx(0):.1f}" y2="200"/>
<polyline class="relu" points="{sx(-4):.1f},{sy(0):.1f} {sx(0):.1f},{sy(0):.1f} {sx(4):.1f},{sy(4):.1f}"/>
<polyline class="curve" points="{pts}"/>{marks}{ticks}
<line class="curve" x1="52" y1="30" x2="76" y2="30"/><text class="tx" x="82" y="34">SiLU</text>
<line class="relu" x1="52" y1="50" x2="76" y2="50"/><text class="tm" x="82" y="54">ReLU</text>
</svg>"""


def marker(mid, cls):
    return (f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path class="{cls}" d="M0,0 L10,5 L0,10 z"/></marker>')

def plus(cx, cy):
    return (f'<circle class="plus" cx="{cx}" cy="{cy}" r="13"/>'
            f'<text class="today" x="{cx}" y="{cy + 5}" text-anchor="middle" style="font-size:17px">+</text>')

def sublayer(y, label2, cls2, cap2, today2):
    """A branch off the stream at height y: RMSNorm -> sublayer -> back to + on the stream."""
    t = cls2 == "fut"
    return f"""
<path class="ln" d="M150,{y} H198" marker-end="url(#ahA)"/>
<rect class="bxa" x="200" y="{y - 17}" width="100" height="34" rx="6"/><text class="tx" x="250" y="{y + 5}" text-anchor="middle">RMSNorm</text>
<path class="ln" d="M300,{y} H328" marker-end="url(#ahA)"/>
<rect class="{cls2}" x="330" y="{y - 17}" width="150" height="34" rx="6"/><text class="{'tcf' if t else 'tcb'}" x="405" y="{y + 5}" text-anchor="middle">{label2}</text>
<text class="tcm" x="250" y="{y + 36}" text-anchor="middle">调到统一大小</text>
<text class="tcm" x="405" y="{y + 36}" text-anchor="middle">{cap2}</text>
<path class="ln" d="M480,{y} H505 V{y + 62} H166" marker-end="url(#ahA)"/>
{plus(150, y + 62)}
<text class="{'tcm' if t else 'today'}" x="614" y="{y + 5}">{today2}</text>"""

ARCH_SVG = f"""<svg viewBox="0 0 690 600" role="img" aria-label="现代 Transformer 的结构：Embedding，N 个 block（每个 block 是 RMSNorm 加注意力、RMSNorm 加 SwiGLU，各自加回残差流），最后 RMSNorm 和 LM Head">
<defs>{marker("ahA", "ah")}</defs>
<text class="tx" x="150" y="20" text-anchor="middle">idx [B, T]</text>
<path class="ln" d="M150,26 V42" marker-end="url(#ahA)"/>
<rect class="bx" x="85" y="44" width="130" height="34" rx="6"/><text class="tx" x="150" y="66" text-anchor="middle">Embedding</text>
<text class="tcm" x="614" y="66">Day 1</text>
<line class="stream" x1="150" y1="82" x2="150" y2="428"/>
<text class="tcm" x="162" y="106">残差流 x  [B, T, D]</text>
<rect class="frame" x="40" y="120" width="560" height="258" rx="12"/>
{sublayer(152, "因果自注意力", "fut", "位置之间搬运信息", "Day 3–5")}
{sublayer(262, "SwiGLU（MLP）", "hlbox", "每个位置内部加工", "今天")}
<text class="tcm" x="168" y="366">以上是 1 个 block，叠 N 层（OLMo 2 7B：N = 32）</text>
<rect class="bxa" x="70" y="432" width="160" height="34" rx="6"/><text class="tc" x="150" y="454" text-anchor="middle">RMSNorm（norm_f）</text>
<text class="today" x="614" y="454">今天</text>
<path class="ln" d="M150,466 V484" marker-end="url(#ahA)"/>
<rect class="bx" x="85" y="486" width="130" height="34" rx="6"/><text class="tx" x="150" y="508" text-anchor="middle">LM Head</text>
<text class="tcm" x="614" y="508">Day 1</text>
<path class="ln" d="M150,520 V538" marker-end="url(#ahA)"/>
<text class="tx" x="150" y="556" text-anchor="middle">logits [B, T, V]</text>
<rect class="bxa" x="40" y="578" width="18" height="12" rx="3"/><text class="tcm" x="64" y="589">今天写的</text>
<rect class="bx" x="140" y="578" width="18" height="12" rx="3"/><text class="tcm" x="164" y="589">Day 1 写好的</text>
<rect class="fut" x="262" y="578" width="18" height="12" rx="3"/><text class="tcm" x="286" y="589">之后几天</text>
<circle class="plus" cx="376" cy="584" r="7"/><text class="tcm" x="390" y="589">残差相加：把子层的结果加回残差流（今天）</text>
</svg>"""

def pos_panel(x0, title, attention):
    cols = [x0 + 70, x0 + 165, x0 + 260]
    seen = ["c", "c a", "c a t"] if attention else ["c", "a", "t"]
    out = f'<text class="tcb" x="{x0 + 165}" y="22" text-anchor="middle">{title}</text>'
    for j, (cx, tokc) in enumerate(zip(cols, "cat")):
        out += (f'<text class="tc" x="{cx}" y="58" text-anchor="middle">{"看到 " if attention else "只看到 "}{seen[j]}</text>'
                f'<path class="ln" d="M{cx},108 V70" marker-end="url(#ahP)"/>'
                f'<rect class="bxa" x="{cx - 35}" y="110" width="70" height="32" rx="6"/><text class="tx" x="{cx}" y="131" text-anchor="middle">MLP</text>'
                f'<path class="ln" d="M{cx},200 V146" marker-end="url(#ahP)"/>'
                f'<rect class="bx" x="{cx - 20}" y="200" width="40" height="30" rx="6"/><text class="tx" x="{cx}" y="220" text-anchor="middle">{tokc}</text>')
        if attention:
            for i in range(j):
                out += f'<path class="att" d="M{cols[i] + 6 + 10 * (j - i - 1)},200 L{cx - 10 - 14 * (j - i - 1)},148" marker-end="url(#ahO)"/>'
    cap = "橙色斜线 = 注意力：后面的位置从前面搬信息" if attention else "每一列各算各的，列与列之间没有连线"
    out += f'<text class="tcm" x="{x0 + 165}" y="258" text-anchor="middle">{cap}</text>'
    return out

POS_SVG = f"""<svg viewBox="0 0 700 270" role="img" aria-label="左：今天只有 MLP，每个位置只看得到自己；右：Day 3 起先注意力再 MLP，后面的位置能看到前面">
<defs>{marker("ahP", "ah")}{marker("ahO", "aho")}</defs>
{pos_panel(0, "今天：只有 MLP", False)}
<line class="axis" x1="350" y1="10" x2="350" y2="262"/>
{pos_panel(370, "Day 3 起：先注意力，再 MLP", True)}
</svg>"""

def vecs(ox, oy, specs):
    out = f'<line class="axis" x1="{ox}" y1="{oy}" x2="{ox + 190}" y2="{oy}"/><line class="axis" x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy - 170}"/>'
    for ang, length in specs:
        a = math.radians(ang)
        out += f'<line class="vec" x1="{ox}" y1="{oy}" x2="{ox + length * math.cos(a):.1f}" y2="{oy - length * math.sin(a):.1f}" marker-end="url(#ahV)"/>'
    return out

VOL_SVG = f"""<svg viewBox="0 0 580 225" role="img" aria-label="RMSNorm 把长短不一的向量缩放到同样的长度，方向不变">
<defs><marker id="ahV" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="11" markerHeight="11" markerUnits="userSpaceOnUse" orient="auto"><path class="ahc" d="M0,0 L10,5 L0,10 z"/></marker></defs>
{vecs(40, 185, [(15, 32), (45, 100), (72, 168)])}
<text class="tc" x="125" y="214" text-anchor="middle">读到的向量：大小不一</text>
<path class="ln" d="M240,110 H310" marker-end="url(#ahA2)"/><text class="tx" x="275" y="100" text-anchor="middle">RMSNorm</text>
<path class="fut" d="M460,185 A105,105 0 0 0 355,80"/>
{vecs(355, 185, [(15, 105), (45, 105), (72, 105)])}
<text class="tc" x="450" y="214" text-anchor="middle">之后：方向不变，长度统一（RMS = 1）</text>
<defs>{marker("ahA2", "ah")}</defs>
</svg>"""

MJ_SVG = f"""<svg viewBox="0 0 700 200" role="img" aria-label="Michael Jordan 例子：gate_proj 看名是不是 Michael，up_proj 看姓是不是 Jordan，相乘后由 down_proj 写入篮球方向">
<defs>{marker("ahM", "ah")}</defs>
<rect class="bx" x="6" y="78" width="104" height="44" rx="6"/><text class="tx" x="58" y="98" text-anchor="middle">x</text>
<text class="tm" x="58" y="114" text-anchor="middle">[名,姓,篮球]</text>
<rect class="bxa" x="160" y="18" width="130" height="44" rx="6"/><text class="tx" x="225" y="37" text-anchor="middle">gate_proj</text><text class="tm" x="225" y="53" text-anchor="middle">[4, 0, 0]</text>
<text class="tcm" x="225" y="80" text-anchor="middle">门：名是 Michael？</text>
<rect class="bx" x="320" y="22" width="64" height="36" rx="6"/><text class="tx" x="352" y="45" text-anchor="middle">SiLU</text>
<rect class="bxa" x="160" y="138" width="130" height="44" rx="6"/><text class="tx" x="225" y="157" text-anchor="middle">up_proj</text><text class="tm" x="225" y="173" text-anchor="middle">[0, 1, 0]</text>
<text class="tcm" x="225" y="132" text-anchor="middle">内容：姓是 Jordan？</text>
<circle class="bx" cx="440" cy="100" r="17"/><text class="tx" x="440" y="105" text-anchor="middle" style="font-size:16px">×</text>
<text class="tcm" x="416" y="105" text-anchor="end">都是才不为 0</text>
<rect class="bxa" x="490" y="78" width="120" height="44" rx="6"/><text class="tx" x="550" y="97" text-anchor="middle">down_proj</text><text class="tm" x="550" y="113" text-anchor="middle">[0, 0, 1]ᵀ</text>
<text class="tcm" x="550" y="140" text-anchor="middle">写：篮球方向</text>
<text class="today" x="640" y="96">+ 加回</text><text class="today" x="640" y="112">残差流</text>
<path class="ln" d="M110,100 H134 V40 H158" marker-end="url(#ahM)"/>
<path class="ln" d="M134,100 V160 H158" marker-end="url(#ahM)"/>
<path class="ln" d="M290,40 H318" marker-end="url(#ahM)"/>
<path class="ln" d="M384,40 H440 V80" marker-end="url(#ahM)"/>
<path class="ln" d="M290,160 H440 V120" marker-end="url(#ahM)"/>
<path class="ln" d="M457,100 H488" marker-end="url(#ahM)"/>
<path class="ln" d="M610,100 H636" marker-end="url(#ahM)"/>
</svg>"""


# ---------------------------------------------------------------- 图：cat 走一遍普通 MLP，一个通道 = W₁ 的一行 + W₂ 的一列
def cat_svg():
    S, G = 34, 4
    P = S + G
    fmt = lambda v: str(v).replace("-", "−")
    def cell(x, y, v, cls):
        return (f'<rect class="{cls}" x="{x}" y="{y}" width="{S}" height="{S}" rx="5"/>'
                f'<text class="num" x="{x + S / 2}" y="{y + S / 2 + 5}" text-anchor="middle">{fmt(v)}</text>')
    def mat(x0, y0, M, cls):
        w, h = len(M[0]) * P - G, len(M) * P - G
        out = f'<path class="brk" d="M{x0 - 4},{y0 - 4} h-5 v{h + 8} h5 M{x0 + w + 4},{y0 - 4} h5 v{h + 8} h-5"/>'
        return out + "".join(cell(x0 + j * P, y0 + i * P, v, cls(i, j)) for i, r in enumerate(M) for j, v in enumerate(r))
    ch = lambda k: f"k{k + 1}"
    W1, W2 = [[1, -1, 0, 0], [-1, 1, 0, 0]], [[0, 0], [0, 0], [1, 0], [0, 1]]
    x, z, h, y, r = [1, 0, 0, 0], [1, -1], [1, 0], [0, 0, 1, 0], [1, 0, 1, 0]
    dims = ["会喵喵叫", "会汪汪叫", "抓老鼠", "看家"]
    col = lambda v: [[t] for t in v]
    op = lambda x_, y_, t: f'<text class="op" x="{x_}" y="{y_ + 7}" text-anchor="middle">{t}</text>'
    s = ""
    # ① 读
    s += '<text class="tcb" x="10" y="20">① 读：每个通道拿 W₁ 里自己的一行，和 x 点乘</text>'
    y0 = 78
    for j, nm in enumerate(["会喵", "会汪", "抓鼠", "看家"]):
        s += f'<text class="tm" x="{170 + j * P + S / 2}" y="{y0 - 10}" text-anchor="middle">{nm}</text>'
    s += mat(170, y0, W1, lambda i, j: ch(i))
    s += f'<text class="kt1" x="156" y="{y0 + 22}" text-anchor="end">通道 1（像猫）</text>'
    s += f'<text class="kt2" x="156" y="{y0 + P + 22}" text-anchor="end">通道 2（像狗）</text>'
    s += f'<text class="tcm" x="{170 + (4 * P - G) / 2}" y="{y0 + 2 * P + 16}" text-anchor="middle">W₁（2 × 4）：一行 = 一个通道</text>'
    cy = y0 + P - G / 2
    s += op(338, cy, "·") + mat(358, cy - (4 * P - G) / 2, col(x), lambda i, j: "k0")
    s += f'<text class="tcm" x="{358 + S / 2}" y="{cy + (4 * P - G) / 2 + 18}" text-anchor="middle">x = cat</text>'
    s += op(415, cy, "=") + mat(435, y0, col(z), lambda i, j: ch(i))
    s += f'<text class="tcm" x="{435 + S / 2}" y="{y0 + 2 * P + 16}" text-anchor="middle">z</text>'
    s += f'<text class="tcm" x="{520}" y="{cy - 6}" text-anchor="middle">ReLU</text>'
    s += f'<path class="ln" d="M482,{cy + 2} H556" marker-end="url(#ahC)"/>'
    s += mat(566, y0, col(h), lambda i, j: ch(i))
    s += f'<text class="tcm" x="{566 + S / 2}" y="{y0 + 2 * P + 16}" text-anchor="middle">h</text>'
    s += f'<text class="kt1" x="616" y="{y0 + 22}">亮了</text><text class="kt2" x="616" y="{y0 + P + 22}">没反应</text>'
    # ② 写
    t0 = 250
    s += f'<text class="tcb" x="10" y="{t0}">② 写：每个通道拿 W₂ 里自己的一列，乘上 h，加回残差流</text>'
    y1 = t0 + 44
    s += f'<text class="tcm" x="156" y="{y1 - 10}" text-anchor="end">通道</text>'
    s += f'<text class="kt1" x="{170 + S / 2}" y="{y1 - 10}" text-anchor="middle">1</text>'
    s += f'<text class="kt2" x="{170 + P + S / 2}" y="{y1 - 10}" text-anchor="middle">2</text>'
    s += mat(170, y1, W2, lambda i, j: ch(j))
    for i, nm in enumerate(dims):
        s += f'<text class="tc" x="156" y="{y1 + i * P + 22}" text-anchor="end">{nm}</text>'
    s += f'<text class="tcm" x="{170 + (2 * P - G) / 2}" y="{y1 + 4 * P + 16}" text-anchor="middle">W₂（4 × 2）：一列 = 一个通道</text>'
    cy = y1 + 2 * P - G / 2
    s += op(268, cy, "·") + mat(288, cy - P + G / 2, col(h), lambda i, j: ch(i))
    s += f'<text class="tcm" x="{288 + S / 2}" y="{cy + P + 14}" text-anchor="middle">h</text>'
    s += op(345, cy, "=") + mat(365, y1, col(y), lambda i, j: "k1" if i == 2 else "k0")
    s += f'<text class="tcm" x="{365 + S / 2}" y="{y1 + 4 * P + 16}" text-anchor="middle">y</text>'
    s += f'<text class="tcm" x="{455}" y="{cy - 6}" text-anchor="middle">x + y</text>'
    s += f'<path class="ln" d="M414,{cy + 2} H496" marker-end="url(#ahC)"/>'
    s += mat(506, y1, col(r), lambda i, j: "k1" if i == 2 else "k0")
    s += f'<text class="tcm" x="{506 + S / 2}" y="{y1 + 4 * P + 16}" text-anchor="middle">加回以后</text>'
    for i, nm in enumerate(dims):
        cls = "kt1" if i == 2 else "tcm"
        lab = "抓老鼠：通道 1 写进来的" if i == 2 else nm
        s += f'<text class="{cls}" x="554" y="{y1 + i * P + 22}">{lab}</text>'
    H = y1 + 4 * P + 30
    return (f'<svg viewBox="0 0 700 {H}" role="img" aria-label="cat 走一遍普通 MLP：通道 1 用 W₁ 的第 1 行读出 1，通道 2 读出 −1、被 ReLU 变成 0；'
            f'通道 1 用 W₂ 的第 1 列往抓老鼠那一维写 1，加回残差流以后 cat 多了抓老鼠"><defs>{marker("ahC", "ah")}</defs>{s}</svg>')


# ---------------------------------------------------------------- 图：同一个 cat 例子画成神经网络（圆圈和连线）
def nn_svg():
    W1, W2 = [[1, -1, 0, 0], [-1, 1, 0, 0]], [[0, 0], [0, 0], [1, 0], [0, 1]]
    x, h, y = [1, 0, 0, 0], [1, 0], [0, 0, 1, 0]
    dims = ["会喵喵叫", "会汪汪叫", "抓老鼠", "看家"]
    XI, XH, XO, R = 180, 360, 540, 21
    YS = [70, 150, 230, 310]          # 输入、输出节点的 y
    YH = [140, 240]                   # 两个通道的 y
    fmt = lambda v: ("+" if v > 0 else "") + str(v).replace("-", "−")
    at = lambda p, q, t: (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
    def edge(p, q, w, c):
        # 从 p 圆边到 q 圆边；权重 0 的画成虚线
        d = ((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2) ** 0.5
        (x1, y1), (x2, y2) = at(p, q, R / d), at(p, q, 1 - R / d)
        return f'<line class="e{c + 1}{"" if w else "z"}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>'
    def wlabel(p, q, t, w, c):
        lx, ly = at(p, q, t)
        return (f'<rect class="lbg" x="{lx - 14:.1f}" y="{ly - 10:.1f}" width="28" height="18" rx="4"/>'
                f'<text class="kt{c + 1}" x="{lx:.1f}" y="{ly + 4:.1f}" text-anchor="middle">{fmt(w)}</text>')
    s, labels = "", ""
    for c in range(2):
        for i in range(4):
            p, q = (XI, YS[i]), (XH, YH[c])
            s += edge(p, q, W1[c][i], c)
            if W1[c][i]:
                labels += wlabel(p, q, 0.3, W1[c][i], c)
        for j in range(4):
            p, q = (XH, YH[c]), (XO, YS[j])
            s += edge(p, q, W2[j][c], c)
            if W2[j][c]:
                labels += wlabel(p, q, 0.72, W2[j][c], c)
    s += labels
    node = lambda cx, cy, v, cls: (f'<circle class="{cls}" cx="{cx}" cy="{cy}" r="{R}"/>'
                                   f'<text class="num" x="{cx}" y="{cy + 5}" text-anchor="middle">{v}</text>')
    for i in range(4):
        s += node(XI, YS[i], x[i], "k0")
        s += f'<text class="tc" x="{XI - R - 10}" y="{YS[i] + 5}" text-anchor="end">{dims[i]}</text>'
        s += node(XO, YS[i], y[i], "k1" if y[i] else "k0")
        lab = f'<tspan class="kt1">{dims[i]}：通道 1 写的</tspan>' if y[i] else dims[i]
        s += f'<text class="tc" x="{XO + R + 10}" y="{YS[i] + 5}">{lab}</text>'
    for c, (nm, relu) in enumerate([("通道 1（像猫）", "ReLU(1) = 1"), ("通道 2（像狗）", "ReLU(−1) = 0")]):
        s += node(XH, YH[c], h[c], f"k{c + 1}")
        ty = YH[c] - R - 24 if c == 0 else YH[c] + R + 20
        s += f'<text class="kt{c + 1}" x="{XH}" y="{ty}" text-anchor="middle">{nm}</text>'
        s += f'<text class="tcm" x="{XH}" y="{ty + (16 if c == 0 else 17)}" text-anchor="middle">{relu}</text>'
    s += f'<text class="tcb" x="{(XI + XH) / 2}" y="22" text-anchor="middle">W₁：连进通道的线</text>'
    s += f'<text class="tcb" x="{(XH + XO) / 2}" y="22" text-anchor="middle">W₂：从通道连出去的线</text>'
    for cx, t in [(XI, "x = cat：D = 4 个数"), (XH, "中间层：H = 2 个通道"), (XO, "y：D = 4 个数")]:
        s += f'<text class="tcm" x="{cx}" y="372" text-anchor="middle">{t}</text>'
    return (f'<svg viewBox="0 0 720 385" role="img" aria-label="cat 例子画成神经网络：4 个输入节点连到 2 个通道，再连到 4 个输出节点。'
            f'连进一个通道的 4 条线是 W₁ 的一行，从它连出去的 4 条线是 W₂ 的一列">{s}</svg>')


# ---------------------------------------------------------------- 图：同样的参数预算，普通 MLP 和 SwiGLU 各放得下几个通道
def budget_svg():
    L, W, D, GAP = 150, 480, 3, 5
    tw = lambda t: sum(13 if ord(c) > 0x2000 else 7.5 for c in t)
    s = ""
    x = L
    for cls, nm in [("bRow", "读的一行（W₁、gate）"), ("bUp", "多出来的一行（up）"), ("bCol", "写的一列（W₂、down）")]:
        s += f'<rect class="{cls}" x="{x}" y="6" width="14" height="14" rx="3"/><text class="tc" x="{x + 20}" y="18">{nm}</text>'
        x += 20 + tw(nm) + 20
    for r, (nm, sub, n, parts) in enumerate([("普通 MLP", "4D = 12 个通道 × 2D = 6", 12, ["bRow", "bCol"]),
                                            ("SwiGLU", "8D/3 = 8 个通道 × 3D = 9", 8, ["bRow", "bUp", "bCol"])]):
        y = 44 + r * 56
        s += f'<text class="tcb" x="0" y="{y + 12}">{nm}</text><text class="tcm" x="0" y="{y + 30}">{sub}</text>'
        cw = (W - (n - 1) * GAP) / n                  # 一个通道的宽度；通道之间留 GAP
        pw = (cw - (len(parts) - 1)) / len(parts)     # 通道里一行或一列的宽度
        for c in range(n):
            x0 = L + c * (cw + GAP)
            for k, cls in enumerate(parts):
                s += f'<rect class="{cls}" x="{x0 + k * (pw + 1):.1f}" y="{y}" width="{pw:.1f}" height="30" rx="2"/>'
        s += f'<text class="tm" x="{L + W + 6}" y="{y + 20}">共 72</text>'
    return (f'<svg viewBox="0 0 680 160" role="img" aria-label="D = 3、预算 72 个参数：普通 MLP 每个通道一行一列 6 个数，放得下 12 个；'
            f'SwiGLU 每个通道两行一列 9 个数，只放得下 8 个">{s}</svg>')

out = open(out_txt, encoding="utf-8").read()
esc = lambda s: html.escape(s, quote=False)
floor_line = next(l for l in out.splitlines() if l.startswith("1. Bigram"))
main = out[out.index("   验证集 loss"): out.index("\n\n3. 深度实验")].strip("\n")
mj = out[out.index("0. 门控的小例子"): out.index("\n\n1. Bigram")].strip("\n")
final = dict(re.findall(r"(Day\d [^\s，]+) (\d\.\d+)", next(l for l in out.splitlines() if l.startswith("最终 val loss"))))
floor = float(re.search(r"val loss = (\d\.\d+)", floor_line).group(1))
v_d1, v_d2t, v_d2u = (float(final[k]) for k in ["Day1 共享", "Day2 共享", "Day2 不共享"])
deep = out[out.index("(b) 训练 500 步：") + len("(b) 训练 500 步："): out.index("\n\n(c)")].strip("\n")
w = lambda v: f"{(v - 2.4) / 0.7 * 100:.1f}"
dots = lambda bad: "".join(f'<span class="dot{" x" if i in bad else ""}" title="种子 {i}{"：NaN" if i in bad else "：正常"}"></span>' for i in range(10))

body = open(body_path, encoding="utf-8").read()
rep = {"{{NN_SVG}}": nn_svg(), "{{CAT_SVG}}": cat_svg(), "{{BUDGET_SVG}}": budget_svg(), "{{MJ_SVG}}": MJ_SVG, "{{ARCH_SVG}}": ARCH_SVG, "{{POS_SVG}}": POS_SVG, "{{VOL_SVG}}": VOL_SVG, "{{SWIGLU_SVG}}": SWIGLU, "{{SILU_SVG}}": SILU, "{{OUT_FLOOR}}": esc(floor_line), "{{OUT_MAIN}}": esc(main),
       "{{OUT_DEEP}}": esc(deep), "{{OUT_MJ}}": esc(mj), "{{W_D1}}": w(v_d1), "{{W_D2T}}": w(v_d2t), "{{W_D2U}}": w(v_d2u), "{{W_FLOOR}}": w(floor),
       "{{V_D1}}": f"{v_d1:.3f}", "{{V_D2T}}": f"{v_d2t:.3f}", "{{V_D2U}}": f"{v_d2u:.3f}", "{{V_FLOOR}}": f"{floor:.3f}",
       "{{SEEDS_STD}}": dots(set()), "{{SEEDS_NONORM}}": dots({1, 2, 4, 8})}
for k, v in rep.items():
    assert k in body, k
    body = body.replace(k, v)
assert "{{" not in body
# log-scale widths for the SwiGLU scaling bars
for old, val in [("2%", 3.5e-7), ("22%", 3.5e-5), ("42%", 3.5e-3), ("63%", 0.45), ("84%", 49)]:
    body = body.replace(f'style="width:{old}"', f'style="width:{(math.log10(val) + 7) / 9 * 100:.0f}%"', 1)
doc = head + EXTRA + "</style>\n</head>\n<body>\n\n" + body + "\n" + script
open(f"{repo}/docs/day2.html", "w", encoding="utf-8").write(doc)
print("wrote", len(doc), "bytes")
