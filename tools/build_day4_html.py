"""生成 docs/day4.html：样式和脚本取自 docs/day1.html，正文是 tools/day4_body.html，
图（SVG）在本文件里画，训练输出取自 tools/day4_train_output.txt。

用法（在仓库根目录）：
    python train_day4.py --impl solutions.day4_solution > tools/day4_train_output.txt   # 训练输出变了才需要
    python tools/build_day4_html.py
"""
import html
import math
import re
from pathlib import Path

repo = str(Path(__file__).resolve().parent.parent)
body_path, out_txt = f"{repo}/tools/day4_body.html", f"{repo}/tools/day4_train_output.txt"
d1 = open(f"{repo}/docs/day1.html", encoding="utf-8").read()
head = d1[: d1.index("</style>")]
script = d1[d1.index("<script>"):]
head = re.sub(r"<title>.*?</title>", "<title>Day 4：多头注意力、GQA、QK-Norm · mini-transformer</title>", head)
head = head.replace("h2{break-after:avoid} pre,table,.pipe,.todo{break-inside:avoid}",
                    "h2{break-after:avoid} pre,table,.pipe,.todo,.ladder,.fig{break-inside:avoid}")
EXTRA = """
/* ---- Day 4 additions ---- */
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
svg .tc{fill:var(--fg);font:13px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcb{fill:var(--fg);font:600 14px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .tcm{fill:var(--muted);font:12px -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
svg .h0{fill:var(--c2);fill-opacity:.28;stroke:var(--c2);stroke-width:1.2}
svg .h1{fill:var(--c3);fill-opacity:.28;stroke:var(--c3);stroke-width:1.2}
svg .h2{fill:var(--c4);fill-opacity:.28;stroke:var(--c4);stroke-width:1.2}
svg .bxa{fill:var(--accent-soft);stroke:var(--accent);stroke-width:1.5}
svg .newbox{fill:var(--note-bg);stroke:var(--note-bd);stroke-width:2}
svg .sbar{fill:var(--accent)} svg .sbarhi{fill:var(--warn-bd)} svg .sbarlo{fill:var(--faint)}
h4{font-size:17px;margin:28px 0 8px}
.timeline .s1{flex:12} .timeline .s2{flex:23} .timeline .s3{flex:3} .timeline .s4{flex:7}
details.more>summary{color:var(--accent);font-weight:600}
"""


def marker(mid, cls):
    return (f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path class="{cls}" d="M0,0 L10,5 L0,10 z"/></marker>')


def cell(x, y, w, h, cls, txt):
    return (f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="3"/>'
            f'<text class="tx" x="{x + w / 2}" y="{y + h / 2 + 5}" text-anchor="middle">{txt}</text>')


# ---------- 拆头：D = 6，3 个头，2 个位置 ----------
def split_svg():
    cw, ch, x0, y0 = 42, 34, 96, 52
    s = f'<defs>{marker("ahS", "ah")}</defs>'
    s += f'<text class="tcb" x="{x0 + 3 * cw}" y="22" text-anchor="middle">拆头之前：x [T = 2, D = 6]</text>'
    for t in range(2):
        s += f'<text class="tc" x="{x0 - 10}" y="{y0 + t * ch + ch / 2 + 5}" text-anchor="end">位置 {t}</text>'
        for j in range(6):
            s += cell(x0 + j * cw, y0 + t * ch, cw - 2, ch - 2, f"h{j // 2}", 6 * t + j)
    for h in range(3):
        s += f'<text class="tcm" x="{x0 + (2 * h + 1) * cw - 1}" y="{y0 + 2 * ch + 16}" text-anchor="middle">头 {h}</text>'
    s += f'<path class="ln" d="M{x0 + 6 * cw + 12},{y0 + ch} H{x0 + 6 * cw + 70}" marker-end="url(#ahS)"/>'
    s += f'<text class="tm" x="{x0 + 6 * cw + 41}" y="{y0 + ch - 8}" text-anchor="middle">view</text>'
    s += f'<text class="tm" x="{x0 + 6 * cw + 41}" y="{y0 + ch + 18}" text-anchor="middle">transpose</text>'
    bx = x0 + 6 * cw + 84
    s += f'<text class="tcb" x="{bx + 145}" y="22" text-anchor="middle">拆头以后：[H = 3, T = 2, hd = 2]</text>'
    for h in range(3):
        hx = bx + h * 104
        s += f'<text class="tcm" x="{hx + cw}" y="{y0 - 8}" text-anchor="middle">头 {h}</text>'
        for t in range(2):
            for j in range(2):
                s += cell(hx + j * cw, y0 + t * ch, cw - 2, ch - 2, f"h{h}", 6 * t + 2 * h + j)
    s += (f'<text class="tcm" x="{bx + 145}" y="{y0 + 2 * ch + 16}" text-anchor="middle">'
          f'每个头各做一次 Day 3 的注意力，打分表各是 T × T</text>')
    return (f'<svg viewBox="0 0 740 150" role="img" aria-label="拆头：6 维的向量切成 3 段，每段 2 维，'
            f'分给 3 个头；每个头拿到所有位置的同一段">{s}</svg>')


# ---------- GQA：Day 3 的数据流图，把每个头画成一格（D = 64，8 个 Q 头，2 个 KV 头） ----------
def gqa_flow():
    def b(x, y, w, t, cls):
        return (f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="34" rx="6"/>'
                f'<text class="tx" x="{x + w / 2}" y="{y + 22}" text-anchor="middle">{t}</text>')

    def stack(x, y, w, t):                    # 后面叠几层：每个头各算一份
        out = "".join(f'<rect class="bx" x="{x + 3 * k}" y="{y - 3 * k}" width="{w}" height="34" rx="6"/>' for k in (3, 2, 1))
        return out + b(x, y, w, t, "bx")

    def heads(x0, y, labels):                 # 一个头一格；颜色 = 它属于哪个 KV 头那一组
        return "".join(cell(x0 + 22 * i, y, 20, 34, f"h{g}", g if lab is None else lab)
                       for i, (g, lab) in enumerate(labels))

    def lab(x, y, t, cls="tm", anchor="middle"):
        return f'<text class="{cls}" x="{x}" y="{y}" text-anchor="{anchor}">{t}</text>'

    arrow = lambda d: f'<path class="ln" d="{d}" marker-end="url(#ahG)"/>'
    Q, K, V = 40, 124, 262                     # 三行的上沿；中线是 +17
    QH = [(i // 4, i) for i in range(8)]       # 8 个 Q 头，0–3 一组、4–7 一组
    KV2 = [(0, None), (1, None)]               # 2 个 KV 头
    KV8 = [(i // 4, None) for i in range(8)]   # repeat_kv 以后：0 0 0 0 1 1 1 1
    s = f'<defs>{marker("ahG", "ah")}</defs>'
    s += b(8, K, 44, "x", "bx") + lab(30, K + 51, "[B,T,64]")
    for y, name, cap, shape in [(Q, "q_proj", "我在找什么", "[B,T,64]"), (K, "k_proj", "我是什么", "[B,T,16]"),
                                (V, "v_proj", "我能提供什么", "[B,T,16]")]:
        s += arrow(f"M52,{K + 17} H64 V{y + 17} H72") if y != K else arrow(f"M52,{K + 17} H72")
        s += b(74, y, 70, name, "bxa") + lab(109, y - 6, cap, "tcm") + lab(109, y + 48, shape)
    for y, name in [(Q, "q_norm"), (K, "k_norm")]:
        s += arrow(f"M144,{y + 17} H162") + b(164, y, 66, name, "newbox")
    # 拆头：虚线左边是一整条 64 维（或 16 维）的向量，右边每格是一个头
    s += '<line class="ln" x1="250" y1="24" x2="250" y2="306" stroke-dasharray="4 4"/>' + lab(250, 16, "split_heads")
    s += arrow(f"M230,{Q + 17} H418") + heads(420, Q, QH) + lab(507, Q - 8, "q：8 个头", "tcm") + lab(507, Q + 48, "[B,8,T,8]")
    for y, name in [(K, "k"), (V, "v")]:
        s += arrow(f"M{230 if y == K else 144},{y + 17} H268") + heads(270, y, KV2) + lab(291, y - 8, f"{name}：2 个头", "tcm")
        s += lab(291, y + 48, "[B,2,T,8]")
        s += arrow(f"M312,{y + 17} H326") + b(328, y, 80, "repeat_kv", "newbox") + arrow(f"M408,{y + 17} H418")
        s += heads(420, y, KV8) + lab(507, y - 8, "每个复制 4 份", "tcm") + lab(507, y + 48, "[B,8,T,8]")
    s += lab(376, 206, "生成时缓存的是 k、v 这 2 个头，不是 8 个", "tcm")
    # 和 Day 3 一样：打分 -> 挡住右上角 -> softmax -> 乘 v，只是每个头各做一份
    s += arrow(f"M594,{Q + 17} H608 V88 H622") + arrow(f"M594,{K + 17} H608 V102 H622")
    s += stack(624, 78, 100, "q·kᵀ / √8") + lab(748, 92, "8 个头", "tcm", "start") + lab(748, 108, "各一张", "tcm", "start")
    s += stack(624, 138, 100, "挡住右上角") + stack(624, 198, 100, "softmax")
    s += arrow("M674,112 V136") + arrow("M674,172 V196") + arrow(f"M674,232 V{V - 2}")
    s += f'<circle class="bx" cx="674" cy="{V + 17}" r="17"/><text class="tx" x="674" y="{V + 22}" text-anchor="middle">@</text>'
    s += arrow(f"M594,{V + 17} H655")
    s += arrow(f"M674,{V + 34} V328") + b(624, 330, 100, "merge_heads", "newbox") + lab(674, 380, "[B,T,64]")
    s += lab(612, 351, "8 个头拼回 64 维", "tcm", "end")
    s += arrow("M724,347 H742") + b(744, 330, 64, "o_proj", "bxa") + lab(776, 380, "[B,T,64]")
    # 图例
    s += f'<rect class="newbox" x="652" y="10" width="18" height="12" rx="3"/>' + lab(676, 21, "今天新加的", "tcm", "start")
    s += f'<rect class="bxa" x="652" y="30" width="18" height="12" rx="3"/>' + lab(676, 41, "Day 3 就有的", "tcm", "start")
    s += cell(8, 334, 20, 22, "h0", "") + lab(36, 350, "Q 头 0–3，和它们共用的 KV 头 0", "tcm", "start")
    s += cell(8, 362, 20, 22, "h1", "") + lab(36, 378, "Q 头 4–7，和它们共用的 KV 头 1", "tcm", "start")
    return (f'<svg viewBox="0 0 812 392" role="img" aria-label="GQA 的数据流，和 Day 3 的图一样，每个头画成一格：'
            f'q 拆成 8 个头；k、v 只拆成 2 个头，repeat_kv 把每个复制 4 份，排成 0 0 0 0 1 1 1 1，和 8 个 Q 头一一对上；'
            f'然后每个头各做一次打分、挡住右上角、softmax、乘 v；最后拼回 64 维，经 o_proj 输出">{s}</svg>')


GQA_SVG = gqa_flow()

# ---------- 训练输出 ----------
out = open(out_txt, encoding="utf-8").read()
esc = lambda s: html.escape(s, quote=False)


def section(start, end):
    i = out.index(start)
    j = out.index(end, i) if end else len(out)
    return out[i:j].strip("\n")


hand = section("0. 手算的例子", "\n\n1. 主实验")
main = section("1. 主实验", "\n\n2. 每个头各找什么")
heads = section("2. 每个头各找什么", "\n\n3. QK-Norm")
qk = section("3. QK-Norm", "\n\n总用时")
final = dict(re.findall(r"([^：，]+?) (\d\.\d+)", next(l for l in out.splitlines() if l.startswith("最终 val loss")).split("：", 1)[1]))
v_d3, v_mha, v_gqa = (float(final[k]) for k in ["Day3 单头", "8 头", "8 头 GQA"])
quad = {m.group(1).strip(): (float(m.group(2)), int(m.group(3).replace(",", "")))
        for m in re.finditer(r"^   ([18] 头(?: \+ QK-Norm)?)\s+(\d\.\d+)\s+([\d,]+)", qk, re.M)}
assert len(quad) == 4, quad
kv = {m.group(1).strip(): (m.group(2), m.group(3))
      for m in re.finditer(r"^   (Llama 3\.1 8B|OLMo 2 7B|OLMo 2 32B)\s+.*?(\d+ GiB)\s+(\d+ GiB)", hand, re.M)}
assert len(kv) == 3, kv
FLOOR = 2.482
w = lambda v: f"{(v - 2.0) / 0.6 * 100:.1f}"


# ---------- KV 缓存：Llama 3.1 8B 存满 128K ----------
def kv_svg():
    gqa = int(kv["Llama 3.1 8B"][0].split()[0])
    mha = int(kv["Llama 3.1 8B"][1].split()[0])
    rows = [("实际（GQA，8 个 KV 头）", gqa, "sbar"), ("每个 Q 头都有自己的 KV", mha, "sbarhi"), ("模型权重本身（bf16）", 15, "sbarlo")]
    s, x0, scale = "", 200, 440 / mha
    for i, (name, v, cls) in enumerate(rows):
        y = 18 + i * 40
        s += f'<text class="tc" x="{x0 - 10}" y="{y + 18}" text-anchor="end">{name}</text>'
        s += f'<rect class="{cls}" x="{x0}" y="{y}" width="{v * scale:.1f}" height="26" rx="3"/>'
        s += f'<text class="tx" x="{x0 + v * scale + 8:.1f}" y="{y + 18}">{"约 " if cls == "sbarlo" else ""}{v} GiB</text>'
    s += f'<text class="tcm" x="{x0 + 220}" y="148" text-anchor="middle">Llama 3.1 8B，一条序列存满 131,072 个 token 时的 KV 缓存</text>'
    return f'<svg viewBox="0 0 720 158" role="img" aria-label="Llama 3.1 8B 存满 128K 个 token：GQA 的 KV 缓存 {gqa} GiB，不用 GQA 要 {mha} GiB，模型权重约 15 GiB">{s}</svg>'


# ---------- QK-Norm：最大打分（对数刻度） ----------
def qk_svg():
    x0, span = 150, 420  # 1 到 10,000：每个数量级 105 像素
    xs = lambda v: x0 + span * math.log10(max(v, 1)) / 4
    s = ""
    for p in range(5):
        x = x0 + span * p / 4
        s += f'<line class="axis" x1="{x}" y1="14" x2="{x}" y2="182"/><text class="tm" x="{x}" y="198" text-anchor="middle">{10 ** p:,}</text>'
    for i, name in enumerate(["1 头", "1 头 + QK-Norm", "8 头", "8 头 + QK-Norm"]):
        loss, mx = quad[name]
        y = 22 + i * 40
        cls = "sbar" if "QK" in name else "sbarhi"
        s += f'<text class="tc" x="{x0 - 10}" y="{y + 17}" text-anchor="end">{name}</text>'
        s += f'<rect class="{cls}" x="{x0}" y="{y}" width="{xs(mx) - x0:.1f}" height="24" rx="3"/>'
        s += f'<text class="tx" x="{xs(mx) + 8:.1f}" y="{y + 17}">{mx:,}</text>'
        s += f'<text class="tcm" x="700" y="{y + 17}" text-anchor="end">loss {loss:.3f}</text>'
    s += f'<text class="tcm" x="{x0 + span / 2}" y="218" text-anchor="middle">最大的打分 q·k / √hd（对数刻度）；学习率 3e-2，训练 300 步</text>'
    return f'<svg viewBox="0 0 710 226" role="img" aria-label="学习率 3e-2 时的最大打分：不加 QK-Norm 涨到上千，加了以后在 15 以内">{s}</svg>'


def sized(svg):
    """按 viewBox 的宽度给 SVG 一个固定宽度：宽屏上不会被放大，窄屏上仍按 max-width:100% 缩小。"""
    vbw = re.search(r'viewBox="0 0 (\d+) \d+"', svg).group(1)
    return svg.replace("<svg ", f'<svg width="{vbw}" ', 1)


SPLIT_SVG, GQA_SVG, KV_SVG, QK_SVG = map(sized, [split_svg(), GQA_SVG, kv_svg(), qk_svg()])

body = open(body_path, encoding="utf-8").read()
rep = {"{{SPLIT_SVG}}": SPLIT_SVG, "{{GQA_SVG}}": GQA_SVG, "{{KV_SVG}}": KV_SVG, "{{QK_SVG}}": QK_SVG,
       "{{OUT_HAND}}": esc(hand), "{{OUT_MAIN}}": esc(main), "{{OUT_HEADS}}": esc(heads), "{{OUT_QK}}": esc(qk),
       "{{W_D3}}": w(v_d3), "{{W_MHA}}": w(v_mha), "{{W_GQA}}": w(v_gqa), "{{W_FLOOR}}": w(FLOOR),
       "{{V_D3}}": f"{v_d3:.3f}", "{{V_MHA}}": f"{v_mha:.3f}", "{{V_GQA}}": f"{v_gqa:.3f}", "{{V_FLOOR}}": f"{FLOOR:.3f}"}
for k, v in rep.items():
    assert k in body, k
    body = body.replace(k, v)
assert "{{" not in body
doc = head + EXTRA + "</style>\n</head>\n<body>\n\n" + body + "\n" + script
open(f"{repo}/docs/day4.html", "w", encoding="utf-8").write(doc)
print("wrote", len(doc), "bytes")
