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
svg .h3{fill:var(--c1);fill-opacity:.28;stroke:var(--c1);stroke-width:1.2}
svg .kv0{fill:var(--c2);stroke:var(--c2)} svg .kv1{fill:var(--c3);stroke:var(--c3)}
svg .lk0{stroke:var(--c2);stroke-width:1.5} svg .lk1{stroke:var(--c3);stroke-width:1.5}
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


# ---------- 普通多头、GQA、MQA ----------
def gqa_panel(x0, title, n_kv, cap):
    s = f'<text class="tcb" x="{x0 + 108}" y="20" text-anchor="middle">{title}</text>'
    s += f'<text class="tcm" x="{x0 - 6}" y="58" text-anchor="end">Q</text><text class="tcm" x="{x0 - 6}" y="134" text-anchor="end">KV</text>'
    group = 8 // n_kv
    for i in range(8):
        x = x0 + i * 27
        s += cell(x, 40, 22, 26, "h3", i)
        g = i // group
        s += f'<line class="lk{g % 2}" x1="{x + 11}" y1="66" x2="{x + 11}" y2="116"/>'
    for g in range(n_kv):
        x = x0 + g * group * 27
        w = group * 27 - 5
        s += (f'<rect class="kv{g % 2}" x="{x}" y="116" width="{w}" height="26" rx="3" fill-opacity=".35"/>'
              f'<text class="tx" x="{x + w / 2}" y="134" text-anchor="middle">{g}</text>')
    s += f'<text class="tcm" x="{x0 + 108}" y="166" text-anchor="middle">{cap}</text>'
    return s


GQA_SVG = (f'<svg viewBox="0 0 770 180" role="img" aria-label="8 个 Q 头：普通多头每个 Q 头有自己的 KV 头；'
           f'GQA 4 个 Q 头一组共用 1 个 KV 头，共 2 个；MQA 全部共用 1 个">'
           f'{gqa_panel(30, "普通多头：8 个 KV 头", 8, "KV 缓存 8 份")}'
           f'{gqa_panel(290, "GQA：2 个 KV 头", 2, "KV 缓存 2 份，省 3/4")}'
           f'{gqa_panel(550, "MQA：1 个 KV 头", 1, "KV 缓存 1 份，省 7/8")}</svg>')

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
