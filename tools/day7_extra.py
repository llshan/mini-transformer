"""Day 7 白板 1.5 节"多讲一点"里的数：人名方向到底是什么、随机方向对照、删掉这个方向。

和 run_day7.py 第 4 节用同一个模型、同样的分组；这里多看几组字，多做两个实验。
用法（在仓库根目录，约 1 分钟）：
    python tools/day7_extra.py > tools/day7_extra_output.txt
"""
import re
import sys
from collections import Counter
from pathlib import Path

import torch

repo = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo))
import solutions.day7_solution as m  # noqa: E402

torch.set_grad_enabled(False)
text = open(repo / "data/tinyshakespeare.txt", encoding="utf-8").read()
tok = m.CharTokenizer(text)
n = int(0.9 * len(text))
train_text, val_text = text[:n], text[n:]
model = m.load_model(str(repo / "data/day6_model.pt"), "cpu")
UP = torch.tensor([c.isupper() for c in tok.decode(list(range(tok.vocab_size)))])
LAYER = 2


def ids(s: str) -> torch.Tensor:
    return torch.tensor([tok.encode(s)])


GROUPS = [(1, "人名行里的大写字母（A 组）"), (5, "台词里行中间的大写字母"), (3, "台词里的 I"),
          (4, "台词里行首的大写字母"), (2, "台词里的小写字母（B 组）")]


def labels(s: str) -> torch.Tensor:
    """1、2 和 run_day7.py 一样（A 组、B 组）；另外 3 = 台词里的 I，4 = 台词里行首的别的大写字母，5 = 台词里行中间的别的大写字母。"""
    lab = torch.zeros(len(s), dtype=torch.long)
    pos = 0
    for line in s.split("\n"):
        is_name = re.fullmatch(r"[A-Z][A-Z ']*:", line) is not None
        for i, c in enumerate(line):
            if is_name and c.isupper():
                lab[pos + i] = 1
            elif not is_name and c.islower():
                lab[pos + i] = 2
            elif not is_name and c == "I":
                lab[pos + i] = 3
            elif not is_name and c.isupper():
                lab[pos + i] = 4 if i == 0 else 5
        pos += len(line) + 1
    return lab


def collect(s: str, layers, T: int = 128):
    lab, x = labels(s), ids(s)[0]
    hs, ls = {k: [] for k in layers}, []
    for i in range(0, len(s) - T + 1, T):
        res = m.capture_residuals(model, x[i : i + T][None])
        for k in layers:
            hs[k].append(res[k][0])
        ls.append(lab[i : i + T])
    return {k: torch.cat(h) for k, h in hs.items()}, torch.cat(ls)


h, lab = collect(train_text[:300_000], [0, LAYER])
hv, labv = collect(val_text[:50_000], [0, LAYER])
dirs = {}
for layer in [0, LAYER]:
    a, b = h[layer][lab == 1].mean(0), h[layer][lab == 2].mean(0)
    dirs[layer] = (a - b, (a + b) / 2)

print("① 第 0 层（Embedding）和第 2 层，各用同样的办法找一个方向；验证集前 5 万个字投影上去")
qs = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])
for layer in [0, LAYER]:
    v, mid = dirs[layer]
    score = (hv[layer] - mid) @ (v / v.norm())
    print(f"   第 {layer} 层：v 长 {v.norm():.1f}。每组：个数，正的比例，分位数（10% 25% 50% 75% 90%）")
    for k, name in GROUPS:
        sk = score[labv == k]
        q = " ".join(f"{t:+.2f}" for t in torch.quantile(sk, qs).tolist())
        print(f"     {name}  {len(sk):,}  {(sk > 0).float().mean() * 100:.1f}%  {q}")
mid_line = [w for line in val_text[:50_000].split("\n") if not re.fullmatch(r"[A-Z][A-Z ']*:", line)
            for w in re.findall(r"(?<=.)\b[A-HJ-Z][a-z']+", line)]
common = [w for w, _ in Counter(mid_line).most_common(8)]
print(f"   台词里行中间的大写字母，最常见的词：{'、'.join(common)}")

v, mid = dirs[LAYER]
u = v / v.norm()
prompt = "ROMEO:\nI do not know what you mean, my good "
x = ids(prompt)


def p_upper(vec, idx=x):
    hook = m.add_to_residual(model, LAYER, vec)
    try:
        return m.stable_softmax(model(idx)[0, -1])[UP].sum().item()
    finally:
        hook.remove()


g = torch.Generator().manual_seed(0)
rand = []
for _ in range(100):
    r = torch.randn(128, generator=g)
    rand.append(p_upper(r / r.norm() * v.norm()))
rand = torch.tensor(rand)
print(f"\n② 对照：100 个随机方向，长度都和 v 一样（{v.norm():.1f}），α = 1 加进第 {LAYER} 层，看 {prompt[-9:]!r} 的下一个字")
print(f"   P(大写字母)：不加 {p_upper(torch.zeros(128)):.2f}；加 v {p_upper(v):.2f}；"
      f"加随机方向 平均 {rand.mean():.2f}，最高 {rand.max():.2f}，超过 0.5 的 {int((rand > 0.5).sum())} 个")


def remove_dir(uu, c):
    """第 LAYER 层出口：每个位置在 uu 上的投影（减掉中点 c 之后）设成 0，别的方向不动。"""
    return model.blocks[LAYER - 1].register_forward_hook(lambda module, inputs, out: out - ((out - c) @ uu)[..., None] * uu)


def val_losses(T: int = 128):
    s = val_text[:50_000]
    xs, lab_ = ids(s)[0], labels(s)
    out, ls = [], []
    for i in range(0, len(s) - T, T):
        lo = model(xs[i : i + T][None])[0]
        lp = lo - torch.logsumexp(lo, -1, keepdim=True)
        out.append(-lp[torch.arange(T), xs[i + 1 : i + T + 1]])
        ls.append(lab_[i : i + T])
    return torch.cat(out), torch.cat(ls)


base, lv = val_losses()
hook = remove_dir(u, mid)
try:
    gone, _ = val_losses()
finally:
    hook.remove()
r = torch.randn(128, generator=torch.Generator().manual_seed(1))
hook = remove_dir(r / r.norm(), mid)
try:
    gone_r, _ = val_losses()
finally:
    hook.remove()
print(f"\n③ 删掉 v 方向：第 {LAYER} 层出口每个位置在 v 上的投影设成 0（减掉中点之后），别的方向不动")
print("   验证集前 5 万个字的 loss          不删     删 v     删一个随机方向")
for name, mk in [("全部位置", torch.ones_like(lv, dtype=torch.bool)), ("台词里的小写字母（猜下一个字）", lv == 2),
                 ("人名行里的大写字母（猜下一个字）", lv == 1)]:
    print(f"   {name}  {base[mk].mean():.3f}  {gone[mk].mean():.3f}  {gone_r[mk].mean():.3f}")
for p in ["ROMEO:\nI do not know what you mean.\n\n", prompt]:
    xp = ids(p)
    p0 = m.stable_softmax(model(xp)[0, -1])[UP].sum().item()
    hook = remove_dir(u, mid)
    try:
        p1 = m.stable_softmax(model(xp)[0, -1])[UP].sum().item()
        torch.manual_seed(0)
        out1 = m.generate_cached(model, xp, 60, temperature=0.8)
    finally:
        hook.remove()
    torch.manual_seed(0)
    out0 = m.generate_cached(model, xp, 60, temperature=0.8)
    print(f"   前文以 {p[-12:]!r} 结尾：P(大写字母) 不删 {p0:.2f}，删 v {p1:.2f}")
    print(f"     不删，接着写：{tok.decode(out0[0, xp.shape[1]:].tolist())!r}")
    print(f"     删 v，接着写：{tok.decode(out1[0, xp.shape[1]:].tolist())!r}")
