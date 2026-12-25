"""Day 5 最后 10 分钟：给多头注意力加上 RoPE，训练，再做几个小实验。

四件事：
  0. 手算的例子：平面上的旋转；打分只看两个位置的差；4 对数各转多快。
  1. 主实验：没有位置信息（Day 4）、GPT-2 的位置向量、RoPE，loss 差多少？1 个头和 8 个头呢？
  2. 每个头看多远：有了位置，有的头专看上一个字。
  3. 顺序和长度：打乱前面的字，预测变不变？比训练时更长的文本呢？

用法：
    python train_day5.py                                  # 训练你写的 day5_skeleton.py
    python train_day5.py --impl solutions.day5_solution   # 用参考答案跑
CPU 上约 1.5 分钟。loss 仍然借用 F.cross_entropy，Day 6 会手写它。
"""
import argparse
import importlib
import math
import time
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F

from solutions.day4_solution import MinimalLM as Day4LM

p = argparse.ArgumentParser()
p.add_argument("--impl", default="day5_skeleton", help="从哪个模块导入 MinimalLM / apply_rope 等")
p.add_argument("--steps", type=int, default=2000)
args = p.parse_args()
m = importlib.import_module(args.impl)
torch.set_num_threads(1)  # 模型很小，多线程的调度开销比计算还大，单线程反而快

LR = 3e-3  # 和 Day 3、Day 4 一样，方便比较

# ---------- 数据：和前几天完全一样 ----------
text = open("data/tinyshakespeare.txt", encoding="utf-8").read()
tok = m.CharTokenizer(text)
V = tok.vocab_size
data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]


def get_batch(split: str, B: int = 32, T: int = 64):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    x = torch.stack([d[i : i + T] for i in ix])
    y = torch.stack([d[i + 1 : i + T + 1] for i in ix])
    return x, y


def lm_loss(model, x, y):
    return F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))


@torch.no_grad()
def val_loss(model, iters: int = 50, T: int = 64) -> float:
    """在验证集上估 loss：固定取同样的 50 个 batch 求平均。T 是每段多少个字。"""
    state = torch.get_rng_state()  # 不打乱训练用的随机数，训练过程和不估 loss 时完全一样
    torch.manual_seed(1)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch("val", T=T)
        total += lm_loss(model, x, y).item()
    torch.set_rng_state(state)
    return total / iters


def pad(s: str, width: int, right: bool = False) -> str:
    """按显示宽度补空格：一个汉字占两格，表格才能对齐。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return " " * (width - w) + s if right else s + " " * (width - w)


def train(models: dict, steps: int, lr: float = LR, log_every: int = 500):
    """用同样的 batch 同时训练几个模型，方便对比。每 log_every 步打印一次验证集 loss。"""
    opts = {k: torch.optim.AdamW(v.parameters(), lr=lr) for k, v in models.items()}
    torch.manual_seed(0)
    if log_every:
        print("   验证集 loss（训练了多少步之后）")
        print(f"{'step':>6}  " + "  ".join(pad(k, 14, right=True) for k in models))
    for step in range(steps + 1):
        if log_every and step % log_every == 0:
            print(f"{step:>6}  " + "  ".join(f"{val_loss(model):>14.3f}" for model in models.values()))
        if step == steps:
            break
        x, y = get_batch("train")
        for k, model in models.items():
            loss = lm_loss(model, x, y)
            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            opts[k].step()


class WithPosition(nn.Module):
    """GPT-2 的做法（Day 3 的预告）：每个位置再学一个向量，加到 Embedding 上。只学了 max_len 个位置。"""

    def __init__(self, lm, max_len: int = 64):
        super().__init__()
        self.lm = lm
        self.pos = nn.Parameter(torch.randn(max_len, lm.d_model) * 0.02)

    def forward(self, idx):
        lm = self.lm
        x = lm.embed(idx) + self.pos[: idx.shape[1]]
        for b in lm.blocks:
            x = b(x)
        return lm.norm_f(x) @ lm.embed.weight.T


t_start = time.time()

# ---------- 0. 手算的例子 ----------
print("0. 手算的例子（白板上为了好算，每个位置转 30°）")
deg = math.radians
f3 = lambda t: f"{float(t):.3f}".replace("-0.000", "0.000")
vec = lambda v: "(" + ", ".join(f3(t) for t in v) + ")"
e1 = torch.tensor([1.0, 0.0])
r34 = m.rotate_2d(torch.tensor([3.0, 4.0]), deg(90))
print(f"   rotate_2d：(1, 0) 转 30° -> {vec(m.rotate_2d(e1, deg(30)))}；(3, 4) 转 90° -> {vec(r34)}，长度还是 {r34.norm():.0f}")
turn = lambda v, pos, step=30: m.rotate_2d(v, deg(step * pos))  # 放到位置 pos 上：转 step° × pos
print("   q = k = (1, 0)：")
for mq, nk in [(2, 1), (4, 3), (4, 0)]:
    q, k = turn(e1, mq), turn(e1, nk)
    print(f"     q 在位置 {mq}，k 在位置 {nk}（差 {mq - nk}）：q -> {vec(q)}，k -> {vec(k)}，点积 {f3((q * k).sum())}")
print("   前两行坐标全变了，点积一样：只看两个位置差多少")
print("   整张点积表（第 m 行：q 在位置 m；第 n 列：k 在位置 n）：每条斜线上的数一样")
f2 = lambda t, w=7: f"{float(t):>{w}.2f}".replace("-0.00", " 0.00")
print("     " + " " * 8 + "".join(pad(f"k 在 {n}", 7, right=True) for n in range(6)))
for mq in range(6):
    print("     " + pad(f"q 在 {mq}", 8) + "".join(f2((turn(e1, mq) * turn(e1, n)).sum()) for n in range(mq + 1)))

chars = "to you"
k_o = torch.tensor([2.0, 0.0])                     # 'o' 的 k；别的字的 k 是 0
q_day4 = torch.tensor([4.0, 0.0])                  # Day 4：只说"我找 'o'"
q_rope = m.rotate_2d(q_day4, deg(-30))             # 少转一格：找上一个 'o'
last = len(chars) - 1
print(f"\n   \"{chars}\" 里最后的 'u' 找 'o'（'o' 的 k = (2, 0)，别的字的 k = (0, 0)，打分 = q·k / 2）：")
print("     " + pad("", 30) + "".join(f"{repr(c):>7}" for c in chars))
for name, q, rope in [(f"没有位置，q = {vec(q_day4)}", q_day4, False), (f"RoPE，q = {vec(q_rope)}", q_rope, True)]:
    qq = turn(q, last) if rope else q
    s_ = torch.tensor([(qq * (turn(k_o, n) if rope else k_o)).sum().item() / 2 if c == "o" else 0.0
                       for n, c in enumerate(chars)])
    w_ = torch.softmax(s_, dim=0)
    print("     " + pad(name, 30) + "".join(f2(v) for v in s_.tolist()) + "   打分")
    print("     " + pad("", 30) + "".join(f"{v:>7.3f}" for v in w_.tolist()) + "   权重")

print("\n   只看位置的头：每个字的 k 都是 (2, 0)，'u' 在位置 5。隔 d 个字分到的权重：")
print("     " + pad("d =", 24) + "".join(f"{d:>7}" for d in range(6)))
for name, start in [("q 起点 -30°（少拨一格）", -30), ("q 起点 -60°（少拨两格）", -60)]:
    qq = turn(m.rotate_2d(q_day4, deg(start)), last)
    s_ = torch.tensor([(qq * turn(k_o, n)).sum().item() / 2 for n in range(len(chars))])
    w_ = torch.softmax(s_, dim=0).flip(0)              # 反过来排：第 d 个是隔 d 个字
    print("     " + pad(name, 24) + "".join(f"{v:>7.3f}" for v in w_.tolist()))
print("   少拨几格，最高的就落在往回第几个字上；对照实验 2 的头 6、头 4")

print("\n   只有一种速度会认错。'o' 隔 d 个字时，每一对的打分（q 比 k 少转一格；q 长 4，k 长 2，除以 2）：")
ds = [1, 2, 7, 13]
print("     " + pad("d =", 22) + "".join(f"{d:>7}" for d in ds))
tot = [0.0] * len(ds)
for name, step in [("快的一对（每位 30°）", 30), ("慢的一对（每位 3°）", 3)]:
    q0 = m.rotate_2d(q_day4, deg(-step))
    row = [(turn(q0, 20, step) * turn(k_o, 20 - d, step)).sum().item() / 2 for d in ds]
    tot = [a + b for a, b in zip(tot, row)]
    print("     " + pad(name, 22) + "".join(f2(v) for v in row))
print("     " + pad("加起来", 22) + "".join(f2(v) for v in tot))
print("   快的一对分不清隔 1 个和隔 13 个，慢的一对分不清隔 1 个和隔 2 个；加起来，隔 1 个最高")

x8 = torch.arange(1.0, 9.0)
c8, s8 = m.rope_cos_sin(2, 8)
print("\n   apply_rope：x = [1, 2, ..., 8] 放在位置 1（真模型的转速）")
row8 = lambda t: "[" + ", ".join(f3(v) for v in t.tolist()) + "]"
print(f"     cos 表位置 1 那一行   {row8(c8[1])}")
print(f"     sin 表位置 1 那一行   {row8(s8[1])}")
print(f"     rotate_half(x)        {row8(m.rotate_half(x8))}")
print(f"     apply_rope 的结果     {row8(m.apply_rope(x8, c8[1], s8[1]))}")
print(f"   第 0 维和第 4 维这一对：rotate_2d((1, 5), 1 弧度) -> {vec(m.rotate_2d(torch.tensor([1.0, 5.0]), 1.0))}，一样")

hd = 8
cos, sin = m.rope_cos_sin(64, hd)
theta = torch.atan2(sin[1, : hd // 2], cos[1, : hd // 2])  # 位置 1 上各对转的角度，就是 θ_i
print(f"\n   真模型的频率表（head_dim = {hd}，base = 10000）：cos、sin 表的形状都是 {tuple(cos.shape)}")
for i, th in enumerate(theta.tolist()):
    print(f"     第 {i} 对（第 {i} 维和第 {i + hd // 2} 维）：每个位置转 {th:g} 弧度，转一圈要 {2 * math.pi / th:,.1f} 个位置")
dists = [0, 1, 2, 3, 4, 8, 16, 32, 63]
print("   隔 d 个字时，每一对贡献的打分 cos(d·θ)（q、k 这一对都是 (1, 0) 时）：")
print("     " + pad("d =", 8) + "".join(f"{d:>7}" for d in dists))
for i, th in enumerate(theta.tolist()):
    print("     " + pad(f"第 {i} 对", 8) + "".join(f"{math.cos(d * th):>7.2f}" for d in dists))
print("   第 0 对转得最快，最能分清相邻的几个字；第 3 对几乎不动，64 个字以内都差不多")
print()

# ---------- 1. 主实验 ----------
models = {}
torch.manual_seed(0)
models["Day4 无位置"] = Day4LM(V, 64, n_layers=1, n_heads=8, n_kv_heads=2)
torch.manual_seed(0)
models["位置向量"] = WithPosition(Day4LM(V, 64, n_layers=1, n_heads=8, n_kv_heads=2))
torch.manual_seed(0)
models["1 头 RoPE"] = m.MinimalLM(V, 64, n_layers=1, n_heads=1)
torch.manual_seed(0)
models["8 头 RoPE"] = m.MinimalLM(V, 64, n_layers=1, n_heads=8, n_kv_heads=2)

print("1. 主实验：位置信息从哪儿来？8 头的都是 8 个 Q 头、2 个 KV 头、QK-Norm，和 Day 4 一样")
print("   " + pad("", 14) + pad("位置信息", 30) + pad("参数", 8, True))
how = {"Day4 无位置": "没有", "位置向量": "每个位置学一个向量，加到输入上",
       "1 头 RoPE": "RoPE，只有 1 个头", "8 头 RoPE": "RoPE"}
for k, model in models.items():
    print("   " + pad(k, 14) + pad(how[k], 30) + f"{sum(p.numel() for p in model.parameters()):>8,}")
print()
train(models, args.steps)
print("\n最终 val loss：" + "，".join(f"{k} {val_loss(v):.3f}" for k, v in models.items()))

# ---------- 2. 每个头看多远 ----------
@torch.no_grad()
def attention_weights(model, x):
    """第一层每个头的注意力权重 [B, H, T, T]：和 forward 里的步骤一模一样，只是把权重留下来。"""
    blk = model.blocks[0]
    a = blk.attn
    hx = blk.attn_norm(model.embed(x))
    q = m.split_heads(a.q_norm(a.q_proj(hx)), a.n_heads)
    k = m.split_heads(a.k_norm(a.k_proj(hx)), a.n_kv_heads)
    v = m.split_heads(a.v_proj(hx), a.n_kv_heads)
    cos, sin = m.rope_cos_sin(x.shape[1], a.head_dim)
    q, k = m.apply_rope(q, cos, sin), m.apply_rope(k, cos, sin)
    rep = a.n_heads // a.n_kv_heads
    _, w = m.attention(q, m.repeat_kv(k, rep), m.repeat_kv(v, rep))
    return w


state = torch.get_rng_state()
torch.manual_seed(1)
x, _ = get_batch("val")
torch.set_rng_state(state)
T = x.shape[1]
cols = [("自己", 0, 0), ("前 1 个", 1, 1), ("前 2 个", 2, 2), ("前 3 个", 3, 3), ("前 4–7 个", 4, 7), ("更远", 8, T)]
print("\n2. 每个头看多远：每个位置把注意力分给了多远的字（第 16–63 位平均，每行加起来是 1）")
print("   " + pad("", 16) + "".join(pad(c, 10, True) for c, _, _ in cols))
for name in ["8 头 RoPE", "1 头 RoPE"]:
    w = attention_weights(models[name], x)  # [B, H, T, T]
    for h in range(w.shape[1]):
        row = []
        for _, lo, hi in cols:
            tot = sum(w[:, h, t, max(t - hi, 0): t - lo + 1].sum(-1).mean().item() for t in range(16, T))
            row.append(tot / (T - 16))
        label = f"8 头 RoPE：头 {h}" if name == "8 头 RoPE" else "1 头 RoPE"
        print("   " + pad(label, 16) + "".join(f"{v:>10.2f}" for v in row))

# ---------- 3. 顺序和长度 ----------
print("\n3. 顺序和长度")
ctx = "First Citizen:\nBefore we proceed"
idx = torch.tensor([tok.encode(ctx)])
g = torch.Generator().manual_seed(0)
shuffled = idx.clone()
shuffled[0, :-1] = idx[0, :-1][torch.randperm(idx.shape[1] - 1, generator=g)]  # 最后一个字不动
print(f"   打乱前面的字（最后一个字 {ctx[-1]!r} 不动）：{tok.decode(shuffled[0].tolist())!r}")
with torch.no_grad():
    for k in ["Day4 无位置", "8 头 RoPE"]:
        pa = m.stable_softmax(models[k](idx)[0, -1])
        pb = m.stable_softmax(models[k](shuffled)[0, -1])
        top = lambda pr: " ".join(f"{tok.decode([j])!r} {p:.2f}" for p, j in zip(*pr.topk(3)) for j in [j.item()])
        print(f"     {pad(k, 12)} 原文：{top(pa)}    打乱：{top(pb)}")


def windowed(window: int):
    """只让每个位置看最近 window 个字（包括自己）的 attention。用来替换 Day 3 的 attention 做对比。"""
    def att(q, k, v, causal=True):
        T = q.shape[-2]
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        i, j = torch.arange(T)[:, None], torch.arange(T)[None, :]
        scores = scores.masked_fill((j > i) | (j <= i - window), float("-inf"))
        w = m.stable_softmax(scores)
        return w @ v, w
    return att


print("\n   训练时每段只有 64 个字。拿更长的文本来测：")
print("   " + pad("", 30) + "".join(pad(f"T = {t}", 10, True) for t in [64, 128, 256]))
mr = models["8 头 RoPE"]
print("   " + pad("8 头 RoPE", 30) + "".join(f"{val_loss(mr, T=t):>10.3f}" for t in [64, 128, 256]))
plain_attention = m.attention
m.attention = windowed(64)  # 临时换掉：每个位置只看最近 64 个字
try:
    print("   " + pad("8 头 RoPE，只看最近 64 个字", 30) + "".join(f"{val_loss(mr, T=t):>10.3f}" for t in [64, 128, 256]))
finally:
    m.attention = plain_attention
try:
    val_loss(models["位置向量"], iters=1, T=128)
    print("   位置向量：居然能跑？")
except RuntimeError:
    print("   位置向量：只学了 64 个位置，128 个字根本跑不了")

print(f"\n总用时 {time.time() - t_start:.0f} 秒")
