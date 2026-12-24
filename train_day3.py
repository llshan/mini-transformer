"""Day 3 最后 10 分钟：把注意力放进 block，训练，再做几个小实验。

六件事：
  0. 手算的例子：用你写的 attention 跑教程 1.3 节的 Michael Jordan 例子；再看看不除以 √d 会怎样。
  1. 主实验：Day 2 的模型（只有 MLP）卡在 Bigram 天花板 2.48；加上注意力以后呢？
  2. 注意力学到了什么：只有一层、又没有位置信息时，打分只取决于"两个字各是什么"，可以列成一张表。
  3. 只认字，不认顺序：把前文打乱，最后一位的预测一模一样。
  4. 预告 Day 5：加上最简单的位置向量，loss 能降多少。
  5. 偷看答案：去掉因果 mask 再训练，loss 低得惊人，生成出来却是乱码。

用法：
    python train_day3.py                                  # 训练你写的 day3_skeleton.py
    python train_day3.py --impl solutions.day3_solution   # 用参考答案跑
CPU 上约 40 秒。loss 仍然借用 F.cross_entropy，Day 6 会手写它。
"""
import argparse
import importlib
import math
import random
import time
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F

from solutions.day2_solution import MinimalLM as Day2LM

p = argparse.ArgumentParser()
p.add_argument("--impl", default="day3_skeleton", help="从哪个模块导入 MinimalLM / attention 等")
p.add_argument("--steps", type=int, default=2000)
args = p.parse_args()
m = importlib.import_module(args.impl)
torch.set_num_threads(1)  # 模型很小，多线程的调度开销比计算还大，单线程反而快

LR = 3e-3  # 比 Day 2 的 1e-2 小：注意力用 1e-2 训不动，2000 步只到 2.48

# ---------- 数据：和 Day 1、Day 2 完全一样 ----------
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
def val_loss(model, iters: int = 50, last_only: bool = False) -> float:
    """在验证集上估 loss：固定取同样的 50 个 batch 求平均。last_only=True 时只算每段最后一位。"""
    state = torch.get_rng_state()  # 不打乱训练用的随机数，训练过程和不估 loss 时完全一样
    torch.manual_seed(1)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch("val")
        logits = model(x)
        if last_only:
            total += F.cross_entropy(logits[:, -1], y[:, -1]).item()
        else:
            total += F.cross_entropy(logits.reshape(-1, V), y.reshape(-1)).item()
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


def fmt_top(logits: torch.Tensor, k: int = 5) -> str:
    probs = m.stable_softmax(logits)
    top = torch.topk(probs, k)
    return "  ".join(f"{tok.decode([i])!r}:{p:.2f}" for p, i in zip(top.values.tolist(), top.indices.tolist()))


def show(s: str) -> str:
    return s.replace("\n", "⏎")


t_start = time.time()

# ---------- 0. 手算的例子（教程 1.3 节） ----------
print("0. 手算的例子：Michael Jordan plays，q、k 是 4 维，v = [名是 Michael, 姓是 Jordan, 篮球]")
q = torch.tensor([[0.0, 0, 0, 0], [2, 0, 0, 0], [2, 2, 0, 0]])  # 我在找什么：Jordan 找名，plays 找名和姓
k = torch.tensor([[4.0, 0, 0, 0], [0, 4, 0, 0], [0, 0, 0, 0]])  # 我是什么：Michael 是名，Jordan 是姓
v = torch.tensor([[1.0, 0, 0], [0, 1, 0], [0, 0, 0]])           # 我能提供什么
with torch.no_grad():
    out, w = m.attention(q, k, v)
    print("   注意力权重：每一行是一个位置分给各位置的份额          输出 = 权重 × v")
    print("   " + pad("当前位置", 10) + "".join(f"{c:>9}" for c in ["Michael", "Jordan", "plays"]))
    for name, wr, orow in zip(["Michael", "Jordan", "plays"], w.tolist(), out.tolist()):
        print(f"   {name:<10}" + "".join(f"{x:>9.3f}" for x in wr) + "      [" + ", ".join(f"{x:.2f}" for x in orow) + "]")
    print("   Jordan 这一位拿到了 0.98 份\"名是 Michael\"，Day 2 的 MLP 就能判断出\"篮球\"。")

    # 为什么除以 √d：随机的 q、k（每个数是标准正态），d = 64，64 个位置
    torch.manual_seed(0)
    q, k, v = torch.randn(1000, 64, 64), torch.randn(1000, 64, 64), torch.randn(1000, 64, 64)
    _, w_scaled = m.attention(q, k, v)
    _, w_raw = m.attention(q * 8, k, v)  # q 先乘 8，再被除以 √64 = 8，等于没除
    last = lambda w: w[:, -1]  # 只看最后一位：它能看到全部 64 个位置
    print("\n   为什么除以 √d（随机的 q、k，d = 64，最后一位能看 64 个位置）：")
    for name, ww in [("除以 √d", w_scaled), ("不除", w_raw)]:
        mx = last(ww).max(dim=-1).values
        print(f"   {pad(name, 8)}  最大的那个权重平均是 {mx.mean().item():.2f}，"
              f"{(mx > 0.99).float().mean().item():.0%} 的情况下一个位置就占了 99% 以上")
print()

# ---------- 1. 主实验 ----------
# Bigram 的天花板：和 Day 2 一样，直接数"a 后面接 b"出现了多少次。
counts = torch.zeros(V, V)
counts.index_put_((train_data[:-1], train_data[1:]), torch.ones(n - 1), accumulate=True)
P = (counts + 1) / (counts + 1).sum(dim=1, keepdim=True)
floor = -torch.log(P[val_data[:-1], val_data[1:]]).mean().item()

models = {}
torch.manual_seed(0)
models["Day2 无注意力"] = Day2LM(V, 64, n_layers=1, tie_weights=True)
torch.manual_seed(0)
models["Day3 有注意力"] = m.MinimalLM(V, 64, n_layers=1, tie_weights=True)

print(f"1. 主实验：Day 2 的模型（只有 MLP）vs 加了注意力的模型。Bigram 天花板 = {floor:.3f}")
for k, v in models.items():
    print(f"   {pad(k, 14)}参数 {sum(p.numel() for p in v.parameters()):,}")
print()
train(models, args.steps)
print("\n最终 val loss：" + "，".join(f"{k} {val_loss(v):.3f}" for k, v in models.items()))
print(f"（Bigram 天花板 {floor:.3f}）")

# ---------- 2. 注意力学到了什么 ----------
d3 = models["Day3 有注意力"]
blk = d3.blocks[0]
with torch.no_grad():
    h = blk.attn_norm(d3.embed.weight)  # 把 65 个字符各自当成一个位置的输入：[V, D]
    S = blk.attn.q_proj(h) @ blk.attn.k_proj(h).T / math.sqrt(h.shape[-1])  # [V, V]
print("\n2. 注意力学到了什么：只有一层、没有位置信息，q·k/√d 只取决于两个字各是什么")
print("   当前字是……      最想看前面的哪些字（括号里是打分）")
for ch in [" ", "\n", "u"]:
    row = S[tok.stoi[ch]]
    top = row.topk(6)
    print(f"   {pad(repr(ch), 14)}  " + "  ".join(f"{tok.decode([i])!r}({s:.1f})" for s, i in zip(top.values.tolist(), top.indices.tolist())))

# ---------- 3. 只认字，不认顺序 ----------
ctx = "To be, or not to be, that is the questio"
chars = list(ctx[:-1])
random.Random(0).shuffle(chars)
shuffled = "".join(chars) + ctx[-1]  # 最后一个字不动，前面的全部打乱
print("\n3. 只认字，不认顺序：前面的字打乱，最后一位的预测")
with torch.no_grad():
    la = d3(torch.tensor([tok.encode(ctx)]))[0, -1]
    lb = d3(torch.tensor([tok.encode(shuffled)]))[0, -1]
for name, s, lg in [("原文", ctx, la), ("打乱", shuffled, lb)]:
    print(f"   {name}：{show(s)!r}")
    print(f"         下一个字：{fmt_top(lg)}")
print(f"   两次的 logits 最多差 {(la - lb).abs().max().item():.1e}：注意力只知道前面有哪些字，不知道它们的顺序。")


# ---------- 4. 预告 Day 5 ----------
class WithPosition(nn.Module):
    """GPT-2 的做法：每个位置再学一个向量，加到 Embedding 上。Day 5 会换成 Llama 用的 RoPE。"""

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

    generate = Day2LM.generate  # 借用 Day 1 写的生成循环


print("\n4. 预告 Day 5：给每个位置再加一个可学习的向量（GPT-2 的做法），同样训练 2000 步")
torch.manual_seed(0)
pos_model = WithPosition(m.MinimalLM(V, 64, n_layers=1))
train({"加位置向量": pos_model}, args.steps, log_every=0)
print(f"   没有位置信息 {val_loss(d3):.3f}  →  加位置向量 {val_loss(pos_model):.3f}")


# ---------- 5. 偷看答案 ----------
class NoMask(nn.Module):
    """把你写的 CausalSelfAttention 换成不加 mask 的版本：每一位都能看到整段，包括后面的字。"""

    def __init__(self, attn):
        super().__init__()
        self.attn = attn

    def forward(self, x):
        a = self.attn
        out, _ = m.attention(a.q_proj(x), a.k_proj(x), a.v_proj(x), causal=False)
        return a.o_proj(out)


def no_mask(lm):
    for b in lm.blocks:
        b.attn = NoMask(b.attn)
    return lm


print("\n5. 偷看答案：去掉因果 mask，各训练 500 步")
trio = {}
torch.manual_seed(0)
trio["有 mask"] = m.MinimalLM(V, 64, n_layers=1)
torch.manual_seed(0)
trio["没有 mask"] = no_mask(m.MinimalLM(V, 64, n_layers=1))
torch.manual_seed(0)
trio["没有 mask+位置"] = WithPosition(no_mask(m.MinimalLM(V, 64, n_layers=1)))
train(trio, steps=500, log_every=250)
print("\n   " + pad("", 16) + pad("所有位置的 loss", 18, True) + pad("只算最后一位", 16, True))
for k, v in trio.items():
    print("   " + pad(k, 16) + f"{val_loss(v):>18.3f}{val_loss(v, last_only=True):>16.3f}")
print("   （最后一位后面没有字，偷看不到；生成时永远是这种情况）")
print("\n   从 'ROMEO:⏎' 开始各生成 50 个字：")
for k, v in trio.items():
    torch.manual_seed(0)
    out = v.generate(torch.tensor([tok.encode("ROMEO:\n")]), max_new_tokens=50)
    print(f"   {pad(k, 16)}{show(tok.decode(out[0].tolist()))!r}")

print(f"\n总用时 {time.time() - t_start:.0f} 秒")
