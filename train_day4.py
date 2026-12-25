"""Day 4 最后 10 分钟：把单头换成多头，训练，再做几个小实验。

四件事：
  0. 手算的例子：拆头、合头、几个 Q 头共用一个 KV 头；再算算真模型的 KV 缓存有多大（今天的验收）。
  1. 主实验：1 个头、8 个头、8 个头共用 2 份 KV（GQA），loss 差多少？KV 缓存差多少？
  2. 每个头各找什么：8 个头分了工。
  3. QK-Norm：学习率调大到 3e-2，打分会不会失控？

用法：
    python train_day4.py                                  # 训练你写的 day4_skeleton.py
    python train_day4.py --impl solutions.day4_solution   # 用参考答案跑
CPU 上约 1 分钟。loss 仍然借用 F.cross_entropy，Day 6 会手写它。
"""
import argparse
import importlib
import math
import time
import unicodedata

import torch
import torch.nn.functional as F

from solutions.day3_solution import MinimalLM as Day3LM

p = argparse.ArgumentParser()
p.add_argument("--impl", default="day4_skeleton", help="从哪个模块导入 MinimalLM / split_heads 等")
p.add_argument("--steps", type=int, default=2000)
args = p.parse_args()
m = importlib.import_module(args.impl)
torch.set_num_threads(1)  # 模型很小，多线程的调度开销比计算还大，单线程反而快

LR = 3e-3  # 和 Day 3 一样，方便比较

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
def val_loss(model, iters: int = 50) -> float:
    """在验证集上估 loss：固定取同样的 50 个 batch 求平均。"""
    state = torch.get_rng_state()  # 不打乱训练用的随机数，训练过程和不估 loss 时完全一样
    torch.manual_seed(1)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch("val")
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


def fmt_bytes(b: float) -> str:
    for unit in ["B", "KiB", "MiB", "GiB"]:
        if b < 1024 or unit == "GiB":
            return f"{b:.0f} {unit}" if b == int(b) else f"{b:.2f} {unit}"
        b /= 1024


t_start = time.time()

# ---------- 0. 手算的例子 ----------
print("0. 手算的例子")
x = torch.arange(12.0).view(1, 2, 6)  # B = 1，T = 2 个位置，D = 6
h = m.split_heads(x, 3)               # 拆成 3 个头，每个头 2 维
print(f"   x 的形状 {tuple(x.shape)}：位置 0 是 {x[0, 0].int().tolist()}，位置 1 是 {x[0, 1].int().tolist()}")
print(f"   拆成 3 个头以后 {tuple(h.shape)}：")
for i in range(3):
    print(f"     头 {i}：位置 0 {h[0, i, 0].int().tolist()}，位置 1 {h[0, i, 1].int().tolist()}")
print(f"   合回去和原来一样：{torch.equal(m.merge_heads(h), x)}")

kv = torch.tensor([10.0, 20.0]).view(1, 2, 1, 1)  # 2 个 KV 头，为了好认，内容就是 10 和 20
r = m.repeat_kv(kv, 4).flatten().int().tolist()
print(f"\n   GQA：8 个 Q 头共用 2 个 KV 头。repeat_kv 以后，Q 头 0–7 用到的 KV：{r}")

print("\n   KV 缓存有多大（bf16，每个数 2 字节；一条序列）")
print("   " + pad("模型", 14) + pad("层", 5, True) + pad("Q 头", 6, True) + pad("KV 头", 7, True)
      + pad("上下文", 9, True) + pad("KV 缓存", 12, True) + pad("每个 Q 头都有自己的 KV", 26, True))
rows = [  # 来自各模型的 config.json
    ("Llama 3.1 8B", 32, 32, 8, 128, 131072),
    ("OLMo 2 7B", 32, 32, 32, 128, 4096),
    ("OLMo 2 32B", 64, 40, 8, 128, 4096),
]
for name, L, nq, nkv, hd, T in rows:
    gqa = m.kv_cache_bytes(L, nkv, hd, T)
    mha = m.kv_cache_bytes(L, nq, hd, T)
    print("   " + pad(name, 14) + f"{L:>5}{nq:>6}{nkv:>7}{T:>9,}" + pad(fmt_bytes(gqa), 12, True) + pad(fmt_bytes(mha), 26, True))
print("   （Llama 3.1 8B 的权重本身约 15 GiB：上下文拉满时，KV 缓存和整个模型差不多大）")
print()

# ---------- 1. 主实验 ----------
specs = {  # 名字：(Q 头数, KV 头数)
    "8 头": (8, 8),
    "8 头 GQA": (8, 2),
}
models = {}
torch.manual_seed(0)
models["Day3 单头"] = Day3LM(V, 64, n_layers=1)
for k, (nq, nkv) in specs.items():
    torch.manual_seed(0)
    models[k] = m.MinimalLM(V, 64, n_layers=1, n_heads=nq, n_kv_heads=nkv)

print("1. 主实验：1 个头 vs 8 个头；8 个头再让几个 Q 头共用 KV。Day 4 的两个都带 QK-Norm")
print("   " + pad("", 12) + pad("Q 头", 6, True) + pad("KV 头", 7, True) + pad("参数", 9, True) + pad("每个字存的 K、V", 18, True))
for k, model in models.items():
    nq, nkv = specs.get(k, (1, 1))
    hd = 64 // nq
    per_tok = 2 * nkv * hd  # 一层：K 和 V 各 nkv × hd 个数
    print("   " + pad(k, 12) + f"{nq:>6}{nkv:>7}{sum(p.numel() for p in model.parameters()):>9,}" + pad(f"{per_tok} 个数", 18, True))
print()
train(models, args.steps)
print("\n最终 val loss：" + "，".join(f"{k} {val_loss(v):.3f}" for k, v in models.items()))

# ---------- 2. 每个头各找什么 ----------
mh = models["8 头"]
blk = mh.blocks[0]
a = blk.attn
with torch.no_grad():
    hx = blk.attn_norm(mh.embed.weight)[None]  # 把 65 个字符各自当成一个位置的输入：[1, V, D]
    qh = m.split_heads(a.q_norm(a.q_proj(hx)), a.n_heads)[0]   # [8, V, 8]
    kh = m.split_heads(a.k_norm(a.k_proj(hx)), a.n_kv_heads)[0]
    S = qh @ kh.transpose(-2, -1) / math.sqrt(qh.shape[-1])     # [8, V, V]：每个头一张打分表
print("\n2. 每个头各找什么：8 个头各有一张打分表（只有一层、没有位置信息，打分只取决于两个字各是什么）")
print("   " + pad("", 6) + pad("当前字是 'u'，最想看前面的……", 40) + "当前字是空格，最想看前面的……")
for i in range(a.n_heads):
    cells = []
    for ch in ["u", " "]:
        top = S[i, tok.stoi[ch]].topk(4)
        cells.append(" ".join(f"{tok.decode([j])!r}({s:.1f})" for s, j in zip(top.values.tolist(), top.indices.tolist())))
    print("   " + pad(f"头 {i}", 6) + pad(cells[0], 40) + cells[1])


# ---------- 3. QK-Norm ----------
@torch.no_grad()
def score_stats(model):
    """最大的打分 |q·k|/√d，以及最后一位（能看 64 个字）把 99% 以上的注意力给了一个字的比例。"""
    state = torch.get_rng_state()
    torch.manual_seed(1)
    x, _ = get_batch("val")
    torch.set_rng_state(state)
    a = model.blocks[0].attn
    hx = model.blocks[0].attn_norm(model.embed(x))
    q = m.split_heads(a.q_norm(a.q_proj(hx)), a.n_heads)
    k = m.repeat_kv(m.split_heads(a.k_norm(a.k_proj(hx)), a.n_kv_heads), a.n_heads // a.n_kv_heads)
    v = m.repeat_kv(m.split_heads(a.v_proj(hx), a.n_kv_heads), a.n_heads // a.n_kv_heads)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    _, w = m.attention(q, k, v)
    top = w[..., -1, :].max(dim=-1).values
    return scores.abs().max().item(), (top > 0.99).float().mean().item()


print("\n3. QK-Norm：学习率从 3e-3 调大到 3e-2，各训练 300 步")
quad = {}
for nq in [1, 8]:
    for qk in [False, True]:
        torch.manual_seed(0)
        quad[f"{nq} 头" + (" + QK-Norm" if qk else "")] = m.MinimalLM(V, 64, n_layers=1, n_heads=nq, qk_norm=qk)
train(quad, steps=300, lr=3e-2, log_every=0)
print("   " + pad("", 18) + pad("val loss", 10, True) + pad("最大的打分", 12, True) + pad("最后一位只盯一个字", 22, True))
for k, model in quad.items():
    mx, sat = score_stats(model)
    print("   " + pad(k, 18) + f"{val_loss(model):>10.3f}{mx:>12,.0f}" + pad(f"{sat:.0%}", 22, True))
print("   （1 头、不加 QK-Norm 的就是 Day 3 的模型。Bigram 天花板 2.48）")

print(f"\n总用时 {time.time() - t_start:.0f} 秒")
