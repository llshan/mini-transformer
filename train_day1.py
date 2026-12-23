"""Day 1 最后 5 分钟：把今天写的 MinimalLM（blocks 为空）在莎士比亚文本上训练一下。

blocks 为空时，第 t 位的输出只取决于第 t 个字符本身，所以这其实就是一个 Bigram 模型：
只能学到"某个字后面通常跟什么字"。这里得到的 val loss 就是本周的起点，以后每加一个组件都和它比。

脚本会同时训练两个模型：共享输入输出权重的、不共享的，各约 5 秒（CPU）。

用法：
    python train_day1.py                                  # 训练你写的 day1_skeleton.py
    python train_day1.py --impl solutions.day1_solution   # 用参考答案跑

注意：loss 这里先借用 F.cross_entropy，Day 6 会手写它。
"""
import argparse
import importlib
import math
import time

import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--impl", default="day1_skeleton", help="从哪个模块导入 CharTokenizer / MinimalLM / stable_softmax")
p.add_argument("--steps", type=int, default=2000)
args = p.parse_args()
m = importlib.import_module(args.impl)

# ---------- 数据：字符级，前 90% 训练，后 10% 验证 ----------
text = open("data/tinyshakespeare.txt", encoding="utf-8").read()
tok = m.CharTokenizer(text)
V = tok.vocab_size
data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]


def get_batch(split: str, B: int = 32, T: int = 64):
    """随机切 B 段长度为 T 的文本。y 是 x 整体右移一位：第 t 位的答案就是第 t+1 个字符。"""
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    x = torch.stack([d[i : i + T] for i in ix])
    y = torch.stack([d[i + 1 : i + T + 1] for i in ix])
    return x, y


def lm_loss(model, x, y):
    logits = model(x)  # [B, T, V]
    return F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))


@torch.no_grad()
def val_loss(model, iters: int = 50) -> float:
    torch.manual_seed(1)
    return sum(lm_loss(model, *get_batch("val")).item() for _ in range(iters)) / iters


def top_next(model, ch: str, temperature: float, k: int = 5) -> str:
    logits = model(torch.tensor([tok.encode(ch)], dtype=torch.long))[0, -1]
    probs = m.stable_softmax(logits, temperature=temperature)
    top = torch.topk(probs, k)
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum().item()
    pairs = "  ".join(f"{tok.decode([i])!r}:{p:.2f}" for p, i in zip(top.values.tolist(), top.indices.tolist()))
    return f"{pairs}   熵={entropy:.2f}"


def sample(model, n_chars: int, temperature: float, seed: int = 0) -> str:
    torch.manual_seed(seed)
    start = torch.tensor([tok.encode("\n")], dtype=torch.long)
    out = model.generate(start, max_new_tokens=n_chars, temperature=temperature)
    return tok.decode(out[0].tolist())


# ---------- 两个模型 ----------
models = {}
for name, tie in [("共享权重", True), ("不共享", False)]:
    torch.manual_seed(0)
    models[name] = m.MinimalLM(V, d_model=64, tie_weights=tie)
opts = {k: torch.optim.AdamW(v.parameters(), lr=1e-2) for k, v in models.items()}

print(f"词表 V={V}。完全瞎猜（均匀分布）的 loss = ln V = {math.log(V):.3f}")
for k, v in models.items():
    n_params = sum(p.numel() for p in v.parameters())
    print(f"  {k}：参数 {n_params:,}，训练前 val loss = {val_loss(v):.3f}   ← 应该≈ln V，否则初始化有问题")
print(f"训练前采样：{sample(models['不共享'], 80, 1.0)!r}\n")

# ---------- 训练 ----------
t0 = time.time()
print(f"{'step':>6}  {'共享权重':>8}  {'不共享':>8}")
torch.manual_seed(0)
for step in range(args.steps + 1):
    x, y = get_batch("train")
    row = []
    for k, model in models.items():
        loss = lm_loss(model, x, y)
        opts[k].zero_grad(set_to_none=True)
        loss.backward()
        opts[k].step()
        row.append(loss.item())
    if step % 500 == 0:
        print(f"{step:>6}  {row[0]:>10.3f}  {row[1]:>10.3f}")
print(f"\n用时 {time.time() - t0:.0f} 秒。最终 val loss：" + "，".join(f"{k} {val_loss(v):.3f}" for k, v in models.items()))

print("\n字母 'h' 后面最可能跟什么（τ=1，前 5 名）：")
for k, v in models.items():
    print(f"  {k}：{top_next(v, 'h', 1.0)}")

# ---------- 温度实验：用不共享权重的那个（真正的 Bigram） ----------
bigram = models["不共享"]
print("\n温度实验（不共享权重的模型），'h' 后面的分布：")
for temp in [0.5, 1.0, 1.5]:
    print(f"  τ={temp:<4} {top_next(bigram, 'h', temp)}")
print()
for temp in [0.5, 1.0, 1.5]:
    print(f"τ={temp} 采样：{sample(bigram, 150, temp)!r}\n")
