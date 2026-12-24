"""Day 2 最后 10 分钟：把今天的 MLPBlock 插进模型，训练，再做一个"拆零件"的深度实验。

三件事：
  1. Bigram 的天花板：只看当前字符的模型，loss 最低能到多少（直接数数算出来）。
  2. 主实验：Day 1 的共享权重模型卡在 3.06；加一个 MLPBlock 以后呢？
  3. 深度实验：叠 8 层，分别去掉残差、去掉 RMSNorm，看会发生什么。

用法：
    python train_day2.py                                  # 训练你写的 day2_skeleton.py
    python train_day2.py --impl solutions.day2_solution   # 用参考答案跑
CPU 上约 40 秒。loss 仍然借用 F.cross_entropy，Day 6 会手写它。
"""
import argparse
import importlib
import math
import time
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F

from solutions.day1_solution import MinimalLM as Day1LM

p = argparse.ArgumentParser()
p.add_argument("--impl", default="day2_skeleton", help="从哪个模块导入 MinimalLM / MLPBlock 等")
p.add_argument("--steps", type=int, default=2000)
args = p.parse_args()
m = importlib.import_module(args.impl)
torch.set_num_threads(1)  # 模型很小，多线程的调度开销比计算还大，单线程反而快 2 倍多

# ---------- 数据：和 Day 1 完全一样 ----------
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
    torch.manual_seed(1)
    return sum(lm_loss(model, *get_batch("val")).item() for _ in range(iters)) / iters


def pad(s: str, width: int, right: bool = False) -> str:
    """按显示宽度补空格：一个汉字占两格，表格才能对齐。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return " " * (width - w) + s if right else s + " " * (width - w)


def train(models: dict, steps: int, lr: float = 1e-2, log_every: int = 500):
    """用同样的 batch 同时训练几个模型，方便对比。"""
    opts = {k: torch.optim.AdamW(v.parameters(), lr=lr) for k, v in models.items()}
    torch.manual_seed(0)
    if log_every:
        print(f"{'step':>6}  " + "  ".join(pad(k, 12, right=True) for k in models))
    for step in range(steps + 1):
        x, y = get_batch("train")
        row = []
        for k, model in models.items():
            loss = lm_loss(model, x, y)
            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            opts[k].step()
            row.append(loss.item())
        if log_every and step % log_every == 0:
            print(f"{step:>6}  " + "  ".join(f"{v:>12.3f}" for v in row))


def fmt_top(logits: torch.Tensor, k: int = 5) -> str:
    probs = m.stable_softmax(logits)
    top = torch.topk(probs, k)
    return "  ".join(f"{tok.decode([i])!r}:{p:.2f}" for p, i in zip(top.values.tolist(), top.indices.tolist()))


@torch.no_grad()
def top_next(model, ch: str, k: int = 5) -> str:
    return fmt_top(model(torch.tensor([tok.encode(ch)]))[0, -1], k)


t_start = time.time()

# ---------- 1. Bigram 的天花板 ----------
# 数一数训练集里"a 后面接 b"出现了多少次，换成概率，就是只看当前字符时最好的预测。
counts = torch.zeros(V, V)
counts.index_put_((train_data[:-1], train_data[1:]), torch.ones(n - 1), accumulate=True)
P = (counts + 1) / (counts + 1).sum(dim=1, keepdim=True)  # +1：没见过的搭配也给一点概率
floor = -torch.log(P[val_data[:-1], val_data[1:]]).mean().item()
print(f"1. Bigram 天花板：直接数数得到的 val loss = {floor:.3f}")
print("   只看当前字符的模型，不管多大，都不可能比它好太多。\n")

# ---------- 2. 主实验 ----------
models = {}
torch.manual_seed(0)
models["Day1 共享"] = Day1LM(V, 64, tie_weights=True)
torch.manual_seed(0)
models["Day2 共享"] = m.MinimalLM(V, 64, n_layers=1, tie_weights=True)
torch.manual_seed(0)
models["Day2 不共享"] = m.MinimalLM(V, 64, n_layers=1, tie_weights=False)

print("2. 主实验：Day 1 的模型 vs 加了 1 个 MLPBlock 的模型")
for k, v in models.items():
    n_params = sum(p.numel() for p in v.parameters())
    print(f"   {k}：参数 {n_params:,}，训练前 val loss = {val_loss(v):.3f}   ← 应该≈ln V = {math.log(V):.3f}")
print()
train(models, args.steps)
print("\n最终 val loss：" + "，".join(f"{k} {val_loss(v):.3f}" for k, v in models.items()))
print(f"（Bigram 天花板 {floor:.3f}）")
print("\n'h' 后面最可能跟什么：")
for k in ["Day1 共享", "Day2 共享"]:
    print(f"   {k}：{top_next(models[k], 'h')}")

# 看 block 到底做了什么：同一个位置，加上 MLP 的增量之前和之后，分别让 norm_f + LM Head 读一次
d2 = models["Day2 共享"]
print("\n这个 block 做了什么（Day2 共享）：MLP 的增量加上去之前和之后，LM Head 分别读出什么")
with torch.no_grad():
    for ch in ["q", "h"]:
        x0 = d2.embed(torch.tensor([tok.encode(ch)]))  # 残差流的初稿：只有 Embedding
        x1 = d2.blocks[0](x0)                          # 你写的 MLPBlock：x0 + MLP(RMSNorm(x0))
        read = lambda x: fmt_top((d2.norm_f(x) @ d2.embed.weight.T)[0, -1])
        print(f"   {ch!r}  加之前：{read(x0)}")
        print(f"        加之后：{read(x1)}")


# ---------- 3. 深度实验 ----------
class Variant(nn.Module):
    """把你写的 MLPBlock 改成对照组：可以去掉残差，也可以去掉 RMSNorm。"""

    def __init__(self, blk, residual: bool, norm: bool):
        super().__init__()
        self.blk, self.residual, self.use_norm = blk, residual, norm

    def forward(self, x):
        h = self.blk.mlp(self.blk.norm(x) if self.use_norm else x)
        return x + h if self.residual else h


VARIANTS = {"标准": (True, True), "去掉残差": (False, True), "去掉 RMSNorm": (True, False), "两个都去掉": (False, False)}
L = 8


def deep_model(variant: str, seed: int = 0):
    torch.manual_seed(seed)
    model = m.MinimalLM(V, 64, n_layers=L, tie_weights=True)
    residual, norm = VARIANTS[variant]
    if variant != "标准":  # 标准的就用你写的 MLPBlock.forward
        model.blocks = nn.ModuleList([Variant(b, residual, norm) for b in model.blocks])
    return model


print(f"\n3. 深度实验：叠 {L} 层，共享权重")
print("\n(a) 训练前：信号能不能传到最后一层？梯度能不能传回第一层？")
print("   " + pad("做法", 14) + pad("第 8 层输出的 RMS", 19, True) + pad("第 1 层的梯度", 15, True) + pad("第 8 层的梯度", 15, True))
torch.manual_seed(0)
x, y = get_batch("train")
for name in VARIANTS:
    model = deep_model(name)
    h = model.embed(x)
    for blk in model.blocks:
        h = blk(h)
    model.zero_grad()
    lm_loss(model, x, y).backward()
    g1, g8 = (
        (b.blk if isinstance(b, Variant) else b).mlp.gate_proj.weight.grad.norm().item()
        for b in (model.blocks[0], model.blocks[-1])
    )
    print("   " + pad(name, 14) + f"{h.pow(2).mean().sqrt().item():>19.1e}{g1:>15.1e}{g8:>15.1e}")
print("   （输入的 RMS 是 0.02，也就是 Embedding 初始化的尺度）")

print("\n(b) 训练 500 步：")
train({k: deep_model(k) for k in ["标准", "去掉残差"]}, steps=500, log_every=250)

print("\n(c) 稳定性：各换 10 个随机种子，训练 40 步，数一数 loss 变成 NaN 的次数")
for name in ["标准", "去掉 RMSNorm"]:
    blown = 0
    for seed in range(10):
        model = deep_model(name, seed)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        torch.manual_seed(seed)
        for _ in range(40):
            loss = lm_loss(model, *get_batch("train"))
            if not math.isfinite(loss.item()):
                blown += 1
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    print(f"   {pad(name, 14)}10 次里炸了 {blown} 次")

print(f"\n总用时 {time.time() - t_start:.0f} 秒")
