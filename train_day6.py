"""Day 6 最后 10 分钟：用自己写的交叉熵、学习率表、梯度裁剪训练，再正式训练一个 6 层的模型。

四件事：
  0. 手算的例子：交叉熵、学习率表、梯度裁剪。
  1. 先背下一个 batch：同一个 batch 反复训练，loss 能不能压到接近 0？背下来以后，别的文本怎么样？
  2. 叠 8 层，三种归一化放法：学习率大一点，谁还训得动？每一层的残差流有多大？
  3. 正式训练：6 层、d_model = 128、每段 128 个字，预热 + 余弦衰减 + 梯度裁剪。看 val loss 和生成的文本。

用法：
    python train_day6.py                                  # 用你写的 day6_skeleton.py
    python train_day6.py --impl solutions.day6_solution   # 用参考答案跑
    python train_day6.py --big-steps 300                  # 正式训练只跑 300 步，先看个大概
    python train_day6.py --device cpu                     # 不用 GPU / MPS
有 GPU 或 Apple 芯片（MPS）时约 4 分钟，会自动用上。只有 CPU 时约 13 分钟。
训练好的模型存到 checkpoints/day6.pt，Day 7 接着用。
"""
import argparse
import importlib
import math
import os
import time
import unicodedata

import torch

p = argparse.ArgumentParser()
p.add_argument("--impl", default="day6_skeleton", help="从哪个模块导入 cross_entropy、MinimalLM、train_step 等")
p.add_argument("--big-steps", type=int, default=2000, help="第 3 部分正式训练的步数")
p.add_argument("--device", default=None, help="cuda、mps 或 cpu；不写就自动选")
args = p.parse_args()
m = importlib.import_module(args.impl)

if args.device:
    DEV = args.device
elif torch.cuda.is_available():
    DEV = "cuda"
elif torch.backends.mps.is_available():
    DEV = "mps"   # Apple 芯片的 GPU
else:
    DEV = "cpu"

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
    return x.to(DEV), y.to(DEV)


@torch.no_grad()
def val_loss(model, iters: int = 50, T: int = 64) -> float:
    """在验证集上估 loss：固定取同样的 50 个 batch 求平均。今天用自己写的 cross_entropy。"""
    state = torch.get_rng_state()  # 不打乱训练用的随机数
    torch.manual_seed(1)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch("val", T=T)
        total += m.cross_entropy(model(x), y).item()
    torch.set_rng_state(state)
    return total / iters


def pad(s: str, width: int, right: bool = False) -> str:
    """按显示宽度补空格：一个汉字占两格，表格才能对齐。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return " " * (width - w) + s if right else s + " " * (width - w)


t_start = time.time()
f3 = lambda t: f"{float(t):.3f}".replace("-0.000", "0.000")  # noqa: E731
vec = lambda v: "[" + ", ".join(f3(t) for t in v) + "]"  # noqa: E731

# ---------- 0. 手算的例子 ----------
print("0. 手算的例子")
z = torch.tensor([[2.0, 1.0, 0.0]], requires_grad=True)
probs = m.stable_softmax(z.detach())[0]
print(f"   交叉熵：logits = [2, 1, 0]，softmax = {vec(probs)}")
for t in [0, 2]:
    print(f"     正确答案是第 {t} 个：−ln {f3(probs[t])} = {f3(m.cross_entropy(z.detach(), torch.tensor([t])))}")
m.cross_entropy(z, torch.tensor([0])).backward()
print(f"     对 logits 的梯度 = softmax − [1, 0, 0] = {vec(z.grad[0])}：正确答案那格往上推，别的往下压")
big = torch.tensor([[1000.0, 0.0, 0.0]])
print(f"     logits = [1000, 0, 0]：直接算 exp(1000) = {torch.exp(big[0, 0]).item()}；减掉最大值以后，loss = {f3(m.cross_entropy(big, torch.tensor([0])))}")
print(f"     65 个字一样可能：loss = {m.cross_entropy(torch.zeros(1, V), torch.tensor([0])).item():.3f} = ln 65")
print("   loss 换算成正确答案的概率 e^(−loss)：" + "，".join(f"{v} -> {math.exp(-v):.2f}" for v in [4.17, 2.5, 1.8, 1.5]))

print("\n   学习率表：max_lr = 1e-3，warmup = 100，total = 1000，min_lr = 1e-4")
steps_show = [0, 49, 99, 100, 325, 550, 775, 999, 1000]
print("     " + pad("step", 8) + "".join(f"{s:>9}" for s in steps_show))
print("     " + pad("lr", 8) + "".join(f"{m.lr_at(s, 1e-3, 100, 1000, 1e-4):>9.2e}" for s in steps_show))

a, b = torch.zeros(2, requires_grad=True), torch.zeros(1, requires_grad=True)
a.grad, b.grad = torch.tensor([3.0, 4.0]), torch.tensor([12.0])
total = m.clip_grad_norm([a, b], 1.0)
print(f"\n   梯度裁剪：两个参数的梯度 [3, 4] 和 [12]，长度 √(9 + 16 + 144) = {float(total):.0f}")
print(f"     裁到 1：都乘 1/13 -> {vec(a.grad)} 和 {vec(b.grad)}，长度 {math.sqrt(sum(float((g ** 2).sum()) for g in [a.grad, b.grad])):.3f}")
print()

# ---------- 1. 先背下一个 batch ----------
def big_model(norm_pos="pre"):
    """正式训练用的模型：6 层，d_model = 128，8 个 Q 头、2 个 KV 头。"""
    return m.MinimalLM(V, 128, n_layers=6, n_heads=8, n_kv_heads=2, norm_pos=norm_pos).to(DEV)


print(f"1. 先背下一个 batch（设备：{DEV}）：4 段、每段 64 个字，同一个 batch 反复训练，学习率 3e-3")
torch.manual_seed(0)
x1, y1 = get_batch("train", B=4, T=64)
torch.manual_seed(0)
model = big_model()
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
print("   " + pad("step", 6) + pad("loss", 10, True) + pad("梯度长度", 12, True))
for step in range(151):
    loss, gnorm = m.train_step(model, opt, x1, y1, lr=3e-3)
    if step % 25 == 0:
        print("   " + pad(str(step), 6) + f"{loss:>10.4f}{gnorm:>12.2f}")
torch.manual_seed(0)
out = model.generate(x1[:1, :8], max_new_tokens=56, temperature=0.01)
print(f"   给它这段的前 8 个字 {tok.decode(x1[0, :8].tolist())!r}，让它接着写 56 个字：")
print(f"     原文：{tok.decode(x1[0].tolist())!r}")
print(f"     接着写：{tok.decode(out[0].tolist())!r}")
print(f"     一模一样：{torch.equal(out[0], x1[0])}")
print(f"   可它在验证集上的 loss 是 {val_loss(model):.2f}，比瞎猜（ln 65 = 4.17）还差：只背下了这 4 段")
print()

# ---------- 2. 三种归一化放法，叠 8 层 ----------
def residual_rms(model, x):
    """每一层出口的残差流，平均每个数多大（RMS）。第 0 个是 Embedding 出来的。"""
    with torch.no_grad():
        h = model.embed(x)
        out = [h.pow(2).mean().sqrt().item()]
        for blk in model.blocks:
            h = blk(h)
            out.append(h.pow(2).mean().sqrt().item())
    return out


runs = {"Pre-Norm": ("pre", 1e-2), "Post-Norm": ("post", 1e-2), "OLMo 2": ("olmo2", 1e-2),
        "Post，3e-3": ("post", 3e-3)}
models2 = {}
for name, (pos, _) in runs.items():
    torch.manual_seed(0)
    models2[name] = m.MinimalLM(V, 64, n_layers=8, n_heads=8, n_kv_heads=2, norm_pos=pos).to(DEV)
opts2 = {k: torch.optim.AdamW(v.parameters()) for k, v in models2.items()}
print("2. 叠 8 层（d_model = 64，和 Day 5 一样宽），三种归一化放法。学习率 1e-2（Day 3–5 是 3e-3），不预热")
print("   最后一列是对照：Post-Norm 用原来的学习率 3e-3")
print("   验证集 loss（训练了多少步之后）")
print("   " + pad("step", 6) + "".join(pad(k, 12, True) for k in models2))
torch.manual_seed(0)
for step in range(501):
    if step % 100 == 0:
        print("   " + pad(str(step), 6) + "".join(f"{val_loss(v):>12.3f}" for v in models2.values()))
    if step == 500:
        break
    x, y = get_batch("train")
    for k, model in models2.items():
        m.train_step(model, opts2[k], x, y, lr=runs[k][1])
print(f"   只按字频猜、完全不看前文，loss 是 3.35")
state = torch.get_rng_state()
torch.manual_seed(1)
xv, _ = get_batch("val")
torch.set_rng_state(state)
print("\n   每一层出口的残差流多大（RMS，平均每个数的大小）：")
names = ["Pre-Norm", "Post-Norm", "OLMo 2"]
print("   " + pad("", 12) + "".join(pad(k, 12, True) for k in names))
rms = {k: residual_rms(models2[k], xv) for k in names}
for i in range(9):
    print("   " + pad("Embedding" if i == 0 else f"第 {i} 层", 12) + "".join(f"{rms[k][i]:>12.2f}" for k in names))
print()

# ---------- 3. 正式训练 ----------
B, T, MAX_LR, WARMUP = 32, 128, 3e-3, 100
STEPS = args.big_steps
torch.manual_seed(0)
model = big_model()
n_params = sum(p.numel() for p in model.parameters())
print(f"3. 正式训练：6 层，d_model = 128，8 个 Q 头、2 个 KV 头，Pre-Norm，参数 {n_params:,}")
print(f"   每步 {B} 段 × {T} 个字 = {B * T:,} 个字；{STEPS} 步，学习率预热 {WARMUP} 步到 {MAX_LR:g}，再按余弦降到 {MAX_LR / 10:g}；梯度裁到 1.0")
print(f"   一共看 {B * T * STEPS / 1e6:.1f}M 个字，训练集只有 {len(train_data) / 1e6:.1f}M 个字：每个字平均看 {B * T * STEPS / len(train_data):.1f} 遍")
opt = torch.optim.AdamW(model.parameters(), lr=MAX_LR)
print("   " + pad("step", 6) + pad("学习率", 10, True) + pad("训练 loss", 12, True) + pad("验证 loss", 12, True)
      + pad("梯度长度", 10, True) + pad("用时", 8, True))
torch.manual_seed(0)
t0 = time.time()
recent, grads, clipped = [], [], []
log_every = max(STEPS // 8, 1)
for step in range(STEPS + 1):
    if step % log_every == 0 or step == STEPS:
        tr = f"{sum(recent) / len(recent):.3f}" if recent else "—"   # 最近这一段训练 batch 的平均 loss
        gn = f"{sum(grads) / len(grads):.2f}" if grads else "—"
        lr_now = m.lr_at(step, MAX_LR, WARMUP, STEPS, MAX_LR / 10)
        print("   " + pad(str(step), 6) + f"{lr_now:>10.2e}" + pad(tr, 12, True) + f"{val_loss(model, T=T):>12.3f}"
              + pad(gn, 10, True) + f"{time.time() - t0:>7.0f}s", flush=True)
        recent, grads = [], []
    if step == STEPS:
        break
    x, y = get_batch("train", B=B, T=T)
    loss, gnorm = m.train_step(model, opt, x, y, lr=m.lr_at(step, MAX_LR, WARMUP, STEPS, MAX_LR / 10))
    recent.append(loss)
    grads.append(gnorm)
    if gnorm > 1.0:
        clipped.append(step)

print(f"\n   梯度长度超过 1、被裁剪的有 {len(clipped)} 步，其中 {sum(s < 250 for s in clipped)} 步在前 250 步")
print(f"   验证集 loss：每段 64 个字（和前几天比）{val_loss(model, T=64):.3f}；每段 128 个字 {val_loss(model, T=128):.3f}")
os.makedirs("checkpoints", exist_ok=True)
torch.save({"model": model.state_dict(), "config": dict(vocab_size=V, d_model=128, n_layers=6, n_heads=8, n_kv_heads=2)},
           "checkpoints/day6.pt")
print("   模型存到了 checkpoints/day6.pt，Day 7 接着用")


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, context=T):
    """和 Day 1 的 generate 一样，只是每次只把最近 context 个字喂进去：比训练时长的文本，模型没见过（Day 5 实验 3）。"""
    for _ in range(max_new_tokens):
        probs = m.stable_softmax(model(idx[:, -context:])[:, -1, :], temperature)
        idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
    return idx


torch.manual_seed(0)
out = generate(model, torch.tensor([tok.encode("ROMEO:\n")], device=DEV), 400, temperature=0.8)
print("\n   生成 400 个字（开头给 \"ROMEO:\\n\"，温度 0.8，每次只看最近 128 个字）：\n")
print("   " + tok.decode(out[0].tolist()).replace("\n", "\n   "))

print(f"\n总用时 {time.time() - t_start:.0f} 秒")
