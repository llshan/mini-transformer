"""加餐 优化器与学习率 最后 10 分钟：同一个 Day 6 模型，换优化器、换学习率、换学习率表，看 loss 怎么变。

五件事：
  0. 手算的例子：动量走三步；Adam 的头两步；Newton–Schulz 把 diag(3, 0.1) 变成差不多大；WSD 学习率表。
  1. 山谷：f(x, y) = (x² + 50y²) / 2，梯度下降、动量、Adam 各走 40 步。
  2. 换优化器：Day 6 的模型，同样训练 1000 步：SGD、SGD + 动量、AdamW、Muon（矩阵用 Muon，其余用 AdamW）。
     再看一个梯度矩阵的奇异值：Muon 把它们推到差不多大。
  3. 学习率扫一遍：AdamW，300 步，学习率从 1e-4 到 1。
  4. WSD 和余弦：AdamW，学习率表换成 WSD，和实验 2 的余弦比。

用法：
    python train_optim.py                                    # 用你写的 optim_skeleton.py
    python train_optim.py --impl solutions.optim_solution    # 用参考答案跑
    python train_optim.py --steps 300                        # 实验 2、4 只跑 300 步，先看个大概
    python train_optim.py --device cpu                       # 不用 GPU / MPS
    python train_optim.py --muon-lr 0.05 --sgd-lr 1.0        # 课后练习：换学习率（还有 --momentum-lr、--adamw-lr、--decay）

在一台 Mac（Apple 芯片）上：用 MPS 约 7 分钟；只用 CPU 时约 30 分钟，--steps 300 约 11 分钟。
"""
import argparse
import importlib
import math
import time
import unicodedata

import torch

import solutions.day6_solution as d6

p = argparse.ArgumentParser()
p.add_argument("--impl", default="optim_skeleton", help="从哪个模块导入 SGDMomentum、AdamW、Muon、wsd_lr 等")
p.add_argument("--steps", type=int, default=1000, help="实验 2、4 训练的步数")
p.add_argument("--device", default=None, help="cuda、mps 或 cpu；不写就自动选")
p.add_argument("--sgd-lr", type=float, default=0.3, help="SGD（没有动量）的最大学习率")
p.add_argument("--momentum-lr", type=float, default=0.1, help="SGD + 动量（μ = 0.9）的最大学习率")
p.add_argument("--adamw-lr", type=float, default=3e-3, help="AdamW 的最大学习率（Day 6 用的 3e-3）")
p.add_argument("--muon-lr", type=float, default=0.02, help="Muon 的最大学习率（其余参数用 AdamW，学习率是 --adamw-lr）")
p.add_argument("--decay", type=float, default=0.2, help="WSD 最后降学习率的那一段占几成")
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

# ---------- 数据和模型：和 Day 6 完全一样 ----------
text = open("data/tinyshakespeare.txt", encoding="utf-8").read()
tok = m.CharTokenizer(text)
V = tok.vocab_size
data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
B, T = 32, 128
STEPS, SWEEP_STEPS = args.steps, max(args.steps * 3 // 10, 50)
WARMUP = max(STEPS // 10, 1)


def get_batch(split: str, B: int = 32, T: int = 128):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    x = torch.stack([d[i : i + T] for i in ix])
    y = torch.stack([d[i + 1 : i + T + 1] for i in ix])
    return x.to(DEV), y.to(DEV)


@torch.no_grad()
def val_loss(model, iters: int = 50, split: str = "val") -> float:
    """估 loss：固定取同样的 50 个 batch 求平均。默认在验证集上；split="train" 在训练集上。"""
    state = torch.get_rng_state()
    torch.manual_seed(1)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(split)
        total += d6.cross_entropy(model(x), y).item()
    torch.set_rng_state(state)
    return total / iters


def pad(s: str, width: int, right: bool = False) -> str:
    """按显示宽度补空格：一个汉字占两格，表格才能对齐。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return " " * (width - w) + s if right else s + " " * (width - w)


def new_model():
    torch.manual_seed(0)
    return m.MinimalLM(V, 128, n_layers=6, n_heads=8, n_kv_heads=2).to(DEV)


def make_opts(kind: str, model, lr: float):
    if kind == "SGD":
        return [m.SGDMomentum(model.parameters(), lr=lr, momentum=0.0)]
    if kind == "SGD + 动量":
        return [m.SGDMomentum(model.parameters(), lr=lr, momentum=0.9)]
    if kind == "AdamW":
        return [m.AdamW(model.parameters(), lr=lr)]
    if kind == "Muon":
        mats, rest = m.split_params(model)
        return [m.Muon(mats, lr=lr), m.AdamW(rest, lr=args.adamw_lr)]
    raise ValueError(kind)


def train(label: str, kind: str, lr: float, steps: int, schedule, every: int, hook=None):
    """训练一个新的 Day 6 模型，每 every 步在验证集上估一次 loss。schedule(step) 给出学习率的比例（0 到 1）。"""
    model = new_model()
    opts = make_opts(kind, model, lr)
    torch.manual_seed(0)
    t0, curve, run = time.time(), [], []
    for step in range(steps + 1):
        if step % every == 0 or step == steps:
            v = val_loss(model)
            tr = sum(run) / len(run) if run else float("nan")
            curve.append((step, v))
            tr_s = "—" if tr != tr else f"{tr:.3f}"
            print(f"   {pad(label, 12)} {step:>5}  学习率 × {schedule(min(step, steps - 1)):.2f}  训练 {tr_s:>5}  "
                  f"验证 {v:.3f}  {time.time() - t0:>4.0f}s", flush=True)
            run = []
            if not math.isfinite(v) or v > 10:
                print(f"   {pad(label, 12)} loss 炸了，停下", flush=True)
                break
        if step == steps:
            break
        x, y = get_batch("train")
        if hook:
            hook(step, model, opts, x, y)
        loss, _ = m.train_step(model, opts, x, y, lr_scale=schedule(step))
        run.append(loss)
    return model, curve, time.time() - t0


t_start = time.time()
cos = lambda s: m.lr_at(s, 1.0, WARMUP, STEPS, 0.1)  # noqa: E731   Day 6 的学习率表：预热 + 余弦，最后降到 1/10

# ---------- 0. 手算的例子 ----------
print("0. 手算的例子（白板）")
w = torch.zeros(1, requires_grad=True)
opt = m.SGDMomentum([w], lr=0.1, momentum=0.9)
ws = []
for g in [1.0, 1.0, 1.0]:
    w.grad = torch.tensor([g])
    opt.step()
    ws.append(w.item())
w2 = torch.zeros(1, requires_grad=True)
opt = m.SGDMomentum([w2], lr=0.1, momentum=0.9)
ws2 = []
for g in [1.0, -1.0, 1.0]:
    w2.grad = torch.tensor([g])
    opt.step()
    ws2.append(w2.item())
print("   动量（白板 1.2 节）：lr = 0.1，μ = 0.9")
print("     梯度一直是 1：     w = " + "、".join(f"{v:.3f}" for v in ws) + "   （方向一致，越走越快）")
print("     梯度 1、−1、1：    w = " + "、".join(f"{v:.3f}" for v in ws2) + "   （来回翻，互相抵消）")
w = torch.zeros(3, requires_grad=True)
opt = m.AdamW([w], lr=0.01, weight_decay=0.0)
print("   Adam（白板 1.3 节）：lr = 0.01")
for i, g in enumerate([[0.5, -0.001, 20.0], [0.5, 0.001, 20.0]]):
    w.grad = torch.tensor(g)
    opt.step()
    print(f"     第 {i + 1} 步，梯度 [{', '.join(f'{v:g}' for v in g)}]：w = [{', '.join(f'{v:+.6f}' for v in w.tolist())}]")
print("     第一步每个参数都正好走 0.01；第二步第二个参数的梯度反了号，只往回走了一点")
s0 = [3 / math.sqrt(9.01), 0.1 / math.sqrt(9.01)]
print("   Newton–Schulz（白板 1.4 节）：G = diag(3, 0.1)，除以长度以后迭代 5 轮，两个奇异值：")
rows = [s0]
for _ in range(5):
    a, b, c = m.NS_COEF
    rows.append([a * s + b * s ** 3 + c * s ** 5 for s in rows[-1]])
print("     轮      " + "".join(f"{i:>8}" for i in range(6)))
for j in range(2):
    print(f"     s{j + 1}      " + "".join(f"{r[j]:>8.4f}" for r in rows))
out = m.newton_schulz(torch.diag(torch.tensor([3.0, 0.1])))
print(f"     newton_schulz 算出来：diag({out[0, 0].item():.4f}, {out[1, 1].item():.4f})")
print("   学习率表（白板 1.5 节）：max_lr = 3e-3，warmup = 100，total = 1000，最后降到 3e-4")
show_steps = [0, 50, 100, 500, 800, 900, 950, 999, 1000]
print("     步      " + "".join(f"{s:>9}" for s in show_steps))
print("     余弦    " + "".join(f"{m.lr_at(s, 3e-3, 100, 1000, 3e-4):>9.2e}" for s in show_steps))
print("     WSD     " + "".join(f"{m.wsd_lr(s, 3e-3, 100, 1000, 200, 3e-4):>9.2e}" for s in show_steps) + "   （最后 200 步降）")

# ---------- 1. 山谷 ----------
H = (1.0, 50.0)
START = (-9.0, 1.5)
print(f"\n1. 山谷：f(x, y) = (x² + 50y²) / 2，从 {START} 出发走 40 步。y 方向比 x 方向陡 50 倍")


def valley(kind: str, lr: float, steps: int = 40):
    xy = torch.tensor(START, requires_grad=True)
    opt = {"梯度下降": lambda: m.SGDMomentum([xy], lr=lr, momentum=0.0),
           "动量": lambda: m.SGDMomentum([xy], lr=lr, momentum=0.9),
           "Adam": lambda: m.AdamW([xy], lr=lr, weight_decay=0.0)}[kind]()
    fs, path = [], [xy.tolist()]
    for _ in range(steps + 1):
        f = 0.5 * (H[0] * xy[0] ** 2 + H[1] * xy[1] ** 2)
        fs.append(f.item())
        if len(fs) > steps:
            break
        opt.zero_grad()
        f.backward()
        opt.step()
        path.append(xy.tolist())
    return fs, path


print("   " + pad("方法", 12) + pad("学习率", 8, True) + "".join(pad(f"第 {s} 步", 12, True) for s in (10, 20, 40)) + "   最后的位置")
VALLEY = [("梯度下降", 0.038), ("梯度下降", 0.042), ("动量", 0.01), ("Adam", 0.3)]
for kind, lr in VALLEY:
    fs, path = valley(kind, lr)
    cells = "".join(pad(f"{fs[s]:.3g}" if fs[s] < 1e6 else "炸了", 12, True) for s in (10, 20, 40))
    print("   " + pad(kind, 12) + pad(f"{lr:g}", 8, True) + cells + f"   ({path[-1][0]:.2f}, {path[-1][1]:.2f})")
print("   梯度下降的学习率超过 2/50 = 0.04，陡的 y 方向就来回越跳越远；不超过，缓的 x 方向又走得很慢")

# ---------- 2. 换优化器 ----------
print(f"\n2. 换优化器：Day 6 的模型（6 层，{sum(p.numel() for p in new_model().parameters()):,} 个参数），设备：{DEV}")
print(f"   每步 {B} 段 × {T} 个字，{STEPS} 步，学习率预热 {WARMUP} 步，再按余弦降到 1/10（和 Day 6 一样），梯度裁到 1.0")
RUNS = [("SGD", "SGD", args.sgd_lr), ("SGD + 动量", "SGD + 动量", args.momentum_lr),
        ("AdamW", "AdamW", args.adamw_lr), ("Muon", "Muon", args.muon_lr)]
print("   最大学习率：" + "，".join(f"{lab} {lr:g}" for lab, _, lr in RUNS) + "，都是试过几个以后挑的")
print("   Muon 只管 Block 里的矩阵；embedding 和 RMSNorm 用 AdamW，学习率和 AdamW 那一组一样")
SV_STEP = STEPS // 2
spectra = {}


def grab_spectrum(step, model, opts, x, y):
    """训练到一半时，看第 3 层 up_proj 的梯度矩阵：它的奇异值、Muon 正交化以后的奇异值。"""
    if step != SV_STEP or spectra:
        return
    model.zero_grad(set_to_none=True)
    d6.cross_entropy(model(x), y).backward()
    G = model.blocks[2].mlp.up_proj.weight.grad.detach().float().cpu()
    spectra["梯度"] = torch.linalg.svdvals(G).tolist()
    spectra["Muon 的更新"] = torch.linalg.svdvals(m.newton_schulz(G)).tolist()
    model.zero_grad(set_to_none=True)


results = {}
for label, kind, lr in RUNS:
    model, curve, sec = train(label, kind, lr, STEPS, cos, max(STEPS // 10, 1), hook=grab_spectrum if kind == "AdamW" else None)
    results[label] = (curve, val_loss(model, split="train") if math.isfinite(curve[-1][1]) else float("nan"), sec)
print("   训练完，在同样的 50 个 batch 上算 loss：")
print("   " + pad("", 12) + pad("训练集", 10, True) + pad("验证集", 10, True) + pad("用时", 8, True))
for label, (curve, tr, sec) in results.items():
    print("   " + pad(label, 12) + f"{tr:>10.3f}{curve[-1][1]:>10.3f}" + pad(f"{sec:.0f} 秒", 8, True))
s = spectra.get("梯度")
if s:
    top = sum(v * v for v in s[:3]) / sum(v * v for v in s)
    print(f"   第 3 层 up_proj 的梯度（AdamW 训练到第 {SV_STEP} 步），128 个奇异值：")
    print("     梯度        最大 " + "、".join(f"{v:.3g}" for v in s[:5]) + f" …… 最小 {s[-1]:.2g}；前 3 个占了 {top:.0%}（按平方算）")
    u = spectra["Muon 的更新"]
    print(f"     Muon 的更新  最大 {u[0]:.3f}，最小 {u[-1]:.3f}：每个方向都走差不多一样远")
    print("     从大到小，每 16 个取 1 个（第 1、17、33……113、128 个）：")
    pick = list(range(0, len(s), 16)) + [len(s) - 1]
    print("       梯度        " + " ".join(f"{s[i]:.1e}" for i in pick))
    print("       Muon 的更新  " + " ".join(f"{u[i]:.3f}" for i in pick))

# ---------- 3. 学习率扫一遍 ----------
print(f"\n3. 学习率扫一遍：AdamW，{SWEEP_STEPS} 步，预热 {max(SWEEP_STEPS // 10, 1)} 步 + 余弦，别的和实验 2 一样")
sweep = []
for lr in [1e-4, 1e-3, 3e-3, 1e-2, 1e-1, 1.0]:
    sw = lambda s: m.lr_at(s, 1.0, max(SWEEP_STEPS // 10, 1), SWEEP_STEPS, 0.1)  # noqa: E731
    model, curve, sec = train(f"AdamW {lr:g}", "AdamW", lr, SWEEP_STEPS, sw, max(SWEEP_STEPS // 3, 1))
    sweep.append((lr, curve[-1][1]))
print("   " + pad("最大学习率", 12) + "".join(f"{lr:>9g}" for lr, _ in sweep))
print("   " + pad("验证集 loss", 12) + "".join(f"{v:>9.3f}" if math.isfinite(v) and v < 10 else f"{'炸了':>7}" for _, v in sweep))

# ---------- 4. WSD 和余弦 ----------
DECAY = int(args.decay * STEPS)
wsd = lambda s: m.wsd_lr(s, 1.0, WARMUP, STEPS, DECAY, 0.1)  # noqa: E731
print(f"\n4. WSD 和余弦：AdamW {args.adamw_lr:g}，{STEPS} 步；WSD 预热 {WARMUP} 步，平台到第 {STEPS - DECAY} 步，最后 {DECAY} 步降到 1/10")
model, curve_wsd, sec = train("AdamW WSD", "AdamW", args.adamw_lr, STEPS, wsd, max(STEPS // 20, 1))
cc, cw = dict(results["AdamW"][0]), dict(curve_wsd)
show = [s for s in sorted(cc) if s in cw and s >= STEPS // 5 and (s % (STEPS // 5) == 0 or s >= STEPS - DECAY)]
print("   验证集 loss：")
print("   " + pad("步", 12) + "".join(f"{s:>8}" for s in show))
print("   " + pad("余弦", 12) + "".join(f"{cc[s]:>8.3f}" for s in show))
print("   " + pad("WSD", 12) + "".join(f"{cw[s]:>8.3f}" for s in show))
print("   训练完，在同样的 50 个 batch 上算 loss：")
print(f"     WSD             训练集 {val_loss(model, split='train'):.3f}  验证集 {curve_wsd[-1][1]:.3f}")
print(f"     余弦（实验 2）  训练集 {results['AdamW'][1]:.3f}  验证集 {cc[STEPS]:.3f}")

print(f"\n总用时 {time.time() - t_start:.0f} 秒")
