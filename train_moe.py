"""加餐 MoE 最后 10 分钟：把 Day 6 模型的 MLP 换成 MoE，训练，和 Day 6 比。

四件事：
  0. 手算的例子：路由器给 "T" 挑专家；"To be" 的负载均衡 loss。
  1. 正式训练，三个模型比：小 dense（每层一个小 SwiGLU）、MoE（4 个同样小的专家，每个字挑 1 个）、Day 6 的模型。
     MoE 每个字算的和小 dense 一样多，参数和 Day 6 的模型一样多。
  2. 不加负载均衡：专家会不会挤在一起？
  3. 专家分工：每个专家都管哪些字？

用法：
    python train_moe.py                                  # 用你写的 moe_skeleton.py
    python train_moe.py --impl solutions.moe_solution    # 用参考答案跑
    python train_moe.py --steps 500                      # 正式训练只跑 500 步，先看个大概
    python train_moe.py --device cpu                     # 不用 GPU / MPS
    python train_moe.py --top-k 2 --experts 8            # 课后练习：换专家个数、每个字挑几个、专家大小（--hidden）、
                                                         #   负载均衡 loss 的系数（--aux-coef）

在一台 Mac（Apple 芯片）上：用 MPS 约 7 分钟；只用 CPU 时 2000 步要 20 分钟以上，--steps 500 约 7 分钟。
Day 6 的模型不重新训练，用仓库里的 data/day6_model.pt（和 Day 7 同一个）。
"""
import argparse
import importlib
import time
import unicodedata

import torch

import solutions.day6_solution as d6

p = argparse.ArgumentParser()
p.add_argument("--impl", default="moe_skeleton", help="从哪个模块导入 Router、MoE、MinimalLM、train_step 等")
p.add_argument("--steps", type=int, default=2000, help="第 1 部分正式训练的步数")
p.add_argument("--device", default=None, help="cuda、mps 或 cpu；不写就自动选")
p.add_argument("--experts", type=int, default=4, help="每层几个专家（课后练习用）")
p.add_argument("--top-k", type=int, default=1, help="每个字挑几个专家（课后练习用）")
p.add_argument("--hidden", type=int, default=88, help="每个专家（和小 dense）的中间层维数（课后练习用）")
p.add_argument("--aux-coef", type=float, default=0.01, help="负载均衡 loss 的系数（课后练习用）")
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

# ---------- 数据：和 Day 6 完全一样 ----------
text = open("data/tinyshakespeare.txt", encoding="utf-8").read()
tok = m.CharTokenizer(text)
V = tok.vocab_size
data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
B, T, MAX_LR, WARMUP = 32, 128, 3e-3, 100
D, H_SMALL, N_EXPERTS, TOP_K = 128, args.hidden, args.experts, args.top_k   # 默认 88 维：Day 6 的 352 维分成 4 份


def get_batch(split: str, B: int = 32, T: int = 64):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    x = torch.stack([d[i : i + T] for i in ix])
    y = torch.stack([d[i + 1 : i + T + 1] for i in ix])
    return x.to(DEV), y.to(DEV)


@torch.no_grad()
def val_loss(model, iters: int = 50, T: int = 128, split: str = "val") -> float:
    """估 loss：固定取同样的 50 个 batch 求平均。默认在验证集上；split="train" 在训练集上。"""
    state = torch.get_rng_state()
    torch.manual_seed(1)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(split, T=T)
        total += d6.cross_entropy(model(x), y).item()
    torch.set_rng_state(state)
    return total / iters


def pad(s: str, width: int, right: bool = False) -> str:
    """按显示宽度补空格：一个汉字占两格，表格才能对齐。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return " " * (width - w) + s if right else s + " " * (width - w)


def show(c: str) -> str:
    return {" ": "␣", "\n": "↵"}.get(c, c)


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def active_params(model) -> int:
    """每个字用到的参数：每层只算 top_k 个专家。"""
    total = n_params(model)
    for blk in model.blocks:
        mlp = blk.mlp
        if hasattr(mlp, "experts"):
            per = sum(p.numel() for p in mlp.experts[0].parameters())
            total -= per * (len(mlp.experts) - mlp.router.top_k)
    return total


def loads(model) -> list[list[float]]:
    """最近一次前向，每一层每个专家分到几成的字。"""
    out = []
    for blk in model.blocks:
        idx = blk.mlp.idx.reshape(-1)
        out.append((torch.bincount(idx, minlength=len(blk.mlp.experts)).float() / idx.numel()).tolist())
    return out


t_start = time.time()
f3 = lambda t: f"{float(t.detach() if torch.is_tensor(t) else t):.3f}"  # noqa: E731
vec = lambda v: "[" + ", ".join(f3(t) for t in v) + "]"  # noqa: E731

# ---------- 0. 手算的例子 ----------
print("0. 手算的例子：x 的 4 维是 [元音, 辅音, 空格或标点, 大写]，4 个专家")
router = m.Router(4, 4, top_k=1)
with torch.no_grad():
    router.proj.weight.copy_(torch.tensor([[2.0, 0, 0, 0.5], [0, 2, 0, 0.5], [0, 0, 2, 0], [0, 0, 0, 2]]))
feat = {"T": [0, 1, 0, 1], "o": [1, 0, 0, 0], " ": [0, 0, 1, 0], "b": [0, 1, 0, 0], "e": [1, 0, 0, 0]}
X = torch.tensor([feat[c] for c in "To be"], dtype=torch.float)
w, idx, probs = router(X)
print(f"   'T'：打分 {vec(router.proj(X[:1])[0].detach())}，概率 {vec(probs[0])}")
print(f"     挑 1 个：专家 {idx[0, 0].item()}，权重 {f3(w[0, 0])}")
router.top_k = 2
w2, idx2, _ = router(X[:1])
print(f"     挑 2 个：专家 {idx2[0].tolist()}，权重 {vec(w2[0])}，加起来 {f3(w2[0].sum())}（不归一化）")
router.top_k = 1
print("   'To be' 5 个字各挑 1 个：" + "，".join(f"{show(c)} -> {e}" for c, e in zip("To be", idx[:, 0].tolist())))
f = torch.bincount(idx.reshape(-1), minlength=4).float() / idx.numel()
print(f"     f（每个专家分到几成）= {vec(f)}")
print(f"     P（概率的平均）     = {vec(probs.mean(0))}")
print(f"     负载均衡 loss = 4 × Σ f × P = {f3(m.load_balance_loss(probs, idx, 4))}")
even = m.load_balance_loss(torch.full((8, 4), 0.25), torch.arange(8).remainder(4).view(8, 1), 4)
one = torch.zeros(8, 4)
one[:, 0] = 1.0
full = m.load_balance_loss(one, torch.zeros(8, 1, dtype=torch.long), 4)
print(f"     分得完全平均：{f3(even)}；全挤到专家 0：{f3(full)}")
print()


# ---------- 1. 正式训练 ----------
def train(model, steps: int, step_fn, log_every: int, label: str):
    """和 Day 6 一样：AdamW，预热 + 余弦衰减，梯度裁到 1。返回每次记录的 (step, 训练 loss, 验证 loss, 秒)。"""
    opt = torch.optim.AdamW(model.parameters(), lr=MAX_LR)
    torch.manual_seed(0)
    hist, recent, t0 = [], [], time.time()
    for step in range(steps + 1):
        if step % log_every == 0 or step == steps:
            tr = sum(recent) / len(recent) if recent else float("nan")
            hist.append((step, tr, val_loss(model), time.time() - t0))
            recent = []
            tr_s = "—" if tr != tr else f"{tr:.3f}"   # 第 0 步还没训练，没有训练 loss
            print(f"   {label} {step:>5}  训练 {tr_s:>5}  验证 {hist[-1][2]:.3f}  {hist[-1][3]:>4.0f}s", flush=True)
        if step == steps:
            break
        x, y = get_batch("train", B=B, T=T)
        recent.append(step_fn(model, opt, x, y, d6.lr_at(step, MAX_LR, WARMUP, steps, MAX_LR / 10)))
    return hist


STEPS = args.steps
log_every = max(STEPS // 8, 1)
print(f"1. 正式训练（设备：{DEV}）：和 Day 6 一样，6 层，d_model = {D}，每步 {B} 段 × {T} 个字，{STEPS} 步")
torch.manual_seed(0)
small = d6.MinimalLM(V, D, n_layers=6, n_heads=8, n_kv_heads=2, hidden_dim=H_SMALL).to(DEV)
torch.manual_seed(0)
moe = m.MinimalLM(V, D, n_layers=6, n_heads=8, n_kv_heads=2, n_experts=N_EXPERTS, top_k=TOP_K, hidden_dim=H_SMALL).to(DEV)
ck = torch.load("data/day6_model.pt", map_location="cpu")
day6 = d6.MinimalLM(**ck["config"])
day6.load_state_dict(ck["model"])
day6 = day6.to(DEV).eval()
print(f"   小 dense：每层 1 个 SwiGLU，中间层 {H_SMALL} 维")
print(f"   MoE     ：每层 {N_EXPERTS} 个同样的 SwiGLU（专家），每个字挑 {TOP_K} 个")
print("   Day 6   ：每层 1 个 SwiGLU，中间层 352 维（data/day6_model.pt，不重新训练）")
print("   " + pad("", 10) + pad("参数", 12, True) + pad("每个字用到的", 16, True))
for name, mod in [("小 dense", small), ("MoE", moe), ("Day 6", day6)]:
    print("   " + pad(name, 10) + f"{n_params(mod):>12,}" + f"{active_params(mod):>16,}")
print()
h_small = train(small, STEPS, lambda md, o, x, y, lr: d6.train_step(md, o, x, y, lr)[0], log_every, pad("小 dense", 9))
print()
aux_hist = []


def moe_step(md, o, x, y, lr):
    ce, aux, _ = m.train_step(md, o, x, y, lr, aux_coef=args.aux_coef)
    aux_hist.append(aux / len(md.blocks))
    return ce


h_moe = train(moe, STEPS, moe_step, log_every, pad("MoE", 9))
print(f"\n   训练完，三个模型在同样的 50 个 batch 上算 loss（每段 {T} 个字）：")
print("     " + pad("", 10) + pad("训练集", 10, True) + pad("验证集", 10, True) + pad("差", 8, True))
for name, mod in [("小 dense", small), ("MoE", moe), ("Day 6", day6)]:
    tr_, va_ = val_loss(mod, split="train"), val_loss(mod)
    print("     " + pad(name, 10) + f"{tr_:>10.3f}{va_:>10.3f}{va_ - tr_:>8.3f}")
print(f"   训练用时：小 dense {h_small[-1][3]:.0f} 秒，MoE {h_moe[-1][3]:.0f} 秒")
print(f"   MoE 的负载均衡 loss（每层平均，1 是分得完全平均）：开头 {aux_hist[0]:.3f}，最后 100 步 {sum(aux_hist[-100:]) / len(aux_hist[-100:]):.3f}")
torch.manual_seed(1)
xv, _ = get_batch("val", B=B, T=T)
with torch.no_grad():
    moe(xv)
L_on = loads(moe)
print()

# ---------- 2. 不加负载均衡 ----------
NO_AUX_STEPS = min(STEPS, 300)
print(f"2. 不加负载均衡（aux_coef = 0），别的一样，训练 {NO_AUX_STEPS} 步。每一层每个专家分到几成的字（验证集上的一个 batch）：")
torch.manual_seed(0)
moe0 = m.MinimalLM(V, D, n_layers=6, n_heads=8, n_kv_heads=2, n_experts=N_EXPERTS, top_k=TOP_K, hidden_dim=H_SMALL).to(DEV)
opt0 = torch.optim.AdamW(moe0.parameters(), lr=MAX_LR)
torch.manual_seed(0)
for step in range(NO_AUX_STEPS):
    x, y = get_batch("train", B=B, T=T)
    m.train_step(moe0, opt0, x, y, d6.lr_at(step, MAX_LR, WARMUP, STEPS, MAX_LR / 10), aux_coef=0.0)
with torch.no_grad():
    moe0(xv)
L_off = loads(moe0)
print("   " + pad("", 8) + pad(f"加负载均衡（实验 1，{STEPS} 步）", 34) + pad(f"不加（{NO_AUX_STEPS} 步）", 30))
for i in range(len(L_on)):
    print("   " + pad(f"第 {i + 1} 层", 8) + pad(vec(L_on[i]).replace("0.", "."), 34) + pad(vec(L_off[i]).replace("0.", "."), 30))
worst = max(range(len(L_off)), key=lambda i: max(L_off[i]))
print(f"   不加的时候，最挤的是第 {worst + 1} 层：{max(L_off[worst]):.0%} 的字挤到了专家 {L_off[worst].index(max(L_off[worst]))}")
print()

# ---------- 3. 专家分工 ----------
print(f"3. 专家分工：实验 1 训练好的 MoE，整个验证集（{len(val_data):,} 个字），每个字被送到哪个专家")
n_chunk = len(val_data) // T
X3 = val_data[: n_chunk * T].view(n_chunk, T).to(DEV)   # 切成每段 T 个字
counts = torch.zeros(len(moe.blocks), N_EXPERTS, V)     # [层, 专家, 字]：多少次
with torch.no_grad():
    for s in range(0, n_chunk, 64):
        chunk = X3[s : s + 64]
        moe(chunk)
        for i, blk in enumerate(moe.blocks):
            e = blk.mlp.idx.cpu()                                   # [N, k]：每个字挑中的 k 个专家
            ch = chunk.reshape(-1, 1).expand(-1, e.shape[1]).cpu()  # 每个字跟着重复 k 次
            counts[i].index_put_((e.reshape(-1), ch.reshape(-1)), torch.ones(e.numel()), accumulate=True)
groups = {"小写元音": "aeiou", "小写辅音": "bcdfghjklmnpqrstvwxyz", "大写字母": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
          "空格": " ", "换行": "\n", "标点": ",.;:!?'-&$3"}
for i in [0, len(moe.blocks) - 1]:
    print(f"   第 {i + 1} 层：每一类字，分到各个专家的比例")
    print("     " + pad("", 10) + "".join(pad(f"专家 {e}", 9, True) for e in range(N_EXPERTS)))
    for g, chars in groups.items():
        cid = [tok.stoi[c] for c in chars if c in tok.stoi]
        c = counts[i][:, cid].sum(1)
        print("     " + pad(g, 10) + "".join(f"{v:>9.0%}" for v in (c / c.sum()).tolist()))
    print("     每个专家最常管的字（按次数）：")
    for e in range(N_EXPERTS):
        top = counts[i][e].topk(8)
        share = counts[i][e].sum() / counts[i].sum()
        print(f"       专家 {e}（{share:.0%}）：" + " ".join(show(tok.itos[int(j)]) for j, v in zip(top.indices, top.values) if v > 0))
print(f"\n总用时 {time.time() - t_start:.0f} 秒")
