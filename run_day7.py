"""Day 7 最后 10 分钟：拿 Day 6 训练好的模型做实验。不训练，只看。

四件事：
  0. 手算的例子：带偏移的因果 mask；这个模型的 KV 缓存有多大。
  1. 有缓存和没缓存，算出来的一样吗？logits 差多少，生成的字是不是一个不差？
  2. 快多少？生成 100、500、1000 个字，各用多少秒。
  3. 读残差流：每一层出口的残差流直接拿去预测下一个字，看答案是在第几层出来的。
  4. 改残差流：先找一个"人名行"的方向，再把它加进第 2 层，看下一个字的概率怎么变、生成的文字怎么变。

用法：
    python run_day7.py                                   # 用你写的 day7_skeleton.py
    python run_day7.py --impl solutions.day7_solution    # 用参考答案跑
    python run_day7.py --ckpt checkpoints/day6.pt        # 换成你 Day 6 自己训练的模型（数会差一点）
    python run_day7.py --device cpu                      # 不用 GPU / MPS
约 3 分钟。默认用仓库里的 data/day6_model.pt，文档里的数都是拿它跑出来的。
"""
import argparse
import importlib
import re
import time
import unicodedata

import torch

p = argparse.ArgumentParser()
p.add_argument("--impl", default="day7_skeleton", help="从哪个模块导入 KVCache、MinimalLM、generate_cached 等")
p.add_argument("--ckpt", default="data/day6_model.pt", help="Day 6 训练好的模型")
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
torch.set_grad_enabled(False)  # 今天只做推理，不算梯度

text = open("data/tinyshakespeare.txt", encoding="utf-8").read()
tok = m.CharTokenizer(text)
n = int(0.9 * len(text))
train_text, val_text = text[:n], text[n:]
model = m.load_model(args.ckpt, "cpu")
cfg = model.config
L = len(model.blocks)


def ids(s: str, device: str = "cpu") -> torch.Tensor:
    return torch.tensor([tok.encode(s)], device=device)


def pad(s: str, width: int, right: bool = False) -> str:
    """按显示宽度补空格：一个汉字占两格，表格才能对齐。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return " " * (width - w) + s if right else s + " " * (width - w)


def show(c: str) -> str:
    return {"\n": "\\n", " ": "␣"}.get(c, c)


t_start = time.time()

# ---------- 0. 手算的例子 ----------
print("0. 手算的例子")
print("   带偏移的因果 mask：缓存里已经有 3 个字（位置 0、1、2），又来了 2 个（位置 3、4）")
print("   causal_mask(2, 5)：行是新来的字，列是它能看的所有字（1 = 能看）")
for i, row in enumerate(m.causal_mask(2, 5).int().tolist()):
    print(f"     位置 {3 + i}：{row}")
kv = 2 * L * cfg["n_kv_heads"] * (cfg["d_model"] // cfg["n_heads"])
print(f"\n   KV 缓存有多大：每个字每层存 k、v 各 {cfg['n_kv_heads']} 个头 × {cfg['d_model'] // cfg['n_heads']} 个数，"
      f"{L} 层一共 2 × {L} × {cfg['n_kv_heads']} × {cfg['d_model'] // cfg['n_heads']} = {kv} 个数")
print(f"     float32 每个数 4 字节：每个字 {kv * 4:,} 字节，1000 个字 {kv * 4 * 1000 / 1e6:.2f} MB"
      f"（模型本身 {sum(p.numel() for p in model.parameters()) * 4 / 1e6:.2f} MB）")
print(f"     如果先复制成 {cfg['n_heads']} 个头再存：{kv * 4 * 1000 * cfg['n_heads'] // cfg['n_kv_heads'] / 1e6:.2f} MB，是 4 倍")
print()

# ---------- 1. 有缓存和没缓存，一样吗 ----------
print(f"1. 有缓存和没缓存，算出来的一样吗？（参数 {sum(p.numel() for p in model.parameters()):,} 个，{L} 层）")
x = ids(val_text[:128])
full = model(x)
cache = m.KVCache(L)
parts = [model(x[:, :64], cache)] + [model(x[:, t : t + 1], cache) for t in range(64, 128)]
inc = torch.cat(parts, dim=1)
print("   验证集的一段 128 个字：")
print("     不用缓存：整段一次算完")
print("     用缓存：先喂前 64 个字，再一个一个喂后 64 个")
print(f"     两种算法的 logits 最多差 {(full - inc).abs().max().item():.1e}（logits 本身在 ±{full.abs().max().item():.0f} 以内）")
print(f"     每个位置最可能的下一个字：{int((full.argmax(-1) == inc.argmax(-1)).sum())}/128 个一样")
print(f"     缓存里存了多少：第 0 层的 k 是 {list(cache.k[0].shape)}（batch，KV 头，字数，head_dim）")
prompt = "ROMEO:\n"
torch.manual_seed(0)
a = model.generate(ids(prompt), 120)
torch.manual_seed(0)
b = m.generate_cached(model, ids(prompt), 120)
print(f"\n   从 {prompt!r} 开始生成 120 个字，随机种子一样：")
print(f"     一个字不差：{torch.equal(a, b)}")
print("     " + tok.decode(b[0].tolist()).replace("\n", "\n     "))
print()


# ---------- 2. 快多少 ----------
def timed(fn, dev):
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    out = fn()
    if dev == "cuda":
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()
    return time.time() - t0, out


print("2. 快多少？从 'ROMEO:\\n'（7 个字）开始，生成 N 个字")
for dev in (["cpu", DEV] if DEV != "cpu" else ["cpu"]):
    mdl = m.load_model(args.ckpt, dev)
    start = ids(prompt, dev)
    m.generate_cached(mdl, start, 5)  # 先热身一次
    mdl.generate(start, 5)
    print(f"   设备：{dev}")
    print("     " + pad("N", 6) + pad("不用缓存", 16, True) + pad("用缓存", 16, True) + pad("快了", 8, True)
          + pad("一样", 8, True))
    for N in [100, 500, 1000]:
        torch.manual_seed(0)
        t1, o1 = timed(lambda: mdl.generate(start, N), dev)
        torch.manual_seed(0)
        t2, o2 = timed(lambda: m.generate_cached(mdl, start, N), dev)
        print("     " + pad(str(N), 6) + pad(f"{t1:.2f} 秒", 16, True) + pad(f"{t2:.2f} 秒", 16, True)
              + pad(f"{t1 / t2:.1f} 倍", 8, True) + pad(str(torch.equal(o1.cpu(), o2.cpu())), 8, True))
n_feed = sum(7 + i for i in range(1000))
print(f"   生成 1000 个字，喂进模型的字一共多少个：不用缓存 {n_feed:,}（7 + 8 + … + 1006），用缓存 {7 + 999:,}")
print()

# ---------- 3. 读残差流 ----------
W = model.embed.weight


def lens(prompt: str, target: str):
    rs = m.capture_residuals(model, ids(prompt))
    t = tok.encode(target)[0]
    print(f"   {prompt[-22:]!r} 的下一个字，正确答案 {target!r}")
    for layer, h in enumerate(rs):
        p = m.stable_softmax(model.norm_f(h[0, -1]) @ W.T)
        top = p.topk(3)
        name = "Embedding" if layer == 0 else f"第 {layer} 层"
        tops = "  ".join(f"{show(tok.decode([i]))} {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))
        print("     " + pad(name, 11) + f"P({show(target)}) = {p[t]:.2f}    最可能的 3 个：{tops}")


print("3. 读残差流：每一层出口的残差流，直接接上最后的 RMSNorm 和 LM Head，看它会猜哪个字")
lens("First Citizen:\nBefore we proceed any further, hear me spea", "k")
lens("ROMEO:\nI do not know what you mean.\n\nJULI", "E")
lens("JULIET:\nO Romeo, Romeo! wherefore art thou", " ")
print()


# ---------- 4. 改残差流 ----------
def labels(s: str) -> torch.Tensor:
    """每个字一个标签：1 = 人名行（像 'ROMEO:' 这样全大写的一行）里的大写字母，2 = 台词里的小写字母，0 = 别的。"""
    lab = torch.zeros(len(s), dtype=torch.long)
    pos = 0
    for line in s.split("\n"):
        is_name = re.fullmatch(r"[A-Z][A-Z ']*:", line) is not None
        for i, c in enumerate(line):
            if is_name and c.isupper():
                lab[pos + i] = 1
            elif not is_name and c.islower():
                lab[pos + i] = 2
        pos += len(line) + 1
    return lab


def collect(s: str, layer: int, T: int = 128):
    """把 s 切成每段 T 个字，记下第 layer 层出口每个位置的残差流和标签。"""
    lab, x = labels(s), ids(s)[0]
    hs, ls = [], []
    for i in range(0, len(s) - T + 1, T):
        hs.append(m.capture_residuals(model, x[i : i + T][None])[layer][0])
        ls.append(lab[i : i + T])
    return torch.cat(hs), torch.cat(ls)


LAYER = 2
print(f"4. 改残差流：第 {LAYER} 层")
h, lab = collect(train_text[:300_000], LAYER)
name_mean, line_mean = h[lab == 1].mean(0), h[lab == 2].mean(0)
v = name_mean - line_mean
print(f"   训练集前 30 万个字：人名行里的大写字母 {int((lab == 1).sum()):,} 个，台词里的小写字母 {int((lab == 2).sum()):,} 个")
print(f"   人名方向 v = 两组残差流平均值的差。长度 {v.norm():.1f}；一个位置的残差流平均长度 {h.norm(dim=-1).mean():.1f}")
hv, labv = collect(val_text[:50_000], LAYER)
score = (hv - (name_mean + line_mean) / 2) @ (v / v.norm())
print("   先读：验证集前 5 万个字，每个位置的残差流投影到 v 上（减掉两组的中点，正的像人名，负的像台词）")
print(f"     人名行里的大写字母：平均 {score[labv == 1].mean():+.1f}，{(score[labv == 1] > 0).float().mean() * 100:.0f}% 是正的")
print(f"     台词里的小写字母：  平均 {score[labv == 2].mean():+.1f}，{(score[labv == 2] < 0).float().mean() * 100:.1f}% 是负的")

UP = torch.tensor([c.isupper() for c in tok.decode(list(range(tok.vocab_size)))])
steer_prompt = "ROMEO:\nI do not know what you mean, my good "
x = ids(steer_prompt)
print(f"\n   再改：每个位置第 {LAYER} 层出口都加上 α × v，看 {steer_prompt[-20:]!r} 的下一个字")
print("     " + pad("α", 6) + pad("P(大写字母)", 14, True) + "   最可能的 5 个")
for alpha in [0, 0.5, 1, 1.5, 2]:
    hook = m.add_to_residual(model, LAYER, alpha * v)
    try:
        p = m.stable_softmax(model(x)[0, -1])
    finally:
        hook.remove()
    top = p.topk(5)
    tops = "  ".join(f"{show(tok.decode([i]))} {val:.2f}" for val, i in zip(top.values.tolist(), top.indices.tolist()))
    print("     " + pad(f"{alpha:g}", 6) + pad(f"{p[UP].sum():.2f}", 14, True) + "   " + tops)
print(f"   去掉 hook 以后又回到原样：P(大写字母) = {m.stable_softmax(model(x)[0, -1])[UP].sum():.2f}")

print("\n   接着生成 80 个字（随机种子一样，温度 0.8）：")
for alpha in [0, 1, 2]:
    hook = m.add_to_residual(model, LAYER, alpha * v)
    try:
        torch.manual_seed(0)
        out = m.generate_cached(model, x, 80, temperature=0.8)
    finally:
        hook.remove()
    print(f"     α = {alpha}：" + repr(tok.decode(out[0, x.shape[1] :].tolist())))
print(f"\n总共用时 {time.time() - t_start:.0f} 秒")
