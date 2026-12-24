"""Build day2_codelab.ipynb (learner) and a solution-filled copy for verification.

usage: python build_codelab2.py <repo_dir> <out_learner.ipynb> <out_filled.ipynb>
"""
import re
import sys

import nbformat as nbf

DAY = "day2"
import argparse
from pathlib import Path

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--filled", metavar="PATH", help="另外生成一份填好参考答案的 notebook，用来从头跑一遍做验证")
_args = _ap.parse_args()
repo = str(Path(__file__).resolve().parent.parent)
out_learner, out_filled = f"{repo}/{DAY}_codelab.ipynb", _args.filled


def body_of(path):
    src = open(path, encoding="utf-8").read()
    src = src.split("\n", 1)[1]  # drop docstring line
    src = re.sub(r"^(import|from) .*\n", "", src, flags=re.M)
    return src.strip()


d1 = body_of(f"{repo}/solutions/day1_solution.py")
d2 = body_of(f"{repo}/solutions/day2_solution.py")


def grab(name, src=d2):
    m = re.search(rf"^(class|def) {name}\b.*?(?=^(class|def) |\Z)", src, re.S | re.M)
    return m.group(0).strip()


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s, **meta):
    c = nbf.v4.new_code_cell(s.strip("\n"))
    c.metadata.update(meta)
    return c


# ---------------------------------------------------------------- learner TODO cells
TODO_LINEAR = '''
class ManualLinear(nn.Module):
    """手写无偏置的线性层（不能用 nn.Linear）。"""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        # TODO 1: 创建形状为 (out_features, in_features) 的可学习参数 self.weight
        # 和 Day 1 一样：标准正态分布乘 0.02，再包进 nn.Parameter
        self.weight = None
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., in_features] -> [..., out_features]"""
        # TODO 1: 一行：x 乘以 weight 的转置
        raise NotImplementedError
'''

TODO_RMSNORM = '''
class RMSNorm(nn.Module):
    """手写 RMSNorm（不能用 nn.RMSNorm / F.rms_norm）。y = x / sqrt(mean(x²) + eps) * weight"""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # TODO 2: 可学习的缩放参数 self.weight，形状 (d_model,)，初始化为全 1
        self.weight = None
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., D] -> [..., D]，dtype 和输入一样"""
        # TODO 2:
        # 1) 先转成 float32：x.float()
        # 2) 沿最后一维求 x² 的均值（keepdim=True），加 eps，用 torch.rsqrt 求 1/sqrt
        # 3) 乘以这个系数，再乘 self.weight
        # 4) 转回输入的 dtype：.to(x.dtype)
        raise NotImplementedError
'''

TODO_SWIGLU = '''
def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU：x · sigmoid(x)。不能用 F.silu / nn.SiLU，可以用 torch.sigmoid。"""
    # TODO 3: 一行
    raise NotImplementedError


class SwiGLU(nn.Module):
    """down_proj( silu(gate_proj(x)) * up_proj(x) )"""

    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        # TODO 3: 用 ManualLinear 建三个线性层：
        #   self.gate_proj: D -> H     self.up_proj: D -> H     self.down_proj: H -> D
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, T, D]"""
        # TODO 3: gate 那一路过 silu，和 up 那一路逐元素相乘，再用 down_proj 投影回 D 维
        raise NotImplementedError
'''

HIDDEN = grab("swiglu_hidden_dim")

TODO_MODEL = HIDDEN + '''


class MLPBlock(nn.Module):
    """Pre-Norm 残差块：x → x + MLP(RMSNorm(x))"""

    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO 4: 一行：先归一化，再过 MLP，结果加回 x
        raise NotImplementedError


class MinimalLM(Day1LM):
    """Day 1 的底盘 + n_layers 个 MLPBlock + 最后一层 RMSNorm。generate 直接继承 Day 1 的。"""

    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 1,
                 hidden_dim: int | None = None, tie_weights: bool = True):
        super().__init__(vocab_size, d_model, tie_weights)
        hidden_dim = hidden_dim or swiglu_hidden_dim(d_model)
        self.blocks = nn.ModuleList([MLPBlock(d_model, hidden_dim) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: [B, T] -> logits: [B, T, V]"""
        # TODO 4: 和 Day 1 一样，只是在投影之前多一步 x = self.norm_f(x)
        raise NotImplementedError
'''

SOL = {
    "todo1": grab("ManualLinear"),
    "todo2": grab("RMSNorm"),
    "todo3": grab("silu") + "\n\n\n" + grab("SwiGLU"),
    "todo4": HIDDEN + "\n\n\n" + grab("MLPBlock") + "\n\n\n" + grab("MinimalLM"),
}

# ---------------------------------------------------------------- shared cells
SETUP = '''
import math, os, time, unicodedata, urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F   # 只在热身和检查里借用；训练时的 F.cross_entropy 到 Day 6 再手写

torch.set_num_threads(1)          # 模型很小，单线程反而更快

DATA = "data/tinyshakespeare.txt"
if not os.path.exists(DATA):       # 在 Colab 里第一次运行时自动下载语料
    os.makedirs("data", exist_ok=True)
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", DATA)
print("PyTorch", torch.__version__, "| 语料", f"{os.path.getsize(DATA):,}", "字节")
'''

DAY1 = ('#@title Day 1 的部件（已经写好，运行即可） { display-mode: "form" }\n'
        "# 分词器、Embedding、softmax、生成循环，和 solutions/day1_solution.py 一样\n\n"
        + d1 + "\n\n\nDay1LM = MinimalLM   # 今天的 MinimalLM 会继承它\n"
        'print("Day 1 的部件已就绪。")')

CHECKS = r'''
#@title 检查工具（运行即可，不用看代码） { display-mode: "form" }
import inspect, re

def _report(title, checks):
    ok = True
    for desc, fn in checks:
        try:
            fn()
            print(f"  ✅ {desc}")
        except NotImplementedError:
            ok = False
            print(f"  ⏳ {desc}：还有 TODO 没写完（记得删掉 raise NotImplementedError）")
        except AssertionError as e:
            ok = False
            print(f"  ❌ {desc}：{e}")
        except Exception as e:
            ok = False
            print(f"  ❌ {desc}：{type(e).__name__}: {e}")
    print(f"\n🎉 {title}全部通过，进入下一步。" if ok else "\n改好后，先重新运行上面的代码单元，再运行这个检查。")

def _uses(objs, *names):
    """在函数源码里找禁用的写法（忽略注释和文档字符串）。"""
    src = ""
    for o in objs:
        try:
            src += inspect.getsource(o)
        except (OSError, TypeError):
            pass
    for q in ('"' * 3, "'" * 3):
        src = re.sub(re.escape(q) + r"[\s\S]*?" + re.escape(q), "", src)
    src = re.sub(r"#.*", "", src)
    return [n for n in names if n in src]

def _same(a, b, atol, what):
    assert a.shape == b.shape, f"{what}的形状不对：应为 {tuple(b.shape)}，得到 {tuple(a.shape)}"
    err = (a - b).abs().max().item()
    assert err <= atol, f"{what}不一致，最大误差 {err:.2e}"

def check_linear(ManualLinear):
    def param():
        lin = ManualLinear(32, 48)
        assert isinstance(lin.weight, nn.Parameter), "self.weight 必须是 nn.Parameter：先乘 0.02，再包进 nn.Parameter"
        assert tuple(lin.weight.shape) == (48, 32), f"weight 的形状应为 [out, in] = (48, 32)，得到 {tuple(lin.weight.shape)}"
        s = lin.weight.std().item()
        assert 0.015 < s < 0.025, f"初始化的标准差应约为 0.02，得到 {s:.4f}"
    def same_as_pytorch():
        torch.manual_seed(0)
        lin, ref = ManualLinear(32, 48), nn.Linear(32, 48, bias=False)
        ref.weight.data.copy_(lin.weight.data)
        x1 = torch.randn(4, 10, 32, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        g = torch.randn(4, 10, 48)
        out, out_ref = lin(x1), ref(x2)
        _same(out, out_ref, 1e-6, "前向输出")
        out.backward(g); out_ref.backward(g)
        _same(x1.grad, x2.grad, 1e-6, "对输入的梯度")
        _same(lin.weight.grad, ref.weight.grad, 1e-5, "对 weight 的梯度")
    def rule():
        bad = _uses([ManualLinear.__init__, ManualLinear.forward], "nn.Linear", "F.linear")
        assert not bad, f"规则：不能用 {bad}"
    _report("ManualLinear", [("weight 是 Parameter，形状 [out, in]，初始化约 0.02", param),
                             ("前向和梯度都与 nn.Linear(bias=False) 一致", same_as_pytorch),
                             ("没有用现成的 Linear", rule)])

def check_rmsnorm(RMSNorm):
    def param():
        n = RMSNorm(64)
        assert isinstance(n.weight, nn.Parameter), "self.weight 必须是 nn.Parameter"
        assert tuple(n.weight.shape) == (64,), f"weight 的形状应为 (64,)，得到 {tuple(n.weight.shape)}"
        assert torch.equal(n.weight.data, torch.ones(64)), "weight 应该初始化为全 1"
    def whiteboard():
        n = RMSNorm(2)
        got = n(torch.tensor([1.0, 7.0]))
        assert torch.allclose(got, torch.tensor([0.2, 1.4]), atol=1e-5), \
            f"[1, 7] 应得 [0.2, 1.4]，得到 {[round(v, 4) for v in got.tolist()]}：是不是用了 sum 而不是 mean？"
        assert torch.allclose(n(torch.tensor([10.0, 70.0])), torch.tensor([0.2, 1.4]), atol=1e-5), "[10, 70] 也应得 [0.2, 1.4]"
    def same_as_pytorch():
        torch.manual_seed(0)
        n, ref = RMSNorm(64, eps=1e-6), nn.RMSNorm(64, eps=1e-6)
        with torch.no_grad():
            n.weight.copy_(torch.randn(64)); ref.weight.copy_(n.weight)
        x1 = (torch.randn(4, 10, 64) * 3 + 1).requires_grad_(True)
        x2 = x1.detach().clone().requires_grad_(True)
        g = torch.randn(4, 10, 64)
        out, out_ref = n(x1), ref(x2)
        _same(out, out_ref, 1e-5, "前向输出")
        out.backward(g); out_ref.backward(g)
        _same(x1.grad, x2.grad, 1e-5, "对输入的梯度")
        _same(n.weight.grad, ref.weight.grad, 1e-4, "对 weight 的梯度")
    def fp16():
        big = torch.full((2, 64), 300.0, dtype=torch.float16)
        out = RMSNorm(64)(big)
        assert out.dtype == torch.float16, f"输出的 dtype 应该和输入一样（float16），得到 {out.dtype}：最后要 .to(x.dtype)"
        o = out.float()
        assert torch.isfinite(o).all() and o.abs().max() > 0, \
            "fp16 的 300 溢出了：300² = 90000 超过了 fp16 的上限 65504，要先 .float() 再求平方"
        assert torch.allclose(o, torch.ones(2, 64), atol=1e-3), "fp16 输入的结果应为全 1：先让上面几项通过"
    def rule():
        bad = _uses([RMSNorm.__init__, RMSNorm.forward], "nn.RMSNorm", "F.rms_norm", "nn.LayerNorm", "F.layer_norm")
        assert not bad, f"规则：不能用 {bad}"
    _report("RMSNorm", [("weight 是全 1 的 Parameter", param), ("白板上的 [1, 7] 和 [10, 70]", whiteboard),
                        ("前向和两种梯度都与 nn.RMSNorm 一致", same_as_pytorch), ("fp16 输入不溢出", fp16),
                        ("没有用现成的归一化层", rule)])

def check_swiglu(silu, SwiGLU, ManualLinear):
    def silu_ok():
        x = torch.linspace(-8, 8, 101)
        _same(silu(x), F.silu(x), 1e-6, "silu 的结果")
        got = silu(torch.tensor([-2.0, 0.0, 2.0]))
        assert torch.allclose(got, torch.tensor([-0.2384, 0.0, 1.7616]), atol=1e-4), \
            f"白板上的三个值应为 [-0.24, 0, 1.76]，得到 {[round(v, 3) for v in got.tolist()]}"
    def layers():
        mlp = SwiGLU(64, 176)
        for name, shape in [("gate_proj", (176, 64)), ("up_proj", (176, 64)), ("down_proj", (64, 176))]:
            layer = getattr(mlp, name, None)
            assert isinstance(layer, ManualLinear), f"self.{name} 应该是一个 ManualLinear（名字要一字不差）"
            assert tuple(layer.weight.shape) == shape, f"{name}.weight 的形状应为 {shape}，得到 {tuple(layer.weight.shape)}"
        n = sum(p.numel() for p in mlp.parameters())
        assert n == 3 * 64 * 176, f"参数量应为 3 × D × H = {3 * 64 * 176:,}，得到 {n:,}"
    def forward():
        torch.manual_seed(0)
        mlp = SwiGLU(64, 176)
        x = torch.randn(2, 7, 64)
        Wg, Wu, Wd = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
        _same(mlp(x), (F.silu(x @ Wg.T) * (x @ Wu.T)) @ Wd.T, 1e-6, "前向输出（顺序是 down( silu(gate(x)) * up(x) )）")
    def rule():
        bad = _uses([silu, SwiGLU.__init__, SwiGLU.forward], "F.silu", "nn.SiLU", "nn.Linear", "F.linear")
        assert not bad, f"规则：不能用 {bad}"
    _report("SwiGLU", [("silu 与 F.silu 一致", silu_ok), ("三个线性层的名字、形状、参数量", layers),
                       ("前向与参考实现一致", forward), ("没有用现成的 SiLU 或 Linear", rule)])

def check_model(MLPBlock, MinimalLM):
    def residual():
        torch.manual_seed(0)
        blk = MLPBlock(64, 176)
        x = torch.randn(1, 6, 64)
        y = blk(x)
        assert y.shape == x.shape, f"block 的输出形状应和输入一样，得到 {tuple(y.shape)}"
        assert not torch.allclose(y, x), "block 的输出等于输入：MLP 的增量没加上去"
        with torch.no_grad():
            blk.mlp.down_proj.weight.zero_()
        assert torch.allclose(blk(x), x, atol=1e-6), \
            "MLP 输出为 0 时，block 应该原样输出 x：加回去的应该是原来的 x，不是归一化以后的 x"
    def positionwise():
        torch.manual_seed(1)
        blk = MLPBlock(64, 176)
        x = torch.randn(1, 6, 64)
        x2 = x.clone(); x2[0, 3] += 1.0
        diff = (blk(x2) - blk(x)).abs().amax(dim=-1)[0]
        assert diff[3] > 0 and torch.all(diff[[0, 1, 2, 4, 5]] == 0), "改了第 3 位，其他位置的输出也变了：MLP 应该逐位置计算"
    def params():
        n = sum(p.numel() for p in MinimalLM(65, 64, n_layers=2).parameters())
        expect = 65 * 64 + 2 * (3 * 64 * 176 + 64) + 64
        assert n == expect, f"2 层、共享权重时参数量应为 {expect:,}，得到 {n:,}"
    def norm_f():
        m = MinimalLM(65, 64, n_layers=1)
        with torch.no_grad():
            m.norm_f.weight.zero_()
        assert torch.all(m(torch.randint(0, 65, (2, 9))) == 0), "forward 里要在投影之前过一次 self.norm_f"
    def blocks():
        class PlusOne(nn.Module):
            def forward(self, x):
                return x + 1.0
        m = MinimalLM(65, 64, n_layers=0)
        m.blocks.append(PlusOne())
        idx = torch.randint(0, 65, (1, 5))
        expect = m.norm_f(m.embed(idx) + 1.0) @ m.embed.weight.T
        _same(m(idx), expect, 1e-5, "forward 的输出（要依次经过 blocks，再过 norm_f）")
    def head_and_generate():
        m = MinimalLM(65, 64, n_layers=1, tie_weights=False)
        with torch.no_grad():
            m.lm_head_weight.zero_()
        idx = torch.randint(0, 65, (2, 3))
        assert torch.all(m(idx) == 0), "不共享时应该用 self.lm_head_weight 做输出投影"
        out = MinimalLM(65, 64, n_layers=1).generate(idx, max_new_tokens=4)
        assert tuple(out.shape) == (2, 7) and torch.equal(out[:, :3], idx), "generate 的输出不对"
    _report("MLPBlock 和 MinimalLM", [("残差：MLP 输出为 0 时原样通过", residual), ("逐位置：改一个位置不影响其他位置", positionwise),
                                      ("参数量", params), ("用了 norm_f", norm_f), ("经过 blocks", blocks),
                                      ("不共享时用 lm_head_weight；generate 能跑", head_and_generate)])

print("检查工具已就绪。")
'''

WARMUP = '''
# ① 手算 RMSNorm：[1, 7] 和 [10, 70]
for v in ([1.0, 7.0], [10.0, 70.0]):
    x = torch.tensor(v)
    rms = x.pow(2).mean().sqrt()
    print(f"x = {v}   RMS = {rms.item():g}   x / RMS = {[round(t, 3) for t in (x / rms).tolist()]}")

# ② SiLU 的三个值
z = torch.tensor([-2.0, 0.0, 2.0])
print("\\nSiLU(-2, 0, 2) =", [round(t, 3) for t in (z * torch.sigmoid(z)).tolist()])

# ③ SwiGLU 大约是二次的：输入放大 10 倍，输出放大约 100 倍
#    （热身先借用 F.silu 看现象，第 4 步你会自己写）
torch.manual_seed(0)
D, H = 64, 176
Wg, Wu, Wd = torch.randn(H, D) * 0.02, torch.randn(H, D) * 0.02, torch.randn(D, H) * 0.02
x = torch.randn(1000, D)
print()
for s in [0.01, 0.1, 1, 10, 100]:
    xs = x * s
    out = (F.silu(xs @ Wg.T) * (xs @ Wu.T)) @ Wd.T
    print(f"输入 RMS {s:>6}  →  输出 RMS {out.pow(2).mean().sqrt().item():.1e}")
'''

COMMON = '''
text = open(DATA, encoding="utf-8").read()
tok = CharTokenizer(text)
V = tok.vocab_size
data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

def get_batch(split, B=32, T=64):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    return torch.stack([d[i:i + T] for i in ix]), torch.stack([d[i + 1:i + T + 1] for i in ix])

def lm_loss(model, x, y):
    return F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))

@torch.no_grad()
def val_loss(model, iters=50):
    """验证集 loss：固定取同样的 50 个 batch 求平均，可以直接和 Bigram 天花板比。"""
    state = torch.get_rng_state()  # 不打乱训练用的随机数
    torch.manual_seed(1)
    loss = sum(lm_loss(model, *get_batch("val")).item() for _ in range(iters)) / iters
    torch.set_rng_state(state)
    return loss

def pad(s, width, right=False):
    """按显示宽度补空格（一个汉字占两格），表格才能对齐。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return " " * (width - w) + s if right else s + " " * (width - w)

def train(models, steps=2000, lr=1e-2, log_every=500):
    """用同样的 batch 同时训练几个模型，方便对比。每 log_every 步打印一次验证集 loss。"""
    opts = {k: torch.optim.AdamW(m.parameters(), lr=lr) for k, m in models.items()}
    torch.manual_seed(0)
    if log_every:
        print("   验证集 loss（训练了多少步之后）")
        print(f"{'step':>6}  " + "  ".join(pad(k, 12, right=True) for k in models))
    for step in range(steps + 1):
        if log_every and step % log_every == 0:
            print(f"{step:>6}  " + "  ".join(f"{val_loss(m):>12.3f}" for m in models.values()))
        if step == steps:
            break
        x, y = get_batch("train")
        for k, m in models.items():
            loss = lm_loss(m, x, y)
            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            opts[k].step()

@torch.no_grad()
def top_next(model, ch, k=5):
    p = stable_softmax(model(torch.tensor([tok.encode(ch)]))[0, -1])
    top = torch.topk(p, k)
    return "  ".join(f"{tok.decode([i])!r}:{v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))
'''

TRAIN = COMMON + '''
# ---- Bigram 的天花板：直接数数 ----
counts = torch.zeros(V, V)
counts.index_put_((train_data[:-1], train_data[1:]), torch.ones(n - 1), accumulate=True)
P = (counts + 1) / (counts + 1).sum(dim=1, keepdim=True)
floor = -torch.log(P[val_data[:-1], val_data[1:]]).mean().item()
print(f"Bigram 天花板（直接数数）：val loss = {floor:.3f}\\n")

# ---- 主实验 ----
torch.manual_seed(0); d1_tied = Day1LM(V, 64, tie_weights=True)
torch.manual_seed(0); d2_tied = MinimalLM(V, 64, n_layers=1, tie_weights=True)
torch.manual_seed(0); d2_untied = MinimalLM(V, 64, n_layers=1, tie_weights=False)
models = {"Day1 共享": d1_tied, "Day2 共享": d2_tied, "Day2 不共享": d2_untied}
for k, m in models.items():
    print(f"  {k}：参数 {sum(p.numel() for p in m.parameters()):,}，训练前 val loss = {val_loss(m):.3f}")
print()
t0 = time.time()
train(models)
print(f"\\n用时 {time.time() - t0:.0f} 秒。最终 val loss：" + "，".join(f"{k} {val_loss(m):.3f}" for k, m in models.items()))
print(f"（Bigram 天花板 {floor:.3f}）")
print("\\n'h' 后面最可能跟什么：")
print("  Day1 共享：", top_next(d1_tied, "h"))
print("  Day2 共享：", top_next(d2_tied, "h"))

# 这个 block 做了什么：同一个位置，MLP 的增量加上去之前和之后，分别用 norm_f + LM Head 读一次
print("\\n这个 block 做了什么（Day2 共享）：")
with torch.no_grad():
    for ch in ["q", "h"]:
        x0 = d2_tied.embed(torch.tensor([tok.encode(ch)]))   # 残差流的初稿：只有 Embedding
        x1 = d2_tied.blocks[0](x0)                           # 你写的 MLPBlock：x0 + MLP(RMSNorm(x0))
        for when, x in [("加之前", x0), ("加之后", x1)]:
            p = stable_softmax((d2_tied.norm_f(x) @ d2_tied.embed.weight.T)[0, -1])
            top = torch.topk(p, 3)
            print(f"  {ch!r} {when}：" + "  ".join(f"{tok.decode([i])!r}:{v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))
'''

DEEP = '''
class Variant(nn.Module):
    """把你写的 MLPBlock 改成对照组：可以去掉残差，也可以去掉 RMSNorm。"""
    def __init__(self, blk, residual, norm):
        super().__init__()
        self.blk, self.residual, self.use_norm = blk, residual, norm
    def forward(self, x):
        h = self.blk.mlp(self.blk.norm(x) if self.use_norm else x)
        return x + h if self.residual else h

VARIANTS = {"标准": (True, True), "去掉残差": (False, True), "去掉 RMSNorm": (True, False), "两个都去掉": (False, False)}
L = 8   # ← 可以改成 4 或 16 试试

def deep_model(variant, seed=0):
    torch.manual_seed(seed)
    model = MinimalLM(V, 64, n_layers=L, tie_weights=True)
    if variant != "标准":   # 标准的就用你写的 MLPBlock
        model.blocks = nn.ModuleList([Variant(b, *VARIANTS[variant]) for b in model.blocks])
    return model

print(f"(a) 训练前，叠 {L} 层：信号能不能传到最后一层？梯度能不能传回第一层？")
print("   " + pad("做法", 14) + pad(f"第 {L} 层 RMS", 14, True) + pad("第 1 层梯度", 14, True) + pad(f"第 {L} 层梯度", 14, True))
torch.manual_seed(0)
x, y = get_batch("train")
for name in VARIANTS:
    model = deep_model(name)
    h = model.embed(x)
    for blk in model.blocks:
        h = blk(h)
    model.zero_grad()
    lm_loss(model, x, y).backward()
    g = [(b.blk if isinstance(b, Variant) else b).mlp.gate_proj.weight.grad.norm().item() for b in (model.blocks[0], model.blocks[-1])]
    print("   " + pad(name, 14) + f"{h.pow(2).mean().sqrt().item():>14.1e}{g[0]:>14.1e}{g[1]:>14.1e}")

print("\\n(b) 训练 500 步：")
train({k: deep_model(k) for k in ["标准", "去掉残差"]}, steps=500, log_every=250)

print("\\n(c) 各换 10 个随机种子，训练 40 步，数一数 loss 变成 NaN 的次数：")
for name in ["标准", "去掉 RMSNorm"]:
    marks = ""
    for seed in range(10):
        model = deep_model(name, seed)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        torch.manual_seed(seed)
        ok = True
        for _ in range(40):
            loss = lm_loss(model, *get_batch("train"))
            if not math.isfinite(loss.item()):
                ok = False
                break
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        marks += "🟢" if ok else "🔴"
    print(f"   {pad(name, 14)}{marks}   炸了 {marks.count('🔴')} 次")
'''

THINK = '''
# 先猜：只有 norm_f、一个 block 都没有的共享权重模型，loss 是接近 3.06、接近 2.49，还是在中间？再运行（约 5 秒）。
torch.manual_seed(0)
only_norm = MinimalLM(V, 64, n_layers=0, tie_weights=True)
train({"只有 norm_f": only_norm}, log_every=0)
print(f"只有 norm_f：val loss = {val_loss(only_norm):.3f}")
print(f"对照：Day1 共享 {val_loss(d1_tied):.3f}，Day2 共享（1 个 block）{val_loss(d2_tied):.3f}")
print("'h' 后面：", top_next(only_norm, "h"))
'''

SOLUTION_CELL = ('#@title 参考答案（先自己写！） { display-mode: "form" }\n'
                 'show_solution = False   # 改成 True 再运行这个单元\n\n'
                 f"SOLUTION = r'''\n{d2}\n'''\n\n"
                 'print(SOLUTION if show_solution else "把 show_solution 改成 True 再运行，就能看到参考答案。")')


def build(filled: bool):
    t = (lambda k, s: SOL[k]) if filled else (lambda k, s: s)
    cells = [
        md('''
# Codelab · Day 2：残差流与逐位置的 MLP

这是 Day 2 教程（`docs/day2.html`）的动手部分。白板讲解（10 分钟）先按教程讲完，再从这里开始。

**做法：** 和 Day 1 一样，每一步先读说明，把 TODO 填完，再运行下面的检查单元。全部 ✅ 再进入下一步。

**你将构建：** Transformer 里的第一个真正的 block：RMSNorm → SwiGLU → 残差相加，插进 Day 1 的 `blocks`。

**你将看到：**
- 共享权重的模型从 Day 1 的 3.06 降到 2.49；但谁也越不过 Bigram 的天花板 2.48
- 叠 8 层时，去掉残差或者去掉 RMSNorm 会发生什么

| 步 | 内容 | 时间 |
|---|---|---|
| 0 | 准备环境 | 1 分钟 |
| 1 | 热身：手算 RMSNorm，看 SwiGLU 的二次放大 | 2 分钟 |
| 2 | TODO 1：ManualLinear | 3 分钟 |
| 3 | TODO 2：RMSNorm | 7 分钟 |
| 4 | TODO 3：SiLU 和 SwiGLU | 6 分钟 |
| 5 | TODO 4：MLPBlock 和 MinimalLM | 7 分钟 |
| 6 | 训练：天花板和主实验 | 3 分钟 |
| 7 | 深度实验：拆掉残差、拆掉 RMSNorm | 3 分钟 |
| 8 | 收尾和思考题 | 2 分钟 |

**规则：** 不能用 `nn.Linear` / `F.linear`、`nn.RMSNorm` / `F.rms_norm` / `nn.LayerNorm`、`F.silu` / `nn.SiLU`。只用 `nn.Parameter`、`@`、`pow`、`mean`、`torch.rsqrt`、`torch.sigmoid`、`.float()`、`.to()`。检查单元会核对这一点。
'''),
        md('''
## 全景：今天写的是哪一部分

一个完整的现代 Transformer（Llama、OLMo 2 都是这个结构）：

```
 idx  [B, T]
  │
 Embedding                                  ← Day 1：每个字符查出一个向量，写进残差流
  │
  │  x  [B, T, D]   残差流
  │
  ├──► RMSNorm ──► Attention ──┐            ← 注意力子层：在位置之间搬运信息（Day 3–5）
  │                            │
  + ◄──────────────────────────┘
  │
  ├──► RMSNorm ──► SwiGLU ─────┐            ← MLP 子层：在每个位置内部加工（今天）
  │                            │
  + ◄──────────────────────────┘            ← +：把子层算出的增量加回残差流（今天）
  │
  │    上面两个子层合起来是 1 个 block，叠 N 层（OLMo 2 7B：N = 32）
  │
 RMSNorm（norm_f）                          ← 今天
  │
 LM Head → logits  [B, T, V]                ← Day 1
```

| 零件 | 在网络里干什么 | 打个比方 |
|---|---|---|
| 残差流 | 贯穿所有层的主干道，每个子层的结果都加到它上面 | 所有人共用的一块黑板 |
| RMSNorm | 每个子层动手之前，先把读到的向量调到统一大小（RMS = 1） | 调音量 |
| 注意力（Day 3） | 让每个位置去看前面的位置，把需要的信息搬过来 | 开会，互相交流 |
| SwiGLU（MLP） | 每个位置各自加工手上的信息，算出要写回黑板的内容 | 散会以后各自消化 |

**今天只写后半个 block**，没有注意力，每个位置只看得到自己：

| | 位置 0 | 位置 1 | 位置 2 |
|---|---|---|---|
| 输入 | c | a | t |
| 今天（只有 MLP）：看得到 | c | a | t |
| Day 3 起（先注意力，再 MLP）：看得到 | c | c a | c a t |

第 6 步训练完，会直接看到 MLP 在一个位置上做了什么：把"我是 q"改写成"下一个是 u"。
'''),
        md('''
## 第 0 步：准备环境 ⏱ 1 分钟

- **本地：** `cd mini-transformer && git pull`，然后 `.venv/bin/jupyter lab day2_codelab.ipynb`。建议先复制一份 `day2_boxuan.ipynb` 在副本里做，`git pull` 时不会冲突。
- **Google Colab：** "文件 → 上传笔记本"，上传这个文件。语料会自动下载。

依次运行下面三个单元：环境、Day 1 的部件、检查工具。后两个在 Colab 里代码默认折叠。
'''),
        code(SETUP),
        code(DAY1, cellView="form"),
        code(CHECKS, cellView="form"),
        md('''
## 第 1 步：热身 ⏱ 2 分钟

用代码把白板上的三件事过一遍：
1. RMSNorm 手算：[1, 7] 和 [10, 70] 归一化以后一样，都是 [0.2, 1.4]。
2. SiLU 在 −2、0、2 的值：−0.24、0、1.76。
3. SwiGLU 大约是输入的二次函数：输入每大 10 倍，输出大约大 100 倍。这就是 MLP 前面必须有归一化的原因。
'''),
        code(WARMUP),
        md('''
## 第 2 步：ManualLinear ⏱ 3 分钟

**TODO 1：**
- `__init__`：`self.weight` 形状 `[out_features, in_features]`，标准正态分布乘 0.02，再包成 `nn.Parameter`。
- `forward`：`x @ self.weight.T`。

**为什么形状是 `[out, in]`：** 和 `nn.Linear`、Hugging Face 的权重文件一致。加餐时可以直接装载 OLMo 2 的权重。

**为什么没有偏置：** Llama、OLMo 2 这一代模型去掉了线性层的偏置，省参数，效果没有变差。
'''),
        code(t("todo1", TODO_LINEAR), codelab="todo1"),
        code("check_linear(ManualLinear)"),
        md('''
## 第 3 步：RMSNorm ⏱ 7 分钟

**TODO 2：**
- `__init__`：`self.weight = nn.Parameter(torch.ones(d_model))`。
- `forward` 四步：
  1. `x32 = x.float()`
  2. `x32.pow(2).mean(dim=-1, keepdim=True)`，加 `self.eps`，用 `torch.rsqrt` 求 1/√
  3. `x32` 乘以这个系数，再乘 `self.weight`
  4. `.to(x.dtype)` 转回输入的类型

**三个坑：**
- 用 `sum` 代替 `mean`：结果整体小 √D 倍。
- 忘了 `keepdim=True`：`[B, T]` 和 `[B, T, D]` 广播不上。
- 跳过 `.float()`：平时看不出来，但 fp16 里 300² = 90000 已经超过上限 65,504，会变成 inf，输出变成全 0。检查会专门喂一个 fp16 的 300。
'''),
        code(t("todo2", TODO_RMSNORM), codelab="todo2"),
        code("check_rmsnorm(RMSNorm)"),
        md('''
## 第 4 步：SiLU 和 SwiGLU ⏱ 6 分钟

**SwiGLU 和 MLP 的关系：** MLP（Multi-Layer Perceptron，多层感知机）是 block 里那个子层的名字，也叫 FFN（Feed-Forward Network，前馈网络：信号只往前走，没有回路），套路是"线性层 → 非线性 → 线性层"。GPT-2 写成 W₂ · GELU(W₁ x)，两个矩阵；Llama、OLMo 2 换成 SwiGLU，三个矩阵。今天的 `MLPBlock` 里，`self.mlp` 说的是岗位，`SwiGLU` 说的是具体写法。

**什么是门控：** 像水龙头上的阀门。一路信号是"内容"，另一路是"门"，输出 = 内容 ⊙ 门。阀门开多大是由输入本身算出来的，同一个通道遇到这个输入就放行，遇到那个输入就挡住。

| 写法 | 谁决定开多大 | 谁是内容 |
|---|---|---|
| ReLU：z × [z > 0] | z 自己（只有开、关两档） | z |
| SiLU：z × σ(z) | z 自己（可以半开） | z |
| SwiGLU：up(x) ⊙ SiLU(gate(x)) | 另一路投影 gate | 另一路投影 up |

普通激活函数是"自己给自己开门"。SwiGLU 把这两件事拆给两路：gate 决定开多大，up 提供内容。把 up 换成常数 1，就退回普通 MLP。

**例子：门控能表达"并且"。** "Michael Jordan plays the sport of ___"：名是 Michael，**并且**姓是 Jordan，才往残差流里写"篮球"。x = [名是 Michael, 姓是 Jordan, 和篮球有关]，gate 只看第 1 维，up 只看第 2 维：

| 输入 | SiLU(gate) | up | 相乘 |
|---|---|---|---|
| Michael Jordan [1, 1, 0] | 3.93 | 1 | **3.93** |
| Michael Phelps [1, 0, 0] | 3.93 | 0 | **0** |
| Jordan（约旦）[0, 1, 0] | 0 | 1 | **0** |

写完 TODO 3，检查下面还有一个单元，用你写的 SwiGLU 把这个例子跑一遍。

**形状：** x `[B, T, D]` → `gate_proj`、`up_proj` 各得到 `[B, T, H]` → SiLU、相乘后仍是 `[B, T, H]` → `down_proj` 回到 `[B, T, D]`。

| 字母 | 含义 | 今天的值 |
|---|---|---|
| B | batch：一次喂几段文字（Day 1 讲过） | 32 |
| T | 每段有几个字符（Day 1 讲过） | 64 |
| D | 每个位置的向量有几维，也就是残差流的宽度（Day 1 讲过） | 64 |
| **H** | **SwiGLU 中间层的宽度，代码里叫 `hidden_dim`（今天新出现）** | **176** |

- 每个位置先从 D 维拉宽到 H 维加工，再压回 D 维，才能加回残差流。
- 中间层每一维是一个通道：`gate_proj` 的一行、`up_proj` 的一行、`down_proj` 的一列。上面的例子只有 1 个通道。

**TODO 3：**
- `silu`：一行，`x * torch.sigmoid(x)`。
- `SwiGLU.__init__`：三个 `ManualLinear`，名字必须是 `gate_proj`（D → H）、`up_proj`（D → H）、`down_proj`（H → D），和 Hugging Face 一致。
- `SwiGLU.forward`：`self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))`。

**常见错误：** SiLU 套在 up 那一路上，或者两路都套了。形状都对，结果却不对。

**H 为什么是 8D/3：** 三个矩阵的参数量 3DH 等于传统两层 MLP（H = 4D）的 8D²。D = 64 时 H = 176（向上取到 16 的倍数）；D = 4096 时 H = 11,008，正是 Llama 2 7B 和 OLMo 2 7B 的宽度。
'''),
        code(t("todo3", TODO_SWIGLU), codelab="todo3"),
        code("check_swiglu(silu, SwiGLU, ManualLinear)"),
        code('''# 用你写的 SwiGLU 跑一遍 Michael Jordan 例子
# x 的三维 = [名是 Michael, 姓是 Jordan, 和篮球有关]；中间层只有 1 个通道
mj = SwiGLU(d_model=3, hidden_dim=1)
with torch.no_grad():
    mj.gate_proj.weight.copy_(torch.tensor([[4.0, 0, 0]]))       # 门：只看"名是不是 Michael"
    mj.up_proj.weight.copy_(torch.tensor([[0.0, 1, 0]]))         # 内容：只看"姓是不是 Jordan"
    mj.down_proj.weight.copy_(torch.tensor([[0.0], [0], [1]]))   # 写回"篮球"那一维
    for name, v in [("Michael Jordan", [1.0, 1, 0]), ("Michael Phelps", [1.0, 0, 0]), ("Jordan（约旦）", [0.0, 1, 0])]:
        print(f"{name}：往'篮球'那一维写入 {mj(torch.tensor([v]))[0, 2].item():.2f}")
# 试试看：把 up_proj 换成"恒等于 1"，Michael Phelps 会得到多少？'''),
        md('''
## 第 5 步：MLPBlock 和 MinimalLM ⏱ 7 分钟

**TODO 4：**
- `MLPBlock.forward`：一行，`return x + self.mlp(self.norm(x))`。
- `MinimalLM.forward`：和 Day 1 一样（embed → blocks → 投影），只在投影之前多一步 `x = self.norm_f(x)`。`generate` 直接继承 Day 1 的。

**常见错误：** 写成两行：

```python
x = self.norm(x)
return x + self.mlp(x)
```

加回去的是归一化**以后**的 x，残差流每过一层就被归一化一次。检查会把 MLP 的输出置零，看 block 是不是原样输出原来的 x。

**为什么要 `norm_f`：** Pre-Norm 只归一化每个 MLP 的输入，残差流本身从来不被归一化，所以出口前要补一次。
'''),
        code(t("todo4", TODO_MODEL), codelab="todo4"),
        code("check_model(MLPBlock, MinimalLM)"),
        md('''
## 第 6 步：训练 ⏱ 3 分钟

直接运行，CPU 上约 20 秒。先算 Bigram 的天花板：数一数训练集里每一对"a 后面接 b"出现了多少次，换成概率，到验证集上算 loss。这是只看当前字符时能做到的最好成绩。

然后用同样的 batch 训练三个模型：Day 1 的共享权重模型、加了 1 个 MLPBlock 的共享和不共享模型。每 500 步在验证集上估一次 loss，可以直接和天花板比。

> **停一下，先猜：** 共享权重的模型能从 Day 1 的 3.06 降到多少？能不能降到天花板 2.48 以下？先写下来，再运行。

换一台机器跑，loss 的第三位小数可能和教程里不一样，这不说明代码写错了。
'''),
        code(TRAIN),
        md('''
**看四件事：**

1. **共享权重的模型从约 3.06 降到约 2.49。** 中间多了一个 block，最后一位的向量不再等于输入向量，Day 1 说的"左右对称"被打破了。
2. **'h' 后面终于是 'e' 了**，不再把 'h' 自己排在前面。
3. **这个 block 做了什么。** 最后一段把同一个位置的残差流读了两次：
   - 加之前，残差流里只有 Embedding 写的初稿，读出来是"我自己"：'q' 读出 'q'，'h' 读出 'h'。
   - MLP 算出一个增量加上去以后，'q' 读出 'u'（约 99%），'h' 读出 'e'、'a'、'i'。MLP 把"当前是什么字"翻译成了"下一个字可能是什么"。
   - 这种在中间直接用 LM Head 读残差流的方法叫 logit lens，Day 7 还会用到。
4. **但三个模型都过不了天花板（约 2.48）。** 表里是验证集 loss，Day 2 的两个模型最低到约 2.49，始终没有低于 2.48。MLP 是逐位置的，第 t 位仍然只看得到第 t 个字符。要越过它，必须看到前文，这是 Day 3 注意力的工作。
'''),
        md('''
## 第 7 步：深度实验 ⏱ 3 分钟

叠 8 层，比较四种做法：标准（残差 + RMSNorm）、去掉残差、去掉 RMSNorm、两个都去掉。约 25 秒。

- **(a)** 训练前，看信号能不能传到第 8 层、梯度能不能传回第 1 层。
- **(b)** 标准和去掉残差的各训练 500 步。
- **(c)** 去掉 RMSNorm 的，换 10 个随机种子各训练 40 步，数一数有几次变成 NaN。

> **停一下，先猜：** 去掉残差和去掉 RMSNorm，哪个更糟？先写下来，再运行。

(c) 里炸的次数对机器很敏感，换一台机器可能差一两次。
'''),
        code(DEEP),
        md('''
**怎么读：**

- **标准：** 信号原样传到底，每层的梯度都在 0.1 左右，很均匀。训练正常。
- **去掉残差：** 第 1 层的梯度是第 8 层的 10 倍，各层步调不一致，loss 卡在 3.3 左右，比 Day 1 的 Bigram 还差。
- **去掉 RMSNorm：** MLP 的输入只有 0.02，平方以后更小，梯度只有约 0.00004，一开始几乎学不动；一旦学大了，二次放大又会失控。10 次里大约有 4 次在前 10 步就变成 NaN。
- **两个都去掉：** 每过一层，信号大约被平方一次再缩小，到第 3 层就变成 0，梯度全是 0，一步也学不动。

这就是为什么从 GPT-2 到 Llama、OLMo 2，每一层都是"残差 + 归一化"。Day 6 叠多层完整的 block，靠的就是这套结构。
'''),
        md('''
## 第 8 步：收尾 ⏱ 2 分钟

**今天 loss 为什么不降？** MLP 再深再宽，也只是在每个位置上把当前字符"想"得更透。它不知道前面是什么字，所以越不过 Bigram 的天花板。

**那今天的东西有什么用？**
- MLP 是大模型的主体。OLMo 2 7B 的 32 层 MLP 共约 43 亿参数，占全部 73 亿的六成左右。
- 残差和归一化让深度成为可能，第 7 步已经看到了。

### 思考题（课后）

一个 block 都不加，只在 LM Head 前面加一个 `norm_f`，共享权重的模型 loss 能到多少？比 3.06 好还是比 2.49 好？先猜，再运行。

提示："a 后面接 b" 的得分变成 Σᵢ gᵢ · e_a,i · e_b,i / RMS(e_a)，而 gᵢ 可以是负数。
'''),
        code(THINK),
        md('''
**参考结果：** 约 2.71，介于两者之间。

- gᵢ 可以是负数，"a 后面接 a" 的得分 Σᵢ gᵢ · e_a,i² 不再一定最大，"hh" 的问题解决了。
- 但 Σᵢ gᵢ · e_a,i · e_b,i 对 a、b 仍然对称，只差一个只和 a 有关的缩放。"h 后面接 e" 和 "e 后面接 h" 还是绑在一起，所以到不了 2.49。
- 看 'h' 后面排第一的是 't'："th" 非常常见，对称的打分让 "ht" 也跟着变高。
'''),
        md('''
## 完成 🎉

你写出了 Transformer block 的一半：RMSNorm、SwiGLU、残差。明天 Day 3 写另一半，因果自注意力，第一次让模型看到前文，loss 终于能越过 2.48。

同样的内容也有 `.py` 版本：`day2_skeleton.py`、`test_day2.py`、`train_day2.py`。
'''),
        code(SOLUTION_CELL, cellView="form"),
    ]
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    for i, c in enumerate(nb.cells):   # 固定 id，重建时 diff 只显示真正改了的内容
        c.id = f"{DAY}-{i:02d}"
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["colab"] = {"provenance": [], "toc_visible": True}
    return nb


nbf.write(build(False), out_learner)
print("wrote", out_learner)
if out_filled:
    nbf.write(build(True), out_filled)
    print("wrote", out_filled)
