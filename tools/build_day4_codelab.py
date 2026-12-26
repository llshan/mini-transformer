"""生成 day4_codelab.ipynb（学生版）；加 --filled 再生成一份填好参考答案的，用来从头跑一遍做验证。

用法（在仓库根目录）：
    python tools/build_day4_codelab.py
    python tools/build_day4_codelab.py --filled /tmp/day4_filled.ipynb
"""
import argparse
import re
from pathlib import Path

import nbformat as nbf

DAY = "day4"
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--filled", metavar="PATH", help="另外生成一份填好参考答案的 notebook，用来从头跑一遍做验证")
_args = _ap.parse_args()
repo = str(Path(__file__).resolve().parent.parent)
out_learner, out_filled = f"{repo}/{DAY}_codelab.ipynb", _args.filled


def body_of(path):
    src = open(path, encoding="utf-8").read()
    src = src.split("\n", 1)[1]  # 去掉第一行的模块说明
    src = re.sub(r"^(import|from) .*\n", "", src, flags=re.M)
    return src.strip()


d1 = body_of(f"{repo}/solutions/day1_solution.py")
d2 = body_of(f"{repo}/solutions/day2_solution.py")
d3 = body_of(f"{repo}/solutions/day3_solution.py")
# Day 3 的 MinimalLM 按名字找 Block；今天会定义新的 Block，所以 Day 3 的那个改名，Day3LM 才不会用错
d3 = re.sub(r"\bBlock\b", "Day3Block", d3)
d4 = body_of(f"{repo}/solutions/day4_solution.py")


def grab(name, src=d4):
    m = re.search(rf"^(class|def) {name}\b.*?(?=^(class|def) |\Z)", src, re.S | re.M)
    return m.group(0).strip()


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s, **meta):
    c = nbf.v4.new_code_cell(s.strip("\n"))
    c.metadata.update(meta)
    return c


# ---------------------------------------------------------------- 学生版的 TODO 单元
TODO_SPLIT = r'''
def split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    """拆头：[B, T, H * hd] -> [B, H, T, hd]"""
    # TODO 1: x.view(B, T, n_heads, -1)，再 .transpose(1, 2)
    # 不能直接 x.view(B, n_heads, T, -1)：形状对了，但会把不同位置的数混进同一个头
    raise NotImplementedError


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    """合头：[B, H, T, hd] -> [B, T, H * hd]"""
    # TODO 1: 先 transpose(1, 2)，再 reshape(B, T, H * hd)。transpose 以后不能用 view
    raise NotImplementedError
'''

TODO_REPEAT = r'''
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """[B, n_kv, T, hd] -> [B, n_kv * n_rep, T, hd]，排成 0 0 0 0 1 1 1 1"""
    # TODO 2: 一行。x.repeat_interleave(n_rep, dim=1)。不要用 x.repeat(...)：那样排成 0 1 0 1 ...
    raise NotImplementedError
'''

TODO_MHA = r'''
class MultiHeadAttention(nn.Module):
    """多头因果自注意力，支持 GQA 和 QK-Norm（OLMo 2 的做法）。"""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int | None = None, qk_norm: bool = True):
        super().__init__()
        n_kv_heads = n_kv_heads or n_heads
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        # TODO 3: self.q_proj：D -> n_heads * head_dim；self.k_proj、self.v_proj：D -> n_kv_heads * head_dim；
        #         self.o_proj：n_heads * head_dim -> D（都用 ManualLinear）
        #         self.q_norm、self.k_norm：qk_norm 为 True 时是 RMSNorm（宽度和 q_proj、k_proj 的输出一样），
        #         否则是 nn.Identity()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, T, D]"""
        # TODO 3: 投影 -> 归一化（只有 q、k）-> 拆头 -> repeat_kv（k、v）-> attention -> 合头 -> o_proj
        raise NotImplementedError
'''

TODO_KV = r'''
def kv_cache_bytes(n_layers: int, n_kv_heads: int, head_dim: int, seq_len: int,
                   batch: int = 1, bytes_per_value: int = 2) -> int:
    """生成时缓存所有 K、V 要多少字节（bf16 每个数 2 字节）。"""
    # TODO 4: 一行。K、V 两份 × 层数 × KV 头数 × head_dim × 长度 × batch × 每个数的字节数
    raise NotImplementedError
'''

SOL = {
    "todo1": grab("split_heads") + "\n\n\n" + grab("merge_heads"),
    "todo2": grab("repeat_kv"),
    "todo3": grab("MultiHeadAttention"),
    "todo4": grab("kv_cache_bytes"),
}

MODEL = ('# 现成的：和 Day 3 一样，只是注意力换成了多头。运行即可\n'
         + grab("Block") + "\n\n\n" + grab("MinimalLM") + '\n\n\nprint("Block、MinimalLM 已就绪。")')

# ---------------------------------------------------------------- 共用的单元
SETUP = r'''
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

PARTS = ('#@title Day 1–3 的部件（已经写好，运行即可） { display-mode: "form" }\n'
         "# 分词器、Embedding、softmax、生成循环、线性层、RMSNorm、SwiGLU、Day 3 的 attention，和 solutions/ 里的参考答案一样\n\n"
         + d1 + "\n\n\nDay1LM = MinimalLM\n\n\n" + d2 + "\n\n\nDay2LM = MinimalLM\n\n\n" + d3
         + "\n\n\nDay3LM = MinimalLM   # 今天的 MinimalLM 会继承它\n"
         'print("Day 1–3 的部件已就绪。")')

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

_BANNED = ("scaled_dot_product_attention", "MultiheadAttention", "F.softmax", "torch.softmax", ".softmax(",
           "nn.Softmax", "nn.Linear", "F.linear")

def check_split_merge(split_heads, merge_heads):
    B, T, H, hd = 2, 3, 4, 3
    x = torch.arange(B * T * H * hd, dtype=torch.float).view(B, T, H * hd)
    expect = x.view(B, T, H, hd).permute(0, 2, 1, 3)
    def split():
        h = split_heads(x, H)
        assert tuple(h.shape) == (B, H, T, hd), f"形状应为 [B, H, T, hd] = {(B, H, T, hd)}，得到 {tuple(h.shape)}"
        assert torch.equal(h, expect), \
            "头 h、位置 t 应该拿到 x[:, t] 的第 h 段：先 view 成 [B, T, H, hd]，再交换 1、2 两维"
    def merge():
        try:
            back = merge_heads(expect.contiguous())
        except NotImplementedError:
            raise
        except RuntimeError as e:
            raise AssertionError(f"transpose 以后张量在内存里不连续，不能用 view，要用 reshape（{e}）") from None
        assert tuple(back.shape) == (B, T, H * hd), f"合头以后形状应为 {(B, T, H * hd)}"
        assert torch.equal(back, x), "合头应该是拆头反过来：先 transpose(1, 2)，再 reshape"
    _report("拆头与合头", [("拆头：形状 [B, H, T, hd]，头 h 拿到每个位置的第 h 段", split),
                         ("合头：拼回原来的样子", merge)])

def check_repeat_kv(repeat_kv):
    def group():
        torch.manual_seed(0)
        x = torch.randn(2, 2, 5, 3)
        r = repeat_kv(x, 4)
        assert tuple(r.shape) == (2, 8, 5, 3), f"形状应为 (2, 8, 5, 3)，得到 {tuple(r.shape)}"
        order = [next(j for j in range(2) if torch.equal(r[:, i], x[:, j])) for i in range(8)]
        assert order == [0, 0, 0, 0, 1, 1, 1, 1], \
            f"8 个 Q 头用到的 KV 头应为 [0, 0, 0, 0, 1, 1, 1, 1]，得到 {order}：用 repeat_interleave，不是 repeat"
        assert torch.equal(repeat_kv(x, 1), x), "n_rep = 1 时应该原样返回"
    _report("repeat_kv", [("相邻的 Q 头一组：0 0 0 0 1 1 1 1", group)])

def _ref_gqa(attn, x):
    H, KV, hd = attn.n_heads, attn.n_kv_heads, attn.head_dim
    B, T, _ = x.shape
    rms = lambda t, w: t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * w
    q = rms(x @ attn.q_proj.weight.T, attn.q_norm.weight).view(B, T, H, hd).transpose(1, 2)
    k = rms(x @ attn.k_proj.weight.T, attn.k_norm.weight).view(B, T, KV, hd).transpose(1, 2)
    v = (x @ attn.v_proj.weight.T).view(B, T, KV, hd).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    return out.transpose(1, 2).reshape(B, T, H * hd) @ attn.o_proj.weight.T

def check_mha(MultiHeadAttention, ManualLinear, RMSNorm):
    def plain():
        torch.manual_seed(0)
        attn = MultiHeadAttention(32, 4, qk_norm=False)
        for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            assert isinstance(getattr(attn, name, None), ManualLinear), f"self.{name} 应该是一个 ManualLinear（名字要一字不差）"
        n = sum(p.numel() for p in attn.parameters())
        assert n == 4 * 32 * 32, f"不加 QK-Norm 时参数量应为 4D² = {4 * 32 * 32:,}，得到 {n:,}"
        ref = nn.MultiheadAttention(32, 4, bias=False, batch_first=True)
        with torch.no_grad():
            ref.in_proj_weight.copy_(torch.cat([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight]))
            ref.out_proj.weight.copy_(attn.o_proj.weight)
        x = torch.randn(2, 7, 32)
        expect, _ = ref(x, x, x, attn_mask=~torch.tril(torch.ones(7, 7, dtype=torch.bool)), need_weights=False)
        _same(attn(x), expect, 1e-5, "和 nn.MultiheadAttention 的输出")
    def gqa():
        torch.manual_seed(0)
        attn = MultiHeadAttention(64, 8, n_kv_heads=2, qk_norm=True)
        for name, shape in {"q_proj": (64, 64), "k_proj": (16, 64), "v_proj": (16, 64), "o_proj": (64, 64)}.items():
            got = tuple(getattr(attn, name).weight.shape)
            assert got == shape, f"{name}.weight 的形状应为 {shape}，得到 {got}：k_proj、v_proj 只输出 n_kv_heads × head_dim 维"
        for name, width in [("q_norm", 64), ("k_norm", 16)]:
            norm = getattr(attn, name, None)
            assert isinstance(norm, RMSNorm) and tuple(norm.weight.shape) == (width,), \
                f"{name} 应该是宽度 {width} 的 RMSNorm：OLMo 2 的做法是拆头之前所有头一起归一化"
        with torch.no_grad():
            attn.q_norm.weight.copy_(torch.randn(64)); attn.k_norm.weight.copy_(torch.randn(16))
        x1 = torch.randn(2, 6, 64, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        try:
            out = attn(x1)
        except RuntimeError as e:
            if "must match the size" not in str(e):
                raise
            raise AssertionError(f"q 有 8 个头，k、v 只有 2 个：要先 repeat_kv（{e}）") from None
        expect = _ref_gqa(attn, x2)
        _same(out, expect, 1e-5, "和 F.scaled_dot_product_attention(enable_gqa=True) 的输出（q、k 先投影、再归一化、再拆头；v 不归一化）")
        g = torch.randn(2, 6, 64)
        out.backward(g); expect.backward(g)
        _same(x1.grad, x2.grad, 1e-5, "对输入的梯度")
    def scale():
        torch.manual_seed(0)
        x = torch.randn(2, 8, 64)
        attn = MultiHeadAttention(64, 8, n_kv_heads=2, qk_norm=True)
        before = attn(x)
        with torch.no_grad():
            attn.q_proj.weight.mul_(100); attn.k_proj.weight.mul_(100)
        assert torch.allclose(before, attn(x), atol=1e-5), "加了 QK-Norm，W_q、W_k 放大 100 倍，输出应该不变：q、k 都要归一化"
    def causal():
        torch.manual_seed(0)
        attn = MultiHeadAttention(64, 8, n_kv_heads=2)
        x = torch.randn(1, 8, 64)
        x2 = x.clone(); x2[0, -1] += 1.0
        diff = (attn(x2) - attn(x)).abs().amax(dim=-1)[0]
        assert torch.all(diff[:-1] == 0), "改了最后一个字，前面的位置也变了：拆头、合头时把不同位置的数混在一起了吗？"
    def rule():
        bad = _uses([MultiHeadAttention.__init__, MultiHeadAttention.forward], *_BANNED)
        assert not bad, f"规则：不能用 {bad}"
    _report("MultiHeadAttention", [("普通多头：参数量 4D²，和 nn.MultiheadAttention 一致", plain),
                                   ("8 个 Q 头、2 个 KV 头、QK-Norm：形状对，前向和梯度与 PyTorch 一致", gqa),
                                   ("QK-Norm：W_q、W_k 放大 100 倍，输出不变", scale),
                                   ("改最后一个字，前面不变", causal), ("没有用现成的注意力或线性层", rule)])

def check_kv_cache(kv_cache_bytes):
    def llama():
        got = kv_cache_bytes(32, 8, 128, 8192)
        assert got == 2**30, f"Llama 3.1 8B 存 8192 个字应为 1 GiB = {2**30:,} 字节，得到 {got:,}：K、V 是两份"
    def more():
        assert kv_cache_bytes(32, 32, 128, 4096) == 2**31, "OLMo 2 7B 存 4096 个字应为 2 GiB"
        assert kv_cache_bytes(1, 2, 8, 64, batch=32, bytes_per_value=4) == 2 * 2 * 8 * 64 * 32 * 4, "要乘上 batch 和每个数的字节数"
    _report("kv_cache_bytes", [("Llama 3.1 8B：8192 个字 1 GiB", llama), ("OLMo 2 7B；batch 和字节数", more)])

print("检查工具已就绪。")
'''

WARMUP = r'''
# ① 拆头：x 是 [B = 1, T = 2, D = 6]，拆成 3 个头，每个头 2 维
x = torch.arange(12.0).view(1, 2, 6)
print("x =", x[0].int().tolist())
print("\n正确：view(1, 2, 3, 2) 再 transpose(1, 2)，每个头拿到所有位置的同一段：")
for i, h in enumerate(x.view(1, 2, 3, 2).transpose(1, 2)[0]):
    print(f"  头 {i}：", h.int().tolist())
print("\n错误：直接 view(1, 3, 2, 2)，位置 0 的数被拆到了两个头里，位置也对不上：")
for i, h in enumerate(x.view(1, 3, 2, 2)[0]):
    print(f"  头 {i}：", h.int().tolist())

# ② 复制 KV 头的两种排法：2 个 KV 头（内容就是 10、20）复制成 8 个
kv = torch.tensor([10, 20])
print("\nrepeat_interleave(4)：", kv.repeat_interleave(4).tolist(), " ← 相邻的 Q 头一组，GQA 要的是这个")
print("repeat(4)：           ", kv.repeat(4).tolist())

# ③ 口算：Llama 3.1 8B 每个 token 要存多少 K、V（32 层、8 个 KV 头、head_dim 128、bf16）
per_token = 2 * 32 * 8 * 128 * 2
print(f"\n每个 token：{per_token:,} 字节 = {per_token // 1024} KiB；存满 131,072 个 token：{per_token * 131072 / 2**30:.0f} GiB")
'''

KV_TABLE = r'''
# 今天的验收：用你写的 kv_cache_bytes 算真模型的 KV 缓存（bf16，一条序列）
rows = [("Llama 3.1 8B", 32, 32, 8, 128, 131072), ("OLMo 2 7B", 32, 32, 32, 128, 4096), ("OLMo 2 32B", 64, 40, 8, 128, 4096)]
print(f"{'模型':<12}{'KV 缓存':>10}{'每个 Q 头都有自己的 KV':>24}")
for name, L, nq, nkv, hd, T in rows:
    print(f"{name:<14}{kv_cache_bytes(L, nkv, hd, T) / 2**30:>8.0f} GiB{kv_cache_bytes(L, nq, hd, T) / 2**30:>30.0f} GiB")
'''

COMMON = r'''
text = open(DATA, encoding="utf-8").read()
tok = CharTokenizer(text)
V = tok.vocab_size
data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
LR = 3e-3   # 和 Day 3 一样

def get_batch(split, B=32, T=64):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    return torch.stack([d[i:i + T] for i in ix]), torch.stack([d[i + 1:i + T + 1] for i in ix])

def lm_loss(model, x, y):
    return F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))

@torch.no_grad()
def val_loss(model, iters=50):
    """验证集 loss：固定取同样的 50 个 batch 求平均。"""
    state = torch.get_rng_state()  # 不打乱训练用的随机数
    torch.manual_seed(1)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch("val")
        total += lm_loss(model, x, y).item()
    torch.set_rng_state(state)
    return total / iters

def pad(s, width, right=False):
    """按显示宽度补空格（一个汉字占两格），表格才能对齐。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return " " * (width - w) + s if right else s + " " * (width - w)

def train(models, steps=2000, lr=LR, log_every=500):
    """用同样的 batch 同时训练几个模型，方便对比。每 log_every 步打印一次验证集 loss。"""
    opts = {k: torch.optim.AdamW(m.parameters(), lr=lr) for k, m in models.items()}
    torch.manual_seed(0)
    if log_every:
        print("   验证集 loss（训练了多少步之后）")
        print(f"{'step':>6}  " + "  ".join(pad(k, 14, right=True) for k in models))
    for step in range(steps + 1):
        if log_every and step % log_every == 0:
            print(f"{step:>6}  " + "  ".join(f"{val_loss(m):>14.3f}" for m in models.values()))
        if step == steps:
            break
        x, y = get_batch("train")
        for k, m in models.items():
            loss = lm_loss(m, x, y)
            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            opts[k].step()

def qkv_heads(model, idx):
    """取出第一层每个头的 q、k、v（k、v 已经复制成和 q 一样多的头）。"""
    blk = model.blocks[0]
    a = blk.attn
    h = blk.attn_norm(model.embed(idx))
    q = split_heads(a.q_norm(a.q_proj(h)), a.n_heads)
    r = a.n_heads // a.n_kv_heads
    k = repeat_kv(split_heads(a.k_norm(a.k_proj(h)), a.n_kv_heads), r)
    v = repeat_kv(split_heads(a.v_proj(h), a.n_kv_heads), r)
    return q, k, v
'''

TRAIN = COMMON + r'''
# ---- 主实验：Day 3 的单头 vs 8 个头 vs 8 个头共用 2 份 KV（约 60 秒） ----
models = {}
torch.manual_seed(0); models["Day3 单头"] = Day3LM(V, 64, n_layers=1)
torch.manual_seed(0); models["8 头"] = MinimalLM(V, 64, n_layers=1, n_heads=8)
torch.manual_seed(0); models["8 头 GQA"] = MinimalLM(V, 64, n_layers=1, n_heads=8, n_kv_heads=2)
for k, m in models.items():
    nkv = getattr(m.blocks[0].attn, "n_kv_heads", 1)
    hd = getattr(m.blocks[0].attn, "head_dim", 64)
    print(f"  {pad(k, 12)}参数 {sum(p.numel() for p in m.parameters()):,}，每个字存的 K、V：{2 * nkv * hd} 个数")
print()
t0 = time.time()
train(models)
print(f"\n用时 {time.time() - t0:.0f} 秒。最终 val loss：" + "，".join(f"{k} {val_loss(m):.3f}" for k, m in models.items()))

# ---- 每个头各找什么：8 个头各有一张打分表 ----
mh = models["8 头"]
with torch.no_grad():
    q, k, _ = qkv_heads(mh, torch.arange(V)[None])           # 把 65 个字符各自当成一个位置
    S = (q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]))[0]  # [8, V, V]
print("\n      当前字是 'u'，最想看前面的……            当前字是空格，最想看前面的……")
for i in range(8):
    cells = []
    for ch in ["u", " "]:                                   # ← 换成别的字符试试
        top = S[i, tok.stoi[ch]].topk(4)
        cells.append(" ".join(f"{tok.decode([j])!r}({s:.1f})" for s, j in zip(top.values.tolist(), top.indices.tolist())))
    print("   " + pad(f"头 {i}", 6) + pad(cells[0], 40) + cells[1])
'''

QK_EXP = r'''
@torch.no_grad()
def score_stats(model):
    """最大的打分，以及最后一位把 99% 以上的注意力给了同一个字的比例。"""
    state = torch.get_rng_state(); torch.manual_seed(1)
    x, _ = get_batch("val")
    torch.set_rng_state(state)
    q, k, v = qkv_heads(model, x)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    _, w = attention(q, k, v)
    return scores.abs().max().item(), (w[..., -1, :].max(dim=-1).values > 0.99).float().mean().item()

# ---- 学习率调大 10 倍：3e-2，各训练 300 步（约 10 秒） ----
quad = {}
for nq in [1, 8]:
    for qk in [False, True]:
        torch.manual_seed(0)
        quad[f"{nq} 头" + (" + QK-Norm" if qk else "")] = MinimalLM(V, 64, n_layers=1, n_heads=nq, qk_norm=qk)
train(quad, steps=300, lr=3e-2, log_every=0)
print("   " + pad("", 18) + pad("val loss", 10, True) + pad("最大的打分", 12, True) + pad("最后一位只盯一个字", 22, True))
for k, m in quad.items():
    mx, sat = score_stats(m)
    print("   " + pad(k, 18) + f"{val_loss(m):>10.3f}{mx:>12,.0f}" + pad(f"{sat:.0%}", 22, True))
print("   （1 头、不加 QK-Norm 的就是 Day 3 的模型。Bigram 天花板 2.48）")
'''

THINK = r'''
# 每个头在一句真话里看的是哪儿？看最后一个字 'u'（"you" 里的那个）
ctx = "quoth the queen to you"   # ← 换成别的句子试试
idx = torch.tensor([tok.encode(ctx)])
with torch.no_grad():
    q, k, v = qkv_heads(models["8 头"], idx)
    _, w = attention(q, k, v)
print(f"{ctx!r}：最后一个字 'u' 在位置 {len(ctx) - 1}，各个头把注意力给了哪些位置（前 3 名）")
for i in range(8):
    top = w[0, i, -1].topk(3)
    print(f"  头 {i}：" + "   ".join(f"位置 {p:>2} {ctx[p]!r} {x:.2f}" for x, p in zip(top.values.tolist(), top.indices.tolist())))
'''

SOLUTION_CELL = ('#@title 参考答案（先自己写！） { display-mode: "form" }\n'
                 'show_solution = False   # 改成 True 再运行这个单元\n\n'
                 f"SOLUTION = r'''\n{d4}\n'''\n\n"
                 'print(SOLUTION if show_solution else "把 show_solution 改成 True 再运行，就能看到参考答案。")')


def build(filled: bool):
    t = (lambda k, s: SOL[k]) if filled else (lambda k, s: s)
    cells = [
        md('''
# Codelab · Day 4：多头注意力、GQA、QK-Norm

这是 Day 4 教程（`docs/day4.html`）的动手部分。白板讲解（12 分钟）先按教程讲完，再从这里开始。

**做法：** 和前几天一样，每一步先读说明，把 TODO 填完，再运行下面的检查单元。全部 ✅ 再进入下一步。

**你将构建：** 把 Day 3 的单头注意力拆成 8 个头；让几个 Q 头共用一份 K、V（GQA）；给 q、k 加上 RMSNorm（QK-Norm，OLMo 2 的做法）。

**你将看到：**
- 8 个头分了工：一个专找前面的 'q'，一个专找标点
- GQA 的 KV 缓存只有 1/4，loss 几乎不变
- 学习率调大 10 倍，不加 QK-Norm 的打分涨到几千；加了以后一直在 15 以内

| 步 | 内容 | 时间 |
|---|---|---|
| 0 | 准备环境 | 1 分钟 |
| 1 | 热身：拆头的形状、两种复制、口算 KV 缓存 | 2 分钟 |
| 2 | TODO 1：split_heads、merge_heads | 5 分钟 |
| 3 | TODO 2：repeat_kv | 3 分钟 |
| 4 | TODO 3：MultiHeadAttention | 12 分钟 |
| 5 | TODO 4：kv_cache_bytes（今天的验收） | 3 分钟 |
| 6 | 训练：主实验、每个头各找什么 | 3 分钟 |
| 7 | QK-Norm：学习率调大 10 倍 | 2 分钟 |
| 8 | 收尾和思考题 | 2 分钟 |

**规则：** 不能用 `F.scaled_dot_product_attention`、`nn.MultiheadAttention`、`torch.softmax` / `F.softmax` / `x.softmax`、`nn.Linear` / `F.linear`。注意力直接调用 Day 3 的 `attention`，线性层用 `ManualLinear`，归一化用 `RMSNorm`。拆头、合头只用 `view`、`reshape`、`transpose`。检查单元会核对这一点。
'''),
        md('''
## 全景：多头注意力里的形状

```
x [B, T, D]
  │ q_proj / k_proj / v_proj
  ▼
q [B, T, H·hd]     k、v [B, T, KV·hd]        ← GQA：k、v 只有 KV 个头
  │ q_norm、k_norm（QK-Norm，拆头之前）
  │ 拆头：view + transpose
  ▼
q [B, H, T, hd]    k、v [B, KV, T, hd]
  │                  │ repeat_kv：每个 KV 头复制 H / KV 份
  ▼                  ▼
  attention（Day 3 写的，一行不改）→ [B, H, T, hd]
  │ 合头：transpose + reshape
  ▼
  [B, T, D] → o_proj → [B, T, D]
```

| | 普通多头 | GQA | MQA |
|---|---|---|---|
| Q 头 | 8 | 8 | 8 |
| KV 头 | 8 | 2 | 1 |
| Q 头 0–7 用的 KV 头 | 0 1 2 3 4 5 6 7 | 0 0 0 0 1 1 1 1 | 0 0 0 0 0 0 0 0 |
| KV 缓存 | 8 份 | 2 份 | 1 份 |
'''),
        md('''
## 第 0 步：准备环境 ⏱ 1 分钟

- **本地：** `cd mini-transformer && git pull`，然后 `.venv/bin/jupyter lab day4_codelab.ipynb`。建议先复制一份 `day4_boxuan.ipynb` 在副本里做，`git pull` 时不会冲突。
- **Google Colab：** "文件 → 上传笔记本"，上传这个文件。语料会自动下载。

依次运行下面三个单元：环境、Day 1–3 的部件、检查工具。后两个在 Colab 里代码默认折叠。
'''),
        code(SETUP),
        code(PARTS, cellView="form"),
        code(CHECKS, cellView="form"),
        md('''
## 第 1 步：热身 ⏱ 2 分钟

用小张量把白板上的三件事过一遍：
1. 拆头：`view` 再 `transpose`，每个头拿到所有位置的同一段。直接 `view` 成 `[B, H, T, hd]` 会把位置搅乱。
2. 复制 KV 头：`repeat_interleave` 排成 0 0 0 0 1 1 1 1，`repeat` 排成 0 1 0 1 …，GQA 要的是前一种。
3. 口算 Llama 3.1 8B 每个 token 的 KV 缓存。
'''),
        code(WARMUP),
        md('''
## 第 2 步：split_heads、merge_heads ⏱ 5 分钟

**TODO 1：**

```python
B, T, _ = x.shape
return x.view(B, T, n_heads, -1).transpose(1, 2)      # 拆头

B, H, T, hd = x.shape
return x.transpose(1, 2).reshape(B, T, H * hd)         # 合头
```

**三个坑：**
- 拆头直接 `view(B, n_heads, T, -1)`：形状对了，内容错了。
- 合头用 `view`：`transpose` 以后张量在内存里不连续，会报错，要用 `reshape`。
- 合头忘了先 `transpose`：不报错，但不同位置的数又混在一起了。
'''),
        code(t("todo1", TODO_SPLIT), codelab="todo1"),
        code("check_split_merge(split_heads, merge_heads)"),
        md('''
## 第 3 步：repeat_kv ⏱ 3 分钟

**TODO 2：** 一行，`x.repeat_interleave(n_rep, dim=1)`。

`x.repeat(1, n_rep, 1, 1)` 形状一样，但排成 0 1 0 1 0 1 0 1：Q 头 1 本该和 Q 头 0 一组，却用了 KV 头 1。在自己的模型里训练不出问题，但装不进 Llama、OLMo 2 训练好的权重。
'''),
        code(t("todo2", TODO_REPEAT), codelab="todo2"),
        code("check_repeat_kv(repeat_kv)"),
        md('''
## 第 4 步：MultiHeadAttention ⏱ 12 分钟

**TODO 3：**

| 名字 | 是什么 | D = 64、8 个 Q 头、2 个 KV 头时 |
|---|---|---|
| `q_proj` | `ManualLinear(D, n_heads * head_dim)` | [64, 64] |
| `k_proj`、`v_proj` | `ManualLinear(D, n_kv_heads * head_dim)` | [16, 64] |
| `o_proj` | `ManualLinear(n_heads * head_dim, D)` | [64, 64] |
| `q_norm` | `RMSNorm(n_heads * head_dim)`，或 `nn.Identity()` | 64 个权重 |
| `k_norm` | `RMSNorm(n_kv_heads * head_dim)`，或 `nn.Identity()` | 16 个权重 |

```python
q = split_heads(self.q_norm(self.q_proj(x)), self.n_heads)
k = split_heads(self.k_norm(self.k_proj(x)), self.n_kv_heads)
v = split_heads(self.v_proj(x), self.n_kv_heads)
n_rep = self.n_heads // self.n_kv_heads
out, _ = attention(q, repeat_kv(k, n_rep), repeat_kv(v, n_rep))
return self.o_proj(merge_heads(out))
```

**四个坑：** 忘了 `repeat_kv`（形状对不上，报错）；`k_proj`、`v_proj` 写成 D × D（能跑，但 GQA 什么都没省）；拆头以后每个头单独归一化（那是 Qwen3 的做法，今天跟 OLMo 2）；给 v 也做了归一化。

检查里有一项很有意思：加了 QK-Norm 以后，把 `W_q`、`W_k` 放大 100 倍，输出一点都不变。
'''),
        code(t("todo3", TODO_MHA), codelab="todo3"),
        code("check_mha(MultiHeadAttention, ManualLinear, RMSNorm)"),
        code(MODEL),
        md('''
## 第 5 步：kv_cache_bytes ⏱ 3 分钟

**TODO 4：** 一行：`2 * n_layers * n_kv_heads * head_dim * seq_len * batch * bytes_per_value`。最前面的 2 是 K、V 两份。

检查通过以后，运行下一个单元，算出真模型的 KV 缓存：这是**今天的验收**。
'''),
        code(t("todo4", TODO_KV), codelab="todo4"),
        code("check_kv_cache(kv_cache_bytes)"),
        code(KV_TABLE),
        md('''
Llama 3.1 8B 的权重本身约 15 GiB。上下文拉满时，光一条序列的 KV 缓存就和整个模型差不多大；要是每个 Q 头都有自己的 K、V，就是模型的 4 倍。
'''),
        md('''
## 第 6 步：训练 ⏱ 3 分钟

直接运行，CPU 上约 60 秒。用同样的 batch 训练三个模型：Day 3 的单头、8 个头、8 个头共用 2 份 KV。学习率和 Day 3 一样，3e-3。Day 4 的两个模型都带 QK-Norm。

> **停一下，先猜：** 8 个头比 1 个头能好多少？8 个 Q 头只配 2 个 KV 头，loss 会差多少？

换一台机器跑，loss 的第三位小数可能和教程里不一样，这不说明代码写错了。
'''),
        code(TRAIN),
        md('''
**看三件事：**

1. **GQA 几乎不掉分：** 8 个头约 2.341，GQA 约 2.345。每个字要存的 K、V 却从 128 个数降到 32 个。
2. **8 个头只比 1 个头（约 2.365）好 0.02 左右**，和换个随机种子的波动差不多。为什么？第 8 步的思考题。
3. **8 个头分了工：**
   - 头 4 专找 'q'。
   - 头 0 找 'o'、'f'、'r'："ou" 后面多半是空格或 r，"fu" 后面多半是 l，都和 "qu" 很不一样。
   - 当前字是空格时，头 1 专找标点（冒号、句号、问号、感叹号）。
'''),
        md('''
## 第 7 步：QK-Norm：学习率调大 10 倍 ⏱ 2 分钟

学习率从 3e-3 调到 3e-2，四个模型各训练 300 步：1 个头和 8 个头，各自加或不加 QK-Norm。约 10 秒。

> **停一下，先猜：** 不加 QK-Norm 的模型会怎样？打分会涨到多大？
'''),
        code(QK_EXP),
        md('''
**怎么读：**

- "最大的打分"是 q·k / √hd 的最大值；"最后一位只盯一个字"是最后一位（能看 64 个字）把 99% 以上的注意力给了同一个字的比例。
- **不加 QK-Norm，打分失控：** 单头涨到约 5,700，8 个头涨到约 1,100，很多时候一个字独占 99% 以上的注意力。
- **Day 3 的模型训崩了：** loss 约 3.14，比 Bigram 天花板 2.48 差得多。
- **加上 QK-Norm：** 打分一直在 15 以内，loss 也好得多。大模型训练中途崩溃，打分失控就是原因之一，OLMo 2 加 QK-Norm 就是为了训练更稳。
'''),
        md('''
## 第 8 步：收尾 ⏱ 2 分钟

**今天学到了什么？**
- **多头：** 把 D 维切成 H 份，同时按 H 种标准去找，参数量不变。
- **GQA：** 几个 Q 头共用一份 K、V，KV 缓存按比例变小，质量几乎不变。
- **QK-Norm：** 打分之前先给 q、k 做 RMSNorm，打分不会失控。

**还差什么？** 顺序。Day 5 用 RoPE 把位置告诉模型。

### 思考题（课后）

8 个头分了工，loss 却只比 1 个头好 0.02。分了工，为什么没好多少？

提示：头 0 找 'o'。当前字是 "you" 里的 'u'，前面有好几个 'o'，头 0 知道哪个 'o' 是紧挨着的吗？先猜，再运行下面的单元看看。
'''),
        code(THINK),
        md('''
**参考结果：**

- 每个头都只能按"是什么字"去找，不知道"在哪儿"。
- 头 0 把注意力平分给了前面三个 'o'（各约 0.24），分不清哪个才是紧挨着的。
- 头 4 把注意力平分给了两个 'q'（各约 0.44），可它们离得很远，和这个 'u' 没关系。
- 分工再细，前文也还是"一袋字"。多几个头，只是从这袋字里多看出几种统计。
- 加上位置以后就不一样了：一个头可以专门看"上一个字"，另一个看"上两个字"。我们提前用 Day 5 的 RoPE 试过：1 个头约 1.91，8 个头约 1.82，差距从 0.02 变成了 0.08。Day 5 会重做这个对比。
'''),
        md('''
## 完成 🎉

注意力已经是现代模型的样子了：多头、GQA、QK-Norm，和 OLMo 2 一样。明天 Day 5 用 RoPE 把位置告诉模型。

同样的内容也有 `.py` 版本：`day4_skeleton.py`、`test_day4.py`、`train_day4.py`。课后可以打开 `docs/day4_guide.html`，看参考答案的逐行精讲。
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
