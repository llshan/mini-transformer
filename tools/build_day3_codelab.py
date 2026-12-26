"""生成 day3_codelab.ipynb（学生版）；加 --filled 再生成一份填好参考答案的，用来从头跑一遍做验证。

用法（在仓库根目录）：
    python tools/build_day3_codelab.py
    python tools/build_day3_codelab.py --filled /tmp/day3_filled.ipynb
"""
import argparse
import re
from pathlib import Path

import nbformat as nbf

DAY = "day3"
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


def grab(name, src=d3):
    m = re.search(rf"^(class|def) {name}\b.*?(?=^(class|def) |\Z)", src, re.S | re.M)
    return m.group(0).strip()


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s, **meta):
    c = nbf.v4.new_code_cell(s.strip("\n"))
    c.metadata.update(meta)
    return c


# ---------------------------------------------------------------- 学生版的 TODO 单元
TODO_MASK = r'''
def causal_mask(T: int) -> torch.Tensor:
    """因果 mask：[T, T] 的 bool 矩阵。第 i 行第 j 列为 True，表示第 i 位可以看第 j 位。"""
    # TODO 1: 一行。torch.ones(T, T, dtype=torch.bool) 再用 torch.tril 取下三角（含对角线）
    raise NotImplementedError
'''

TODO_ATTN = r'''
def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True):
    """缩放点积注意力。q, k: [..., T, d]，v: [..., T, d_v]。返回 (out, weights)。"""
    # TODO 2:
    # 1) scores = q @ k 的转置 / √d，d = q.shape[-1]。转置用 k.transpose(-2, -1)，不要用 k.T
    # 2) causal 为 True 时：scores = scores.masked_fill(~mask, float("-inf"))
    #    mask = causal_mask(T).to(q.device)，T = q.shape[-2]
    # 3) weights = stable_softmax(scores)：Day 1 写的，exp(-inf) = 0
    # 4) return weights @ v, weights
    raise NotImplementedError
'''

TODO_SELF = r'''
class CausalSelfAttention(nn.Module):
    """单头的因果自注意力：每个位置用 q 去找前面位置的 k，按匹配程度取走它们的 v。"""

    def __init__(self, d_model: int):
        super().__init__()
        # TODO 3: 用 ManualLinear 建 4 个 D -> D 的线性层：
        #   self.q_proj：我在找什么      self.k_proj：我是什么
        #   self.v_proj：我能提供什么    self.o_proj：整理一下，再加回残差流
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, T, D]"""
        # TODO 3: 算出 q、k、v；out, _ = attention(q, k, v)；返回 self.o_proj(out)
        raise NotImplementedError
'''

MODEL = r'''


class MinimalLM(Day2LM):
    """Day 2 的模型，blocks 换成今天的 Block。forward、generate 都直接继承。（现成的）"""

    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 1,
                 hidden_dim: int | None = None, tie_weights: bool = True):
        super().__init__(vocab_size, d_model, n_layers=0, hidden_dim=hidden_dim, tie_weights=tie_weights)
        hidden_dim = hidden_dim or swiglu_hidden_dim(d_model)
        self.blocks = nn.ModuleList([Block(d_model, hidden_dim) for _ in range(n_layers)])
'''

TODO_BLOCK = r'''
class Block(nn.Module):
    """完整的 Transformer block：先注意力，再 MLP，各自加回残差流。"""

    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model)
        self.mlp_norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, T, D]"""
        # TODO 4: 两行：
        # 1) x 加上 注意力(attn_norm(x))
        # 2) 再加上 MLP(mlp_norm(x))：这里的 x 是第 1 步加完以后的
        raise NotImplementedError
''' + MODEL

SOL = {
    "todo1": grab("causal_mask"),
    "todo2": grab("attention"),
    "todo3": grab("CausalSelfAttention"),
    "todo4": grab("Block") + MODEL,
}

# ---------------------------------------------------------------- 共用的单元
SETUP = r'''
import math, os, random, time, unicodedata, urllib.request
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

PARTS = ('#@title Day 1、Day 2 的部件（已经写好，运行即可） { display-mode: "form" }\n'
         "# 分词器、Embedding、softmax、生成循环、线性层、RMSNorm、SwiGLU，和 solutions/ 里的参考答案一样\n\n"
         + d1 + "\n\n\nDay1LM = MinimalLM\n\n\n" + d2 + "\n\n\nDay2LM = MinimalLM   # 今天的 MinimalLM 会继承它\n"
         'print("Day 1、Day 2 的部件已就绪。")')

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

def check_mask(causal_mask):
    def kind():
        m = causal_mask(3)
        assert isinstance(m, torch.Tensor) and m.dtype == torch.bool, \
            f"mask 应该是 bool 张量（后面要用 ~mask 取反），得到 {getattr(m, 'dtype', type(m))}"
        assert tuple(m.shape) == (3, 3), f"形状应为 (3, 3)，得到 {tuple(m.shape)}"
    def lower():
        expect = torch.tensor([[True, False, False], [True, True, False], [True, True, True]])
        got = causal_mask(3)
        assert torch.equal(got, expect), f"T = 3 时应为下三角（含对角线）：\n{expect.int()}\n得到：\n{got.int()}"
        assert torch.equal(causal_mask(64), torch.tril(torch.ones(64, 64, dtype=torch.bool))), "T = 64 时也应是下三角"
    _report("causal_mask", [("bool，形状 [T, T]", kind), ("下三角，含对角线", lower)])

def check_attention(attention):
    def average():
        q = torch.zeros(3, 2)
        out, w = attention(q, q, torch.tensor([[3.0], [6.0], [9.0]]))
        expect = torch.tensor([[1, 0, 0], [1 / 2, 1 / 2, 0], [1 / 3, 1 / 3, 1 / 3]])
        assert torch.allclose(w, expect, atol=1e-5), \
            f"打分全是 0 时，权重应为 [1]、[1/2, 1/2]、[1/3, 1/3, 1/3]，得到 {[[round(x, 3) for x in r] for r in w.tolist()]}"
        assert torch.allclose(out.flatten(), torch.tensor([3.0, 4.5, 6.0]), atol=1e-5), \
            f"输出应为前缀平均 [3, 4.5, 6]，得到 {[round(x, 3) for x in out.flatten().tolist()]}"
    def jordan():
        q = torch.tensor([[0.0, 0, 0, 0], [2, 0, 0, 0], [2, 2, 0, 0]])
        k = torch.tensor([[4.0, 0, 0, 0], [0, 4, 0, 0], [0, 0, 0, 0]])
        v = torch.tensor([[1.0, 0, 0], [0, 1, 0], [0, 0, 0]])
        _, w = attention(q, k, v)
        assert abs(w[1, 0].item() - 0.982) < 1e-3, \
            f"Jordan 那一行应为 [0.982, 0.018, 0]，得到 {[round(x, 3) for x in w[1].tolist()]}：打分要除以 √4 = 2"
    def causal():
        torch.manual_seed(0)
        _, w = attention(*(torch.randn(2, 6, 16) for _ in range(3)))
        upper = ~torch.tril(torch.ones(6, 6, dtype=torch.bool))
        assert torch.all(w[:, upper] == 0), "对角线右上方的权重应该是 0：第 i 位不能看后面的字"
        assert torch.allclose(w.sum(-1), torch.ones(2, 6), atol=1e-5), \
            "每一行的权重加起来应该是 1：mask 要在 softmax 之前加（填 -inf），不能在 softmax 之后把权重清零"
    def same_as_pytorch():
        torch.manual_seed(0)
        q1, k1, v1 = (torch.randn(2, 6, 16, requires_grad=True) for _ in range(3))
        q2, k2, v2 = (t.detach().clone().requires_grad_(True) for t in (q1, k1, v1))
        out, _ = attention(q1, k1, v1)
        ref = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True)
        _same(out, ref, 1e-5, "前向输出")
        g = torch.randn(2, 6, 16)
        out.backward(g); ref.backward(g)
        for name, a, b in [("q", q1, q2), ("k", k1, k2), ("v", v1, v2)]:
            _same(a.grad, b.grad, 1e-5, f"对 {name} 的梯度")
        out_nc, _ = attention(q1, k1, v1, causal=False)
        _same(out_nc, F.scaled_dot_product_attention(q1, k1, v1), 1e-5, "causal=False 时的输出")
    def rule():
        bad = _uses([attention], *_BANNED)
        assert not bad, f"规则：不能用 {bad}；softmax 用 Day 1 的 stable_softmax"
    _report("attention", [("白板例子 1：打分全是 0 就是求前缀平均", average), ("白板例子 2：Michael Jordan 的 0.982", jordan),
                          ("右上角权重是 0，每行加起来是 1", causal),
                          ("前向和梯度都与 F.scaled_dot_product_attention 一致", same_as_pytorch),
                          ("没有用现成的注意力或 softmax", rule)])

def check_self_attention(CausalSelfAttention, ManualLinear):
    def layers():
        attn = CausalSelfAttention(32)
        for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            layer = getattr(attn, name, None)
            assert isinstance(layer, ManualLinear), f"self.{name} 应该是一个 ManualLinear（名字要一字不差）"
            assert tuple(layer.weight.shape) == (32, 32), f"{name}.weight 的形状应为 (32, 32)，得到 {tuple(layer.weight.shape)}"
        n = sum(p.numel() for p in attn.parameters())
        assert n == 4 * 32 * 32, f"参数量应为 4D² = {4 * 32 * 32:,}，得到 {n:,}"
    def forward():
        torch.manual_seed(0)
        attn = CausalSelfAttention(32)
        x = torch.randn(2, 7, 32)
        Wq, Wk, Wv, Wo = (getattr(attn, n).weight for n in ["q_proj", "k_proj", "v_proj", "o_proj"])
        expect = F.scaled_dot_product_attention(x @ Wq.T, x @ Wk.T, x @ Wv.T, is_causal=True) @ Wo.T
        _same(attn(x), expect, 1e-6, "前向输出（o_proj( attention(q_proj(x), k_proj(x), v_proj(x)) )）")
    def last_char():
        torch.manual_seed(0)
        attn = CausalSelfAttention(32)
        x = torch.randn(1, 8, 32)
        x2 = x.clone(); x2[0, -1] += 1.0
        diff = (attn(x2) - attn(x)).abs().amax(dim=-1)[0]
        assert torch.all(diff[:-1] == 0), "改了最后一个字，前面的位置也变了：mask 没起作用，模型在偷看后面"
        x3 = x.clone(); x3[0, 0] += 1.0
        diff = (attn(x3) - attn(x)).abs().amax(dim=-1)[0]
        assert torch.all(diff > 0), "改了第一个字，后面的位置应该都会变：注意力要把前面的信息搬过来"
    def rule():
        bad = _uses([CausalSelfAttention.__init__, CausalSelfAttention.forward], *_BANNED)
        assert not bad, f"规则：不能用 {bad}"
    _report("CausalSelfAttention", [("4 个线性层的名字、形状，参数量 4D²", layers), ("前向与参考实现一致", forward),
                                    ("验收：改最后一个字，前面不变；改第一个字，后面全变", last_char),
                                    ("没有用现成的注意力或线性层", rule)])

def check_block(Block, MinimalLM):
    def sequential():
        torch.manual_seed(0)
        blk = Block(32, 96)
        with torch.no_grad():
            blk.attn_norm.weight.copy_(torch.randn(32)); blk.mlp_norm.weight.copy_(torch.randn(32))
        x = torch.randn(2, 5, 32)
        x1 = x + blk.attn(blk.attn_norm(x))
        out = blk(x)
        parallel = x + blk.attn(blk.attn_norm(x)) + blk.mlp(blk.mlp_norm(x))
        assert not torch.allclose(out, parallel, atol=1e-6), \
            "MLP 读的是原来的 x：要先把注意力的结果加回 x，再让 MLP 读更新后的 x"
        _same(out, x1 + blk.mlp(blk.mlp_norm(x1)), 1e-6, "block 的输出（x = x + attn(attn_norm(x))；x = x + mlp(mlp_norm(x))）")
    def residual():
        torch.manual_seed(0)
        blk = Block(32, 96)
        with torch.no_grad():
            blk.attn.o_proj.weight.zero_(); blk.mlp.down_proj.weight.zero_()
        x = torch.randn(2, 5, 32)
        assert torch.allclose(blk(x), x, atol=1e-6), "两个子层输出都是 0 时，block 应该原样输出 x：是不是忘了加回 x？"
    def model():
        torch.manual_seed(0)
        m = MinimalLM(65, 64, n_layers=2)
        n = sum(p.numel() for p in m.parameters())
        expect = 65 * 64 + 2 * (4 * 64 * 64 + 3 * 64 * 176 + 2 * 64) + 64
        assert n == expect, f"2 层、共享权重时参数量应为 {expect:,}，得到 {n:,}"
        idx = torch.randint(0, 65, (2, 10))
        idx2 = idx.clone(); idx2[:, -1] = (idx2[:, -1] + 1) % 65
        a, b = m(idx), m(idx2)
        assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6), "改了最后一个字，前面位置的 logits 也变了"
        out = m.generate(idx[:, :3], max_new_tokens=4)
        assert tuple(out.shape) == (2, 7) and torch.equal(out[:, :3], idx[:, :3]), "generate 的输出不对"
    _report("Block 和 MinimalLM", [("先注意力、再 MLP（不是并行写法）", sequential), ("两个残差都加回去了", residual),
                                   ("整个模型：参数量、改最后一个字前面不变、generate 能跑", model)])

print("检查工具已就绪。")
'''

WARMUP = r'''
# ① 求平均：一个下三角矩阵乘一次，所有位置同时算完
v = torch.tensor([[3.0], [6.0], [9.0]])
W = torch.tril(torch.ones(3, 3))
W = W / W.sum(dim=1, keepdim=True)          # 每一行除以这一行的个数
print("权重 W =\n", W)
print("W @ v =", (W @ v).flatten().tolist())

# 同一个 W，也可以写成"打分全是 0，挡住右上角，再 softmax"（热身先借用 torch.softmax，第 3 步你会用 Day 1 的）
scores = torch.zeros(3, 3).masked_fill(~torch.tril(torch.ones(3, 3, dtype=torch.bool)), float("-inf"))
print("\nsoftmax(全 0 + mask) =\n", torch.softmax(scores, dim=-1))

# ② 手算 Michael Jordan 那一行：打分 [4, 0]，softmax 以后
s = torch.tensor([4.0, 0.0])
print("\nJordan 的权重：", [round(x, 3) for x in torch.softmax(s, dim=-1).tolist()], "  e^4 =", round(math.exp(4), 1))

# ③ 为什么除以 √d：随机 q、k 的点积，标准差约是 √d
torch.manual_seed(0)
print()
for d in [4, 64, 4096]:
    q, k = torch.randn(2000, d), torch.randn(2000, d)
    print(f"d = {d:>4}：q·k 的标准差 {(q * k).sum(-1).std().item():5.1f}   √d = {math.sqrt(d):.0f}")
'''

MJ_RUN = r'''
# 用你写的 attention 跑白板上的 Michael Jordan 例子
# 输入 X：每个位置一行，4 维 = [名是 Michael, 姓是 Jordan, 篮球, 是动词]
X = torch.tensor([[1.0, 0, 0, 0],    # Michael
                  [0, 1, 0, 0],      # Jordan
                  [0, 0, 0, 1]])     # plays
Wq = torch.tensor([[0.0, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0], [2, 2, 0, 0]])   # 第 i 行：x 的第 i 维是 1 时，往 q 里加什么
Wk = torch.tensor([[4.0, 0, 0, 0], [0, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
Wv = torch.tensor([[1.0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]])
q, k, v = X @ Wq, X @ Wk, X @ Wv     # 我在找什么、我是什么、我能提供什么
print("Q = X @ Wq =", q.tolist())
out, w = attention(q, k, v)
for name, wr, o in zip(["Michael", "Jordan", "plays"], w.tolist(), out.tolist()):
    print(f"{name:<8} 权重 {[round(x, 3) for x in wr]}   输出 {[round(x, 2) for x in o]}")

Wo = torch.tensor([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])   # o_proj：把三维的输出放回 x 的前三维
print("\n加回残差流 X + out @ Wo：Jordan 那一行变成", [round(x, 3) for x in (X + out @ Wo)[1].tolist()])

_, w_nomask = attention(q, k, v, causal=False)
print("\n不加 mask 时 Michael 那一行：", [round(x, 3) for x in w_nomask[0].tolist()], "← 它提前看到了后面的 Jordan 和 plays")

# 为什么除以 √d：同样的随机 q、k，除不除 √d
torch.manual_seed(0)
q, k, v = torch.randn(1000, 64, 64), torch.randn(1000, 64, 64), torch.randn(1000, 64, 64)
for name, qq in [("除以 √d", q), ("不除", q * 8)]:   # q 先乘 8，再被除以 √64 = 8，等于没除
    mx = attention(qq, k, v)[1][:, -1].max(dim=-1).values   # 最后一位：能看 64 个位置
    print(f"{name}：最大的那个权重平均是 {mx.mean().item():.2f}，{(mx > 0.99).float().mean().item():.0%} 的情况下一个位置就占了 99% 以上")
'''

CAUSAL_RUN = r'''
# 今天的验收，亲眼看一遍：改最后一个字，前面所有位置的输出一点都不变
torch.manual_seed(0)
attn = CausalSelfAttention(64)
x = torch.randn(1, 8, 64)
x2 = x.clone(); x2[0, -1] += 1.0        # 只改最后一个位置
diff = (attn(x2) - attn(x)).abs().amax(dim=-1)[0]
print("改最后一个位置，各位置输出的最大变化：", [f"{d:.1e}" for d in diff.tolist()])
x3 = x.clone(); x3[0, 0] += 1.0         # 只改第一个位置
diff = (attn(x3) - attn(x)).abs().amax(dim=-1)[0]
print("改第一个位置，各位置输出的最大变化：  ", [f"{d:.1e}" for d in diff.tolist()])
'''

COMMON = r'''
text = open(DATA, encoding="utf-8").read()
tok = CharTokenizer(text)
V = tok.vocab_size
data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
LR = 3e-3   # 比 Day 2 的 1e-2 小：注意力用 1e-2 训不动

def get_batch(split, B=32, T=64):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    return torch.stack([d[i:i + T] for i in ix]), torch.stack([d[i + 1:i + T + 1] for i in ix])

def lm_loss(model, x, y):
    return F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))

@torch.no_grad()
def val_loss(model, iters=50, last_only=False):
    """验证集 loss：固定取同样的 50 个 batch 求平均。last_only=True 时只算每段最后一位。"""
    state = torch.get_rng_state()  # 不打乱训练用的随机数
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

def fmt_top(logits, k=5):
    p = stable_softmax(logits)
    top = torch.topk(p, k)
    return "  ".join(f"{tok.decode([i])!r}:{v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))

def shuffled_prediction(model, ctx, seed=0):
    """前面的字打乱、最后一个字不动，比较最后一位的预测。"""
    chars = list(ctx[:-1])
    random.Random(seed).shuffle(chars)
    shuffled = "".join(chars) + ctx[-1]
    with torch.no_grad():
        a = model(torch.tensor([tok.encode(ctx)]))[0, -1]
        b = model(torch.tensor([tok.encode(shuffled)]))[0, -1]
    for name, s, lg in [("原文", ctx, a), ("打乱", shuffled, b)]:
        print(f"  {name}：{s!r}\n        下一个字：{fmt_top(lg)}")
    print(f"  两次的 logits 最多差 {(a - b).abs().max().item():.1e}")
'''

TRAIN = COMMON + r'''
# ---- Bigram 的天花板：和 Day 2 一样，直接数数 ----
counts = torch.zeros(V, V)
counts.index_put_((train_data[:-1], train_data[1:]), torch.ones(n - 1), accumulate=True)
P = (counts + 1) / (counts + 1).sum(dim=1, keepdim=True)
floor = -torch.log(P[val_data[:-1], val_data[1:]]).mean().item()
print(f"Bigram 天花板（直接数数）：val loss = {floor:.3f}\n")

# ---- 主实验：Day 2 的模型（只有 MLP）vs 加了注意力 ----
torch.manual_seed(0); d2 = Day2LM(V, 64, n_layers=1, tie_weights=True)
torch.manual_seed(0); d3 = MinimalLM(V, 64, n_layers=1, tie_weights=True)
models = {"Day2 无注意力": d2, "Day3 有注意力": d3}
for k, m in models.items():
    print(f"  {k}：参数 {sum(p.numel() for p in m.parameters()):,}")
print()
t0 = time.time()
train(models)
print(f"\n用时 {time.time() - t0:.0f} 秒。最终 val loss：" + "，".join(f"{k} {val_loss(m):.3f}" for k, m in models.items()))
print(f"（Bigram 天花板 {floor:.3f}）")

# ---- 注意力学到了什么：只有一层、没有位置信息，打分只取决于"两个字各是什么" ----
blk = d3.blocks[0]
with torch.no_grad():
    h = blk.attn_norm(d3.embed.weight)                                      # 65 个字符各自当成一个位置的输入
    S = blk.attn.q_proj(h) @ blk.attn.k_proj(h).T / math.sqrt(h.shape[-1])  # [V, V] 的打分表
print("\n当前字是……   最想看前面的哪些字（括号里是打分）")
for ch in [" ", "\n", "u"]:   # ← 换成别的字符试试
    top = S[tok.stoi[ch]].topk(6)
    print(f"  {repr(ch):<6}  " + "  ".join(f"{tok.decode([i])!r}({s:.1f})" for s, i in zip(top.values.tolist(), top.indices.tolist())))

# ---- 只认字，不认顺序 ----
print("\n前面的字打乱，最后一位的预测：")
shuffled_prediction(d3, "To be, or not to be, that is the questio")
'''

EXPERIMENTS = r'''
class WithPosition(nn.Module):
    """GPT-2 的做法：每个位置再学一个向量，加到 Embedding 上。Day 5 会换成 RoPE。"""
    def __init__(self, lm, max_len=64):
        super().__init__()
        self.lm = lm
        self.pos = nn.Parameter(torch.randn(max_len, lm.d_model) * 0.02)
    def forward(self, idx):
        lm = self.lm
        x = lm.embed(idx) + self.pos[: idx.shape[1]]
        for b in lm.blocks:
            x = b(x)
        return lm.norm_f(x) @ lm.embed.weight.T
    generate = Day2LM.generate   # 借用 Day 1 写的生成循环

class NoMask(nn.Module):
    """把你写的 CausalSelfAttention 换成不加 mask 的版本：每一位都能看到整段，包括后面的字。"""
    def __init__(self, attn):
        super().__init__()
        self.attn = attn
    def forward(self, x):
        a = self.attn
        out, _ = attention(a.q_proj(x), a.k_proj(x), a.v_proj(x), causal=False)
        return a.o_proj(out)

def no_mask(lm):
    for b in lm.blocks:
        b.attn = NoMask(b.attn)
    return lm

# ---- 预告 Day 5：加上位置向量（约 10 秒） ----
torch.manual_seed(0)
pos_model = WithPosition(MinimalLM(V, 64, n_layers=1))
train({"加位置向量": pos_model}, log_every=0)
print(f"没有位置信息 {val_loss(d3):.3f}  →  加位置向量 {val_loss(pos_model):.3f}\n")

# ---- 偷看答案：去掉因果 mask，各训练 500 步（约 6 秒） ----
trio = {}
torch.manual_seed(0); trio["有 mask"] = MinimalLM(V, 64, n_layers=1)
torch.manual_seed(0); trio["没有 mask"] = no_mask(MinimalLM(V, 64, n_layers=1))
torch.manual_seed(0); trio["没有 mask+位置"] = WithPosition(no_mask(MinimalLM(V, 64, n_layers=1)))
train(trio, steps=500, log_every=250)
print("\n   " + pad("", 16) + pad("所有位置的 loss", 18, True) + pad("只算最后一位", 16, True))
for k, m in trio.items():
    print("   " + pad(k, 16) + f"{val_loss(m):>18.3f}{val_loss(m, last_only=True):>16.3f}")
print("\n从 'ROMEO:\\n' 开始各生成 50 个字：")
for k, m in trio.items():
    torch.manual_seed(0)
    out = m.generate(torch.tensor([tok.encode("ROMEO:\n")]), max_new_tokens=50)
    print(f"   {pad(k, 16)}{tok.decode(out[0].tolist())!r}")
'''

THINK = r'''
# 先猜：两层的模型，打乱前文以后，最后一位的预测还会一模一样吗？再运行（约 15 秒）。
torch.manual_seed(0)
two = MinimalLM(V, 64, n_layers=2)
train({"两层": two}, log_every=0)
print(f"两层：val loss = {val_loss(two):.3f}（一层是 {val_loss(d3):.3f}）\n")
shuffled_prediction(two, "To be, or not to be, that is the questio")
'''

SOLUTION_CELL = ('#@title 参考答案（先自己写！） { display-mode: "form" }\n'
                 'show_solution = False   # 改成 True 再运行这个单元\n\n'
                 f"SOLUTION = r'''\n{d3}\n'''\n\n"
                 'print(SOLUTION if show_solution else "把 show_solution 改成 True 再运行，就能看到参考答案。")')


def build(filled: bool):
    t = (lambda k, s: SOL[k]) if filled else (lambda k, s: s)
    cells = [
        md('''
# Codelab · Day 3：因果自注意力（单头）

这是 Day 3 教程（`docs/day3.html`）的动手部分。白板讲解（12 分钟）先按教程讲完，再从这里开始。

**做法：** 和前两天一样，每一步先读说明，把 TODO 填完，再运行下面的检查单元。全部 ✅ 再进入下一步。

**你将构建：** block 的前半部分，因果自注意力。每个位置终于能看到前文了。

**你将看到：**
- loss 第一次越过 Bigram 的天花板 2.48，降到 2.37
- 把前文打乱，最后一位的预测一模一样：注意力不知道顺序
- 去掉 mask，训练 loss 降到 0.05，生成出来却是乱码

| 步 | 内容 | 时间 |
|---|---|---|
| 0 | 准备环境 | 1 分钟 |
| 1 | 热身：求平均、手算 Michael Jordan、点积的标准差 | 2 分钟 |
| 2 | TODO 1：causal_mask | 3 分钟 |
| 3 | TODO 2：attention | 9 分钟 |
| 4 | TODO 3：CausalSelfAttention | 6 分钟 |
| 5 | TODO 4：Block | 5 分钟 |
| 6 | 训练：主实验、注意力学到了什么、打乱顺序 | 3 分钟 |
| 7 | 预告 Day 5、偷看答案 | 3 分钟 |
| 8 | 收尾和思考题 | 2 分钟 |

**规则：** 不能用 `F.scaled_dot_product_attention`、`nn.MultiheadAttention`、`torch.softmax` / `F.softmax` / `x.softmax`、`nn.Linear` / `F.linear`。softmax 用 Day 1 的 `stable_softmax`，线性层用 Day 2 的 `ManualLinear`。只用 `@`、`transpose`、`masked_fill`、`torch.tril`、`math.sqrt`。检查单元会核对这一点。
'''),
        md('''
## 全景：今天写的是哪一部分

```
 idx  [B, T]
  │
 Embedding                                  ← Day 1
  │
  │  x  [B, T, D]   残差流
  │
  ├──► RMSNorm ──► 因果自注意力 ─┐          ← 今天：位置之间搬运信息
  │                              │
  + ◄────────────────────────────┘
  │
  ├──► RMSNorm ──► SwiGLU ───────┐          ← Day 2：每个位置内部加工
  │                              │
  + ◄────────────────────────────┘
  │
 RMSNorm（norm_f）→ LM Head → logits [B, T, V]
```

| | 位置 0 | 位置 1 | 位置 2 |
|---|---|---|---|
| 输入 | c | a | t |
| Day 2（只有 MLP）：看得到 | c | a | t |
| 今天（先注意力，再 MLP）：看得到 | c | c a | c a t |

**q、k、v：**

| 向量 | 含义 | 打个比方（开会） |
|---|---|---|
| q = `q_proj(x)` | 我在找什么 | 我想问的问题 |
| k = `k_proj(x)` | 我是什么 | 每个人胸前的名牌 |
| v = `v_proj(x)` | 我能提供什么 | 每个人真正能讲的内容 |

第 i 位：拿 q 和前面每个位置的 k 做点积、除以 √d，后面的位置挡住（填 −∞），softmax 变成权重，再按权重把 v 加起来。写成矩阵：softmax(QKᵀ/√d + M) V。
'''),
        md('''
## 第 0 步：准备环境 ⏱ 1 分钟

- **本地：** `cd mini-transformer && git pull`，然后 `.venv/bin/jupyter lab day3_codelab.ipynb`。建议先复制一份 `day3_boxuan.ipynb` 在副本里做，`git pull` 时不会冲突。
- **Google Colab：** "文件 → 上传笔记本"，上传这个文件。语料会自动下载。

依次运行下面三个单元：环境、Day 1 和 Day 2 的部件、检查工具。后两个在 Colab 里代码默认折叠。
'''),
        code(SETUP),
        code(PARTS, cellView="form"),
        code(CHECKS, cellView="form"),
        md('''
## 第 1 步：热身 ⏱ 2 分钟

用代码把白板上的三件事过一遍：
1. 求平均：下三角矩阵乘一次，所有位置同时算出前缀平均 [3, 4.5, 6]。它和"打分全是 0、挡住右上角、再 softmax"是同一个矩阵。
2. Michael Jordan：打分 [4, 0]，softmax 以后是 [0.982, 0.018]。
3. 随机 q、k 的点积，标准差约是 √d。d 越大，分数差得越大。
'''),
        code(WARMUP),
        md('''
## 第 2 步：causal_mask ⏱ 3 分钟

**TODO 1：** 返回 `[T, T]` 的 bool 矩阵，下三角（含对角线）是 True。一行：`torch.tril(torch.ones(T, T, dtype=torch.bool))`。

**为什么要 bool：** 下一步要用 `~mask` 取反，找出该挡住的位置。float 的 0/1 矩阵不能用 `~`。

```
          看 →  c   a   t   s
当前  c         ✓   ✗   ✗   ✗
      a         ✓   ✓   ✗   ✗
      t         ✓   ✓   ✓   ✗
      s         ✓   ✓   ✓   ✓
```
'''),
        code(t("todo1", TODO_MASK), codelab="todo1"),
        code("check_mask(causal_mask)"),
        md('''
## 第 3 步：attention ⏱ 9 分钟

**TODO 2：** 四步。
1. `scores = q @ k.transpose(-2, -1) / math.sqrt(d)`，d 是 `q.shape[-1]`。
2. `causal` 为 True 时：`scores = scores.masked_fill(~mask, float("-inf"))`，其中 `mask = causal_mask(T).to(q.device)`，T 是 `q.shape[-2]`。
3. `weights = stable_softmax(scores)`：Day 1 写的，先减最大值，所以 −∞ 也不怕。
4. `return weights @ v, weights`。

**形状：** q、k、v 是 `[B, T, d]`，scores 和 weights 是 `[B, T, T]`，输出是 `[B, T, d]`。

**四个坑：**
- 用 `k.T`：它把所有维度都倒过来，`[B, T, d]` 会变成 `[d, T, B]`。要用 `k.transpose(-2, -1)`。
- 忘了除以 √d：形状都对，结果和 PyTorch 对不上，Michael Jordan 也算不出 0.982。
- 先 softmax，再把权重乘上 mask：右上角是 0 了，但每一行加起来不是 1。
- 把分数乘上 mask（`scores * mask`）：被挡住的分数是 0 而不是 −∞，softmax 以后照样有权重。
'''),
        code(t("todo2", TODO_ATTN), codelab="todo2"),
        code("check_attention(attention)"),
        md('''
通过以后，用你写的 `attention` 把白板上的例子跑一遍。Jordan 应该把 98% 的注意力给 Michael；不加 mask 时，Michael 会提前"看到"后面的词。最后再看一遍不除以 √d 会怎样。
'''),
        code(MJ_RUN),
        md('''
## 第 4 步：CausalSelfAttention ⏱ 6 分钟

**TODO 3：**
- `__init__`：4 个 `ManualLinear(d_model, d_model)`，名字必须是 `q_proj`、`k_proj`、`v_proj`、`o_proj`，和 Hugging Face 一致。
- `forward`：三行。
  ```python
  q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
  out, _ = attention(q, k, v)
  return self.o_proj(out)
  ```

**`o_proj` 是什么：** 取回来的东西先过一个 D → D 的线性层，整理成适合写回残差流的样子。所以一个注意力层有 4 个 D × D 的矩阵，共 4D² 个参数，D = 64 时是 16,384。

**常见错误：** 忘了 `o_proj`；或者 `attention` 返回的是 `(out, weights)` 两个东西，忘了拆开。

检查里的第三项就是**今天的验收**：改最后一个字，前面所有位置的输出不变。
'''),
        code(t("todo3", TODO_SELF), codelab="todo3"),
        code("check_self_attention(CausalSelfAttention, ManualLinear)"),
        md('''
亲眼看一遍验收：只改最后一个位置，前 7 个位置的变化应该全是 0；只改第一个位置，8 个位置全都会变。
'''),
        code(CAUSAL_RUN),
        md('''
## 第 5 步：Block ⏱ 5 分钟

**TODO 4：** 两行，都是 Day 2 的 Pre-Norm 残差：

```python
x = x + self.attn(self.attn_norm(x))
return x + self.mlp(self.mlp_norm(x))
```

**常见错误：** 写成一行，`x + attn(attn_norm(x)) + mlp(mlp_norm(x))`。这样 MLP 读到的是原来的 x，看不到注意力刚搬来的信息：Michael Jordan 的例子里，MLP 要先读到"名是 Michael"，才能判断出"篮球"。（GPT-J、PaLM 用过这种并行写法来提速，但 Llama 和 OLMo 2 都是先注意力、再 MLP。）

`MinimalLM` 是现成的：直接继承 Day 2 的，只是把 blocks 换成今天的 `Block`。
'''),
        code(t("todo4", TODO_BLOCK), codelab="todo4"),
        code("check_block(Block, MinimalLM)"),
        md('''
## 第 6 步：训练 ⏱ 3 分钟

直接运行，CPU 上约 20 秒。用同样的 batch 训练两个模型：Day 2 的（只有 MLP）和加了注意力的，每 500 步在验证集上估一次 loss。学习率从 Day 2 的 1e-2 降到了 3e-3：注意力用 1e-2 训不动。

> **停一下，先猜：** 加了注意力，loss 能越过天花板 2.48 吗？把前文打乱，最后一位的预测会变多少？先写下来，再运行。

换一台机器跑，loss 的第三位小数可能和教程里不一样，这不说明代码写错了。
'''),
        code(TRAIN),
        md('''
**看三件事：**

1. **第一次越过了天花板：** 加了注意力的模型约 2.37，低于 2.48。但只低了约 0.12，前文那么多字，为什么只用上这么一点？
2. **注意力学到了什么。** 模型只有一层，又没有位置信息，所以打分只取决于"当前是什么字"和"被看的是什么字"，可以列成一张 65 × 65 的表：
   - 'u' 最想找 'q'。语料里 "qu" 后面接 e、i、a 的占 97%，一般的 'u' 后面最常见的是 r、空格、s。
   - 换行最想找冒号、句号这些标点：上一行怎么结尾，决定下一行怎么开头。
   - 只在语料里出现 27 次的 '3' 也排在前面，影响不大，可以忽略。
3. **只认字，不认顺序。** 把前文打乱，最后一位的预测一模一样（差别只是浮点误差）。对模型来说，前文只是"一袋字"：它知道前面有 q、u、e、s、t、i，却不知道最后几个字是 "questi"，所以猜不出下一个是 'n'。这就是 loss 只降了一点的原因。
'''),
        md('''
## 第 7 步：预告 Day 5、偷看答案 ⏱ 3 分钟

约 20 秒，做两件事：

- **预告 Day 5：** 用最简单的办法把位置告诉模型。每个位置（0 到 63）再学一个向量，加到 Embedding 上，这是 GPT-2 的做法。
- **偷看答案：** 去掉因果 mask，各训练 500 步。比较两种 loss：所有位置的平均，和只算每段最后一位的。最后一位后面没有字，偷看不到；生成时每一步都是这种情况。

> **停一下，先猜：** 去掉 mask，训练时的 loss 会变高还是变低？生成出来的文字呢？
'''),
        code(EXPERIMENTS),
        md('''
**怎么读：**

- **加位置向量：** loss 从约 2.37 降到约 1.86，一下子降了 0.5。Day 5 会换成 Llama 和 OLMo 2 用的 RoPE。
- **没有 mask、也没有位置：** 每一位都能看到后面的字，但分不清哪个是紧挨着的下一个，只占了一点便宜（约 2.31）。
- **没有 mask、有位置：** 它知道"下一个位置"是哪个，直接把答案抄过来，loss 降到约 0.05，几乎全对。
- **可是只算最后一位，两个偷看的模型都比 Bigram 天花板还差**（约 2.7）。生成时每一步都在最后一位上预测，所以生成出来全是乱码。训练 loss 好看不等于模型好；mask 保证训练时做的题和生成时一样。
'''),
        md('''
## 第 8 步：收尾 ⏱ 2 分钟

**今天学到了什么？** 注意力让每个位置按内容去前文里找信息：q 找 k，取走 v。block 的两个子层都齐了。

**还差什么？**
- **顺序：** 今天的模型把前文当成一袋字。Day 5 用 RoPE 把位置告诉它。
- **只有一个头：** 一个位置一次只能按一种标准去找。Day 4 拆成多个头。

### 思考题（课后）

一层注意力对前文的顺序毫不敏感。叠两层呢？第二层的 k、v 来自第一层的输出，打乱前文还会得到一模一样的预测吗？先猜，再运行。

提示：第一层之后，第 s 位的向量取决于"第 0 到 s 位有哪些字"。打乱以后，这个集合变不变？
'''),
        code(THINK),
        md('''
**参考结果：** 会变。

- 第一层之后，第 s 位的向量记住的是"前 s + 1 个字组成的那一袋"。打乱以后，每个位置前面的那一袋都变了，第二层读到的东西也就不一样了。两层的模型能间接推断出一点顺序。
- 实测两层的 val loss 约 2.16，比一层的约 2.37 好不少；打乱前文后，'n' 的概率从约 0.21 掉到约 0.06。
- 有论文专门研究过这个现象（Haviv 等, 2022）：不加位置编码的多层因果 Transformer，也能学到一些位置信息。但效果不如直接告诉它位置，所以 Llama、OLMo 2 都用 RoPE。
'''),
        md('''
## 完成 🎉

Transformer block 的两半都齐了：注意力负责交流，MLP 负责消化。明天 Day 4 把注意力拆成多个头，再看看 GQA 怎么省下推理时的显存。

同样的内容也有 `.py` 版本：`day3_skeleton.py`、`test_day3.py`、`train_day3.py`。课后可以打开 `docs/day3_guide.html`，看参考答案的逐行精讲。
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
