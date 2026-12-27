"""生成 moe_codelab.ipynb（学生版）；加 --filled 再生成一份填好参考答案的，用来从头跑一遍做验证。

用法（在仓库根目录）：
    python tools/build_moe_codelab.py
    python tools/build_moe_codelab.py --filled /tmp/moe_filled.ipynb
"""
import argparse
import re
from pathlib import Path

import nbformat as nbf

DAY = "moe"
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--filled", metavar="PATH", help="另外生成一份填好参考答案的 notebook，用来从头跑一遍做验证")
_args = _ap.parse_args()
repo = str(Path(__file__).resolve().parent.parent)
out_learner, out_filled = f"{repo}/{DAY}_codelab.ipynb", _args.filled


def body_of(path):
    src = open(path, encoding="utf-8").read()
    src = src.split('"""', 2)[2] if src.startswith('"""') else src  # 去掉开头的模块说明
    src = re.sub(r"^(import|from) .*\n", "", src, flags=re.M)
    src = re.sub(r"^# Day 1–\d 的部件.*\n", "", src, flags=re.M)
    return src.strip()


d1 = body_of(f"{repo}/solutions/day1_solution.py")
d2 = body_of(f"{repo}/solutions/day2_solution.py")
d3 = body_of(f"{repo}/solutions/day3_solution.py")
d4 = body_of(f"{repo}/solutions/day4_solution.py")
d5 = body_of(f"{repo}/solutions/day5_solution.py")
d6 = body_of(f"{repo}/solutions/day6_solution.py")
# 前几天的 MinimalLM 按名字找 Block、MultiHeadAttention；今天会定义新的，所以前几天的改名，Day3LM … Day6LM 才不会用错。
# Day 6 的 train_step 改名 day6_train_step：今天的 TODO 4 也叫 train_step，训练小 dense 模型时还要用 Day 6 的
d3 = re.sub(r"\bBlock\b", "Day3Block", d3)
d4 = re.sub(r"\bBlock\b", "Day4Block", d4)
d4 = re.sub(r"\bMultiHeadAttention\b", "Day4MHA", d4)
d5 = re.sub(r"\bBlock\b", "Day5Block", d5)
d5 = re.sub(r"\bMultiHeadAttention\b", "Day5MHA", d5)
d6 = re.sub(r"\bBlock\b", "Day6Block", d6)
d6 = re.sub(r"\bMultiHeadAttention\b", "Day6MHA", d6)
d6 = re.sub(r"\btrain_step\b", "day6_train_step", d6)
dm = body_of(f"{repo}/solutions/moe_solution.py")
skel = body_of(f"{repo}/moe_skeleton.py")


def grab(name, src=dm):
    m = re.search(rf"^(?:@.*\n)*(class|def) {name}\b.*?(?=^(?:@|class |def )|\Z)", src, re.S | re.M)
    return m.group(0).strip()


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s, **meta):
    c = nbf.v4.new_code_cell(s.strip("\n"))
    c.metadata.update(meta)
    return c


# ---------------------------------------------------------------- TODO 单元：学生版取自 moe_skeleton.py，填好的取自参考答案
TODO = {
    "todo1": grab("Router", skel),
    "todo2": grab("MoE", skel),
    "todo3": grab("load_balance_loss", skel),
    "todo4": grab("train_step", skel),
}
SOL = {
    "todo1": grab("Router"),
    "todo2": grab("MoE"),
    "todo3": grab("load_balance_loss"),
    "todo4": grab("train_step"),
}
for k in TODO:
    assert "raise NotImplementedError" in TODO[k] and "raise NotImplementedError" not in SOL[k], k

MODEL = ('# 现成的：Day 6 的 Block，MLP 换成 MoE；模型多了 n_experts、top_k 两个参数和 aux_loss()。运行即可\n'
         + grab("Block", skel) + "\n\n\n" + grab("MinimalLM", skel) + '\n\n\nprint("Block、MinimalLM 已就绪。")')

# 每个 TODO 的讲解取自 docs/moe.md 的"二、写代码"，和网页版一致
_doc = open(f"{repo}/docs/moe.md", encoding="utf-8").read()
_code = _doc[_doc.index("## 二、写代码"): _doc.index("## 三、验收")]
HINT = {}
for i, part in enumerate(re.split(r"^### TODO \d.*\n", _code, flags=re.M)[1:], start=1):
    part = part.split("\n---")[0]
    part = re.sub(r"\n`Block`、`MinimalLM` 是现成的.*", "", part, flags=re.S)
    HINT[f"todo{i}"] = part.replace("测试会", "检查会").strip()
assert len(HINT) == 4, HINT.keys()

# ---------------------------------------------------------------- 共用的单元
SETUP = r'''
import math, os, time, unicodedata, urllib.request
import torch
import torch.nn as nn

if torch.cuda.is_available():
    DEV = "cuda"                   # NVIDIA 显卡（Colab 里选 "运行时 → 更改运行时类型 → GPU"）
elif torch.backends.mps.is_available():
    DEV = "mps"                    # Apple 芯片的 GPU
else:
    DEV = "cpu"

DATA = "data/tinyshakespeare.txt"
CKPT = "data/day6_model.pt"        # Day 6 训练好的模型（参考答案训练的，验证集 1.55），拿来和 MoE 比
os.makedirs("data", exist_ok=True)
if not os.path.exists(DATA):       # 在 Colab 里第一次运行时自动下载语料
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", DATA)
if not os.path.exists(CKPT):       # 在 Colab 里第一次运行时，从这个课程的仓库下载模型（约 4 MB）
    urllib.request.urlretrieve("https://raw.githubusercontent.com/llshan/mini-transformer/main/" + CKPT, CKPT)
print("PyTorch", torch.__version__, "| 设备", DEV, "| 语料", f"{os.path.getsize(DATA):,}", "字节",
      "| 模型", f"{os.path.getsize(CKPT):,}", "字节")
'''

PARTS = ('#@title Day 1–6 的部件（已经写好，运行即可） { display-mode: "form" }\n'
         "# 分词器、Embedding、softmax、生成循环、线性层、RMSNorm、SwiGLU、注意力、多头、RoPE、\n"
         "# Day 6 的 Block、交叉熵、学习率表、梯度裁剪，和 solutions/ 里的参考答案一样\n\n"
         + d1 + "\n\n\nDay1LM = MinimalLM\n\n\n" + d2 + "\n\n\nDay2LM = MinimalLM\n\n\n" + d3
         + "\n\n\nDay3LM = MinimalLM\n\n\n" + d4 + "\n\n\nDay4LM = MinimalLM\n\n\n" + d5
         + "\n\n\nDay5LM = MinimalLM\n\n\n" + d6
         + "\n\n\nDay6LM = MinimalLM   # 今天的 MinimalLM 会继承它；Day 6 的 Block 叫 Day6Block，train_step 叫 day6_train_step\n"
         'print("Day 1–6 的部件已就绪。")')

CHECKS = r'''
#@title 检查工具（运行即可，不用看代码） { display-mode: "form" }
import ast, inspect, textwrap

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

_FORBIDDEN_ANY = {"scaled_dot_product_attention", "MultiheadAttention", "softmax", "Softmax", "log_softmax",
                  "logsumexp", "cross_entropy", "CrossEntropyLoss", "nll_loss", "clip_grad_norm_"}
_FORBIDDEN_TORCH = {"Linear", "linear"}
_TORCH_BASES = {"nn", "F", "functional", "torch", "torch.nn", "torch.nn.functional"}

def _dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None

def _rule(*objs):
    """在源码里找现成的实现：softmax、nn.Linear、F.cross_entropy……"""
    def f():
        used = []
        for o in objs:
            try:
                src = textwrap.dedent(inspect.getsource(o))
            except (OSError, TypeError):
                continue
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, ast.Attribute) and (node.attr in _FORBIDDEN_ANY or
                                                        (node.attr in _FORBIDDEN_TORCH and _dotted(node.value) in _TORCH_BASES)):
                    used.append(_dotted(node) or "." + node.attr)
        assert not used, f"规则：今天要自己写，不能用 {sorted(set(used))}"
    return f

# 白板 1.2 节：4 个特征 [元音, 辅音, 空格或标点, 大写]，4 个专家
_W_R = torch.tensor([[2.0, 0, 0, 0.5], [0, 2, 0, 0.5], [0, 0, 2, 0], [0, 0, 0, 2]])
_FEAT = {"T": [0, 1, 0, 1], "o": [1, 0, 0, 0], " ": [0, 0, 1, 0], "b": [0, 1, 0, 0], "e": [1, 0, 0, 0]}
_X_TOBE = torch.tensor([_FEAT[c] for c in "To be"], dtype=torch.float)

def _hand_router(Router, top_k):
    r = Router(4, 4, top_k)
    with torch.no_grad():
        r.proj.weight.copy_(_W_R)
    return r

def check_router(Router):
    def hand():
        out = _hand_router(Router, 1)(_X_TOBE[:1])
        assert isinstance(out, tuple) and len(out) == 3, "应该返回 (weights, idx, probs) 三样"
        weights, idx, probs = out
        assert tuple(probs.shape) == (1, 4), f"probs 应该是 [N, E] = [1, 4]，得到 {tuple(probs.shape)}"
        if torch.allclose(probs, torch.tensor([[0.5, 2.5, 0.0, 2.0]])):
            raise AssertionError("probs 是打分本身（logits）：还要过一次 stable_softmax，每一行加起来才是 1")
        assert torch.allclose(probs, torch.tensor([[0.074, 0.548, 0.045, 0.333]]), atol=1e-3), \
            f"打分 [0.5, 2.5, 0, 2] 过 softmax 应该是 [0.074, 0.548, 0.045, 0.333]，得到 {[round(v, 3) for v in probs[0].tolist()]}"
        assert tuple(idx.shape) == (1, 1) and tuple(weights.shape) == (1, 1), \
            f"top_k = 1 时，weights 和 idx 都应该是 [N, k] = [1, 1]，得到 {tuple(weights.shape)}、{tuple(idx.shape)}"
        assert idx.item() == 1, f"概率最大的是专家 1（0.548），得到 {idx.item()}"
        if abs(weights.item() - 1.0) < 1e-6:
            raise AssertionError("权重是 1：不要把挑出来的权重再归一化。只挑 1 个时，归一化以后永远是 1，路由器就学不到东西了")
        assert abs(weights.item() - 0.548) < 1e-3, f"权重就是它的概率 0.548，得到 {weights.item():.3f}"
    def two():
        weights, idx, _ = _hand_router(Router, 2)(_X_TOBE[:1])
        assert idx.tolist() == [[1, 3]], f"top_k = 2：应该挑专家 1 和 3（0.548、0.333），从大到小，得到 {idx.tolist()}"
        assert torch.allclose(weights, torch.tensor([[0.548, 0.333]]), atol=1e-3), \
            f"权重是 [0.548, 0.333]（加起来 0.881，不再归一化），得到 {[round(v, 3) for v in weights[0].tolist()]}"
        _, idx, probs = _hand_router(Router, 1)(_X_TOBE)
        assert idx.flatten().tolist() == [1, 0, 2, 1, 0], f'"To be" 5 个字挑的专家应该是 [1, 0, 2, 1, 0]，得到 {idx.flatten().tolist()}'
        assert torch.allclose(probs.sum(-1), torch.ones(5), atol=1e-6), "probs 每一行加起来应该是 1：沿最后一维做 softmax"
    _report("Router", [
        ('白板 1.2 节："T" 的概率 [0.074, 0.548, 0.045, 0.333]，挑 1 个是专家 1，权重 0.548', hand),
        ('挑 2 个是专家 1 和 3；"To be" 挑的是 [1, 0, 2, 1, 0]', two),
        ("没有用现成的 softmax、线性层", _rule(Router))])

def _ref_moe(moe, x):
    flat = x.reshape(-1, x.shape[-1])
    weights, idx, _ = moe.router(flat)
    rows = [sum(weights[i, j] * moe.experts[int(idx[i, j])](flat[i]) for j in range(idx.shape[1])) for i in range(flat.shape[0])]
    return torch.stack(rows).reshape(x.shape)

def check_moe(MoE):
    def one():
        torch.manual_seed(0)
        moe = MoE(16, 24, n_experts=1, top_k=1)
        x = torch.randn(2, 5, 16)
        out = moe(x)
        assert tuple(out.shape) == tuple(x.shape), f"输出形状应该和输入一样 {tuple(x.shape)}，得到 {tuple(out.shape)}：最后要 reshape 回去"
        assert torch.allclose(out, moe.experts[0](x), atol=1e-6), "1 个专家时，输出应该和这个专家（一个 SwiGLU）直接算的一样"
    def ref():
        torch.manual_seed(0)
        moe = MoE(16, 24, n_experts=4, top_k=2)
        x = torch.randn(3, 7, 16)
        out = moe(x)
        if not torch.allclose(out, _ref_moe(moe, x), atol=1e-5):
            flat = x.reshape(-1, 16)
            weights, idx, _ = moe.router(flat)
            no_w = torch.stack([sum(moe.experts[int(idx[i, j])](flat[i]) for j in range(2)) for i in range(flat.shape[0])])
            if torch.allclose(out.reshape(-1, 16), no_w, atol=1e-5):
                raise AssertionError("没有乘权重：每个专家的输出要乘上 weights[rows, slot, None] 再加回去")
            j_last = idx.argmax(dim=-1)
            last = torch.stack([moe.experts[int(idx[i, j_last[i]])](flat[i]) * weights[i, j_last[i]] for i in range(flat.shape[0])])
            if torch.allclose(out.reshape(-1, 16), last, atol=1e-5):
                raise AssertionError("每个字只剩下一个专家的输出：要用 out.index_add_ 把两个专家的输出加起来，不能用 out[rows] = … 覆盖")
            raise AssertionError("和一个字一个字算的结果不一致")
        x2 = x.clone()
        x2[1, 3] += 5.0
        changed = (moe(x2) - out).abs().amax(dim=-1) > 1e-6
        assert changed.sum().item() == 1 and changed[1, 3], "只改了一个字，只有这个字的输出应该变：每个字的路由和计算都是自己的"
    def chosen():
        torch.manual_seed(0)
        moe = MoE(16, 24, n_experts=4, top_k=1)
        seen = []
        for e, ex in enumerate(moe.experts):
            ex.register_forward_hook(lambda mod, inp, out, e=e: seen.append((e, inp[0].reshape(-1, 16).shape[0])))
        x = torch.randn(2, 10, 16)
        moe(x)
        total = sum(n for _, n in seen)
        assert total != 80, "每个专家把 20 个字全算了一遍（20 × 4 = 80 次）：只算挑中它的那些字，x[rows]"
        assert total == 20, f"20 个字、每个字挑 1 个专家，专家们一共应该算 20 个字，得到 {total}"
    def learns():
        torch.manual_seed(0)
        moe = MoE(16, 24, n_experts=4, top_k=1)
        (moe(torch.randn(2, 6, 16)) ** 2).sum().backward()
        g = moe.router.proj.weight.grad
        assert g is not None and g.abs().sum() > 1e-8, \
            "路由器没有梯度（或者小到只剩舍入误差）：输出要乘上 weights（路由器给的概率），路由器才知道该怎么改；" \
            "weights 不能 .detach()，也不能再归一化（k = 1 时归一化以后永远是 1）"
        assert moe.probs is not None and moe.idx is not None, "前向里要存下 self.probs, self.idx = probs, idx，算负载均衡 loss 要用"
        assert tuple(moe.probs.shape) == (12, 4) and tuple(moe.idx.shape) == (12, 1), \
            f"存下的 probs 应该是 [N, E] = [12, 4]，idx 是 [N, k] = [12, 1]，得到 {tuple(moe.probs.shape)}、{tuple(moe.idx.shape)}"
    _report("MoE.forward", [
        ("只有 1 个专家时，就是这个 SwiGLU", one),
        ("4 个专家挑 2 个，和一个字一个字算的一致；改一个字只影响它自己", ref),
        ("每个专家只算挑中它的字", chosen),
        ("路由器有梯度；probs、idx 存了下来", learns),
        ("没有用现成的 softmax、线性层", _rule(MoE))])

def check_load_balance(load_balance_loss, Router):
    def hand():
        _, idx, probs = _hand_router(Router, 1)(_X_TOBE)
        got = load_balance_loss(probs, idx, 4)
        assert got.dim() == 0, f"应该返回一个数，得到形状 {tuple(got.shape)}"
        assert abs(got.item() - 1.203) < 1e-3, \
            f'白板 1.4 节："To be" 的 f = [0.4, 0.4, 0.2, 0]，P = [0.338, 0.310, 0.209, 0.144]，loss = 1.203，得到 {got.item():.3f}'
    def ends():
        even = load_balance_loss(torch.full((8, 4), 0.25), torch.arange(8).remainder(4).view(8, 1), 4)
        assert abs(even.item() - 1.0) < 1e-6, f"分得完全平均（f、P 都是 1/4）时应该是 1，得到 {even.item():.4f}"
        one = torch.zeros(8, 4)
        one[:, 0] = 1.0
        full = load_balance_loss(one, torch.zeros(8, 1, dtype=torch.long), 4)
        assert abs(full.item() - 4.0) < 1e-6, f"全挤到专家 0（f = P = [1, 0, 0, 0]）时应该是 E = 4，得到 {full.item():.4f}"
    def topk2():
        torch.manual_seed(0)
        logits = torch.randn(10, 4, requires_grad=True)
        p = stable_softmax(logits)
        idx2 = p.topk(2, dim=-1).indices
        got = load_balance_loss(p, idx2, 4)
        f = torch.stack([(idx2 == e).float().sum() for e in range(4)]) / idx2.numel()
        expect = 4 * (f * p.mean(0)).sum()
        if abs(got.item() - 2 * expect.item()) < 1e-5:
            raise AssertionError("挑 2 个时大了一倍：f 要除以所有名额 N × k（idx.numel()），不是 N，f 加起来才是 1")
        assert abs(got.item() - expect.item()) < 1e-5, f"挑 2 个时和公式不一致：{got.item():.5f} vs {expect.item():.5f}"
        got.backward()
        assert logits.grad is not None and logits.grad.abs().sum() > 0, "梯度要能从 P（probs 的平均）传回去：P 不能 .detach()"
    _report("load_balance_loss", [
        ('白板 1.4 节："To be" 是 1.203', hand),
        ("分得完全平均是 1，全挤到一个专家是 4", ends),
        ("挑 2 个时按 N × k 个名额算；梯度能从 P 传回去", topk2)])

def check_train(MinimalLM, train_step):
    text = open(DATA, encoding="utf-8").read()
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text[:8000]))
    starts = [1000, 3000, 5000, 7000]
    x = torch.stack([data[i: i + 32] for i in starts])
    y = torch.stack([data[i + 1: i + 33] for i in starts])
    def basic():
        torch.manual_seed(0)
        m1 = MinimalLM(tok.vocab_size, 32, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=4, top_k=1)
        m2 = MinimalLM(tok.vocab_size, 32, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=4, top_k=1)
        m2.load_state_dict(m1.state_dict())
        o1, o2 = torch.optim.SGD(m1.parameters(), lr=1.0), torch.optim.SGD(m2.parameters(), lr=1.0)
        r = train_step(m1, o1, x, y, lr=0.0, aux_coef=0.0, max_norm=1e9)
        assert isinstance(r, tuple) and len(r) == 3 and all(isinstance(v, float) for v in r), \
            f"应该返回 (交叉熵, 负载均衡 loss, 梯度长度) 三个普通的数（用 .item()），得到 {r!r}"
        assert abs(r[0] - math.log(tok.vocab_size)) < 0.1, f"刚初始化时交叉熵应该接近 ln 65 = 4.17，得到 {r[0]:.3f}"
        assert 1.8 <= r[1] < 8.0, f"刚初始化时每层的负载均衡 loss 接近 1，2 层加起来应该接近 2，得到 {r[1]:.3f}"
        assert o1.param_groups[0]["lr"] == 0.0, "没有把 lr 写进 opt.param_groups"
        r2 = train_step(m2, o2, x, y, lr=0.0, aux_coef=100.0, max_norm=1e9)
        g1 = m1.blocks[0].mlp.router.proj.weight.grad
        g2 = m2.blocks[0].mlp.router.proj.weight.grad
        assert g1 is not None and g2 is not None, "路由器没有梯度"
        assert not torch.allclose(g1, g2), "aux_coef 从 0 换成 100，路由器的梯度没变：loss 要加上 aux_coef × model.aux_loss()"
        m3 = MinimalLM(tok.vocab_size, 32, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=4, top_k=1)
        m3.load_state_dict(m1.state_dict())
        ce3 = cross_entropy(m3(x), y)
        aux3 = m3.aux_loss()
        assert abs(r2[0] - ce3.item()) < 1e-4, \
            f"第一个返回值应该是交叉熵 {ce3.item():.4f}，得到 {r2[0]:.4f}：返回 ce.item()，不是总 loss（总 loss 里有 aux_coef × aux）"
        assert abs(r2[1] - aux3.item()) < 1e-4, \
            f"第二个返回值应该是各层负载均衡 loss 加起来 {aux3.item():.4f}，得到 {r2[1]:.4f}：model.aux_loss() 原样返回，不要再除"
        (100.0 * aux3).backward()
        g3 = m3.blocks[0].mlp.router.proj.weight.grad
        assert torch.allclose(g2 - g1, g3, rtol=1e-3, atol=1e-6), \
            "aux_coef = 100 比 aux_coef = 0 多出来的梯度，应该正好是 100 × model.aux_loss() 的梯度：loss = ce + aux_coef × aux，aux 不要除以层数，也不要 .detach()"
    def overfit():
        torch.manual_seed(0)
        model = MinimalLM(tok.vocab_size, 64, n_layers=2, n_heads=8, n_kv_heads=2, n_experts=4, top_k=1)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        losses = [train_step(model, opt, x, y, lr=lr_at(s, 3e-3, 10, 150))[0] for s in range(150)]
        assert losses[-1] < 0.1, f"同一个 batch 训练 150 步，交叉熵应该压到 0.1 以下，得到 {losses[-1]:.3f}"
    def device():
        if DEV == "cpu":
            return
        torch.manual_seed(0)
        cpu = MinimalLM(65, 32, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=4, top_k=1)
        acc = MinimalLM(65, 32, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=4, top_k=1)
        acc.load_state_dict(cpu.state_dict())
        acc = acc.to(DEV)
        xx, yy = torch.randint(0, 65, (2, 16)), torch.randint(0, 65, (2, 16))
        l1 = train_step(cpu, torch.optim.AdamW(cpu.parameters()), xx, yy, lr=1e-3)[0]
        l2 = train_step(acc, torch.optim.AdamW(acc.parameters()), xx.to(DEV), yy.to(DEV), lr=1e-3)[0]
        assert abs(l1 - l2) < 1e-3, f"同样的模型和 batch，{DEV} 上的 loss {l2:.5f} 和 CPU 上的 {l1:.5f} 应该差不多"
    _report("train_step", [
        ("返回交叉熵、各层负载均衡 loss 的和、梯度长度；loss 里加上了 aux_coef × 负载均衡 loss", basic),
        ("同一个 batch 训练 150 步，交叉熵压到 0.1 以下", overfit),
        (f"能放到 {DEV} 上训练" if DEV != "cpu" else "（没有 GPU，跳过 GPU 上的检查）", device),
        ("没有用现成的交叉熵、梯度裁剪", _rule(train_step))])

print("检查工具已就绪。")
'''

WARMUP = r'''
# ① 白板 1.1 节：Day 6 的模型里，MLP 占多少参数
per_layer = 3 * 128 * 352
print(f"一层 SwiGLU：3 × 128 × 352 = {per_layer:,}；6 层 {6 * per_layer:,}，占 1,067,712 的 {6 * per_layer / 1_067_712:.0%}")

# ② 白板 1.2 节：字 "T" 是辅音、大写，x = [元音, 辅音, 空格或标点, 大写] = [0, 1, 0, 1]
W_r = torch.tensor([[2.0, 0, 0, 0.5], [0, 2, 0, 0.5], [0, 0, 2, 0], [0, 0, 0, 2]])   # 4 个专家，一行一个
x = torch.tensor([0.0, 1, 0, 1])
z = W_r @ x
p = stable_softmax(z)
print("\n打分：", z.tolist(), " 概率：", [round(v, 3) for v in p.tolist()])
w, i = p.topk(2)
print("挑 2 个：专家", i.tolist(), "权重", [round(v, 3) for v in w.tolist()], f"加起来 {w.sum():.3f}（不归一化）")

# ③ 白板 1.3、1.4 节："To be" 5 个字，各挑 1 个
feat = {"T": [0, 1, 0, 1], "o": [1, 0, 0, 0], " ": [0, 0, 1, 0], "b": [0, 1, 0, 0], "e": [1, 0, 0, 0]}
X = torch.tensor([feat[c] for c in "To be"], dtype=torch.float)
P = stable_softmax(X @ W_r.T)          # [5, 4]
pick = P.argmax(dim=-1)
print("\n挑中的专家：", pick.tolist())
for e in range(4):
    print(f"  专家 {e}：位置 {torch.where(pick == e)[0].tolist()}")
f = torch.bincount(pick, minlength=4).float() / 5
print("f =", f.tolist(), " P =", [round(v, 3) for v in P.mean(0).tolist()])
print(f"负载均衡 loss = 4 × Σ f × P = {4 * (f * P.mean(0)).sum():.3f}；完全平均是 1，全挤到一个是 4")
'''

COMMON = r'''
text = open(DATA, encoding="utf-8").read()
tok = CharTokenizer(text)
V = tok.vocab_size
data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
B, T, MAX_LR, WARMUP = 32, 128, 3e-3, 100
D, H_SMALL, N_EXPERTS = 128, 88, 4   # 小 SwiGLU 的中间层 88 维：Day 6 的 352 维分成 4 份

def get_batch(split, B=32, T=64):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    x = torch.stack([d[i:i + T] for i in ix])
    y = torch.stack([d[i + 1:i + T + 1] for i in ix])
    return x.to(DEV), y.to(DEV)

@torch.no_grad()
def val_loss(model, iters=50, T=128, split="val"):
    """估 loss：固定取同样的 50 个 batch 求平均。默认在验证集上；split="train" 在训练集上。"""
    state = torch.get_rng_state()
    torch.manual_seed(1)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(split, T=T)
        total += cross_entropy(model(x), y).item()
    torch.set_rng_state(state)
    return total / iters

def pad(s, width, right=False):
    """按显示宽度补空格（一个汉字占两格），表格才能对齐。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return " " * (width - w) + s if right else s + " " * (width - w)

def show(c):
    return {" ": "␣", "\n": "↵"}.get(c, c)

def n_params(model):
    return sum(p.numel() for p in model.parameters())

def active_params(model):
    """每个字用到的参数：每层只算 top_k 个专家。"""
    total = n_params(model)
    for blk in model.blocks:
        if hasattr(blk.mlp, "experts"):
            per = sum(p.numel() for p in blk.mlp.experts[0].parameters())
            total -= per * (len(blk.mlp.experts) - blk.mlp.router.top_k)
    return total

def loads(model):
    """最近一次前向，每一层每个专家分到几成的字。"""
    out = []
    for blk in model.blocks:
        idx = blk.mlp.idx.reshape(-1)
        out.append((torch.bincount(idx, minlength=len(blk.mlp.experts)).float() / idx.numel()).tolist())
    return out

def train(model, steps, step_fn, log_every, label):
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
        recent.append(step_fn(model, opt, x, y, lr_at(step, MAX_LR, WARMUP, steps, MAX_LR / 10)))
    return hist

ck = torch.load(CKPT, map_location="cpu")
day6 = Day6LM(**ck["config"])
day6.load_state_dict(ck["model"])
day6 = day6.to(DEV).eval()
print(f"训练集 {len(train_data):,} 个字，验证集 {len(val_data):,} 个字；设备 {DEV}；Day 6 的模型已载入")
'''

TRAIN = r'''
STEPS = 2000          # ← 只有 CPU 时可以先改成 500，看个大概
log_every = max(STEPS // 8, 1)
torch.manual_seed(0)
small = Day6LM(V, D, n_layers=6, n_heads=8, n_kv_heads=2, hidden_dim=H_SMALL).to(DEV)
torch.manual_seed(0)
moe = MinimalLM(V, D, n_layers=6, n_heads=8, n_kv_heads=2, n_experts=N_EXPERTS, top_k=1, hidden_dim=H_SMALL).to(DEV)
print("   " + pad("", 10) + pad("参数", 12, True) + pad("每个字用到的", 16, True))
for name, mod in [("小 dense", small), ("MoE", moe), ("Day 6", day6)]:
    print("   " + pad(name, 10) + f"{n_params(mod):>12,}" + f"{active_params(mod):>16,}")
print()
h_small = train(small, STEPS, lambda md, o, x, y, lr: day6_train_step(md, o, x, y, lr)[0], log_every, pad("小 dense", 9))
print()
aux_hist = []
def moe_step(md, o, x, y, lr):
    ce, aux, _ = train_step(md, o, x, y, lr)
    aux_hist.append(aux / len(md.blocks))
    return ce
h_moe = train(moe, STEPS, moe_step, log_every, pad("MoE", 9))
print(f"\n   训练完，三个模型在同样的 50 个 batch 上算 loss（每段 {T} 个字）：")
print("     " + pad("", 10) + pad("训练集", 10, True) + pad("验证集", 10, True) + pad("差", 8, True))
for name, mod in [("小 dense", small), ("MoE", moe), ("Day 6", day6)]:
    tr_, va_ = val_loss(mod, split="train"), val_loss(mod)
    print("     " + pad(name, 10) + f"{tr_:>10.3f}{va_:>10.3f}{va_ - tr_:>8.3f}")
print(f"   训练用时：小 dense {h_small[-1][3]:.0f} 秒，MoE {h_moe[-1][3]:.0f} 秒")
print(f"   MoE 的负载均衡 loss（每层平均）：开头 {aux_hist[0]:.3f}，最后 100 步 {sum(aux_hist[-100:]) / len(aux_hist[-100:]):.3f}")
'''

NOAUX = r'''
NO_AUX_STEPS = min(STEPS, 300)
torch.manual_seed(1)
xv, _ = get_batch("val", B=B, T=T)
with torch.no_grad():
    moe(xv)
L_on = loads(moe)
torch.manual_seed(0)
moe0 = MinimalLM(V, D, n_layers=6, n_heads=8, n_kv_heads=2, n_experts=N_EXPERTS, top_k=1, hidden_dim=H_SMALL).to(DEV)
opt0 = torch.optim.AdamW(moe0.parameters(), lr=MAX_LR)
torch.manual_seed(0)
for step in range(NO_AUX_STEPS):
    x, y = get_batch("train", B=B, T=T)
    train_step(moe0, opt0, x, y, lr_at(step, MAX_LR, WARMUP, STEPS, MAX_LR / 10), aux_coef=0.0)   # ← 不加负载均衡
with torch.no_grad():
    moe0(xv)
L_off = loads(moe0)
fmt = lambda v: "[" + ", ".join(f"{t:.2f}" for t in v) + "]"
print("每一层每个专家分到几成的字（验证集上的一个 batch）：")
print("   " + pad("", 8) + pad(f"加负载均衡（{STEPS} 步）", 30) + pad(f"不加（{NO_AUX_STEPS} 步）", 30))
for i in range(len(L_on)):
    print("   " + pad(f"第 {i + 1} 层", 8) + pad(fmt(L_on[i]), 30) + pad(fmt(L_off[i]), 30))
'''

SPEC = r'''
n_chunk = len(val_data) // T
X3 = val_data[: n_chunk * T].view(n_chunk, T).to(DEV)
counts = torch.zeros(len(moe.blocks), N_EXPERTS, V)     # [层, 专家, 字]：多少次
with torch.no_grad():
    for s in range(0, n_chunk, 64):
        chunk = X3[s:s + 64]
        moe(chunk)
        for i, blk in enumerate(moe.blocks):
            e = blk.mlp.idx.reshape(-1).cpu()
            counts[i].index_put_((e, chunk.reshape(-1).cpu()), torch.ones(e.numel()), accumulate=True)
groups = {"小写元音": "aeiou", "小写辅音": "bcdfghjklmnpqrstvwxyz", "大写字母": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
          "空格": " ", "换行": "\n", "标点": ",.;:!?'-&$3"}
LAYER = 0             # ← 第几层（从 0 数）：0 是第 1 层，5 是第 6 层
print(f"第 {LAYER + 1} 层：每一类字，分到各个专家的比例")
print("  " + pad("", 10) + "".join(pad(f"专家 {e}", 9, True) for e in range(N_EXPERTS)))
for g, chars in groups.items():
    c = counts[LAYER][:, [tok.stoi[ch] for ch in chars if ch in tok.stoi]].sum(1)
    print("  " + pad(g, 10) + "".join(f"{v:>9.0%}" for v in (c / c.sum()).tolist()))
print("每个专家最常管的字（按次数）：")
for e in range(N_EXPERTS):
    top = counts[LAYER][e].topk(8)
    share = counts[LAYER][e].sum() / counts[LAYER].sum()
    print(f"  专家 {e}（{share:.0%}）：" + " ".join(show(tok.itos[int(j)]) for j, v in zip(top.indices, top.values) if v > 0))
'''

SOLUTION_CELL = ('#@title 参考答案（先自己写！） { display-mode: "form" }\n'
                 'show_solution = False   # 改成 True 再运行这个单元\n\n'
                 f"SOLUTION = r'''\n{dm}\n'''\n\n"
                 'print(SOLUTION if show_solution else "把 show_solution 改成 True 再运行，就能看到参考答案。")')

# 实验结果的讲解：你跑出来的数和参考答案不会一模一样，这里写的是"约"，括号里是参考答案在一台 Mac（MPS）上的结果
TEXT = {
    "train": '''
- **MoE 和小 dense 的验证集 loss 都约 1.54，分不出高下。** 同样的设置我们跑了三次：MoE 1.537、1.542、1.549，小 dense 1.545、1.542、1.540。就算随机种子一样，GPU、MPS 上每次算的顺序也有一点点不同，最后会差 0.01 左右，你跑出来谁高谁低都正常。
- **每次都一样的是训练集：** MoE 的训练集 loss 比小 dense 低一点（约 1.26 对 1.27）。多放的 3 份专家记住了更多训练集，可没变成对新文本的本事。
- **看表里的"差"：** Day 6 的训练集比 MoE 又低 0.08 左右，验证集（1.532）只低一点：多出来的本事大半也用来背书了。Tiny Shakespeare 只有 100 万个字，每个字看了 8 遍。真的大模型有几万亿个字，参数多学到的东西才都用得上。所以 MoE 在大模型里很划算，在这里占不到便宜。
- **每个字算的一样多，MoE 却慢了一倍多**（我们跑的：95 秒对 214 秒）。模型这么小，乘法本身很快，时间都花在零碎的事上：路由、按专家挑出那几行、4 次小矩阵乘法、`index_add_` 加回去。大模型的矩阵大，这些开销才不算什么。
- **负载均衡 loss 每层约 1.00：** 几乎完全平均。
''',
    "noaux": '''
- **加了负载均衡：** 每一层 4 个专家都在 25% 上下。
- **不加，才 300 步：** 有的层六七成的字挤到一个专家，有的专家只分到 1%–2%（我们跑的一次：第 4 层七成多挤到了一个专家）。哪一层、哪个专家最挤，每次跑都不一样。就是白板 1.4 节说的"越用越好用"。
- 我们试过不加负载均衡训练满 2000 步：第 1 层九成左右的字挤在同一个专家，到最后也没散开。
''',
    "spec": '''
- **第 1 层分得很清楚：** 空格、换行几乎全去各自的一个专家；辅音、元音也各有偏爱的专家（我们跑的：空格 98%、换行 100% 各去一个专家）。没人告诉路由器什么是元音，是它自己学出来的。专家的编号没有意义，每次跑都不一样。
- **到第 6 层就混在一起了：** 第 1 层的残差流里几乎只有"这个字是什么"；到第 6 层，装的是"前文说了什么、下一个字该是什么"，路由器按这些来分，按字的种类就看不出来了。
''',
}
GOALS = '''- MoE 每个字算的和小 dense 一样多，训练集 loss 低一点，验证集上分不出高下，训练却慢了一倍多
- 不加负载均衡，300 步就有一层六七成的字挤到一个专家
- 没人教，第 1 层的专家自己分了工：空格、换行、元音、辅音各有各的专家'''
DEVICE_NOTE = ('第 6 步要训练两个模型，有 GPU 或 Apple 芯片约 6 分钟（Colab 里选"运行时 → 更改运行时类型 → GPU"）；'
               '只有 CPU 时，把第 6 步的 `STEPS` 改成 500，约 5 分钟（2000 步要 20 分钟以上）。')
WRAP = '''**今天学到了什么？**

- 参数和计算分开：E 个专家，参数是 E 份，每个字只算挑中的 k 份。
- 路由器就是一个线性层 + softmax + 挑最大的 k 个。输出要乘上权重，路由器才学得到东西。
- 按专家分组算：每个专家把分到的字摞起来一次算完，再用 `index_add_` 加回去；没挑中的专家一个乘法也不做。
- 负载均衡 loss E × Σ f × P：不加它，专家会挤在一起，多放的参数白放。
- 专家的分工是自己学出来的：第 1 层按字的种类分，越往后越看不出来。

**动手试试：** 命令行版 `train_moe.py` 有现成的参数：`--top-k 2`（每个字挑 2 个）、`--experts 16`、`--hidden 352`（每个专家和 Day 6 的一样大）、`--aux-coef 1`。参考结果在 `docs/moe.html` 的"课后"。'''
FILL = {"{{GOALS}}": GOALS, "{{TRAIN_MIN}}": "6 分钟", "{{DEVICE_NOTE}}": DEVICE_NOTE, "{{WRAP}}": WRAP}


def build(filled: bool):
    t = (lambda k: SOL[k]) if filled else (lambda k: TODO[k])
    cells = [
        md('''
# Codelab · 加餐：混合专家（MoE）

这是加餐教程（`docs/moe.html`）的动手部分。白板讲解（14 分钟）先按教程讲完，再从这里开始。做完 Day 6 再来。

**做法：** 和前几天一样，每一步先读说明，把 TODO 填完，再运行下面的检查单元。全部 ✅ 再进入下一步。

**你将构建：** 路由器（给每个字挑专家）；MoE 层（按专家分组算，每个字只算挑中的专家）；负载均衡 loss；带辅助 loss 的一步训练。

**你将看到：**
{{GOALS}}

| 步 | 内容 | 时间 |
|---|---|---|
| 0 | 准备环境（下载 Day 6 训练好的模型） | 1 分钟 |
| 1 | 热身：把白板上的手算跑一遍 | 2 分钟 |
| 2 | TODO 1：Router | 3 分钟 |
| 3 | TODO 2：MoE.forward | 8 分钟 |
| 4 | TODO 3：load_balance_loss | 4 分钟 |
| 5 | TODO 4：train_step | 3 分钟 |
| 6 | 正式训练：小 dense、MoE、Day 6 | {{TRAIN_MIN}} |
| 7 | 不加负载均衡 | 1 分钟 |
| 8 | 专家分工 | 1 分钟 |
| 9 | 收尾 | 2 分钟 |

**设备：** {{DEVICE_NOTE}}

**规则：** 路由器的 softmax 用 Day 1 的 `stable_softmax`，线性层用 Day 2 的 `ManualLinear`；前几天的规则照旧（不能用现成的 softmax、线性层、交叉熵、梯度裁剪）。`torch.topk`、`torch.where`、`index_add_`、`torch.bincount` 可以用。检查单元会核对这一点。
'''),
        md('''
## 全景：今天只换掉 Block 里的 MLP

```
Day 6：  x ─► RMSNorm ─► SwiGLU ─────────────────────────────────────────► + x
今天：   x ─► RMSNorm ─► 路由器（TODO 1）─► 每个字挑 k 个专家 ─► 按专家分组算（TODO 2）─► + x
                          └► probs、idx ─► 负载均衡 loss（TODO 3）─► 加进训练的 loss（TODO 4）
```

| | 参数（存多少） | 每个字算多少 |
|---|---|---|
| Day 6：1 个 SwiGLU | 1 份 | 1 份 |
| MoE：E 个专家，每个字挑 k 个 | E 份 | k 份 |
'''),
        md('''
## 第 0 步：准备环境 ⏱ 1 分钟

- **本地：** `cd mini-transformer && git pull`，然后 `.venv/bin/jupyter lab moe_codelab.ipynb`。建议先复制一份 `moe_boxuan.ipynb` 在副本里做，`git pull` 时不会冲突。
- **Google Colab：** "文件 → 上传笔记本"，上传这个文件。语料和 Day 6 训练好的模型（`data/day6_model.pt`，约 4 MB）会自动下载。

依次运行下面三个单元：环境、Day 1–6 的部件、检查工具。后两个在 Colab 里代码默认折叠。
'''),
        code(SETUP),
        code(PARTS, cellView="form"),
        code(CHECKS, cellView="form"),
        md('''
## 第 1 步：热身 ⏱ 2 分钟

把白板上的手算跑一遍，和你在白板上算的对一下：
1. 1.1 节：Day 6 的模型里，6 层 SwiGLU 占了多少参数。
2. 1.2 节：字 "T" 的打分 [0.5, 2.5, 0, 2]，概率 [0.074, 0.548, 0.045, 0.333]；挑 2 个是专家 1 和 3。
3. 1.3、1.4 节："To be" 5 个字挑的专家，按专家分组；负载均衡 loss 1.203。
'''),
        code(WARMUP),
        md("## 第 2 步：Router ⏱ 3 分钟\n\n**TODO 1：** " + HINT["todo1"]),
        code(t("todo1"), codelab="todo1"),
        code("check_router(Router)"),
        md("## 第 3 步：MoE.forward ⏱ 8 分钟\n\n**TODO 2：** " + HINT["todo2"]),
        code(t("todo2"), codelab="todo2"),
        code("check_moe(MoE)"),
        md("## 第 4 步：load_balance_loss ⏱ 4 分钟\n\n**TODO 3：** " + HINT["todo3"]),
        code(t("todo3"), codelab="todo3"),
        code("check_load_balance(load_balance_loss, Router)"),
        md("## 第 5 步：train_step ⏱ 3 分钟\n\n先运行下面这个现成的单元（Block 和 MinimalLM），再写 train_step。\n\n**TODO 4：** " + HINT["todo4"]),
        code(MODEL),
        code(t("todo4"), codelab="todo4"),
        code("check_train(MinimalLM, train_step)"),
        md('''
## 第 6 步：正式训练 ⏱ {{TRAIN_MIN}}

三个模型，结构都是 Day 6 的（6 层、d_model = 128、8 个 Q 头、2 个 KV 头），只有 MLP 不一样：

| 模型 | 每层的 MLP | 每个字算多少 | 参数 |
|---|---|---|---|
| 小 dense | 1 个 SwiGLU，中间层 88 维 | 1 份 | 少 |
| MoE | 4 个同样的 SwiGLU（专家），每个字挑 1 个 | 1 份 | 和 Day 6 一样多 |
| Day 6 | 1 个 SwiGLU，中间层 352 维 = 4 × 88 | 4 份 | 和 MoE 一样多 |

小 dense 和 MoE 现在训练，和 Day 6 一样 2000 步；Day 6 的模型不重新训练，用 `data/day6_model.pt`。

> **停一下，先猜：** MoE 的验证集 loss 会落在哪儿？更像小 dense，还是更像 Day 6？谁训练得快？

先运行下一个单元，准备数据、几个小工具，载入 Day 6 的模型。
'''),
        code(COMMON),
        code(TRAIN),
        md(TEXT["train"].strip()),
        md('''
## 第 7 步：不加负载均衡 ⏱ 1 分钟

同样的 MoE，训练时 `aux_coef = 0`，只训练 300 步：塌缩来得很快，不用训练完。

> **停一下，先猜：** 哪一层最容易挤在一起？
'''),
        code(NOAUX),
        md(TEXT["noaux"].strip()),
        md('''
## 第 8 步：专家分工 ⏱ 1 分钟

没人告诉专家该管什么。拿第 6 步训练好的 MoE 跑一遍整个验证集，数一数每个字被送到了哪个专家。把 `LAYER` 改成 5，再看第 6 层。
'''),
        code(SPEC),
        md(TEXT["spec"].strip()),
        md('''
## 第 9 步：收尾 ⏱ 2 分钟

{{WRAP}}
'''),
        md('''
## 完成 🎉

同样的内容也有 `.py` 版本：`moe_skeleton.py`、`test_moe.py`、`train_moe.py`。课后可以打开 `docs/moe_guide.html`，看参考答案的逐行精讲。
'''),
        code(SOLUTION_CELL, cellView="form"),
    ]
    for c in cells:
        if c.cell_type == "markdown":
            for k, v in FILL.items():
                c.source = c.source.replace(k, v)
            assert "{{" not in c.source, c.source[:200]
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
