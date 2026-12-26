"""生成 day6_codelab.ipynb（学生版）；加 --filled 再生成一份填好参考答案的，用来从头跑一遍做验证。

用法（在仓库根目录）：
    python tools/build_day6_codelab.py
    python tools/build_day6_codelab.py --filled /tmp/day6_filled.ipynb
"""
import argparse
import re
from pathlib import Path

import nbformat as nbf

DAY = "day6"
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
# 前几天的 MinimalLM 按名字找 Block、MultiHeadAttention；今天会定义新的，所以前几天的改名，Day3LM … Day5LM 才不会用错
d3 = re.sub(r"\bBlock\b", "Day3Block", d3)
d4 = re.sub(r"\bBlock\b", "Day4Block", d4)
d4 = re.sub(r"\bMultiHeadAttention\b", "Day4MHA", d4)
d5 = re.sub(r"\bBlock\b", "Day5Block", d5)
d5 = re.sub(r"\bMultiHeadAttention\b", "Day5MHA", d5)
d6 = body_of(f"{repo}/solutions/day6_solution.py")
skel = body_of(f"{repo}/day6_skeleton.py")


def grab(name, src=d6):
    m = re.search(rf"^(class|def) {name}\b.*?(?=^(class|def) |\Z)", src, re.S | re.M)
    return m.group(0).strip()


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s, **meta):
    c = nbf.v4.new_code_cell(s.strip("\n"))
    c.metadata.update(meta)
    return c


# ---------------------------------------------------------------- TODO 单元：学生版取自 day6_skeleton.py，填好的取自参考答案
TODO = {
    "todo1": grab("cross_entropy", skel),
    "todo2": grab("Block", skel),
    "todo3": grab("lr_at", skel),
    "todo4": grab("clip_grad_norm", skel) + "\n\n\n" + grab("train_step", skel),
}
SOL = {
    "todo1": grab("cross_entropy"),
    "todo2": grab("Block"),
    "todo3": grab("lr_at"),
    "todo4": grab("clip_grad_norm") + "\n\n\n" + grab("train_step"),
}
for k in TODO:
    assert "raise NotImplementedError" in TODO[k] and "raise NotImplementedError" not in SOL[k], k

MHA = '# 现成的：Day 5 的多头注意力，只多了一行，把 cos、sin 表搬到 x 所在的设备上。运行即可\n' + grab("MultiHeadAttention", skel)
MODEL = ('# 现成的：Day 5 的模型，blocks 换成今天的 Block，多了一个参数 norm_pos。运行即可\n'
         + grab("MinimalLM", skel) + '\n\n\nprint("MinimalLM 已就绪。")')

# 每个 TODO 的讲解取自 docs/day6.md 的"二、写代码"，和网页版一致
_doc = open(f"{repo}/docs/day6.md", encoding="utf-8").read()
_code = _doc[_doc.index("## 二、写代码"): _doc.index("## 三、验收")]
HINT = {}
for i, part in enumerate(re.split(r"^### TODO \d.*\n", _code, flags=re.M)[1:], start=1):
    part = part.split("\n---")[0]
    part = re.sub(r"\n`MultiHeadAttention`、`MinimalLM` 是现成的.*", "", part, flags=re.S)
    HINT[f"todo{i}"] = part.replace("测试会", "检查会").strip()
assert len(HINT) == 4, HINT.keys()

# ---------------------------------------------------------------- 共用的单元
SETUP = r'''
import math, os, time, unicodedata, urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F   # 只在检查里借用，用来和你写的交叉熵对答案

if torch.cuda.is_available():
    DEV = "cuda"                   # NVIDIA 显卡（Colab 里选 "运行时 → 更改运行时类型 → GPU"）
elif torch.backends.mps.is_available():
    DEV = "mps"                    # Apple 芯片的 GPU
else:
    DEV = "cpu"

DATA = "data/tinyshakespeare.txt"
if not os.path.exists(DATA):       # 在 Colab 里第一次运行时自动下载语料
    os.makedirs("data", exist_ok=True)
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", DATA)
print("PyTorch", torch.__version__, "| 设备", DEV, "| 语料", f"{os.path.getsize(DATA):,}", "字节")
'''

PARTS = ('#@title Day 1–5 的部件（已经写好，运行即可） { display-mode: "form" }\n'
         "# 分词器、Embedding、softmax、生成循环、线性层、RMSNorm、SwiGLU、Day 3 的 attention、Day 4 的拆头合头、repeat_kv、\n"
         "# 多头注意力、Day 5 的 RoPE，和 solutions/ 里的参考答案一样\n\n"
         + d1 + "\n\n\nDay1LM = MinimalLM\n\n\n" + d2 + "\n\n\nDay2LM = MinimalLM\n\n\n" + d3
         + "\n\n\nDay3LM = MinimalLM\n\n\n" + d4 + "\n\n\nDay4LM = MinimalLM\n\n\n" + d5
         + "\n\n\nDay5LM = MinimalLM   # 今天的 MinimalLM 会继承它；Day 5 的多头注意力叫 Day5MHA，Block 叫 Day5Block\n"
         'print("Day 1–5 的部件已就绪。")')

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
                  "logsumexp", "cross_entropy", "CrossEntropyLoss", "nll_loss", "NLLLoss",
                  "clip_grad_norm_", "clip_grad_value_", "lr_scheduler"}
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
    """在函数源码里找现成的实现：F.cross_entropy、torch.logsumexp、clip_grad_norm_、lr_scheduler、softmax、nn.Linear……"""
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

def check_cross_entropy(cross_entropy):
    def hand():
        got = cross_entropy(torch.tensor([[2.0, 1.0, 0.0]]), torch.tensor([0]))
        assert got.dim() == 0, f"应该返回一个数（0 维张量），得到形状 {tuple(got.shape)}：最后要对所有位置求平均"
        assert abs(got.item() - 0.408) < 1e-3, f"logits [2, 1, 0]、答案是第 0 个，loss = −ln 0.665 = 0.408，得到 {got.item():.3f}"
        got2 = cross_entropy(torch.tensor([[2.0, 1.0, 0.0]]), torch.tensor([2])).item()
        assert abs(got2 - 2.408) < 1e-3, f"答案是第 2 个时，loss = −ln 0.090 = 2.408，得到 {got2:.3f}"
    def match():
        torch.manual_seed(0)
        B, T, V = 4, 16, 65
        a = (torch.randn(B, T, V) * 3).requires_grad_(True)
        b = a.detach().clone().requires_grad_(True)
        y = torch.randint(0, V, (B, T))
        out = cross_entropy(a, y)
        expect = F.cross_entropy(b.reshape(-1, V), y.reshape(-1))
        assert abs(out.item() - expect.item() * B * T) > 1e-2, "求了和，应该求平均：loss 是每个位置 −ln p 的平均，不同大小的 batch 才能比较"
        assert abs(out.item() + expect.item()) > 1e-3, "正负号反了：loss = lse − picked（−ln p），是正数"
        assert abs(out.item() - expect.item()) < 1e-5, f"和 F.cross_entropy 不一致：{out.item():.6f} vs {expect.item():.6f}"
        out.backward(); expect.backward()
        assert torch.allclose(a.grad, b.grad, atol=1e-6), "梯度和 F.cross_entropy 不一致"
    def stable():
        big = torch.tensor([[1000.0, 0.0, 0.0], [0.0, 1000.0, -1000.0]])
        out = cross_entropy(big, torch.tensor([0, 2]))
        assert torch.isfinite(out), "logits 有 1000 时得到了 inf 或 nan：exp 之前要先减掉每一行的最大值"
        assert abs(out.item() - 1000.0) < 1e-3, f"第一行 loss ≈ 0，第二行 ≈ 2000，平均 1000，得到 {out.item():.3f}"
        mixed = cross_entropy(torch.tensor([[1000.0, 0.0, 0.0], [-1000.0, -999.0, -998.0]]), torch.tensor([0, 2]))
        assert torch.isfinite(mixed) and abs(mixed.item() - 0.2038) < 1e-3, \
            "两行的最大值差很多时出错了：每一行减自己的最大值（max(dim=-1, keepdim=True)），不是整个 batch 的最大值"
        flat = cross_entropy(torch.zeros(5, 65), torch.arange(5))
        assert abs(flat.item() - math.log(65)) < 1e-5, f"65 个字一样可能时，loss 应该是 ln 65 = 4.174，得到 {flat.item():.4f}"
        sure = cross_entropy(torch.tensor([[0.0, 30.0, 0.0]]), torch.tensor([1]))
        assert 0 <= sure.item() < 1e-6, f"正确答案的概率接近 1 时，loss 应该接近 0，得到 {sure.item():.2e}"
    _report("cross_entropy", [("白板 1.1 节：[2, 1, 0]，答案第 0 个 0.408，第 2 个 2.408", hand),
                              ("[B, T, V] 的 logits：前向和梯度都和 F.cross_entropy 一致", match),
                              ("logits 有 1000 也不溢出；全一样时是 ln 65；很确定时接近 0", stable),
                              ("没有用现成的交叉熵、log_softmax、logsumexp", _rule(cross_entropy))])

_NAMES = {"pre": "Pre-Norm：x + F(Norm(x))", "post": "Post-Norm：Norm(x + F(x))", "olmo2": "OLMo 2：x + Norm(F(x))"}

def _ref_block(blk, x, pos):
    if pos == "pre":
        x = x + blk.attn(blk.attn_norm(x))
        return x + blk.mlp(blk.mlp_norm(x))
    if pos == "post":
        x = blk.attn_norm(x + blk.attn(x))
        return blk.mlp_norm(x + blk.mlp(x))
    x = x + blk.attn_norm(blk.attn(x))
    return x + blk.mlp_norm(blk.mlp(x))

def check_block(Block, MinimalLM):
    def pre():
        torch.manual_seed(0)
        b5 = Day5Block(64, 176, 8, 2)
        with torch.no_grad():   # 两个 Norm 的权重初始都是 1，换成不一样的，才分得出用的是哪一个
            b5.attn_norm.weight.copy_(torch.rand(64) + 0.5)
            b5.mlp_norm.weight.copy_(torch.rand(64) + 0.5)
        b6 = Block(64, 176, 8, 2, norm_pos="pre")
        b6.load_state_dict(b5.state_dict(), strict=True)
        x = torch.randn(2, 10, 64)
        with torch.no_grad():
            assert torch.allclose(b6(x), b5(x), atol=1e-6), "norm_pos=\"pre\" 时应该和 Day 5 的 Block 一模一样：x = x + F(Norm(x))；注意力那一半用 attn_norm，MLP 那一半用 mlp_norm"
    def others():
        torch.manual_seed(0)
        x = torch.randn(2, 10, 64) * 3
        for pos in ["post", "olmo2"]:
            torch.manual_seed(1)
            blk = Block(64, 176, 8, 2, norm_pos=pos)
            with torch.no_grad():
                blk.attn_norm.weight.copy_(torch.rand(64) + 0.5)
                blk.mlp_norm.weight.copy_(torch.rand(64) + 0.5)
                out = blk(x)
                if not torch.allclose(out, _ref_block(blk, x, pos), atol=1e-5):
                    for other in _NAMES:
                        if other != pos and torch.allclose(out, _ref_block(blk, x, other), atol=1e-5):
                            raise AssertionError(f"norm_pos=\"{pos}\" 写成了 {_NAMES[other]}。应该是 {_NAMES[pos]}")
                    raise AssertionError(f"norm_pos=\"{pos}\" 和参考写法不一致。应该是 {_NAMES[pos]}，注意力和 MLP 两半都要这样写；注意力那一半用 attn_norm，MLP 那一半用 mlp_norm")
        with torch.no_grad():
            rms = Block(64, 176, 8, 2, norm_pos="post")(x).pow(2).mean(-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3), "Post-Norm 每层最后一步是 RMSNorm，出口每个位置的 RMS 应该是 1"
    def stack():
        torch.manual_seed(0)
        m5 = Day5LM(65, 64, n_layers=4, n_heads=8, n_kv_heads=2)
        m6 = MinimalLM(65, 64, n_layers=4, n_heads=8, n_kv_heads=2)
        m6.load_state_dict(m5.state_dict(), strict=True)
        idx = torch.randint(0, 65, (2, 9))
        with torch.no_grad():
            assert torch.allclose(m6(idx), m5(idx), atol=1e-5), "4 层、norm_pos=\"pre\" 时应该和 Day 5 的模型一模一样"
        n = {pos: sum(p.numel() for p in MinimalLM(65, 64, n_layers=4, norm_pos=pos).parameters()) for pos in _NAMES}
        assert n["pre"] == n["olmo2"] == n["post"] + 64, "三种放法的 Norm 一样多，只是 Post-Norm 少一个 norm_f（64 个参数）"
        for pos in _NAMES:
            assert MinimalLM(65, 64, n_layers=4, norm_pos=pos).generate(idx[:, :3], max_new_tokens=20).shape == (2, 23)
    _report("Block", [("\"pre\"：和 Day 5 的 Block 一模一样", pre),
                      ("\"post\"、\"olmo2\"：和参考写法一致；Post-Norm 出口的 RMS 是 1", others),
                      ("叠 4 层：和 Day 5 的模型一样；三种放法都能生成", stack),
                      ("没有用现成的注意力或线性层", _rule(Block.forward))])

def check_lr_at(lr_at):
    f = lambda s: lr_at(s, 1e-3, 100, 1000, 1e-4)
    def table():
        assert f(0) != 0, "第 0 步的学习率是 0，这一步就白走了：预热要用 (step + 1) / warmup"
        expect = {0: 1e-5, 49: 5e-4, 99: 1e-3, 100: 1e-3, 550: 5.5e-4, 1000: 1e-4, 5000: 1e-4}
        got = {s: f(s) for s in expect}
        for s, v in expect.items():
            assert abs(got[s] - v) < 1e-9, f"第 {s} 步应该是 {v:g}，得到 {got[s]:g}。全部：{ {k: round(v, 7) for k, v in got.items()} }"
    def shape():
        seq = [f(s) for s in range(1001)]
        assert all(a < b for a, b in zip(seq[:99], seq[1:100])), "前 100 步应该一路升"
        assert all(a >= b for a, b in zip(seq[100:], seq[101:])), "第 100 步以后应该一路降"
        assert abs(lr_at(0, 1.0, 0, 10) - 1.0) < 1e-9, "warmup = 0 时，第 0 步就是 max_lr"
    _report("lr_at", [("白板 1.3 节的表：第 0 步 1e-5，第 99 步 1e-3，第 550 步 5.5e-4，第 1000 步以后 1e-4", table),
                      ("前 100 步一路升，之后一路降；warmup = 0 也能用", shape),
                      ("没有用 torch.optim.lr_scheduler", _rule(lr_at))])

_tiny = {}

def check_train(clip_grad_norm, train_step):
    def clip_hand():
        a, b = torch.zeros(2, requires_grad=True), torch.zeros(1, requires_grad=True)
        a.grad, b.grad = torch.tensor([3.0, 4.0]), torch.tensor([12.0])
        c = torch.zeros(3, requires_grad=True)   # 没有梯度的参数要跳过
        total = clip_grad_norm([a, b, c], 1.0)
        assert abs(float(total) - 13.0) < 1e-5, f"[3, 4] 和 [12] 拼起来长度是 13，应该返回裁剪之前的长度 13，得到 {float(total)}"
        assert torch.allclose(a.grad, torch.tensor([3 / 13, 4 / 13]), atol=1e-5) and torch.allclose(b.grad, torch.tensor([12 / 13]), atol=1e-5), \
            f"都乘 1/13：应该是 [0.231, 0.308] 和 [0.923]，得到 {a.grad.tolist()} 和 {b.grad.tolist()}。" \
            + ("梯度没变：要原地乘 g.mul_(coef)，g = g * coef 改不了 p.grad" if a.grad[0].item() == 3.0 else "")
        a.grad, b.grad = torch.tensor([0.3, 0.4]), torch.tensor([0.0])
        clip_grad_norm([a, b], 1.0)
        assert torch.allclose(a.grad, torch.tensor([0.3, 0.4])), "长度 0.5 没超过 1，梯度应该不变：系数最大只取 1，不放大"
    def clip_torch():
        torch.manual_seed(0)
        m1 = MinimalLM(65, 32, n_layers=2, n_heads=4, n_kv_heads=2)
        m2 = MinimalLM(65, 32, n_layers=2, n_heads=4, n_kv_heads=2)
        m2.load_state_dict(m1.state_dict())
        idx = torch.randint(0, 65, (2, 8))
        for mm in (m1, m2):
            (mm(idx) ** 2).mean().backward()
        t1 = clip_grad_norm(m1.parameters(), 0.01)    # 传进去的是生成器，也要能用
        t2 = torch.nn.utils.clip_grad_norm_(m2.parameters(), 0.01)
        assert abs(float(t1) - float(t2)) < 1e-4 * float(t2), f"总长度和 PyTorch 不一致：{float(t1):.5f} vs {float(t2):.5f}"
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            assert torch.allclose(p1.grad, p2.grad, atol=1e-7), "裁剪后的梯度和 torch.nn.utils.clip_grad_norm_ 不一致"
    def step():
        _tiny.clear()
        text = open(DATA, encoding="utf-8").read()
        tok = CharTokenizer(text)
        data = torch.tensor(tok.encode(text[:8000]))
        starts = [1000, 3000, 5000, 7000]             # 4 段，每段 32 个字
        x = torch.stack([data[i: i + 32] for i in starts])
        y = torch.stack([data[i + 1: i + 33] for i in starts])
        torch.manual_seed(0)
        model = MinimalLM(tok.vocab_size, 64, n_layers=2, n_heads=8, n_kv_heads=2)
        opt = torch.optim.AdamW(model.parameters(), lr=123.0)
        g, calls = train_step.__globals__, []
        real = g["clip_grad_norm"]
        g["clip_grad_norm"] = lambda params, max_norm: calls.append(max_norm) or real(params, max_norm)
        try:
            before = [p.detach().clone() for p in model.parameters()]
            r1 = train_step(model, opt, x, y, lr=0.0, max_norm=1e9)   # max_norm 很大，这两步不裁剪
            r2 = train_step(model, opt, x, y, lr=0.0, max_norm=1e9)
        except NotImplementedError:
            _tiny["todo"] = True
            raise
        except Exception:
            if calls and all(p.grad is None for p in model.parameters()):   # 调到了 clip_grad_norm，可一个梯度也没有
                raise AssertionError("算完 backward 以后梯度全没了：opt.zero_grad() 要放在 loss.backward() 之前，不然刚算好的梯度就被清掉了") from None
            raise
        finally:
            g["clip_grad_norm"] = real
        assert isinstance(r1, tuple) and len(r1) == 2 and all(isinstance(v, float) for v in r1), \
            f"应该返回 (loss, 梯度长度) 两个普通的数（用 .item()），得到 {r1!r}"
        assert opt.param_groups[0]["lr"] == 0.0, "没有把 lr 写进 opt.param_groups"
        assert all(torch.equal(a, p) for a, p in zip(before, model.parameters())), "学习率是 0，参数不应该变"
        assert calls == [1e9, 1e9], "train_step 里要调用 clip_grad_norm(model.parameters(), max_norm)，在 backward 之后、step 之前"
        assert abs(r1[0] - math.log(tok.vocab_size)) < 0.1, f"刚初始化时 loss 应该接近 ln 65 = 4.17，得到 {r1[0]:.3f}"
        assert r1[1] > 0, "梯度长度是 0：opt.zero_grad() 要放在 loss.backward() 之前，不然刚算好的梯度就被清掉了"
        assert abs(r2[1] - 2 * r1[1]) > 1e-3 * r1[1], "第二步的梯度长度翻倍了：backward 之前要 opt.zero_grad()，不然梯度会累加"
        assert abs(r2[1] - r1[1]) < 1e-4 * r1[1], "参数没变、batch 一样，两步的梯度长度应该一样"
        seen = []   # opt.step() 的时候，梯度有多长
        real_step = opt.step
        opt.step = lambda *a, **k: seen.append(math.sqrt(sum(float((p.grad ** 2).sum()) for p in model.parameters()
                                                             if p.grad is not None))) or real_step(*a, **k)
        try:
            train_step(model, opt, x, y, lr=0.0, max_norm=1e-3)
        finally:
            del opt.step
        assert seen, "train_step 里没有调用 opt.step()"
        assert seen[0] <= 1.001e-3, f"opt.step() 的时候梯度长度是 {seen[0]:.3g}，还没裁到 1e-3。先看上面两项（clip_grad_norm）过没过；都过了的话，clip_grad_norm 要放在 opt.step() 之前"
        _tiny.update(model=model, opt=opt, x=x, y=y)
    def overfit():
        if _tiny.get("todo"):
            raise NotImplementedError
        assert "model" in _tiny, "先把上一项改对"
        losses = [train_step(_tiny["model"], _tiny["opt"], _tiny["x"], _tiny["y"], lr=lr_at(s, 3e-3, 10, 150)) for s in range(150)]
        assert losses[-1][0] < 0.05, f"同一个 batch 训练 150 步，loss 应该压到接近 0（< 0.05），得到 {losses[-1][0]:.3f}"
    def device():
        if DEV == "cpu":
            return
        torch.manual_seed(0)
        cpu = MinimalLM(65, 64, n_layers=2, n_heads=8, n_kv_heads=2)
        acc = MinimalLM(65, 64, n_layers=2, n_heads=8, n_kv_heads=2)
        acc.load_state_dict(cpu.state_dict())
        acc = acc.to(DEV)
        x, y = torch.randint(0, 65, (2, 16)), torch.randint(0, 65, (2, 16))
        l1, _ = train_step(cpu, torch.optim.AdamW(cpu.parameters()), x, y, lr=1e-3)
        l2, _ = train_step(acc, torch.optim.AdamW(acc.parameters()), x.to(DEV), y.to(DEV), lr=1e-3)
        assert abs(l1 - l2) < 1e-3, f"同样的模型和 batch，{DEV} 上的 loss {l2:.5f} 和 CPU 上的 {l1:.5f} 应该差不多"
    _report("clip_grad_norm、train_step", [
        ("白板 1.4 节：[3, 4] 和 [12] 长度 13，裁到 1 都乘 1/13；不够长的不放大", clip_hand),
        ("和 torch.nn.utils.clip_grad_norm_ 一致", clip_torch),
        ("train_step：设学习率、清空旧梯度、裁剪；返回两个普通的数", step),
        ("同一个 batch 训练 150 步，loss 压到 0.05 以下", overfit),
        (f"能放到 {DEV} 上训练" if DEV != "cpu" else "（没有 GPU，跳过 GPU 上的检查）", device),
        ("没有用现成的梯度裁剪、交叉熵", _rule(clip_grad_norm, train_step))])

print("检查工具已就绪。")
'''

WARMUP = r'''
# ① 白板 1.1 节：logits = [2, 1, 0]，三个字是 空格、o、y
z = torch.tensor([2.0, 1.0, 0.0])
p = stable_softmax(z)
print("softmax：", [round(v, 3) for v in p.tolist()])
for t in range(3):
    print(f"  正确答案是第 {t} 个：loss = −ln {p[t]:.3f} = {-math.log(p[t]):.3f}")
lse = z.max() + torch.log(torch.exp(z - z.max()).sum())
print(f"lse = ln Σ e^z = {lse:.3f}；lse − z[0] = {lse - z[0]:.3f}，lse − z[2] = {lse - z[2]:.3f}：和上面一样，不用真的算 softmax")
print("梯度 = softmax − one-hot（答案是第 0 个）：", [round(v, 3) for v in (p - torch.tensor([1.0, 0, 0])).tolist()])

# ② 不先减最大值会怎样
big = torch.tensor([1000.0, 0.0, 0.0])
print("\n直接算 exp(1000)：", torch.exp(big[0]).item(), "；先减最大值：exp([0, −1000, −1000]) =", torch.exp(big - big.max()).tolist())

# ③ loss 换算成"平均给正确答案多大的概率"
print(f"\n65 个字一样可能：loss = ln 65 = {math.log(65):.3f}")
for v in [4.17, 2.5, 1.82, 1.5]:     # ← Day 5 是 1.82，今天能到多少？
    print(f"  loss {v} -> e^(−loss) = {math.exp(-v):.2f}")

# ④ 白板 1.2 节：Post-Norm 叠 8 层，一共 16 个 Norm。F(x) 的 RMS 是 x 的 r 倍时，x 自己还剩多少
print()
for r in [0.5, 1, 3]:
    keep = 1 / math.sqrt(1 + r * r)
    print(f"r = {r}：每过一个 Norm 剩 {keep:.3f}，16 个以后剩 {keep ** 16:.2g}")

# ⑤ OLMo 2：每一半加进去的是 Norm(F(x))，RMS 是 1。加 k 个方向不相关的，残差流约 √k
torch.manual_seed(0)
h = torch.zeros(64)
for k in range(1, 17):
    v = torch.randn(64)
    h = h + v / v.pow(2).mean().sqrt()
    if k in (1, 4, 9, 16):
        print(f"加了 {k:>2} 个：RMS = {h.pow(2).mean().sqrt():.2f}（√{k} = {math.sqrt(k):.0f}）")
'''

COMMON = r'''
text = open(DATA, encoding="utf-8").read()
tok = CharTokenizer(text)
V = tok.vocab_size
data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

def get_batch(split, B=32, T=64):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    x = torch.stack([d[i:i + T] for i in ix])
    y = torch.stack([d[i + 1:i + T + 1] for i in ix])
    return x.to(DEV), y.to(DEV)

@torch.no_grad()
def val_loss(model, iters=50, T=64):
    """验证集 loss：固定取同样的 50 个 batch 求平均。今天用你自己写的 cross_entropy。"""
    state = torch.get_rng_state()  # 不打乱训练用的随机数
    torch.manual_seed(1)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch("val", T=T)
        total += cross_entropy(model(x), y).item()
    torch.set_rng_state(state)
    return total / iters

def pad(s, width, right=False):
    """按显示宽度补空格（一个汉字占两格），表格才能对齐。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return " " * (width - w) + s if right else s + " " * (width - w)

def big_model(norm_pos="pre"):
    """正式训练用的模型：6 层，d_model = 128，8 个 Q 头、2 个 KV 头。"""
    return MinimalLM(V, 128, n_layers=6, n_heads=8, n_kv_heads=2, norm_pos=norm_pos).to(DEV)

def residual_rms(model, x):
    """每一层出口的残差流，平均每个数多大（RMS）。第 0 个是 Embedding 出来的。"""
    with torch.no_grad():
        h = model.embed(x)
        out = [h.pow(2).mean().sqrt().item()]
        for blk in model.blocks:
            h = blk(h)
            out.append(h.pow(2).mean().sqrt().item())
    return out

@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, context=128):
    """和 Day 1 的 generate 一样，只是每次只把最近 context 个字喂进去：比训练时长的文本，模型没见过（Day 5 实验 3）。"""
    for _ in range(max_new_tokens):
        probs = stable_softmax(model(idx[:, -context:])[:, -1, :], temperature)
        idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
    return idx

print(f"训练集 {len(train_data):,} 个字，验证集 {len(val_data):,} 个字；设备 {DEV}")
'''

MEM = r'''
# ---- 先背下一个 batch：4 段、每段 64 个字，同一个 batch 反复训练 ----
torch.manual_seed(0)
x1, y1 = get_batch("train", B=4, T=64)
torch.manual_seed(0)
model = big_model()
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
print(f"参数 {sum(p.numel() for p in model.parameters()):,}，学习率 3e-3")
print(pad("step", 6) + pad("loss", 10, True) + pad("梯度长度", 12, True))
for step in range(151):
    loss, gnorm = train_step(model, opt, x1, y1, lr=3e-3)
    if step % 25 == 0:
        print(pad(str(step), 6) + f"{loss:>10.4f}{gnorm:>12.2f}")
torch.manual_seed(0)
out = model.generate(x1[:1, :8], max_new_tokens=56, temperature=0.01)
print(f"\n给它这段的前 8 个字 {tok.decode(x1[0, :8].tolist())!r}，让它接着写 56 个字：")
print(f"  原文：  {tok.decode(x1[0].tolist())!r}")
print(f"  接着写：{tok.decode(out[0].tolist())!r}")
print(f"  一模一样：{torch.equal(out[0], x1[0])}")
print(f"\n验证集 loss：{val_loss(model):.2f}（瞎猜是 ln 65 = 4.17）")
'''

NORM = r'''
# ---- 叠 8 层（d_model = 64，和 Day 5 一样宽），三种放法，学习率 1e-2 ----
STEPS2 = 500                          # ← 只有 CPU、嫌慢，可以改成 300
runs = {"Pre-Norm": ("pre", 1e-2), "Post-Norm": ("post", 1e-2), "OLMo 2": ("olmo2", 1e-2),
        "Post，3e-3": ("post", 3e-3)}  # 最后一个是对照：Post-Norm 用原来的学习率
models2 = {}
for name, (pos, _) in runs.items():
    torch.manual_seed(0)
    models2[name] = MinimalLM(V, 64, n_layers=8, n_heads=8, n_kv_heads=2, norm_pos=pos).to(DEV)
opts2 = {k: torch.optim.AdamW(v.parameters()) for k, v in models2.items()}
print("验证集 loss（训练了多少步之后）")
print(pad("step", 6) + "".join(pad(k, 12, True) for k in models2))
t0 = time.time()
torch.manual_seed(0)
for step in range(STEPS2 + 1):
    if step % 100 == 0 or step == STEPS2:
        print(pad(str(step), 6) + "".join(f"{val_loss(v):>12.3f}" for v in models2.values()), flush=True)
    if step == STEPS2:
        break
    x, y = get_batch("train")
    for k, mdl in models2.items():
        train_step(mdl, opts2[k], x, y, lr=runs[k][1])
print(f"只按字频猜、完全不看前文，loss 是 3.35。用时 {time.time() - t0:.0f} 秒")

state = torch.get_rng_state(); torch.manual_seed(1)
xv, _ = get_batch("val")
torch.set_rng_state(state)
names = ["Pre-Norm", "Post-Norm", "OLMo 2"]
rms = {k: residual_rms(models2[k], xv) for k in names}
print("\n每一层出口的残差流多大（RMS，平均每个数的大小）：")
print(pad("", 12) + "".join(pad(k, 12, True) for k in names))
for i in range(9):
    print(pad("Embedding" if i == 0 else f"第 {i} 层", 12) + "".join(f"{rms[k][i]:>12.2f}" for k in names))
'''

BIG = r'''
# ---- 正式训练：6 层，d_model = 128，Pre-Norm；预热 + 余弦衰减 + 梯度裁剪 ----
B, T, MAX_LR, WARMUP = 32, 128, 3e-3, 100
STEPS = 2000                          # ← 只有 CPU、嫌慢，可以改成 1000（loss 会差一点）
torch.manual_seed(0)
model = big_model()
opt = torch.optim.AdamW(model.parameters(), lr=MAX_LR)
print(f"参数 {sum(p.numel() for p in model.parameters()):,}；每步 {B} 段 × {T} 个字；{STEPS} 步")
print(pad("step", 6) + pad("学习率", 10, True) + pad("训练 loss", 12, True) + pad("验证 loss", 12, True)
      + pad("梯度长度", 10, True) + pad("用时", 8, True))
torch.manual_seed(0)
t0 = time.time()
recent, grads, clipped = [], [], []
log_every = max(STEPS // 8, 1)
for step in range(STEPS + 1):
    if step % log_every == 0 or step == STEPS:
        tr = f"{sum(recent) / len(recent):.3f}" if recent else "—"    # 最近这一段训练 batch 的平均 loss
        gn = f"{sum(grads) / len(grads):.2f}" if grads else "—"
        print(pad(str(step), 6) + f"{lr_at(step, MAX_LR, WARMUP, STEPS, MAX_LR / 10):>10.2e}" + pad(tr, 12, True)
              + f"{val_loss(model, T=T):>12.3f}" + pad(gn, 10, True) + f"{time.time() - t0:>7.0f}s", flush=True)
        recent, grads = [], []
    if step == STEPS:
        break
    x, y = get_batch("train", B=B, T=T)
    loss, gnorm = train_step(model, opt, x, y, lr=lr_at(step, MAX_LR, WARMUP, STEPS, MAX_LR / 10))
    recent.append(loss); grads.append(gnorm)
    if gnorm > 1.0:
        clipped.append(step)

print(f"\n梯度长度超过 1、被裁剪的有 {len(clipped)} 步，其中 {sum(s < 250 for s in clipped)} 步在前 250 步")
print(f"验证集 loss：每段 64 个字（和前几天比）{val_loss(model, T=64):.3f}；每段 128 个字 {val_loss(model, T=128):.3f}")
os.makedirs("checkpoints", exist_ok=True)
torch.save({"model": model.state_dict(), "config": dict(vocab_size=V, d_model=128, n_layers=6, n_heads=8, n_kv_heads=2)},
           "checkpoints/day6.pt")
print("模型存到了 checkpoints/day6.pt，Day 7 接着用")
'''

GEN = r'''
torch.manual_seed(0)
start = "ROMEO:\n"                    # ← 换个开头试试，比如 "JULIET:\n"
TEMP = 0.8                            # ← 温度：换成 0.5、1.2 试试
out = generate(model, torch.tensor([tok.encode(start)], device=DEV), 400, temperature=TEMP)
print(tok.decode(out[0].tolist()))
'''

SOLUTION_CELL = ('#@title 参考答案（先自己写！） { display-mode: "form" }\n'
                 'show_solution = False   # 改成 True 再运行这个单元\n\n'
                 f"SOLUTION = r'''\n{d6}\n'''\n\n"
                 'print(SOLUTION if show_solution else "把 show_solution 改成 True 再运行，就能看到参考答案。")')


def build(filled: bool):
    t = (lambda k: SOL[k]) if filled else (lambda k: TODO[k])
    cells = [
        md('''
# Codelab · Day 6：组装与训练

这是 Day 6 教程（`docs/day6.html`）的动手部分。白板讲解（16 分钟）先按教程讲完，再从这里开始。

**做法：** 和前几天一样，每一步先读说明，把 TODO 填完，再运行下面的检查单元。全部 ✅ 再进入下一步。

**你将构建：** 手写的交叉熵；Block 的三种归一化放法（Pre-Norm、Post-Norm、OLMo 2），叠成多层；学习率先预热、再按余弦降；梯度裁剪；完整的一步训练。

**你将看到：**
- 一个 batch 反复训练，100 步就背下来了，可它在没见过的文本上比瞎猜还差
- 学习率调大到 1e-2，Post-Norm 训不动，卡在"只按字频猜"的 3.35；Pre-Norm 的残差流越叠越大
- 6 层、约 100 万参数的模型，验证集 loss 从 Day 5 的 1.82 降到 1.55 左右，生成的文本像样了

| 步 | 内容 | 时间 |
|---|---|---|
| 0 | 准备环境 | 1 分钟 |
| 1 | 热身：把白板上的手算跑一遍 | 2 分钟 |
| 2 | TODO 1：cross_entropy | 5 分钟 |
| 3 | TODO 2：Block 的三种放法 | 4 分钟 |
| 4 | TODO 3：lr_at | 3 分钟 |
| 5 | TODO 4：clip_grad_norm、train_step | 4 分钟 |
| 6 | 先背下一个 batch | 1 分钟 |
| 7 | 三种放法，叠 8 层 | 2 分钟 |
| 8 | 正式训练、生成 | 3 分钟 |
| 9 | 收尾 | 2 分钟 |

**设备：** 第 7、8 步要训练好几个模型。有 GPU（Colab：运行时 → 更改运行时类型 → GPU）或 Apple 芯片时一共约 4 分钟，会自动用上；只有 CPU 时约 13 分钟，可以边跑边讲，也可以把步数改小（单元里有注释）。

**规则：** 不能用 `F.cross_entropy`、`nn.CrossEntropyLoss`、`F.log_softmax`、`torch.logsumexp`、`F.nll_loss`、`torch.nn.utils.clip_grad_norm_`、`torch.optim.lr_scheduler`；前几天的规则照旧（不能用现成的注意力、softmax、线性层）。优化器用现成的 `torch.optim.AdamW`。检查单元会核对这一点。
'''),
        md('''
## 全景：今天补齐的是训练这一半

```
          ┌─────────────── 模型（Day 1–5 + 今天的 Block）───────────────┐
x ──► Embedding ──► Block × N ──► RMSNorm ──► LM Head ──► logits ──► cross_entropy（TODO 1）──► loss
                    └ norm_pos：pre / post / olmo2（TODO 2）

一步训练（TODO 4）：设学习率 lr_at(step)（TODO 3）→ 前向算 loss → 清空旧梯度 → 反向 → 裁剪梯度 → 更新
```

| 放法 | 一半怎么算 | 谁在用 |
|---|---|---|
| Post-Norm | x ← Norm(x + F(x)) | 2017 年的原版 Transformer、BERT |
| Pre-Norm | x ← x + F(Norm(x)) | GPT-2、Llama、Qwen；Day 2–5 一直这样写 |
| OLMo 2 | x ← x + Norm(F(x)) | OLMo 2 |
'''),
        md('''
## 第 0 步：准备环境 ⏱ 1 分钟

- **本地：** `cd mini-transformer && git pull`，然后 `.venv/bin/jupyter lab day6_codelab.ipynb`。建议先复制一份 `day6_boxuan.ipynb` 在副本里做，`git pull` 时不会冲突。
- **Google Colab：** "文件 → 上传笔记本"，上传这个文件。语料会自动下载。

依次运行下面三个单元：环境、Day 1–5 的部件、检查工具。后两个在 Colab 里代码默认折叠。
'''),
        code(SETUP),
        code(PARTS, cellView="form"),
        code(CHECKS, cellView="form"),
        md('''
## 第 1 步：热身 ⏱ 2 分钟

把白板上的手算跑一遍，和你在白板上算的对一下：
1. 1.1 节：logits = [2, 1, 0]，答案是第 0 个 loss 0.408，第 2 个 2.408；用 lse − z 算，结果一样。梯度是 softmax − one-hot。
2. 不先减最大值，exp(1000) 就是 inf。
3. loss 换算成"平均给正确答案多大的概率"：ln 65 = 4.17 是瞎猜；1.82 是 Day 5。
4. 1.2 节：Post-Norm 叠 8 层，16 个 Norm 以后 x 自己还剩多少。
5. OLMo 2 的放法：每次加一个 RMS 为 1 的东西，加 k 个以后残差流约 √k。
'''),
        code(WARMUP),
        md("## 第 2 步：cross_entropy ⏱ 5 分钟\n\n**TODO 1：** " + HINT["todo1"]),
        code(t("todo1"), codelab="todo1"),
        code("check_cross_entropy(cross_entropy)"),
        md("## 第 3 步：Block 的三种放法 ⏱ 4 分钟\n\n先运行下面这个现成的单元（Day 5 的多头注意力，能放到 GPU 上），"
           "再写 Block。`MinimalLM` 也是现成的，写完 Block 运行它，再运行检查。\n\n**TODO 2：** " + HINT["todo2"]),
        code(MHA),
        code(t("todo2"), codelab="todo2"),
        code(MODEL),
        code("check_block(Block, MinimalLM)"),
        md("## 第 4 步：lr_at ⏱ 3 分钟\n\n**TODO 3：** " + HINT["todo3"]),
        code(t("todo3"), codelab="todo3"),
        code("check_lr_at(lr_at)"),
        code('''# 白板 1.3 节的表
for s in [0, 49, 99, 100, 325, 550, 775, 999, 1000]:
    print(f"第 {s:>4} 步：{lr_at(s, 1e-3, 100, 1000, 1e-4):.3g}")'''),
        md("## 第 5 步：clip_grad_norm、train_step ⏱ 4 分钟\n\n**TODO 4：** " + HINT["todo4"]
           + "\n\n检查的倒数第二项：拿同一个 batch（4 段 × 32 个字）训练 150 步，loss 应该压到 0.05 以下。这就是下一步要做的事，只是模型小一点。"),
        code(t("todo4"), codelab="todo4"),
        code("check_train(clip_grad_norm, train_step)"),
        md('''
## 第 6 步：先背下一个 batch ⏱ 1 分钟

正式训练前，拿同一个 batch（4 段 × 64 个字）反复训练。100 万个参数背 256 个答案很容易，loss 应该一路降到接近 0。降不下去，一定是哪里写错了。

> **停一下，先猜：** 多少步能背下来？背下来以后，拿没见过的文本去测，loss 会怎样？

先运行下一个单元，准备数据和几个小工具。
'''),
        code(COMMON),
        code(MEM),
        md('''
- **100 步左右就背下来了：** loss 从 4.17 降到 0.01 以下。给它开头 8 个字，它一字不差地接出了后面 56 个字。说明交叉熵、反向传播、优化器这一整套是通的。
- **验证集 7.8 左右，比瞎猜（4.17）还差：** 它只记住了这 4 段，对别的文本信心满满地猜错。这就是**过拟合**：背下来不等于学会。
'''),
        md('''
## 第 7 步：三种放法，叠 8 层 ⏱ 2 分钟

叠 8 层（d_model = 64，和 Day 5 一样宽），学习率从 3e-3 调到 1e-2，不预热。最后一列是对照：Post-Norm 用原来的学习率 3e-3。

> **停一下，先猜：** 三种放法里，哪个会出问题？

有 GPU 或 Apple 芯片时约 1 分钟，只有 CPU 时约 5 分钟。换一台机器跑，loss 的第三位小数可能和教程里不一样，这不说明代码写错了。
'''),
        code(NORM),
        md('''
**看四件事：**

1. **Post-Norm（1e-2）从第 100 步起卡在 3.34 左右，** 和只按字频猜（3.35）一样：前文一点没用上。同样的 Post-Norm 用 3e-3 能训到 1.86 左右，是四列里最好的。所以代码没写错，是学习率一大它就训不动了。
2. **Pre-Norm 训得动（2.0 左右），可残差流第 1 层出口就有 40 多，到第 8 层是 80 到 90：** 每一层加的东西没人管。
3. **OLMo 2 在 1e-2 下最好（2.0 以下，比 Pre-Norm 低一点），残差流从 2 左右慢慢长到 5 左右：** 每一半加进去的是 Norm(F(x))，大小被管住了。
4. **Post-Norm 每层出口都是 1 左右：** 每一半的最后一步就是 Norm。
'''),
        md('''
## 第 8 步：正式训练、生成 ⏱ 3 分钟

6 层、d_model = 128、8 个 Q 头、2 个 KV 头、Pre-Norm，约 107 万个参数。每步 32 段 × 128 个字，2000 步；学习率预热 100 步到 3e-3，再按余弦降到 3e-4；梯度裁到 1.0。

> **停一下，先猜：** 验证集 loss 能降到多少？Day 5 是 1.82。

有 GPU 或 Apple 芯片时约 2 分钟，只有 CPU 时约 7 分钟。
'''),
        code(BIG),
        md('''
- **验证集 loss 约 1.55**（每段 64 个字，和前几天比）。Day 5 的 1 层模型是 1.82。
- **训练 loss 一直降（约 1.18），验证 loss 在 1750 步左右最低，之后不降了。** 两条线越拉越开：每个字平均看了 8 遍，模型开始背书了。
- **被裁剪的步数都在最前面：** 刚开始权重是随机的，梯度又大又乱；之后梯度长度稳定在 0.4 左右，裁剪就不起作用了。

下面让它写 400 个字。生成时每次只看最近 128 个字：训练时每段 128 个字，更远的距离模型没见过（Day 5 实验 3）。
'''),
        code(GEN),
        md('''
- 有人名、冒号、换行，两段台词之间空一行；大多数是真的英文单词，偶尔编一个；句子读起来像那么回事，可意思接不上。Day 1 的 Bigram 只会生成"字母汤"。
- 温度低，文本更保守，常常重复同几个词；温度高，错字和怪名字多起来。
'''),
        md('''
## 第 9 步：收尾 ⏱ 2 分钟

**今天学到了什么？**
- 交叉熵 = lse − picked：先减最大值，exp 才不会溢出；梯度是 softmax − one-hot。
- 归一化放在哪儿，决定了残差流怎么走：Post-Norm 打断了直通的路，学习率稍大就训不动；Pre-Norm 的残差流越叠越大；OLMo 2 两头都顾上。
- 预热、余弦衰减、梯度裁剪：让训练稳下来的三样东西。
- 正式训练前，先背一个 batch，检查代码是通的。
- 模型完整了：Embedding → 6 × [RMSNorm → 注意力（GQA、QK-Norm、RoPE）→ RMSNorm → SwiGLU] → RMSNorm → LM Head。和 Llama、OLMo 2 的结构一样，只是小。

**还差什么？** 生成太慢：每生成一个字，都把整段前文重新算一遍。Day 7 用 KV 缓存；还会读取、改写残差流，看模型里面在干什么。实验对象是今天这样训练出来的模型：仓库里放了一份（`data/day6_model.pt`），大家拿到的一样，数才对得上；也可以换成你今天存下的 `checkpoints/day6.pt`。

### 动手试试（课后）

1. 正式训练换成 OLMo 2 的放法：第 8 步里 `big_model()` 改成 `big_model("olmo2")`。loss 差多少？
2. 第 7 步里，给学习率 1e-2 的 Post-Norm 加上预热：把 `lr=runs[k][1]` 改成 `lr=lr_at(step, runs[k][1], 100, STEPS2)`。还训不动吗？
3. 过拟合：第 8 步的 `STEPS` 改成 4000。训练 loss 和验证 loss 各怎么变？
'''),
        md('''
**参考结果：**

1. 我们试过：验证集 1.539（每段 64 个字），Pre-Norm 是 1.548，差不多。学习率 3e-3 时 OLMo 2 的放法占不了多少便宜，它的长处是学习率大一点也稳（第 7 步）。
2. 还是卡在 3.34。我们试过预热 100 步、训 1500 步，也一样：只预热不够，学习率得降下来。
3. 我们试过 3000 步：训练 loss 一直降，验证 loss 在 2000 步左右最低（约 1.55），到 3000 步回升到 1.58。
'''),
        md('''
## 完成 🎉

模型完整了，也训练好了。明天 Day 7：KV 缓存，再打开模型看看里面。

同样的内容也有 `.py` 版本：`day6_skeleton.py`、`test_day6.py`、`train_day6.py`。课后可以打开 `docs/day6_guide.html`，看参考答案的逐行精讲。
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
