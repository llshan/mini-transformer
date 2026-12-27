"""生成 day7_codelab.ipynb（学生版）；加 --filled 再生成一份填好参考答案的，用来从头跑一遍做验证。

用法（在仓库根目录）：
    python tools/build_day7_codelab.py
    python tools/build_day7_codelab.py --filled /tmp/day7_filled.ipynb
"""
import argparse
import re
from pathlib import Path

import nbformat as nbf

DAY = "day7"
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
# 前几天的 MinimalLM 按名字找 Block、MultiHeadAttention；今天会定义新的，所以前几天的改名，Day3LM … Day6LM 才不会用错
d3 = re.sub(r"\bBlock\b", "Day3Block", d3)
d4 = re.sub(r"\bBlock\b", "Day4Block", d4)
d4 = re.sub(r"\bMultiHeadAttention\b", "Day4MHA", d4)
d5 = re.sub(r"\bBlock\b", "Day5Block", d5)
d5 = re.sub(r"\bMultiHeadAttention\b", "Day5MHA", d5)
d6 = re.sub(r"\bBlock\b", "Day6Block", d6)
d6 = re.sub(r"\bMultiHeadAttention\b", "Day6MHA", d6)
d7 = body_of(f"{repo}/solutions/day7_solution.py")
skel = body_of(f"{repo}/day7_skeleton.py")


def grab(name, src=d7):
    """取出一个 class 或 def（连同它上面的装饰器，比如 @torch.no_grad()）。"""
    m = re.search(rf"^(?:@.*\n)*(class|def) {name}\b.*?(?=^(?:@|class |def )|\Z)", src, re.S | re.M)
    return m.group(0).strip()


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s, **meta):
    c = nbf.v4.new_code_cell(s.strip("\n"))
    c.metadata.update(meta)
    return c


# ---------------------------------------------------------------- TODO 单元：学生版取自 day7_skeleton.py，填好的取自参考答案
TODO = {
    "todo1": grab("causal_mask", skel) + "\n\n\n" + grab("KVCache", skel),
    "todo2": grab("MultiHeadAttention", skel),
    "todo3": grab("generate_cached", skel),
    "todo4": grab("capture_residuals", skel) + "\n\n\n" + grab("add_to_residual", skel),
}
SOL = {
    "todo1": grab("causal_mask") + "\n\n\n" + grab("KVCache"),
    "todo2": grab("MultiHeadAttention"),
    "todo3": grab("generate_cached"),
    "todo4": grab("capture_residuals") + "\n\n\n" + grab("add_to_residual"),
}
for k in TODO:
    assert "raise NotImplementedError" in TODO[k] and "raise NotImplementedError" not in SOL[k], k
assert TODO["todo3"].startswith("@torch.no_grad()") and TODO["todo4"].startswith("@torch.no_grad()")

ATTN = '# 现成的：Day 3 的注意力，mask 换成 causal_mask(t_q, t_k)，q 可以比 k 短。运行即可\n' + grab("attention", skel)
MODEL = ('# 现成的：Day 6 的 Block 和模型，把 cache 和第几层（layer_idx）一路传下去；load_model 读 Day 6 存下的模型。运行即可\n'
         + grab("Block", skel) + "\n\n\n" + grab("MinimalLM", skel) + "\n\n\n" + grab("load_model", skel)
         + '\n\n\nprint("Block、MinimalLM、load_model 已就绪。")')

# 每个 TODO 的讲解取自 docs/day7.md 的"二、写代码"，和网页版一致
_doc = open(f"{repo}/docs/day7.md", encoding="utf-8").read()
_code = _doc[_doc.index("## 二、写代码"): _doc.index("## 三、验收")]
HINT = {}
for i, part in enumerate(re.split(r"^### TODO \d.*\n", _code, flags=re.M)[1:], start=1):
    part = part.split("\n---")[0]
    part = re.sub(r"\n`attention` 是现成的.*", "", part, flags=re.S)
    part = re.sub(r"\n`load_model` 是现成的.*", "", part, flags=re.S)
    HINT[f"todo{i}"] = part.replace("测试会", "检查会").replace("测试允许", "检查允许").replace("测试也能过", "检查也能过").strip()
assert len(HINT) == 4, HINT.keys()

# ---------------------------------------------------------------- 共用的单元
SETUP = r'''
import math, os, re, time, unicodedata, urllib.request
import torch
import torch.nn as nn

if torch.cuda.is_available():
    DEV = "cuda"                   # NVIDIA 显卡
elif torch.backends.mps.is_available():
    DEV = "mps"                    # Apple 芯片的 GPU
else:
    DEV = "cpu"                    # 今天不训练，只有 CPU 也够用

DATA = "data/tinyshakespeare.txt"
CKPT = "data/day6_model.pt"        # Day 6 训练好的模型（参考答案训练的，验证集 1.55）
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
         "# 分词器、Embedding、softmax、生成循环、线性层、RMSNorm、SwiGLU、Day 3 的 attention、Day 4 的拆头合头、repeat_kv、\n"
         "# 多头注意力、Day 5 的 RoPE、Day 6 的交叉熵和三种归一化放法，和 solutions/ 里的参考答案一样\n\n"
         + d1 + "\n\n\nDay1LM = MinimalLM\n\n\n" + d2 + "\n\n\nDay2LM = MinimalLM\n\n\n" + d3
         + "\n\n\nDay3LM = MinimalLM\n\n\n" + d4 + "\n\n\nDay4LM = MinimalLM\n\n\n" + d5
         + "\n\n\nDay5LM = MinimalLM\n\n\n" + d6
         + "\n\n\nDay6LM = MinimalLM   # 今天的 MinimalLM 会继承它；Day 6 的多头注意力叫 Day6MHA，Block 叫 Day6Block\n"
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

_FORBIDDEN_ANY = {"scaled_dot_product_attention", "MultiheadAttention", "softmax", "Softmax", "log_softmax"}
_FORBIDDEN_TORCH = {"Linear", "linear"}
_TORCH_BASES = {"nn", "F", "functional", "torch", "torch.nn", "torch.nn.functional"}

def _dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None

def _rule(*objs, no_generate=None):
    """在源码里找现成的实现：F.scaled_dot_product_attention、softmax、nn.Linear……；generate_cached 里不能调用 model.generate。"""
    def f():
        used = []
        for o in objs:
            try:
                src = textwrap.dedent(inspect.getsource(o))
            except (OSError, TypeError):
                continue
            for node in ast.walk(ast.parse(src)):
                if not isinstance(node, ast.Attribute):
                    continue
                if node.attr in _FORBIDDEN_ANY or (node.attr in _FORBIDDEN_TORCH and _dotted(node.value) in _TORCH_BASES):
                    used.append(_dotted(node) or "." + node.attr)
                if o is no_generate and node.attr == "generate":
                    raise AssertionError("generate_cached 里调用了 model.generate：要自己写循环，每次只喂新来的字")
        assert not used, f"规则：今天要自己写，不能用 {sorted(set(used))}"
    return f

def _tiny(seed=0, n_layers=2):
    torch.manual_seed(seed)
    return MinimalLM(65, 64, n_layers=n_layers, n_heads=8, n_kv_heads=2).eval()

def _hooks_left(model):
    return sum(len(mod._forward_hooks) for mod in model.modules())

def check_cache(causal_mask, KVCache):
    def mask():
        got = causal_mask(2, 5)
        assert got.dtype == torch.bool, f"应该是 bool（True = 能看），得到 {got.dtype}"
        assert tuple(got.shape) == (2, 5), f"形状应该是 [t_q, t_k] = [2, 5]，得到 {list(got.shape)}"
        expect = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        assert not torch.equal(got, torch.ones(2, 5, dtype=torch.bool).tril()), \
            "对角线没挪：新来的 2 个字前面还有 3 个字在缓存里，位置 3 要能看 0–3。tril(diagonal=t_k − t_q)"
        assert torch.equal(got, expect), f"causal_mask(2, 5) 应该是 {expect.int().tolist()}，得到 {got.int().tolist()}"
        assert torch.equal(causal_mask(4, 4), torch.ones(4, 4, dtype=torch.bool).tril()), "t_q = t_k 时应该就是 Day 3 的下三角"
        assert bool(causal_mask(1, 6).all()), "只来一个字时，它能看缓存里所有的字和它自己：应该全是 True"
    def cache():
        torch.manual_seed(0)
        c = KVCache(2)
        k1, v1, k2, v2 = torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4), torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4)
        k, v = c.update(0, k1, v1)
        assert torch.equal(k, k1) and torch.equal(v, v1), "第一次存：缓存是空的，返回的就是传进来的 k、v"
        assert c.length(0) == 3, f"存了 3 个字，length(0) 应该是 3，得到 {c.length(0)}：要存回 self.k[layer]、self.v[layer]"
        try:
            k, v = c.update(0, k2, v2)
        except RuntimeError as e:
            raise AssertionError(f"接的时候出错了（{str(e)[:60]}……）：要接在字数那一维，torch.cat([存着的, 新的], dim=-2)")
        assert tuple(k.shape) == (1, 2, 4, 4), f"第二次又来 1 个字：k 应该是 [1, 2, 4, 4]，得到 {list(k.shape)}。要接在字数那一维（dim=-2）"
        assert not torch.equal(k, torch.cat([k2, k1], dim=-2)), "接反了：新来的字要接在后面，torch.cat([存着的, 新的], dim=-2)"
        assert torch.equal(k, torch.cat([k1, k2], dim=-2)) and torch.equal(v, torch.cat([v1, v2], dim=-2)), \
            "返回的 k、v 应该是 torch.cat([存着的, 新的], dim=-2)"
        assert c.length(0) == 4, f"接好以后要存回去：length(0) 应该是 4，得到 {c.length(0)}"
        assert c.length(1) == 0 and c.k[1] is None, "只存到第 layer 层，别的层不动"
    _report("causal_mask、KVCache", [("白板 1.3 节：causal_mask(2, 5)；t_q = t_k 时是下三角；只来一个字时全能看", mask),
                                     ("update：接在字数那一维后面；存回去；别的层不动", cache),
                                     ("没有用现成的注意力、softmax、线性层", _rule(causal_mask, KVCache))])

def check_attention(MultiHeadAttention, MinimalLM):
    def attn():
        torch.manual_seed(0)
        x = torch.randn(2, 12, 64)
        for rope in (False, True):
            torch.manual_seed(1)
            mha = MultiHeadAttention(64, 8, 2, rope=rope)
            ref = Day6MHA(64, 8, 2, rope=rope)
            ref.load_state_dict(mha.state_dict())
            with torch.no_grad():
                full = mha(x)
                assert torch.allclose(full, ref(x), atol=1e-6), "不传 cache 时，要和 Day 6 的多头注意力一模一样"
                c = KVCache(1)
                parts, t = [], 0
                for n in (5, 1, 1, 1, 1, 3):
                    parts.append(mha(x[:, t : t + n], c, 0))
                    t += n
                inc = torch.cat(parts, dim=1)
            assert c.k[0] is not None, "缓存是空的：cache 不是 None 时，要 k, v = cache.update(layer_idx, k, v)"
            assert c.k[0].shape[1] != 8, f"缓存里的 k 是 {list(c.k[0].shape)}：存的是 repeat_kv 之前的，只存 2 个头，省 4 倍"
            assert tuple(c.k[0].shape) == (2, 2, 12, 8), f"缓存里的 k 应该是 [2, 2, 12, 8]（batch，2 个 KV 头，12 个字，head_dim），得到 {list(c.k[0].shape)}"
            err = (full - inc).abs().max().item()
            assert not (err > 1e-5 and rope), (f"关掉 RoPE 时对，打开就差 {err:.3g}：新来的字在位置 start、start + 1、……，"
                                               "cos、sin 要算到 start + T 那么长，取 [start:]；而且要先转再存进缓存")
            assert err < 1e-5, (f"分几次喂（5、1、1、1、1、3 个字）和一次喂完，输出最多差 {err:.3g}。先看第 2 步的检查过没过；"
                                "都过了的话，缓存里要是前面所有字的 k、v，新来的 q 和它们一起打分")
        with torch.no_grad():
            k = split_heads(mha.k_norm(mha.k_proj(x)), 2)
            cos, sin = rope_cos_sin(12, 8)
            assert torch.allclose(c.k[0], apply_rope(k, cos, sin), atol=1e-5), \
                "输出是对的，可缓存里存的不是转过的 k：先转再存，以后每一步就不用把缓存里的 k 再转一遍"
    def model():
        mdl = _tiny()
        ref = Day6LM(65, 64, n_layers=2, n_heads=8, n_kv_heads=2).eval()
        ref.load_state_dict(mdl.state_dict())
        torch.manual_seed(2)
        idx = torch.randint(0, 65, (3, 20))
        with torch.no_grad():
            full = mdl(idx)
            assert torch.allclose(full, ref(idx), atol=1e-5), "不传 cache 时，要和 Day 6 的模型一模一样"
            c = KVCache(2)
            inc = torch.cat([mdl(idx[:, :7], c)] + [mdl(idx[:, t : t + 1], c) for t in range(7, 20)], dim=1)
        err = (full - inc).abs().max().item()
        assert err < 1e-5, f"先喂 7 个、再一个一个喂，logits 和一次算完最多差 {err:.3g}"
        big = load_model(CKPT)
        x = torch.randint(0, 65, (1, 64))
        with torch.no_grad():
            c = KVCache(len(big.blocks))
            inc = torch.cat([big(x[:, :32], c)] + [big(x[:, t : t + 1], c) for t in range(32, 64)], dim=1)
            err = (big(x) - inc).abs().max().item()
        assert err < 1e-4, f"Day 6 训练好的模型（6 层）：有缓存和没缓存的 logits 最多差 {err:.3g}"
    def device():
        if DEV == "cpu":
            return
        cpu = _tiny()
        acc = _tiny().to(DEV)
        torch.manual_seed(8)
        idx = torch.randint(0, 65, (2, 12))
        with torch.no_grad():
            full = cpu(idx)
            c = KVCache(2)
            inc = torch.cat([cpu(idx[:, :6], c)] + [cpu(idx[:, t : t + 1], c) for t in range(6, 12)], dim=1)
            assert (inc - full).abs().max().item() < 1e-4, "CPU 上有缓存和没缓存就不一样：先把上面两项改对"
            c = KVCache(2)
            try:
                inc = torch.cat([acc(idx[:, :6].to(DEV), c)] + [acc(idx[:, t : t + 1].to(DEV), c) for t in range(6, 12)], dim=1)
            except RuntimeError as e:
                raise AssertionError(f"在 {DEV} 上出错了（{str(e)[:80]}……）：cos、sin 表要搬到 x 所在的设备上，.to(x.device)")
        err = (inc.cpu() - full).abs().max().item()
        assert err < 1e-3, f"{DEV} 上用缓存算的 logits 和 CPU 上的差 {err:.3g}"
    _report("带缓存的多头注意力", [
        ("分 6 次喂和一次喂完，输出一样；不传 cache 时和 Day 6 一样；缓存里是转过的、2 个头的 k", attn),
        ("整个模型：先喂 7 个、再一个一个喂，logits 和一次算完一样；Day 6 训练好的模型也一样", model),
        (f"在 {DEV} 上：用缓存算的 logits 和 CPU 上一样" if DEV != "cpu" else "（没有 GPU，跳过 GPU 上的检查）", device),
        ("没有用现成的注意力、softmax、线性层", _rule(MultiHeadAttention))])

def check_generate(generate_cached, MinimalLM):
    def same():
        mdl = _tiny()
        torch.manual_seed(3)
        prompt = torch.randint(0, 65, (2, 5))
        calls = []
        real_forward = mdl.forward
        def spy(idx, cache=None):
            calls.append((idx.shape[1], cache))
            return real_forward(idx, cache)
        mdl.forward = spy
        try:
            torch.manual_seed(4)
            got = generate_cached(mdl, prompt, 30)
        finally:
            del mdl.forward
        assert tuple(got.shape) == (2, 35), f"返回整段（前文 5 个 + 新写的 30 个）：应该是 [2, 35]，得到 {list(got.shape)}"
        assert torch.equal(got[:, :5], prompt), "返回的前 5 个字应该就是传进来的前文"
        assert calls and all(c is not None for _, c in calls), "每次调用模型都要把 cache 传进去：model(idx, cache)"
        assert all(c is calls[0][1] for _, c in calls), "整个生成过程用同一个 KVCache：在循环外面建一次"
        assert calls[0][0] == 5, f"第一次要把整段前文（5 个字）喂进去，缓存才是满的，得到 {calls[0][0]} 个"
        later = [t for t, _ in calls[1:]]
        assert all(t == 1 for t in later), (f"缓存没用上：之后每次只喂新来的那一个字，可喂了 {max(later)} 个。"
                                            "logits = model(nxt, cache)，不是 model(idx, cache)")
        assert len(calls) in (30, 31), f"生成 30 个字，应该调用模型 30 或 31 次，得到 {len(calls)} 次"
        for temp in (1.0, 0.5):
            torch.manual_seed(4)
            expect = mdl.generate(prompt, 30, temperature=temp)
            torch.manual_seed(4)
            got = generate_cached(mdl, prompt, 30, temperature=temp)
            assert torch.equal(got, expect), (f"温度 {temp}：写出来的字和 model.generate 不一样。每一步：用最后一个位置的 logits 和 "
                                              "temperature 算概率，torch.multinomial 抽一个，接到 idx 后面，再把它喂给模型")
    _report("generate_cached", [
        ("随机种子一样，和 model.generate 写出来的字一个不差；先喂整段前文，之后每次只喂 1 个字", same),
        ("没有调用 model.generate，也没有用现成的 softmax", _rule(generate_cached, no_generate=generate_cached))])

def check_hooks(capture_residuals, add_to_residual, MinimalLM):
    def capture():
        mdl = _tiny()
        torch.manual_seed(5)
        idx = torch.randint(0, 65, (2, 10))
        rs = capture_residuals(mdl, idx)
        assert isinstance(rs, list) and len(rs) == 3, (f"2 层的模型应该记下 3 个（Embedding 出来的 1 个 + 每层出口各 1 个），"
                                                       f"得到 {len(rs) if isinstance(rs, list) else type(rs).__name__}")
        assert _hooks_left(mdl) == 0, "用完要把 hook 摘掉：每个 handle.remove()，不然以后每次调用模型都会记"
        assert not torch.equal(rs[0], idx), "记成了模块的输入：hook 函数 save(module, inputs, output) 要记第 3 个参数 output"
        shapes = [tuple(r.shape) for r in rs]
        assert all(sh == (2, 10, 64) for sh in shapes), f"每个都应该是 [B, T, D] = [2, 10, 64]，得到 {shapes}"
        with torch.no_grad():
            h0 = mdl.embed(idx)
            assert torch.allclose(rs[0], h0), "第 0 个应该是 Embedding 出来的：model.embed 上也要挂 hook"
            h1 = mdl.blocks[0](h0)
            assert torch.allclose(rs[1], h1, atol=1e-6), "第 1 个应该是第 1 层（blocks[0]）出口的残差流"
            assert torch.allclose(rs[2], mdl.blocks[1](h1), atol=1e-6), "第 2 个应该是第 2 层（blocks[1]）出口的残差流"
            logits = mdl.norm_f(rs[-1]) @ mdl.embed.weight.T
            assert torch.allclose(logits, mdl(idx), atol=1e-5), "最后一个接上 norm_f 和 LM Head，应该就是模型的 logits"
        assert len(capture_residuals(mdl, idx)) == 3, "再调用一次，还是 3 个"
        try:
            capture_residuals(mdl, torch.tensor([[999]]))   # 没有第 999 个字：Embedding 会报错
        except Exception:
            pass
        assert _hooks_left(mdl) == 0, "模型出错时也要把 hook 摘掉：model(idx) 放在 try 里，remove 放在 finally 里"
    def add():
        mdl = _tiny()
        torch.manual_seed(6)
        idx = torch.randint(0, 65, (2, 10))
        vec = torch.randn(64)
        W = mdl.embed.weight
        def manual(layer):
            h = mdl.embed(idx)
            for i, blk in enumerate([None] + list(mdl.blocks)):
                if blk is not None:
                    h = blk(h)
                if i == layer:
                    h = h + vec
            return mdl.norm_f(h) @ W.T
        with torch.no_grad():
            base = mdl(idx)
            expect = {layer: manual(layer) for layer in range(3)}
            for layer in range(3):
                handle = add_to_residual(mdl, layer, vec)
                assert handle is not None and hasattr(handle, "remove"), "要返回 register_forward_hook 给的 handle"
                got = mdl(idx)
                again = mdl(idx)
                handle.remove()
                assert not torch.allclose(got, base, atol=1e-6), "hook 没起作用，logits 没变：hook 函数要 return output + vec"
                for other in range(3):
                    assert other == layer or not torch.allclose(got, expect[other], atol=1e-5), \
                        f"layer = {layer} 加到了第 {other} 层出口：第 0 层挂 model.embed，第 i 层挂 model.blocks[i − 1]"
                assert torch.allclose(got, expect[layer], atol=1e-5), f"layer = {layer}：应该在第 {layer} 层出口加上 vec"
                assert torch.allclose(again, got, atol=1e-6), "没摘之前，每次调用模型都要加，而且只加一次"
                assert torch.allclose(mdl(idx), base, atol=1e-6), "handle.remove() 以后应该恢复原样"
        assert _hooks_left(mdl) == 0, "handle.remove() 以后，模型上不该再有 hook"
        with torch.no_grad():   # 先不挂 hook：缓存本身要是对的
            c = KVCache(2)
            inc = torch.cat([mdl(idx[:, :4], c)] + [mdl(idx[:, t : t + 1], c) for t in range(4, 10)], dim=1)
            ok = c.length(0) == 10 and c.length(1) == 10 and (mdl(idx) - inc).abs().max().item() < 1e-5
        assert ok, "不挂 hook 时，有缓存和没缓存就不一样：先把第 3 步的检查改对"
        handle = add_to_residual(mdl, 1, vec)
        try:
            with torch.no_grad():
                full = mdl(idx)
                c = KVCache(2)
                inc = torch.cat([mdl(idx[:, :4], c)] + [mdl(idx[:, t : t + 1], c) for t in range(4, 10)], dim=1)
            torch.manual_seed(7)
            a = mdl.generate(idx[:, :4], 20)
            torch.manual_seed(7)
            b = generate_cached(mdl, idx[:, :4], 20)
        finally:
            handle.remove()
        assert c.length(0) == 10 and c.length(1) == 10, (f"挂着 hook 时，两层的缓存存了 {c.length(0)}、{c.length(1)} 个字，"
                                                          "都应该是 10：hook 不能把 cache 弄丢")
        assert (full - inc).abs().max().item() < 1e-5, "挂着 hook 时，有缓存和没缓存的 logits 应该一样"
        assert torch.equal(a, b), "挂着 hook 时，有缓存和没缓存生成的字应该一样（先看第 4 步的检查过没过）"
    _report("capture_residuals、add_to_residual", [
        ("层数 + 1 个残差流，每一个都对得上；最后一个接上 norm_f 和 LM Head 就是 logits；hook 都摘掉了", capture),
        ("第 0、1、2 层各加一次，和手算的一样；摘掉以后恢复原样；挂着 hook 时生成也对", add),
        ("没有用现成的注意力、softmax、线性层", _rule(capture_residuals, add_to_residual))])

print("检查工具已就绪。")
'''

WARMUP = r'''
# ① 白板 1.1 节：从 "ROMEO:\n"（7 个字）开始写 1000 个字，一共喂进模型多少个字
P, N = 7, 1000
print("不用缓存：", f"{sum(P + i for i in range(N)):,}", "个字（7 + 8 + … + 1006）")
print("用缓存：  ", f"{P + N - 1:,}", "个字（先喂 7 个，之后每步 1 个）")

# ② 白板 1.2 节：Day 6 的模型 KV 缓存多大（6 层，2 个 KV 头，head_dim = 16，float32 每个数 4 字节）
per_token = 2 * 6 * 2 * 16
print(f"\n每个字 {per_token} 个数 = {per_token * 4:,} 字节；1000 个字 {per_token * 4 * 1000 / 1e6:.2f} MB；"
      f"先复制成 8 个头再存：{per_token * 4 * 1000 * 4 / 1e6:.2f} MB")

# ③ 白板 1.3 节：tril(diagonal=d) 留下第 j 列 ≤ 第 i 行 + d 的格子
for d in [0, 3]:
    print(f"\ntorch.ones(2, 5).tril(diagonal={d})：")
    print(torch.ones(2, 5).tril(diagonal=d).int())

# ④ 白板 1.3 节：新来的字在位置 7，cos、sin 表用第 7 行
cos7 = rope_cos_sin(8, 16)[0][7:]
print("\n表算到 8 行，取 [7:]：形状", list(cos7.shape), "，前 4 个数", [round(v, 3) for v in cos7[0, :4].tolist()])
print("直接 rope_cos_sin(1, 16) 拿到的是第 0 行（全是 1）：", rope_cos_sin(1, 16)[0][0, :4].tolist())
'''

COMMON = r'''
torch.set_grad_enabled(False)          # 今天只做推理，不算梯度
text = open(DATA, encoding="utf-8").read()
tok = CharTokenizer(text)
n = int(0.9 * len(text))
train_text, val_text = text[:n], text[n:]
model = load_model(CKPT, "cpu")
L = len(model.blocks)
print(f"Day 6 的模型：{L} 层，参数 {sum(p.numel() for p in model.parameters()):,} 个")

def ids(s, device="cpu"):
    return torch.tensor([tok.encode(s)], device=device)

def pad(s, width, right=False):
    """按显示宽度补空格：一个汉字占两格，表格才能对齐。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return " " * (width - w) + s if right else s + " " * (width - w)

def show(c):
    return {"\n": "\\n", " ": "␣"}.get(c, c)
'''

SAME = r'''
# ---- 有缓存和没缓存，算出来的一样吗 ----
x = ids(val_text[:128])
full = model(x)                                   # 不用缓存：整段一次算完
cache = KVCache(L)
parts = [model(x[:, :64], cache)] + [model(x[:, t : t + 1], cache) for t in range(64, 128)]
inc = torch.cat(parts, dim=1)                     # 用缓存：先喂前 64 个字，再一个一个喂后 64 个
print(f"logits 最多差 {(full - inc).abs().max().item():.1e}（logits 本身在 ±{full.abs().max().item():.0f} 以内）")
print(f"每个位置最可能的下一个字：{int((full.argmax(-1) == inc.argmax(-1)).sum())}/128 个一样")
print(f"缓存里存了多少：第 0 层的 k 是 {list(cache.k[0].shape)}（batch，KV 头，字数，head_dim）")

prompt = "ROMEO:\n"
torch.manual_seed(0)
a = model.generate(ids(prompt), 120)
torch.manual_seed(0)
b = generate_cached(model, ids(prompt), 120)
print(f"\n从 {prompt!r} 开始生成 120 个字，随机种子一样：一个字不差 {torch.equal(a, b)}")
print(tok.decode(b[0].tolist()))
'''

SPEED = r'''
# ---- 快多少：从 "ROMEO:\n" 开始生成 N 个字 ----
NS = [100, 500, 1000]                 # ← 嫌慢可以去掉 1000（不用缓存时，CPU 上要 40 秒左右）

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

for dev in (["cpu", DEV] if DEV != "cpu" else ["cpu"]):
    mdl = load_model(CKPT, dev)
    start = ids("ROMEO:\n", dev)
    generate_cached(mdl, start, 5); mdl.generate(start, 5)   # 先热身一次
    print(f"设备：{dev}")
    print("  " + pad("N", 6) + pad("不用缓存", 14, True) + pad("用缓存", 14, True) + pad("快了", 10, True) + pad("一样", 8, True))
    for N in NS:
        torch.manual_seed(0)
        t1, o1 = timed(lambda: mdl.generate(start, N), dev)
        torch.manual_seed(0)
        t2, o2 = timed(lambda: generate_cached(mdl, start, N), dev)
        print("  " + pad(str(N), 6) + pad(f"{t1:.2f} 秒", 14, True) + pad(f"{t2:.2f} 秒", 14, True)
              + pad(f"{t1 / t2:.1f} 倍", 10, True) + pad(str(torch.equal(o1.cpu(), o2.cpu())), 8, True))
'''

LENS = r'''
# ---- 读残差流：每一层出口的残差流，直接接上最后的 RMSNorm 和 LM Head，看它会猜哪个字 ----
W = model.embed.weight

def lens(prompt, target):
    rs = capture_residuals(model, ids(prompt))
    t = tok.encode(target)[0]
    print(f"{prompt[-22:]!r} 的下一个字，正确答案 {target!r}")
    for layer, h in enumerate(rs):
        p = stable_softmax(model.norm_f(h[0, -1]) @ W.T)
        top = p.topk(3)
        name = "Embedding" if layer == 0 else f"第 {layer} 层"
        tops = "  ".join(f"{show(tok.decode([i]))} {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))
        print("  " + pad(name, 11) + f"P({show(target)}) = {p[t]:.2f}    最可能的 3 个：{tops}")

lens("First Citizen:\nBefore we proceed any further, hear me spea", "k")
lens("ROMEO:\nI do not know what you mean.\n\nJULI", "E")
lens("JULIET:\nO Romeo, Romeo! wherefore art thou", " ")
# ← 换个句子试试：lens("你的前文", "你觉得的下一个字")
'''

STEER = r'''
# ---- 改残差流：先找"人名方向"，再加进第 2 层 ----
def labels(s):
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

def collect(s, layer, T=128):
    """把 s 切成每段 T 个字，记下第 layer 层出口每个位置的残差流和标签。"""
    lab, x = labels(s), ids(s)[0]
    hs, ls = [], []
    for i in range(0, len(s) - T + 1, T):
        hs.append(capture_residuals(model, x[i : i + T][None])[layer][0])
        ls.append(lab[i : i + T])
    return torch.cat(hs), torch.cat(ls)

LAYER = 2                             # ← 换一层试试（课后第 1 题）
h, lab = collect(train_text[:300_000], LAYER)
name_mean, line_mean = h[lab == 1].mean(0), h[lab == 2].mean(0)
v = name_mean - line_mean
print(f"人名行里的大写字母 {int((lab == 1).sum()):,} 个，台词里的小写字母 {int((lab == 2).sum()):,} 个")
print(f"人名方向 v：长度 {v.norm():.1f}；一个位置的残差流平均长度 {h.norm(dim=-1).mean():.1f}")

# 先读：验证集里每个位置的残差流，减掉两组的中点，投影到 v 上
hv, labv = collect(val_text[:50_000], LAYER)
score = (hv - (name_mean + line_mean) / 2) @ (v / v.norm())
print(f"\n验证集：人名行里的大写字母 {(score[labv == 1] > 0).float().mean() * 100:.0f}% 是正的；"
      f"台词里的小写字母 {(score[labv == 2] < 0).float().mean() * 100:.1f}% 是负的")

# 再改：第 LAYER 层出口每个位置都加上 α × v
UP = torch.tensor([c.isupper() for c in tok.decode(list(range(tok.vocab_size)))])
steer_prompt = "ROMEO:\nI do not know what you mean, my good "
x = ids(steer_prompt)
print(f"\n{steer_prompt[-20:]!r} 的下一个字")
print("  " + pad("α", 6) + pad("P(大写字母)", 14, True) + "   最可能的 5 个")
for alpha in [0, 0.5, 1, 1.5, 2]:
    hook = add_to_residual(model, LAYER, alpha * v)
    try:
        p = stable_softmax(model(x)[0, -1])
    finally:
        hook.remove()
    top = p.topk(5)
    tops = "  ".join(f"{show(tok.decode([i]))} {val:.2f}" for val, i in zip(top.values.tolist(), top.indices.tolist()))
    print("  " + pad(f"{alpha:g}", 6) + pad(f"{p[UP].sum():.2f}", 14, True) + "   " + tops)
'''

STEER_GEN = r'''
# ---- 加着 α × v 接着写 80 个字（随机种子一样，温度 0.8）----
for alpha in [0, 1, 2]:               # ← 试试负的 α（课后第 2 题）
    hook = add_to_residual(model, LAYER, alpha * v)
    try:
        torch.manual_seed(0)
        out = generate_cached(model, x, 80, temperature=0.8)
    finally:
        hook.remove()
    print(f"α = {alpha}：" + repr(tok.decode(out[0, x.shape[1]:].tolist())))
'''

SOLUTION_CELL = ('#@title 参考答案（先自己写！） { display-mode: "form" }\n'
                 'show_solution = False   # 改成 True 再运行这个单元\n\n'
                 f"SOLUTION = r'''\n{d7}\n'''\n\n"
                 'print(SOLUTION if show_solution else "把 show_solution 改成 True 再运行，就能看到参考答案。")')


def build(filled: bool):
    t = (lambda k: SOL[k]) if filled else (lambda k: TODO[k])
    cells = [
        md('''
# Codelab · Day 7：推理与可解释性

这是 Day 7 教程（`docs/day7.html`）的动手部分。白板讲解（16 分钟）先按教程讲完，再从这里开始。

**做法：** 和前几天一样，每一步先读说明，把 TODO 填完，再运行下面的检查单元。全部 ✅ 再进入下一步。

**你将构建：** 带偏移的因果 mask 和 KV 缓存；带缓存的多头注意力；用缓存生成（`generate_cached`）；用 hook 读出、改写残差流。

**你将看到：**
- 有缓存和没缓存，生成的字一个不差；生成 1000 个字，CPU 上快 9 倍多
- 逐层读残差流，"hear me spea" 的下一个字 k 到第 4 层才冒出来
- 往第 2 层加一个"人名方向"，模型一行接一行地写起人名来

| 步 | 内容 | 时间 |
|---|---|---|
| 0 | 准备环境（下载 Day 6 训练好的模型） | 1 分钟 |
| 1 | 热身：把白板上的手算跑一遍 | 2 分钟 |
| 2 | TODO 1：causal_mask、KVCache.update | 3 分钟 |
| 3 | TODO 2：带缓存的多头注意力 | 5 分钟 |
| 4 | TODO 3：generate_cached | 3 分钟 |
| 5 | TODO 4：capture_residuals、add_to_residual | 5 分钟 |
| 6 | 有缓存和没缓存：一样吗、快多少 | 3 分钟 |
| 7 | 读残差流 | 2 分钟 |
| 8 | 改残差流 | 3 分钟 |
| 9 | 收尾 | 2 分钟 |

**设备：** 今天不训练，只有 CPU 也够用。第 6 步测速度要 1–2 分钟。

**规则：** 不能用 `F.scaled_dot_product_attention`、现成的 softmax、`nn.Linear`；`generate_cached` 里不能调用 `model.generate`。hook 用 PyTorch 的 `register_forward_hook`。检查单元会核对这一点。
'''),
        md('''
## 全景：今天给模型加两样东西

```
KV 缓存（TODO 1–3）
  预填充：整段前文 ──► 模型（每一层把 k、v 存进缓存）──► 最后一个位置的 logits ──► 抽一个字
  解码：  新来的 1 个字 ──► 模型（每一层：算它的 q、k、v；k、v 接到缓存后面；q 和缓存里所有的 k 打分）──► 抽下一个字

hook（TODO 4）
  Embedding ─► 第 1 层 ─► 第 2 层 ─► … ─► 第 6 层 ─► RMSNorm ─► LM Head
     x0          x1        x2 ▲              x6
  读：每个出口挂一个 hook，记下 x0 … x6         写：第 2 层出口每个位置加上 α × v
```
'''),
        md('''
## 第 0 步：准备环境 ⏱ 1 分钟

- **本地：** `cd mini-transformer && git pull`，然后 `.venv/bin/jupyter lab day7_codelab.ipynb`。建议先复制一份 `day7_boxuan.ipynb` 在副本里做，`git pull` 时不会冲突。
- **Google Colab：** "文件 → 上传笔记本"，上传这个文件。语料和 Day 6 训练好的模型（`data/day6_model.pt`，约 4 MB）会自动下载。

依次运行下面三个单元：环境、Day 1–6 的部件、检查工具。后两个在 Colab 里代码默认折叠。
'''),
        code(SETUP),
        code(PARTS, cellView="form"),
        code(CHECKS, cellView="form"),
        md('''
## 第 1 步：热身 ⏱ 2 分钟

把白板上的手算跑一遍，和你在白板上算的对一下：
1. 1.1 节：写 1000 个字，不用缓存一共喂进去 506,500 个字，用缓存只要 1,006 个。
2. 1.2 节：每个字的 KV 缓存 1,536 字节；先复制再存，大 4 倍。
3. 1.3 节：`tril(diagonal=3)` 就是 `causal_mask(2, 5)`。
4. 1.3 节：新来的字在位置 7，要用 cos 表的第 7 行；直接 `rope_cos_sin(1, …)` 拿到的是第 0 行。
'''),
        code(WARMUP),
        md("## 第 2 步：causal_mask、KVCache.update ⏱ 3 分钟\n\n**TODO 1：** " + HINT["todo1"]),
        code(t("todo1"), codelab="todo1"),
        code("check_cache(causal_mask, KVCache)"),
        md("## 第 3 步：带缓存的多头注意力 ⏱ 5 分钟\n\n先运行下面这个现成的单元（Day 3 的注意力，mask 换成了 `causal_mask(t_q, t_k)`），"
           "再写多头注意力。`Block`、`MinimalLM`、`load_model` 也是现成的，写完运行它，再运行检查。\n\n**TODO 2：** " + HINT["todo2"]),
        code(ATTN),
        code(t("todo2"), codelab="todo2"),
        code(MODEL),
        code("check_attention(MultiHeadAttention, MinimalLM)"),
        md("## 第 4 步：generate_cached ⏱ 3 分钟\n\n**TODO 3：** " + HINT["todo3"]),
        code(t("todo3"), codelab="todo3"),
        code("check_generate(generate_cached, MinimalLM)"),
        md("## 第 5 步：capture_residuals、add_to_residual ⏱ 5 分钟\n\n**TODO 4：** " + HINT["todo4"]
           + "\n\n检查的第二项最后还会挂着 hook 生成一段，用到 TODO 3 的 `generate_cached`。"),
        code(t("todo4"), codelab="todo4"),
        code("check_hooks(capture_residuals, add_to_residual, MinimalLM)"),
        md('''
## 第 6 步：有缓存和没缓存，一样吗、快多少 ⏱ 3 分钟

> **停一下，先猜：** 生成 1000 个字，喂进模型的字少了 500 倍。实际能快多少倍？

先运行下一个单元，读入语料和 Day 6 训练好的模型，再准备几个小工具。
'''),
        code(COMMON),
        code(SAME),
        md('''
- **logits 最多差 1e-5，不是 0：** 两种算法做加法的顺序不一样，float32 的舍入误差不一样。128 个位置最可能的字都一样。
- **生成的字一个不差：** 每一步抽字用的概率只在小数点后五六位上不一样，同样的随机数，抽到的是同一个字。
- **为什么只写 120 个字：** 前文 7 个 + 120 个 = 127 个，不超过训练时的 128。再长，模型没见过那么远的距离，就开始乱。
'''),
        code(SPEED),
        md('''
- **喂进去的字少了 500 倍，CPU 上只快了 9 倍多。** 每一步还有很多和字数无关的开销：Python 循环、每层十几次小矩阵乘法的调用。这个模型太小（128 维），这些开销比真正的计算还多。注意力那部分也省不掉：新来的字要和前面所有的字打分。
- **字数多 10 倍，不用缓存慢了 70 倍左右，用缓存慢了 20 倍左右。** 不用缓存，每一步都算整段，总时间大约和字数的平方成正比。用缓存时，`torch.cat` 每一步都把整个缓存复制一遍，越长越慢。真正的推理框架会先开好一大块内存，往里写，不复制。
- **在 Mac 上，MPS 反而比 CPU 慢：** 一次只生成 1 个字，每一步的计算很小，GPU 每次启动的开销占了大头。大模型、一次生成很多条时，GPU 才占优。
'''),
        md('''
## 第 7 步：读残差流 ⏱ 2 分钟

把每一层出口的残差流直接接上最后的 RMSNorm 和 LM Head，就当模型在这一层就停了，看它会猜哪个字（logit lens）。

> **停一下，先猜：** "hear me spea" 的下一个字是 k。第几层才能看出来？
'''),
        code(LENS),
        md('''
- **"spea"：** 第 1–3 层都猜 r（"ea" 后面常接 r），第 4 层才换成 k。光看最后几个字不够，要看出是 "hear me spea"。
- **"JULI"：** 第 1–2 层猜 I，第 3 层 E 追上来，第 5 层 E 已经 0.94。
- **"wherefore art thou"：** 一直猜 g，最后一层才改成空格（0.76）。
- **Embedding 那一行都是当前这个字自己：** 只看到当前的字，又共享权重，和自己的点积最大。
'''),
        md('''
## 第 8 步：改残差流 ⏱ 3 分钟

在训练集的前 30 万个字上，记下第 2 层出口的残差流，分两组：人名行里的大写字母、台词里的小写字母。两组平均值的差 v 叫"人名方向"。先拿它去读验证集，再把 α × v 加进第 2 层。

> **停一下，先猜：** 把"人名方向"加进第 2 层，模型会写出什么？

约半分钟。
'''),
        code(STEER),
        md('''
- **先读：** 在没见过的验证集上，人名字母 96% 投影是正的，台词字母 99.9% 是负的。第 2 层的残差流里，"现在在人名行里"这件事看得出来。
- **再改：** α = 0.5 时变化不大（0.15 → 0.25）；α = 1 时跳到 0.90，最可能的 5 个字全是大写；α = 1.5 以后就是 1.00。
'''),
        code(STEER_GEN),
        md('''
- α = 0 时正常写台词。α = 1 时台词里混进了人名和冒号。α = 2 时一行接一行全是编出来的人名，每个都以冒号结尾：模型以为自己一直在人名行里。
- 模型的参数一个没动，只是推理时往第 2 层的残差流里加了一个 128 维的向量。这叫 **activation steering**（激活引导）。
- 想多知道一点：这个方向到底是什么（第 0 层和第 2 层比一比）、换成随机方向行不行、删掉它会怎样。见 `docs/day7.html` 白板 1.5 节"多讲一点"。
'''),
        md('''
## 第 9 步：收尾 ⏱ 2 分钟

**今天学到了什么？**
- KV 缓存：因果 mask 让前面字的 k、v 永远不变，存起来，新来一个字只算它自己。先转再存、复制之前存；RoPE 和 mask 都要从缓存的长度开始数。
- 缓存只改变快慢，不改变结果：随机种子一样，写出来的字一个不差。
- hook：不改模型代码，读出、改写中间的残差流。
- 模型里面不是黑箱：逐层读，看得到答案在哪一层冒出来；找到一个方向，加进去，就能改它的行为。

**这一周：** 一个 Llama / OLMo 2 结构的语言模型，从分词到生成，每一行都是自己写的。和真的大模型比，只是小：OLMo 2 1B 有 16 层、d_model = 2048，参数是我们的 1000 多倍。

**加餐：** MoE（混合专家，`moe_codelab.ipynb`）：每一层的 MLP 换成 4 个专家，每个字只挑一个算，和 Day 6 的模型比。以后还有一个：把 OLMo 2 1B 的权重装进自己写的模型（`norm_pos="olmo2"`），logits 和 Hugging Face 的实现对齐。

### 动手试试（课后）

1. 换一层：第 8 步里 `LAYER = 2` 改成 1、4、6（方向也在那一层找）。要多大的 α，P(大写字母) 才过 0.9？
2. 反过来加：`steer_prompt` 换成 `"ROMEO:\\nI do not know what you mean.\\n\\n"`（下一行本该是人名），α 取 −1、−2。模型还写人名吗？
3. 自己找一个方向：比如"问句里的字"减"陈述句里的字"，加进去，看模型是不是更爱写问号。
4. Day 6 生成时只看最近 128 个字。有了缓存，还能这样截断吗？
'''),
        md('''
**参考结果：**

1. 我们试过：每一层都在 α = 1 到 1.5 之间过 0.9。第 1、2、3、5、6 层 α = 1 时已经是 0.90–0.96，第 4 层要 1.5（0.97）。
2. α = 0 时下一个字是大写的概率是 1.00，接着写 "LEONTES:"。α = −1 时还是写人名，可写成了 "Clown:"：大写开头、后面小写的那种名字。α = −2 时 P(大写字母) 降到 0.04，接着写出来的是一串小写的乱字。
3. 没有标准答案。提示：用 `labels()` 那样的函数给每个字分组，`collect()` 收集残差流，两组平均值相减。
4. 不能直接截。截断以后，窗口里第一个字的位置变成了 0，后面的字看到的前文也变了，每一层的 k、v 都要重算，缓存里存的全作废。只扔掉最老的 k、v（滑动窗口）是另一种算法，结果和"截断后整段重算"不完全一样。
'''),
        md('''
## 完成 🎉

一周的课到这里就结束了：一个现代 Transformer，从分词、注意力、RoPE、训练，到 KV 缓存和 hook，每一行都是自己写的。

同样的内容也有 `.py` 版本：`day7_skeleton.py`、`test_day7.py`、`run_day7.py`。课后可以打开 `docs/day7_guide.html`，看参考答案的逐行精讲。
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
