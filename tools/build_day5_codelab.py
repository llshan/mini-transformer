"""生成 day5_codelab.ipynb（学生版）；加 --filled 再生成一份填好参考答案的，用来从头跑一遍做验证。

用法（在仓库根目录）：
    python tools/build_day5_codelab.py
    python tools/build_day5_codelab.py --filled /tmp/day5_filled.ipynb
"""
import argparse
import re
from pathlib import Path

import nbformat as nbf

DAY = "day5"
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--filled", metavar="PATH", help="另外生成一份填好参考答案的 notebook，用来从头跑一遍做验证")
_args = _ap.parse_args()
repo = str(Path(__file__).resolve().parent.parent)
out_learner, out_filled = f"{repo}/{DAY}_codelab.ipynb", _args.filled


def body_of(path):
    src = open(path, encoding="utf-8").read()
    src = src.split('"""', 2)[2] if src.startswith('"""') else src  # 去掉开头的模块说明
    src = re.sub(r"^(import|from) .*\n", "", src, flags=re.M)
    src = re.sub(r"^# Day 1–4 的部件.*\n", "", src, flags=re.M)
    return src.strip()


d1 = body_of(f"{repo}/solutions/day1_solution.py")
d2 = body_of(f"{repo}/solutions/day2_solution.py")
d3 = body_of(f"{repo}/solutions/day3_solution.py")
d4 = body_of(f"{repo}/solutions/day4_solution.py")
# 前几天的 MinimalLM 按名字找 Block、MultiHeadAttention；今天会定义新的，所以前几天的改名，Day3LM、Day4LM 才不会用错
d3 = re.sub(r"\bBlock\b", "Day3Block", d3)
d4 = re.sub(r"\bBlock\b", "Day4Block", d4)
d4 = re.sub(r"\bMultiHeadAttention\b", "Day4MHA", d4)
d5 = body_of(f"{repo}/solutions/day5_solution.py")
skel = body_of(f"{repo}/day5_skeleton.py")


def grab(name, src=d5):
    m = re.search(rf"^(class|def) {name}\b.*?(?=^(class|def) |\Z)", src, re.S | re.M)
    return m.group(0).strip()


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s, **meta):
    c = nbf.v4.new_code_cell(s.strip("\n"))
    c.metadata.update(meta)
    return c


# ---------------------------------------------------------------- TODO 单元：学生版取自 day5_skeleton.py，填好的取自参考答案
TODO = {
    "todo1": grab("rotate_2d", skel),
    "todo2": grab("rope_cos_sin", skel),
    "todo3": grab("rotate_half", skel) + "\n\n\n" + grab("apply_rope", skel),
    "todo4": grab("MultiHeadAttention", skel),
}
SOL = {
    "todo1": grab("rotate_2d"),
    "todo2": grab("rope_cos_sin"),
    "todo3": grab("rotate_half") + "\n\n\n" + grab("apply_rope"),
    "todo4": grab("MultiHeadAttention"),
}
for k in TODO:
    assert "raise NotImplementedError" in TODO[k] and "raise NotImplementedError" not in SOL[k], k

MODEL = ('# 现成的：和 Day 4 一样，只是注意力换成了带 RoPE 的。运行即可\n'
         + grab("Block", skel) + "\n\n\n" + grab("MinimalLM", skel) + '\n\n\nprint("Block、MinimalLM 已就绪。")')

# ---------------------------------------------------------------- 共用的单元
SETUP = r'''
import copy, math, os, time, unicodedata, urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F   # 只在检查里借用；训练时的 F.cross_entropy 到 Day 6 再手写

torch.set_num_threads(1)          # 模型很小，单线程反而更快

DATA = "data/tinyshakespeare.txt"
if not os.path.exists(DATA):       # 在 Colab 里第一次运行时自动下载语料
    os.makedirs("data", exist_ok=True)
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", DATA)
print("PyTorch", torch.__version__, "| 语料", f"{os.path.getsize(DATA):,}", "字节")
'''

PARTS = ('#@title Day 1–4 的部件（已经写好，运行即可） { display-mode: "form" }\n'
         "# 分词器、Embedding、softmax、生成循环、线性层、RMSNorm、SwiGLU、Day 3 的 attention、Day 4 的拆头合头、repeat_kv、\n"
         "# 多头注意力，和 solutions/ 里的参考答案一样\n\n"
         + d1 + "\n\n\nDay1LM = MinimalLM\n\n\n" + d2 + "\n\n\nDay2LM = MinimalLM\n\n\n" + d3
         + "\n\n\nDay3LM = MinimalLM\n\n\n" + d4
         + "\n\n\nDay4LM = MinimalLM   # 今天的 MinimalLM 会继承它；Day 4 的多头注意力叫 Day4MHA\n"
         'print("Day 1–4 的部件已就绪。")')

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

_BANNED = ("scaled_dot_product_attention", "MultiheadAttention", "F.softmax", "torch.softmax", ".softmax(",
           "nn.Softmax", "nn.Linear", "F.linear")

def _rule(*objs):
    def f():
        bad = _uses(objs, *_BANNED)
        assert not bad, f"规则：不能用 {bad}"
    return f

def _ref_cos_sin(T, hd, base=10000.0):
    """参考答案：和 Hugging Face 的 OLMo 2 一样的算法，用 float64 算。"""
    theta = base ** (-torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    ang = torch.arange(T, dtype=torch.float64)[:, None] * theta[None, :]
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos().float(), ang.sin().float()

def _ref_rope(x, base=10000.0):
    """另一种算法，不经过 rotate_half：把每一对 (x_i, x_{i+hd/2}) 看成复数，乘上 e^{i·mθ}。"""
    T, hd = x.shape[-2], x.shape[-1]
    theta = base ** (-torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    ang = torch.arange(T, dtype=torch.float64)[:, None] * theta[None, :]
    z = torch.complex(x[..., : hd // 2].double(), x[..., hd // 2:].double()) * torch.polar(torch.ones_like(ang), ang)
    return torch.cat([z.real, z.imag], dim=-1).to(x.dtype)

def check_rotate_2d(rotate_2d):
    def ccw():
        e1, e2 = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
        r = rotate_2d(e1, math.pi / 2)
        assert tuple(r.shape) == (2,), f"输出形状应该和输入一样是 (2,)，得到 {tuple(r.shape)}"
        assert not torch.allclose(r, -e2, atol=1e-6), \
            "转反了：(1, 0) 逆时针转 90° 应该得到 (0, 1)。检查 sin 前面的正负号：x' = x·cos − y·sin，y' = x·sin + y·cos"
        assert torch.allclose(r, e2, atol=1e-6), f"(1, 0) 转 90° 应该得到 (0, 1)，得到 {r.tolist()}"
        assert torch.allclose(rotate_2d(e2, math.pi / 2), -e1, atol=1e-6), "(0, 1) 转 90° 应该得到 (-1, 0)"
    def batched():
        torch.manual_seed(0)
        v, ang = torch.randn(5, 2), torch.randn(5)
        out = rotate_2d(v, ang)
        expect = torch.stack([v[:, 0] * ang.cos() - v[:, 1] * ang.sin(), v[:, 0] * ang.sin() + v[:, 1] * ang.cos()], -1)
        assert torch.allclose(out, expect, atol=1e-6), "angle 是张量时，第 i 行应该转 angle[i]"
        assert torch.allclose(out.norm(dim=-1), v.norm(dim=-1), atol=1e-5), "旋转不应该改变向量的长度"
    def relative():
        torch.manual_seed(1)
        q, k = torch.randn(2), torch.randn(2)
        dot = lambda m, n: (rotate_2d(q, m * 1.0) * rotate_2d(k, n * 1.0)).sum().item()
        assert abs(dot(5, 3) - dot(45, 43)) < 1e-4, "q 在 5、k 在 3，和 q 在 45、k 在 43，打分应该一样：只看差 2"
    _report("rotate_2d", [("逆时针转：(1, 0) 转 90° 是 (0, 1)", ccw), ("每一行转自己的角度，长度不变", batched),
                          ("打分只看两个位置的差", relative), ("没有用现成的注意力或线性层", _rule(rotate_2d))])

def check_rope_cos_sin(rope_cos_sin):
    T, hd = 16, 8
    def shape():
        cos, sin = rope_cos_sin(T, hd)
        assert tuple(cos.shape) == (T, hd) and tuple(sin.shape) == (T, hd), \
            f"cos、sin 的形状都应为 [seq_len, head_dim] = {(T, hd)}，得到 {tuple(cos.shape)}、{tuple(sin.shape)}"
        assert torch.allclose(cos[0], torch.ones(hd)) and torch.allclose(sin[0], torch.zeros(hd), atol=1e-7), \
            "位置 0 的角度都是 0：cos 全是 1，sin 全是 0"
    def speeds():
        cos, sin = rope_cos_sin(T, hd)
        assert torch.allclose(cos[:, : hd // 2], cos[:, hd // 2:]) and torch.allclose(sin[:, : hd // 2], sin[:, hd // 2:]), \
            "第 i 维和第 i + 4 维是一对，要转同一个角度：最后一步是 torch.cat([angles, angles], dim=-1)"
        a1 = torch.atan2(sin[1, : hd // 2], cos[1, : hd // 2])
        assert torch.allclose(a1, torch.tensor([1.0, 0.1, 0.01, 0.001]), atol=1e-6), \
            f"4 对数每个位置各转 1、0.1、0.01、0.001 弧度，得到 {[round(a, 4) for a in a1.tolist()]}：指数是 2i / head_dim"
        rc, rs = _ref_cos_sin(T, hd)
        assert torch.allclose(cos, rc, atol=1e-6) and torch.allclose(sin, rs, atol=1e-6), "和参考实现不一致"
    def base():
        rc, rs = _ref_cos_sin(40, 16, base=500000.0)
        c2, s2 = rope_cos_sin(40, 16, base=500000.0)
        if not (torch.allclose(c2, rc, atol=1e-5) and torch.allclose(s2, rs, atol=1e-5)):
            c10, _ = _ref_cos_sin(40, 16)
            assert not torch.allclose(c2, c10, atol=1e-5), "要用传进来的 base（OLMo 2 用 500,000），不要写死 10000"
            raise AssertionError("head_dim = 16、base = 500,000 时和参考实现不一致：先把上一项改对")
    _report("rope_cos_sin", [("形状 [T, hd]，位置 0 不转", shape), ("4 对的速度 1、0.1、0.01、0.001，第 i 维和第 i + 4 维一样", speeds),
                             ("用传进来的 base", base), ("没有用现成的注意力或线性层", _rule(rope_cos_sin))])

def check_rope(rotate_half, apply_rope, rope_cos_sin):
    def half():
        out = rotate_half(torch.arange(1.0, 9.0))
        expect = torch.tensor([-5.0, -6, -7, -8, 1, 2, 3, 4])
        assert not torch.equal(out, -expect), "正负号反了：应该是 [−x2, x1]，不是 [x2, −x1]"
        assert torch.equal(out, expect), f"rotate_half([1..8]) 应为 {expect.tolist()}，得到 {out.tolist()}"
        y = torch.randn(2, 3, 5, 8)
        assert torch.equal(rotate_half(y), torch.cat([-y[..., 4:], y[..., :4]], dim=-1)), "要在最后一维上切"
    def apply():
        torch.manual_seed(0)
        x = torch.randn(2, 3, 12, 8)
        cos, sin = _ref_cos_sin(12, 8)
        out = apply_rope(x, cos, sin)
        assert tuple(out.shape) == tuple(x.shape), f"形状应该不变：{tuple(x.shape)}，得到 {tuple(out.shape)}"
        assert torch.allclose(out, _ref_rope(x), atol=1e-5), "和复数乘法的写法不一致：应该是 x * cos + rotate_half(x) * sin"
        assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-4), "RoPE 只是旋转，每个向量的长度应该不变"
    def distance():
        torch.manual_seed(0)
        T, hd = 16, 8
        q, k = torch.randn(hd), torch.randn(hd)
        cos, sin = rope_cos_sin(T, hd)
        S = apply_rope(q.expand(1, 1, T, hd), cos, sin)[0, 0] @ apply_rope(k.expand(1, 1, T, hd), cos, sin)[0, 0].T
        assert torch.allclose(S[1:, 1:], S[:-1, :-1], atol=1e-4), "q、k 同时往后挪一位，打分应该不变"
        assert abs(S[5, 3] - S[5, 1]) > 1e-3, "隔 2 个字和隔 4 个字，打分应该不一样"
    _report("rotate_half、apply_rope", [("rotate_half：[1..8] -> [−5..−8, 1..4]", half),
                                        ("apply_rope：和复数乘法一致，长度不变", apply),
                                        ("同一个 q、k 同时往后挪，打分不变", distance),
                                        ("没有用现成的注意力或线性层", _rule(rotate_half, apply_rope))])

def _rms(t, w):
    return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * w

def _ref_attention(attn, x, rope_q=True, rope_k=True, rope_v=False):
    H, KV, hd = attn.n_heads, attn.n_kv_heads, attn.head_dim
    B, T, _ = x.shape
    q = _rms(x @ attn.q_proj.weight.T, attn.q_norm.weight).view(B, T, H, hd).transpose(1, 2)
    k = _rms(x @ attn.k_proj.weight.T, attn.k_norm.weight).view(B, T, KV, hd).transpose(1, 2)
    v = (x @ attn.v_proj.weight.T).view(B, T, KV, hd).transpose(1, 2)
    q, k, v = (_ref_rope(t) if r else t for t, r in [(q, rope_q), (k, rope_k), (v, rope_v)])
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    return out.transpose(1, 2).reshape(B, T, H * hd) @ attn.o_proj.weight.T

def check_mha(MultiHeadAttention, Day4MHA):
    def ref():
        torch.manual_seed(0)
        D, H, KV = 64, 8, 2
        attn = MultiHeadAttention(D, H, n_kv_heads=KV)
        n = sum(p.numel() for p in attn.parameters())
        assert n == sum(p.numel() for p in Day4MHA(D, H, n_kv_heads=KV).parameters()), "RoPE 没有参数，参数量应该和 Day 4 一样"
        with torch.no_grad():
            attn.q_norm.weight.copy_(torch.randn(D)); attn.k_norm.weight.copy_(torch.randn(KV * D // H))
        x1 = torch.randn(2, 10, D, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        try:
            out = attn(x1)
        except NotImplementedError:
            raise
        except RuntimeError as e:
            if "must match the size" not in str(e):
                raise
            raise AssertionError(f"cos、sin 和 q、k 的形状对不上：cos、sin 应该是 [T, head_dim]，T = x.shape[1]，"
                                 f"head_dim = self.head_dim（每个头的维数，不是 D）。原来的报错：{e}") from None
        expect = _ref_attention(attn, x2)
        if not torch.allclose(out, expect, atol=1e-5):
            with torch.no_grad():
                assert not torch.allclose(out, _ref_attention(attn, x2, rope_q=False, rope_k=False), atol=1e-5), \
                    "输出和 Day 4 一模一样：forward 里还没有给 q、k 加 RoPE"
                assert not torch.allclose(out, _ref_attention(attn, x2, rope_v=True), atol=1e-5), \
                    "v 也转了：RoPE 只加在 q、k 上，v 是取回来的内容，不用转"
                assert not torch.allclose(out, _ref_attention(attn, x2, rope_k=False), atol=1e-5), \
                    "只转了 q：k 也要转，打分才只取决于两个位置的差"
            raise AssertionError(f"和参考实现不一致，最大误差 {(out - expect).abs().max().item():.2e}："
                                 "顺序是 投影 -> q_norm、k_norm -> 拆头 -> q、k 各自 apply_rope -> repeat_kv -> attention")
        g = torch.randn_like(out)
        out.backward(g); expect.backward(g)
        assert torch.allclose(x1.grad, x2.grad, atol=1e-5), "对输入的梯度和参考实现不一致"
    def order():
        torch.manual_seed(0)
        x = torch.randn(1, 12, 64)
        perm = torch.cat([torch.randperm(11), torch.tensor([11])])   # 前 11 个位置打乱，最后一个不动
        on, off = MultiHeadAttention(64, 8, n_kv_heads=2), MultiHeadAttention(64, 8, n_kv_heads=2, rope=False)
        with torch.no_grad():
            d_on = (on(x)[0, -1] - on(x[:, perm])[0, -1]).abs().max().item()
            d_off = (off(x)[0, -1] - off(x[:, perm])[0, -1]).abs().max().item()
        assert d_off < 1e-4, f"rope=False 时应该和 Day 4 一样分不清顺序（差 {d_off:.1e}）"
        assert d_on > 1e-3, "加了 RoPE，打乱前面的位置，最后一位的输出应该变"
    def causal():
        torch.manual_seed(0)
        attn = MultiHeadAttention(64, 8, n_kv_heads=2)
        x = torch.randn(1, 8, 64)
        x2 = x.clone(); x2[0, -1] += 1.0
        with torch.no_grad():
            diff = (attn(x2) - attn(x)).abs().amax(dim=-1)[0]
        assert torch.all(diff[:-1] == 0), "改了最后一个位置，前面的位置也变了"
    _report("MultiHeadAttention", [("8 个 Q 头、2 个 KV 头、QK-Norm、RoPE：前向和梯度与参考实现一致", ref),
                                   ("打乱前面的位置，最后一位变了；rope=False 时不变", order),
                                   ("改最后一个位置，前面不变", causal),
                                   ("没有用现成的注意力或线性层", _rule(MultiHeadAttention.forward))])

print("检查工具已就绪。")
'''

WARMUP = r'''
# ① 平面上的旋转：旋转矩阵 [[cos, −sin], [sin, cos]]，逆时针转 deg 度
def R(deg):
    a = math.radians(deg)
    return torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

show = lambda v: "(" + ", ".join(f"{x:.3f}".replace("-0.000", "0.000") for x in v.tolist()) + ")"
print("(1, 0) 转 30°：", show(R(30) @ torch.tensor([1.0, 0.0])))
print("(3, 4) 转 90°：", show(R(90) @ torch.tensor([3.0, 4.0])))

# ② 白板 1.2 节：q = k = (1, 0)，每个位置转 30°，点积只看差
e1 = torch.tensor([1.0, 0.0])
for m_, n_ in [(2, 1), (4, 3), (4, 0)]:          # ← 换几组试试
    q, k = R(30 * m_) @ e1, R(30 * n_) @ e1
    print(f"q 在位置 {m_}，k 在位置 {n_}（差 {m_ - n_}）：q -> {show(q)}，k -> {show(k)}，点积 {q @ k:+.3f}")

# ③ 整张点积表：每条斜线上的数一样
print("整张点积表（第 m 行：q 在位置 m；第 n 列：k 在位置 n）：")
for m_ in range(6):
    row = [f"{(R(30 * m_) @ e1) @ (R(30 * n_) @ e1):6.2f}".replace("-0.00", " 0.00") for n_ in range(m_ + 1)]
    print(f"  q 在 {m_}", "".join(row))

# ④ 白板 1.3 节的 "to you"：最后的 'u' 找 'o'。'o' 的 k = (2, 0)，别的字的 k = (0, 0)，打分 = q·k / 2
chars, k_o = "to you", torch.tensor([2.0, 0.0])
for name, q, rope in [("没有位置，q = (4, 0)", torch.tensor([4.0, 0.0]), False),
                      ("RoPE，q = (3.46, −2)", R(-30) @ torch.tensor([4.0, 0.0]), True)]:   # 少转一格：找上一个字
    qq = R(30 * 5) @ q if rope else q                                                       # 'u' 在位置 5
    scores = torch.tensor([(qq @ (R(30 * n) @ k_o if rope else k_o)).item() / 2 if c == "o" else 0.0
                           for n, c in enumerate(chars)])
    print(f"{name}  打分 {[round(v, 2) + 0.0 for v in scores.tolist()]}  权重 {[round(v, 3) for v in stable_softmax(scores).tolist()]}")

# ⑤ 白板 1.4 节：只有一种速度会认错。'o' 隔 d 个字时每一对的打分（q 比 k 少转一格）
def pair_score(step, d, pos=20):                 # 'u' 在位置 pos，'o' 在位置 pos − d，每个位置转 step 度
    q = R(step * pos - step) @ torch.tensor([4.0, 0.0])
    k = R(step * (pos - d)) @ k_o
    return (q @ k).item() / 2
for d in [1, 2, 7, 13]:
    f, s = pair_score(30, d), pair_score(3, d)
    print(f"隔 {d:>2} 个字：快的一对（30°）{f:+.2f}，慢的一对（3°）{s:+.2f}，加起来 {f + s:+.2f}")

# ⑥ 真模型：head_dim = 8 有 4 对数，第 i 对每个位置转 θ_i = 10000^(−2i/8)
for i in range(4):
    th = 10000 ** (-2 * i / 8)
    print(f"第 {i} 对：每个位置转 {th:g} 弧度，转一圈要 {2 * math.pi / th:,.1f} 个位置")
'''

COMMON = r'''
text = open(DATA, encoding="utf-8").read()
tok = CharTokenizer(text)
V = tok.vocab_size
data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
LR = 3e-3   # 和 Day 3、Day 4 一样

def get_batch(split, B=32, T=64):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    return torch.stack([d[i:i + T] for i in ix]), torch.stack([d[i + 1:i + T + 1] for i in ix])

def lm_loss(model, x, y):
    return F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))

@torch.no_grad()
def val_loss(model, iters=50, T=64):
    """验证集 loss：固定取同样的 50 个 batch 求平均。T 是每段多少个字。"""
    state = torch.get_rng_state()  # 不打乱训练用的随机数
    torch.manual_seed(1)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch("val", T=T)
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

class WithPosition(nn.Module):
    """GPT-2 的做法：每个位置再学一个向量，加到 Embedding 上。只学了 max_len 个位置。"""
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
'''

TRAIN = COMMON + r'''
# ---- 主实验：位置信息从哪儿来？（约 80 秒） ----
models = {}
torch.manual_seed(0); models["Day4 无位置"] = Day4LM(V, 64, n_layers=1, n_heads=8, n_kv_heads=2)
torch.manual_seed(0); models["位置向量"] = WithPosition(Day4LM(V, 64, n_layers=1, n_heads=8, n_kv_heads=2))
torch.manual_seed(0); models["1 头 RoPE"] = MinimalLM(V, 64, n_layers=1, n_heads=1)
torch.manual_seed(0); models["8 头 RoPE"] = MinimalLM(V, 64, n_layers=1, n_heads=8, n_kv_heads=2)
for k, m in models.items():
    print(f"  {pad(k, 14)}参数 {sum(p.numel() for p in m.parameters()):,}")
print()
t0 = time.time()
train(models)
print(f"\n用时 {time.time() - t0:.0f} 秒。最终 val loss：" + "，".join(f"{k} {val_loss(m):.3f}" for k, m in models.items()))
'''

HEADS = r'''
@torch.no_grad()
def attention_weights(model, x):
    """第一层每个头的注意力权重 [B, H, T, T]：和 forward 里的步骤一样，只是把权重留下来。"""
    blk = model.blocks[0]
    a = blk.attn
    hx = blk.attn_norm(model.embed(x))
    q = split_heads(a.q_norm(a.q_proj(hx)), a.n_heads)
    k = split_heads(a.k_norm(a.k_proj(hx)), a.n_kv_heads)
    v = split_heads(a.v_proj(hx), a.n_kv_heads)
    cos, sin = rope_cos_sin(x.shape[1], a.head_dim)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    rep = a.n_heads // a.n_kv_heads
    _, w = attention(q, repeat_kv(k, rep), repeat_kv(v, rep))
    return w

state = torch.get_rng_state(); torch.manual_seed(1)
x, _ = get_batch("val")
torch.set_rng_state(state)
T = x.shape[1]
cols = [("自己", 0, 0), ("前 1 个", 1, 1), ("前 2 个", 2, 2), ("前 3 个", 3, 3), ("前 4–7 个", 4, 7), ("更远", 8, T)]
print("每个位置把注意力分给了多远的字（第 16–63 位平均，每行加起来是 1）")
print("   " + pad("", 16) + "".join(pad(c, 10, True) for c, _, _ in cols))
for name in ["8 头 RoPE", "1 头 RoPE"]:
    w = attention_weights(models[name], x)
    for h in range(w.shape[1]):
        row = [sum(w[:, h, t, max(t - hi, 0): t - lo + 1].sum(-1).mean().item() for t in range(16, T)) / (T - 16)
               for _, lo, hi in cols]
        label = f"8 头 RoPE：头 {h}" if name == "8 头 RoPE" else "1 头 RoPE"
        print("   " + pad(label, 16) + "".join(f"{v:>10.2f}" for v in row))
'''

ORDER = r'''
# ---- 打乱前面的字，最后一个字不动 ----
ctx = "First Citizen:\nBefore we proceed"     # ← 换成别的句子试试
idx = torch.tensor([tok.encode(ctx)])
g = torch.Generator().manual_seed(0)
shuffled = idx.clone()
shuffled[0, :-1] = idx[0, :-1][torch.randperm(idx.shape[1] - 1, generator=g)]
print(f"打乱以后：{tok.decode(shuffled[0].tolist())!r}")
top = lambda pr: " ".join(f"{tok.decode([j])!r} {p:.2f}" for p, j in zip(pr.topk(3).values.tolist(), pr.topk(3).indices.tolist()))
with torch.no_grad():
    for k in ["Day4 无位置", "8 头 RoPE"]:
        pa = stable_softmax(models[k](idx)[0, -1])
        pb = stable_softmax(models[k](shuffled)[0, -1])
        print(f"  {pad(k, 12)} 原文：{top(pa)}    打乱：{top(pb)}")

# ---- 比训练时更长的文本 ----
def windowed(window):
    """只让每个位置看最近 window 个字（包括自己）的 attention。"""
    def att(q, k, v, causal=True):
        T = q.shape[-2]
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        i, j = torch.arange(T)[:, None], torch.arange(T)[None, :]
        scores = scores.masked_fill((j > i) | (j <= i - window), float("-inf"))
        w = stable_softmax(scores)
        return w @ v, w
    return att

mr = models["8 头 RoPE"]
print("\n训练时每段只有 64 个字。拿更长的文本来测（约 10 秒）：")
print("   " + pad("", 30) + "".join(pad(f"T = {t}", 10, True) for t in [64, 128, 256]))
print("   " + pad("8 头 RoPE", 30) + "".join(f"{val_loss(mr, T=t):>10.3f}" for t in [64, 128, 256]))
plain_attention = attention
attention = windowed(64)      # 临时换掉：MultiHeadAttention.forward 调用的就是这个名字
try:
    print("   " + pad("8 头 RoPE，只看最近 64 个字", 30) + "".join(f"{val_loss(mr, T=t):>10.3f}" for t in [64, 128, 256]))
finally:
    attention = plain_attention
'''

THINK = r'''
# 相邻配对（RoPE 原论文、Meta 原版 Llama）：第 2i 维和第 2i+1 维是一对
def apply_rope_adjacent(x, base=10000.0):
    T, hd = x.shape[-2], x.shape[-1]
    theta = 1.0 / (base ** (torch.arange(0, hd, 2).float() / hd))
    ang = torch.arange(T).float()[:, None] * theta[None, :]
    c, s = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)

def forward_adjacent(a, x):
    """和 MultiHeadAttention.forward 一样，只是 RoPE 换成相邻配对。"""
    q = split_heads(a.q_norm(a.q_proj(x)), a.n_heads)
    k = split_heads(a.k_norm(a.k_proj(x)), a.n_kv_heads)
    v = split_heads(a.v_proj(x), a.n_kv_heads)
    q, k = apply_rope_adjacent(q), apply_rope_adjacent(k)
    r = a.n_heads // a.n_kv_heads
    out, _ = attention(q, repeat_kv(k, r), repeat_kv(v, r))
    return a.o_proj(merge_heads(out))

def to_adjacent(w, n_heads):
    """每个头的行从 [0, 1, 2, 3 | 4, 5, 6, 7] 排成 [0, 4, 1, 5, 2, 6, 3, 7]：原来配对的第 i、i+4 行挨在一起。"""
    hd = w.shape[0] // n_heads
    return w.reshape(n_heads, 2, hd // 2, *w.shape[1:]).transpose(1, 2).reshape(w.shape)

print("一个头的 8 行重排以后：", to_adjacent(torch.arange(8), 1).tolist())
a = models["8 头 RoPE"].blocks[0].attn
x = torch.randn(2, 64, 64)
b = copy.deepcopy(a)
with torch.no_grad():
    b.q_proj.weight.copy_(to_adjacent(a.q_proj.weight, a.n_heads))
    b.k_proj.weight.copy_(to_adjacent(a.k_proj.weight, a.n_kv_heads))
    b.q_norm.weight.copy_(to_adjacent(a.q_norm.weight, a.n_heads))     # QK-Norm 的权重也是一维一个，跟着排
    b.k_norm.weight.copy_(to_adjacent(a.k_norm.weight, a.n_kv_heads))
    print(f"不重排，直接换成相邻配对：输出最大差 {(forward_adjacent(a, x) - a(x)).abs().max():.2f}")
    print(f"重排 W_q、W_k 的行以后：  输出最大差 {(forward_adjacent(b, x) - a(x)).abs().max():.1e}")
'''

SOLUTION_CELL = ('#@title 参考答案（先自己写！） { display-mode: "form" }\n'
                 'show_solution = False   # 改成 True 再运行这个单元\n\n'
                 f"SOLUTION = r'''\n{d5}\n'''\n\n"
                 'print(SOLUTION if show_solution else "把 show_solution 改成 True 再运行，就能看到参考答案。")')

FLOW = open(f"{repo}/docs/day5.md", encoding="utf-8").read()
FLOW = FLOW[FLOW.index("x ─┬─ q_proj ─► q_norm ─► split_heads ─► apply_rope"):]
FLOW = FLOW[: FLOW.index("\n```")]


def build(filled: bool):
    t = (lambda k: SOL[k]) if filled else (lambda k: TODO[k])
    cells = [
        md('''
# Codelab · Day 5：位置信息 RoPE

这是 Day 5 教程（`docs/day5.html`）的动手部分。白板讲解（18 分钟）先按教程讲完，再从这里开始。

**做法：** 和前几天一样，每一步先读说明，把 TODO 填完，再运行下面的检查单元。全部 ✅ 再进入下一步。

**你将构建：** 平面上的旋转；RoPE 的 cos、sin 表；`rotate_half` 和 `apply_rope`；给 Day 4 的多头注意力加上 RoPE。写法和 Hugging Face 的 OLMo 2 一样。

**你将看到：**
- loss 从 2.35 降到 1.82，比 GPT-2 那种"每个位置学一个向量"还好，而且不加参数
- 有了位置，8 个头分工更细：有一个头专看上一个字
- 打乱前面的字，预测变了；拿比训练时更长的文本去测，loss 变差

| 步 | 内容 | 时间 |
|---|---|---|
| 0 | 准备环境 | 1 分钟 |
| 1 | 热身：把白板上的手算跑一遍 | 2 分钟 |
| 2 | TODO 1：rotate_2d | 3 分钟 |
| 3 | TODO 2：rope_cos_sin | 5 分钟 |
| 4 | TODO 3：rotate_half、apply_rope | 5 分钟 |
| 5 | TODO 4：带 RoPE 的 MultiHeadAttention | 4 分钟 |
| 6 | 训练：位置信息从哪儿来 | 2 分钟 |
| 7 | 每个头看多远；顺序和长度 | 2 分钟 |
| 8 | 收尾和思考题 | 2 分钟 |

**规则：** 不能用 `F.scaled_dot_product_attention`、`nn.MultiheadAttention`、`torch.softmax` / `F.softmax` / `x.softmax`、`nn.Linear` / `F.linear`。cos、sin 用 `torch.cos` / `torch.sin`（或 `x.cos()`、`x.sin()`）自己算。注意力直接调用 Day 3 的 `attention`，拆头、合头、复制 KV 头用 Day 4 的函数。检查单元会核对这一点。
'''),
        md(f'''
## 全景：RoPE 加在哪儿

```
{FLOW}
```

- q、k 先做 QK-Norm、再拆头，然后按位置转一个角度；v 不转。
- 每个头 head_dim = 8 维，看成 4 对：第 i 维和第 i + 4 维是一对。

| | 每个位置转 | 转一圈要几个位置 |
|---|---|---|
| 第 0 对 | 1 弧度 | 6.3 |
| 第 1 对 | 0.1 弧度 | 63 |
| 第 2 对 | 0.01 弧度 | 628 |
| 第 3 对 | 0.001 弧度 | 6,283 |
'''),
        md('''
## 第 0 步：准备环境 ⏱ 1 分钟

- **本地：** `cd mini-transformer && git pull`，然后 `.venv/bin/jupyter lab day5_codelab.ipynb`。建议先复制一份 `day5_boxuan.ipynb` 在副本里做，`git pull` 时不会冲突。
- **Google Colab：** "文件 → 上传笔记本"，上传这个文件。语料会自动下载。

依次运行下面三个单元：环境、Day 1–4 的部件、检查工具。后两个在 Colab 里代码默认折叠。
'''),
        code(SETUP),
        code(PARTS, cellView="form"),
        code(CHECKS, cellView="form"),
        md('''
## 第 1 步：热身 ⏱ 2 分钟

用旋转矩阵把白板上的手算跑一遍（白板上为了好算，每个位置转 30°），和你在白板上算的对一下：
1. (1, 0) 转 30° 是 (0.866, 0.5)；(3, 4) 转 90° 是 (−4, 3)，长度还是 5。
2. 1.2 节的手算表：q 在 2、k 在 1，和 q 在 4、k 在 3，坐标全变了，点积都是 0.866。
3. 整张点积表：每条斜线上的数一样，打分只看隔了几个字。
4. 1.3 节的 "to you"：没有位置时，两个 'o' 各分到 0.482；加上 RoPE、q 少转一格，紧挨着的 'o' 分到 0.916。
5. 1.4 节的快慢两对：快的一对分不清隔 1 个和隔 13 个，慢的一对分不清隔 1 个和隔 2 个，加起来隔 1 个最高。
6. 真模型的 4 对数各转多快。
'''),
        code(WARMUP),
        md('''
## 第 2 步：rotate_2d ⏱ 3 分钟

**TODO 1：** 白板 1.2 节的公式：x′ = x cos θ − y sin θ，y′ = x sin θ + y cos θ。

```python
angle = torch.as_tensor(angle, dtype=v.dtype)
c, s = torch.cos(angle), torch.sin(angle)
x, y = v[..., 0], v[..., 1]
return torch.stack([x * c - y * s, x * s + y * c], dim=-1)
```

**坑：** sin 前面的正负号写反，就成了顺时针转。
'''),
        code(t("todo1"), codelab="todo1"),
        code("check_rotate_2d(rotate_2d)"),
        md('''
## 第 3 步：rope_cos_sin ⏱ 5 分钟

**TODO 2：** 三步。

```python
inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))   # [hd/2]：θ_0 … θ_3
angles = torch.arange(seq_len).float()[:, None] * inv_freq[None, :]           # [T, hd/2]：位置 × θ
angles = torch.cat([angles, angles], dim=-1)                                  # [T, hd]
return angles.cos(), angles.sin()
```

前三行就是白板 1.5 节的角度表：第一行算出 4 对的速度 [1, 0.1, 0.01, 0.001]；第二行用 `[:, None]` 和 `[None, :]` 把位置（竖着排）和速度（横着排）乘成一张 [T, 4] 的表，第 t 行第 i 列是 t × θ_i；第三行左右接一遍，变成 [T, 8]。前 4 个位置：

```
角度       第 0 维  第 1 维  第 2 维  第 3 维 | 第 4 维  第 5 维  第 6 维  第 7 维
位置 0       0       0       0       0     |   0       0       0       0
位置 1       1       0.1     0.01    0.001 |   1       0.1     0.01    0.001
位置 2       2       0.2     0.02    0.002 |   2       0.2     0.02    0.002
位置 3       3       0.3     0.03    0.003 |   3       0.3     0.03    0.003
```

最后接一遍，是因为第 i 维和第 i + 4 维是一对，要转同一个角度。

**两个坑：**
- 写成 `torch.arange(head_dim // 2) / head_dim`，漏了 2，速度就成了 1、0.32、0.1、0.03。
- 用 `repeat_interleave(2)` 代替 `cat`：变成相邻两维转同一个角度，和 `rotate_half` 的配对对不上。
'''),
        code(t("todo2"), codelab="todo2"),
        code("check_rope_cos_sin(rope_cos_sin)"),
        md('''
## 第 4 步：rotate_half、apply_rope ⏱ 5 分钟

**TODO 3：** 两个函数加起来 3 行。

```python
x1, x2 = x.chunk(2, dim=-1)
return torch.cat([-x2, x1], dim=-1)        # rotate_half

return x * cos + rotate_half(x) * sin      # apply_rope
```

拿一对 (x₀, x₄) 验算：前一半得到 x₀ cos − x₄ sin，后一半得到 x₄ cos + x₀ sin，正是 `rotate_2d` 的公式。cos、sin 是 `[T, hd]`，乘 `[B, H, T, hd]` 时会自动广播。

**两个坑：** `rotate_half` 写成 `[x2, -x1]`；`apply_rope` 写成 `x * cos - rotate_half(x) * sin`。两种都是转反了。

检查的最后一项就是 RoPE 的核心：同一个 q、k 同时往后挪一位，打分不变。

检查全部 ✅ 以后，运行下面那个单元：把白板 1.5 节的 [1, 2, …, 8] 放在位置 1 算一遍。第 0 维应该是 −3.667，第 4 维应该是 3.543，和用 `rotate_2d` 把 (1, 5) 转 1 弧度一样。
'''),
        code(t("todo3"), codelab="todo3"),
        code("check_rope(rotate_half, apply_rope, rope_cos_sin)"),
        code('''# 白板 1.5 节的手算：x = [1, 2, …, 8] 放在位置 1
cos, sin = rope_cos_sin(2, 8)
fmt = lambda v: [round(t, 3) + 0.0 for t in v.tolist()]
x8 = torch.arange(1.0, 9.0)
print("cos 表位置 1 那一行：", fmt(cos[1]))
print("sin 表位置 1 那一行：", fmt(sin[1]))
print("rotate_half(x)：     ", fmt(rotate_half(x8)))
print("apply_rope 的结果：  ", fmt(apply_rope(x8, cos[1], sin[1])))
print("rotate_2d((1, 5), 1 弧度)：", fmt(rotate_2d(torch.tensor([1.0, 5.0]), 1.0)))'''),
        md('''
## 第 5 步：带 RoPE 的 MultiHeadAttention ⏱ 4 分钟

**TODO 4：** `__init__` 是现成的。在 Day 4 的 forward 里加两行：

```python
q = split_heads(self.q_norm(self.q_proj(x)), self.n_heads)
k = split_heads(self.k_norm(self.k_proj(x)), self.n_kv_heads)
v = split_heads(self.v_proj(x), self.n_kv_heads)
if self.rope:
    cos, sin = rope_cos_sin(x.shape[1], self.head_dim, self.rope_base)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
n_rep = self.n_heads // self.n_kv_heads
out, _ = attention(q, repeat_kv(k, n_rep), repeat_kv(v, n_rep))
return self.o_proj(merge_heads(out))
```

**三个坑：** v 也转了；只转了 q（打分就不再只看距离了）；cos、sin 表按整个 D 的宽度算（每个头只有 head_dim = 8 维）。

先 `repeat_kv` 再转也对，结果一样，只是 2 份 k 复制成 8 份以后再转，多转了 6 份。
'''),
        code(t("todo4"), codelab="todo4"),
        code("check_mha(MultiHeadAttention, Day4MHA)"),
        code(MODEL),
        md('''
## 第 6 步：训练：位置信息从哪儿来 ⏱ 2 分钟

直接运行，CPU 上约 80 秒。用同样的 batch 训练四个模型：

| 模型 | 位置信息 |
|---|---|
| Day4 无位置 | 没有 |
| 位置向量 | GPT-2 的做法：每个位置学一个向量，加到输入上 |
| 1 头 RoPE | RoPE，只有 1 个头 |
| 8 头 RoPE | RoPE，8 个 Q 头、2 个 KV 头、QK-Norm，和 Day 4 一样 |

> **停一下，先猜：** RoPE 和位置向量，哪个好？有了位置，8 个头比 1 个头能好多少？（Day 4 只好 0.02）

换一台机器跑，loss 的第三位小数可能和教程里不一样，这不说明代码写错了。
'''),
        code(TRAIN),
        md('''
**看三件事：**

1. **RoPE 最好：** 约 1.824，比位置向量（约 1.853）还好，而且一个参数都没加。位置向量多了 64 × 64 = 4,096 个参数。
2. **比 Day 4（约 2.345）好了 0.5。** Day 2 到 Day 4 每天最多降 0.12。
3. **有了位置，多头才有用：** 8 个头比 1 个头（约 1.908）好 0.08；Day 4 没有位置时只好 0.02。
'''),
        md('''
## 第 7 步：每个头看多远；顺序和长度 ⏱ 2 分钟

> **停一下，先猜：** 训练时每段只有 64 个字。拿 256 个字去测，会怎样？
'''),
        code(HEADS),
        md('''
- **头 6 专看上一个字**（约 0.58），头 4 主要看上上个字（约 0.39）。
- 头 0–3 有三分之一到一半的注意力给了 8 个字以外，更像 Day 4 那样按内容找。
- 1 个头只能折中：看近处，就顾不上远处。
'''),
        code(ORDER),
        md('''
- **打乱前文：** Day 4 的预测一模一样；RoPE 的模型变了。
- **比训练时更长：** 128 个字约 2.09，256 个字约 2.71，越长越差。
- **只看最近 64 个字，又回到约 1.82。** 所以位置编号大不是问题，RoPE 只看距离；问题是训练时最远只隔 63 个字，更远的距离从来没见过。真模型在多长的文本上训练，才在多长的文本上好用。
'''),
        md('''
## 第 8 步：收尾 ⏱ 2 分钟

**今天学到了什么？**
- 注意力本身分不清顺序。RoPE 按位置把 q、k 转一个角度，打分就只取决于两个字隔了多远。
- 几对数各转各的速度：快的分清近处，慢的分清远处。
- 没有新参数，只加在 q、k 上，放在 QK-Norm 和拆头之后。
- 只在训练时见过的距离以内好用。

**还差什么？** 深度：到现在只有 1 层。Day 6 把 Block 叠成多层，再手写交叉熵。

### 思考题（课后）

Hugging Face 的 OLMo 2 把第 i 维和第 i + 4 维配成一对；RoPE 原论文和 Meta 原版的 Llama 代码，把相邻两维（第 2i、2i + 1 维）配成一对。两种写法从头训练，效果一样吗？为什么 Hugging Face 转换 Meta 的 Llama 权重时，要先把 `W_q`、`W_k` 的行重新排一遍？

提示：打分是 q、k 对应维相乘再加起来。把 q 的 8 维、k 的 8 维按同一种顺序重新排一下，打分变不变？先猜，再运行下面的单元：它用今天训练好的 8 头模型，换成相邻配对，看重排 `W_q`、`W_k` 的行前后，输出差多少。
'''),
        code(THINK),
        md('''
**参考结果：**

- **不重排，输出就变了：** 相邻配对转的是第 0、1 维，可这个模型学到的是第 0、4 维一对。
- **重排以后一样**（只差浮点舍入误差）：哪两维配对只是给维度起名字，q、k 按同一种顺序排，点积不变。所以从头训练，两种写法一样好：我们用相邻配对训练过一次，loss 1.815，今天的写法 1.824。
- 装别人训练好的权重时，就必须对上。Hugging Face 的转换脚本 `convert_llama_weights_to_hf.py` 里有一个 `permute` 函数，做的就是上面 `to_adjacent` 反过来的事。
- 和 Day 4 的 `repeat` 与 `repeat_interleave` 是同一类问题。
'''),
        md('''
## 完成 🎉

模型现在知道顺序了：多头、GQA、QK-Norm、RoPE，注意力部分和 OLMo 2 一样了。明天 Day 6 把 Block 叠成多层。

同样的内容也有 `.py` 版本：`day5_skeleton.py`、`test_day5.py`、`train_day5.py`。课后可以打开 `docs/day5_guide.html`，看参考答案的逐行精讲，还能拖滑块看向量怎么转。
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
