"""Day 5 验收：pytest -v test_day5.py

默认测试你写的 day5_skeleton.py。想用参考答案跑：IMPL=solutions.day5_solution pytest -v test_day5.py
"""
import ast
import importlib
import inspect
import math
import os
import textwrap

import torch
import torch.nn.functional as F

from solutions.day4_solution import MultiHeadAttention as Day4MHA
from solutions.day4_solution import MinimalLM as Day4LM

_m = importlib.import_module(os.environ.get("IMPL", "day5_skeleton"))
rotate_2d, rope_cos_sin, rotate_half, apply_rope = _m.rotate_2d, _m.rope_cos_sin, _m.rotate_half, _m.apply_rope
MultiHeadAttention, Block, MinimalLM = _m.MultiHeadAttention, _m.Block, _m.MinimalLM


def _ref_cos_sin(T, hd, base=10000.0):
    """参考答案：和 Hugging Face 的 OLMo 2 一样的算法，用 float64 算。"""
    theta = base ** (-torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    ang = torch.arange(T, dtype=torch.float64)[:, None] * theta[None, :]
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos().float(), ang.sin().float()


def _ref_rope(x, base=10000.0):
    """另一种算法，不经过 rotate_half：把每一对 (x_i, x_{i+hd/2}) 看成复数 x_i + i·x_{i+hd/2}，乘上 e^{i·mθ}。"""
    T, hd = x.shape[-2], x.shape[-1]
    theta = base ** (-torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    ang = torch.arange(T, dtype=torch.float64)[:, None] * theta[None, :]
    z = torch.complex(x[..., : hd // 2].double(), x[..., hd // 2:].double()) * torch.polar(torch.ones_like(ang), ang)
    return torch.cat([z.real, z.imag], dim=-1).to(x.dtype)


def test_rotate_2d():
    """TODO 1：逆时针转；转完长度不变；两个向量各转一个角度，点积只取决于两个角度的差；白板 1.2 节的手算。"""
    e1, e2 = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    r = rotate_2d(e1, math.pi / 2)
    assert tuple(r.shape) == (2,), f"输出形状应该和输入一样是 (2,)，得到 {tuple(r.shape)}"
    if torch.allclose(r, torch.tensor([0.0, -1.0]), atol=1e-6):
        raise AssertionError("转反了：(1, 0) 逆时针转 90° 应该得到 (0, 1)。检查 sin 前面的正负号：x' = x·cos − y·sin，y' = x·sin + y·cos")
    assert torch.allclose(r, e2, atol=1e-6), f"(1, 0) 转 90° 应该得到 (0, 1)，得到 {r.tolist()}"
    assert torch.allclose(rotate_2d(e2, math.pi / 2), -e1, atol=1e-6), "(0, 1) 转 90° 应该得到 (-1, 0)"
    r34 = rotate_2d(torch.tensor([3.0, 4.0]), math.pi / 2)
    assert torch.allclose(r34, torch.tensor([-4.0, 3.0]), atol=1e-5), f"白板 1.2 节：(3, 4) 转 90° 应该得到 (-4, 3)，得到 {r34.tolist()}"
    torch.manual_seed(0)
    v, ang = torch.randn(5, 2), torch.randn(5)
    out = rotate_2d(v, ang)  # 每一行转自己的角度
    expect = torch.stack([v[:, 0] * ang.cos() - v[:, 1] * ang.sin(), v[:, 0] * ang.sin() + v[:, 1] * ang.cos()], -1)
    assert torch.allclose(out, expect, atol=1e-6), "angle 是张量时，第 i 行应该转 angle[i]"
    assert torch.allclose(out.norm(dim=-1), v.norm(dim=-1), atol=1e-5), "旋转不应该改变向量的长度"
    q, k = torch.randn(2), torch.randn(2)
    dot = lambda m, n: (rotate_2d(q, m * 1.0) * rotate_2d(k, n * 1.0)).sum().item()  # 每个位置转 1 弧度
    assert abs(dot(5, 3) - dot(45, 43)) < 1e-4, "q 在位置 5、k 在位置 3，和 q 在 45、k 在 43，打分应该一样：只看差 2"
    # 白板 1.2 节的手算表：q = k = (1, 0)，每个位置转 30°
    d30 = lambda m, n: (rotate_2d(e1, math.radians(30 * m)) * rotate_2d(e1, math.radians(30 * n))).sum().item()
    got = [round(d30(2, 1), 3), round(d30(4, 3), 3), round(d30(4, 0), 3)]
    assert got == [0.866, 0.866, -0.5], f"白板 1.2 节的手算表应该是 0.866、0.866、-0.5，得到 {got}"


def test_rope_cos_sin():
    """TODO 2：形状 [T, hd]；位置 0 不转；第 i 对每个位置转 base^(−2i/hd) 弧度；第 i 维和第 i + hd/2 维转同一个角度。"""
    T, hd = 16, 8
    cos, sin = rope_cos_sin(T, hd)
    assert tuple(cos.shape) == (T, hd) and tuple(sin.shape) == (T, hd), \
        f"cos、sin 的形状都应为 [seq_len, head_dim] = {(T, hd)}，得到 {tuple(cos.shape)}、{tuple(sin.shape)}"
    assert torch.allclose(cos[0], torch.ones(hd)) and torch.allclose(sin[0], torch.zeros(hd), atol=1e-7), \
        "位置 0 的角度都是 0：cos 全是 1，sin 全是 0"
    assert torch.allclose(cos[:, : hd // 2], cos[:, hd // 2:]) and torch.allclose(sin[:, : hd // 2], sin[:, hd // 2:]), \
        "第 i 维和第 i + hd/2 维是一对，要转同一个角度：最后一步是 torch.cat([angles, angles], dim=-1)"
    angles_at_1 = torch.atan2(sin[1, : hd // 2], cos[1, : hd // 2])
    assert torch.allclose(angles_at_1, torch.tensor([1.0, 0.1, 0.01, 0.001]), atol=1e-6), \
        f"head_dim = 8 时，4 对数每个位置各转 1、0.1、0.01、0.001 弧度，得到 {[round(a, 4) for a in angles_at_1.tolist()]}"
    rc, rs = _ref_cos_sin(T, hd)
    assert torch.allclose(cos, rc, atol=1e-6) and torch.allclose(sin, rs, atol=1e-6), "和参考实现不一致"
    rc, rs = _ref_cos_sin(40, 16, base=500000.0)
    c2, s2 = rope_cos_sin(40, 16, base=500000.0)
    assert torch.allclose(c2, rc, atol=1e-5) and torch.allclose(s2, rs, atol=1e-5), "要用传进来的 base（OLMo 2 用 500,000）"


def test_rotate_half():
    """TODO 3：[1, 2, …, 8] -> [−5, −6, −7, −8, 1, 2, 3, 4]，对任意多的前置维度都成立。"""
    x = torch.arange(1.0, 9.0)
    out = rotate_half(x)
    expect = torch.tensor([-5.0, -6, -7, -8, 1, 2, 3, 4])
    if torch.equal(out, -expect):
        raise AssertionError("正负号反了：应该是 [−x2, x1]，不是 [x2, −x1]")
    assert torch.equal(out, expect), f"rotate_half([1..8]) 应为 {expect.tolist()}，得到 {out.tolist()}"
    y = torch.randn(2, 3, 5, 8)
    assert torch.equal(rotate_half(y), torch.cat([-y[..., 4:], y[..., :4]], dim=-1)), "要在最后一维上切"


def test_apply_rope():
    """TODO 3：每一对 (x_i, x_{i+hd/2}) 按位置转一个角度；和复数乘法的写法一致；每个向量的长度不变；白板 1.5 节的手算。"""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 12, 8)
    cos, sin = _ref_cos_sin(12, 8)  # 用参考的 cos、sin，只测 apply_rope 本身
    out = apply_rope(x, cos, sin)
    assert tuple(out.shape) == tuple(x.shape), f"形状应该不变：{tuple(x.shape)}，得到 {tuple(out.shape)}"
    assert torch.allclose(out, _ref_rope(x), atol=1e-5), \
        "和复数乘法的写法不一致：应该是 x * cos + rotate_half(x) * sin"
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-4), "RoPE 只是旋转，每个向量的长度应该不变"
    assert torch.allclose(out[..., 0, :], x[..., 0, :]), "位置 0 不转"
    # 白板 1.5 节的手算表：x = [1, 2, …, 8] 放在位置 1
    c1, s1 = _ref_cos_sin(2, 8)
    got = apply_rope(torch.arange(1.0, 9.0), c1[1], s1[1])
    expect = torch.tensor([-3.667, 1.391, 2.930, 3.992, 3.543, 6.170, 7.030, 8.004])
    assert torch.allclose(got, expect, atol=1e-3), \
        f"白板 1.5 节：[1, 2, …, 8] 在位置 1 应该得到 {expect.tolist()}，得到 {[round(v, 3) for v in got.tolist()]}"


def test_scores_depend_only_on_distance():
    """RoPE 的核心：同一个 q、同一个 k，放到位置 m、n，打分只取决于 m − n。"""
    torch.manual_seed(0)
    T, hd = 16, 8
    q, k = torch.randn(hd), torch.randn(hd)
    cos, sin = rope_cos_sin(T, hd)
    qr = apply_rope(q.expand(1, 1, T, hd), cos, sin)[0, 0]  # 同一个 q 放在每个位置上
    kr = apply_rope(k.expand(1, 1, T, hd), cos, sin)[0, 0]
    S = qr @ kr.T  # S[m, n]：q 在位置 m、k 在位置 n 的打分
    assert torch.allclose(S[1:, 1:], S[:-1, :-1], atol=1e-4), \
        "q、k 同时往后挪一位，打分应该不变：S[m+1, n+1] = S[m, n]"
    assert abs(S[5, 3] - S[5, 1]) > 1e-3, "隔 2 个字和隔 4 个字，打分应该不一样"


def _rms(t, w):
    return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * w


def _reference_attention(attn, x, rope_q=True, rope_k=True, rope_v=False):
    """参考实现：Day 4 的 GQA + QK-Norm，q、k 拆头以后按 OLMo 2 的顺序加 RoPE。"""
    H, KV, hd = attn.n_heads, attn.n_kv_heads, attn.head_dim
    B, T, _ = x.shape
    q = _rms(x @ attn.q_proj.weight.T, attn.q_norm.weight).view(B, T, H, hd).transpose(1, 2)
    k = _rms(x @ attn.k_proj.weight.T, attn.k_norm.weight).view(B, T, KV, hd).transpose(1, 2)
    v = (x @ attn.v_proj.weight.T).view(B, T, KV, hd).transpose(1, 2)
    q, k, v = (_ref_rope(t) if r else t for t, r in [(q, rope_q), (k, rope_k), (v, rope_v)])
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    return out.transpose(1, 2).reshape(B, T, H * hd) @ attn.o_proj.weight.T


def test_mha_with_rope_matches_reference():
    """TODO 4：8 个 Q 头、2 个 KV 头、QK-Norm、RoPE，前向和梯度都与参考实现一致。"""
    torch.manual_seed(0)
    D, H, KV = 64, 8, 2
    attn = MultiHeadAttention(D, H, n_kv_heads=KV)
    n = sum(p.numel() for p in attn.parameters())
    assert n == sum(p.numel() for p in Day4MHA(D, H, n_kv_heads=KV).parameters()), "RoPE 没有参数，参数量应该和 Day 4 一样"
    with torch.no_grad():
        attn.q_norm.weight.copy_(torch.randn(D))
        attn.k_norm.weight.copy_(torch.randn(KV * D // H))
    x1 = torch.randn(2, 10, D, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    try:
        out = attn(x1)
    except RuntimeError as e:
        if "must match the size" not in str(e):
            raise
        raise AssertionError(f"cos、sin 和 q、k 的形状对不上：cos、sin 应该是 [T, head_dim]，T = x.shape[1]，"
                             f"head_dim = self.head_dim（每个头的维数，不是 D）。原来的报错：{e}") from None
    expect = _reference_attention(attn, x2)
    if not torch.allclose(out, expect, atol=1e-5):
        with torch.no_grad():
            if torch.allclose(out, _reference_attention(attn, x2, rope_q=False, rope_k=False), atol=1e-5):
                raise AssertionError("输出和 Day 4 一模一样：forward 里还没有给 q、k 加 RoPE")
            if torch.allclose(out, _reference_attention(attn, x2, rope_v=True), atol=1e-5):
                raise AssertionError("v 也转了：RoPE 只加在 q、k 上，v 是取回来的内容，不用转")
            if torch.allclose(out, _reference_attention(attn, x2, rope_k=False), atol=1e-5):
                raise AssertionError("只转了 q：k 也要转，打分才只取决于两个位置的差")
        raise AssertionError(f"和参考实现不一致，最大误差 {(out - expect).abs().max().item():.2e}："
                             "顺序是 投影 -> q_norm、k_norm -> 拆头 -> q、k 各自 apply_rope -> repeat_kv -> attention")
    g = torch.randn_like(out)
    out.backward(g)
    expect.backward(g)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5), "对输入的梯度和参考实现不一致"


def test_order_now_matters():
    """有了 RoPE，打乱前面的字，最后一位的输出就会变；rope=False（Day 4）时不变。改最后一个字，前面不变。"""
    torch.manual_seed(0)
    model = MinimalLM(65, 64, n_layers=1, n_heads=8, n_kv_heads=2)
    idx = torch.randint(0, 65, (1, 12))
    shuffled = idx.clone()
    shuffled[0, :11] = idx[0, :11][torch.randperm(11)]  # 前 11 个字打乱，最后一个字不动
    with torch.no_grad():
        diff = (model(idx)[0, -1] - model(shuffled)[0, -1]).abs().max().item()
        model_off = MinimalLM(65, 64, n_layers=1, n_heads=8, n_kv_heads=2, rope=False)
        diff_off = (model_off(idx)[0, -1] - model_off(shuffled)[0, -1]).abs().max().item()
        assert diff_off < 1e-4, f"rope=False 时应该和 Day 4 一样分不清顺序（差 {diff_off:.1e}）"
        assert diff > 1e-3, "加了 RoPE，打乱前面的字，最后一位的输出应该变：模型现在知道顺序了"
        idx2 = idx.clone()
        idx2[0, -1] = (idx[0, -1] + 1) % 65
        d = (model(idx2) - model(idx)).abs().amax(dim=-1)[0]
        assert torch.all(d[:-1] == 0), "改最后一个字，前面的位置也变了：因果 mask 还在吗？"


def test_model_matches_day4_and_generates():
    """rope=False 时和 Day 4 的模型一模一样；RoPE 不加参数；generate 能跑，而且能生成比训练时更长的文本。"""
    torch.manual_seed(0)
    d4 = Day4LM(65, 64, n_layers=2, n_heads=8, n_kv_heads=2)
    off = MinimalLM(65, 64, n_layers=2, n_heads=8, n_kv_heads=2, rope=False)
    off.load_state_dict(d4.state_dict(), strict=True)
    idx = torch.randint(0, 65, (2, 9))
    with torch.no_grad():
        assert torch.allclose(off(idx), d4(idx), atol=1e-6), "rope=False 时输出应该和 Day 4 的模型一样"
    on = MinimalLM(65, 64, n_layers=2, n_heads=8, n_kv_heads=2)
    assert sum(p.numel() for p in on.parameters()) == sum(p.numel() for p in d4.parameters()), "RoPE 不应该增加参数"
    out = on.generate(idx[:, :3], max_new_tokens=100)
    assert out.shape == (2, 103) and torch.equal(out[:, :3], idx[:, :3])


_FORBIDDEN_ANY = {"scaled_dot_product_attention", "MultiheadAttention", "softmax", "Softmax"}
_FORBIDDEN_TORCH = {"Linear", "linear"}
_TORCH_BASES = {"nn", "F", "functional", "torch", "torch.nn", "torch.nn.functional"}


def _dotted(node):
    """把 torch.nn.functional 这样的属性链还原成字符串；不是纯名字链就返回 None。"""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def test_no_forbidden_apis():
    """规则：没有用 F.scaled_dot_product_attention、nn.MultiheadAttention、现成的 softmax、nn.Linear。"""
    used = []
    for obj in [rotate_2d, rope_cos_sin, rotate_half, apply_rope, MultiHeadAttention, Block, MinimalLM]:
        for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(obj)))):
            if not isinstance(node, ast.Attribute):
                continue
            if node.attr in _FORBIDDEN_ANY or (node.attr in _FORBIDDEN_TORCH and _dotted(node.value) in _TORCH_BASES):
                used.append(f"{obj.__name__} 里用了 {_dotted(node) or '.' + node.attr}")
    for node in ast.walk(ast.parse(inspect.getsource(_m))):  # from torch.nn.functional import softmax 这种写法
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("torch"):
            used += [f"导入了 {node.module}.{a.name}" for a in node.names
                     if a.name in _FORBIDDEN_ANY | _FORBIDDEN_TORCH]
    assert not used, "今天要自己写，不能用现成的实现：" + "；".join(used)
