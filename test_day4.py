"""Day 4 验收：pytest -v test_day4.py

默认测试你写的 day4_skeleton.py。想用参考答案跑：IMPL=solutions.day4_solution pytest -v test_day4.py
"""
import ast
import importlib
import inspect
import os
import textwrap

import torch
import torch.nn as nn
import torch.nn.functional as F

from solutions.day3_solution import MinimalLM as Day3LM

_m = importlib.import_module(os.environ.get("IMPL", "day4_skeleton"))
split_heads, merge_heads, repeat_kv, kv_cache_bytes = _m.split_heads, _m.merge_heads, _m.repeat_kv, _m.kv_cache_bytes
MultiHeadAttention, Block, MinimalLM = _m.MultiHeadAttention, _m.Block, _m.MinimalLM
ManualLinear, RMSNorm = _m.ManualLinear, _m.RMSNorm


def _causal(T):
    return torch.tril(torch.ones(T, T, dtype=torch.bool))


def test_split_merge_heads():
    """TODO 1：头 h 拿到每个位置向量里的第 h 段；合回去和原来一模一样。"""
    B, T, H, hd = 2, 3, 4, 3
    x = torch.arange(B * T * H * hd, dtype=torch.float).view(B, T, H * hd)
    h = split_heads(x, H)
    assert tuple(h.shape) == (B, H, T, hd), f"形状应为 [B, H, T, hd] = {(B, H, T, hd)}，得到 {tuple(h.shape)}"
    expect = x.view(B, T, H, hd).permute(0, 2, 1, 3)
    assert torch.equal(h, expect), \
        "头 h、位置 t 应该拿到 x[:, t] 的第 h 段（第 h*hd 到 (h+1)*hd 个数）：先 view 成 [B, T, H, hd]，再交换 1、2 两维"
    assert torch.equal(h[0, 1, 2], x[0, 2, 3:6]), "头 1、位置 2 应该是位置 2 那个向量的第 3、4、5 个数"

    try:  # attention 的输出是连续存放的 [B, H, T, hd]，transpose 以后就不连续了
        back = merge_heads(expect.contiguous())
    except NotImplementedError:
        raise
    except RuntimeError as e:
        raise AssertionError(f"transpose 以后张量在内存里不连续，不能用 view，要用 reshape。原来的报错：{e}") from None
    assert tuple(back.shape) == (B, T, H * hd), f"合头以后形状应为 {(B, T, H * hd)}"
    assert torch.equal(back, x), "merge_heads 应该是 split_heads 反过来：先换回 [B, T, H, hd]，再 reshape"
    assert torch.equal(merge_heads(split_heads(x, 2)), x)


def test_repeat_kv():
    """TODO 2：每个 KV 头连续复制 n_rep 份，Q 头 i 用的是 KV 头 i // n_rep。"""
    torch.manual_seed(0)
    x = torch.randn(2, 2, 5, 3)  # 2 个 KV 头
    r = repeat_kv(x, 4)
    assert tuple(r.shape) == (2, 8, 5, 3), f"形状应为 (2, 8, 5, 3)，得到 {tuple(r.shape)}"
    for i in range(8):
        assert torch.equal(r[:, i], x[:, i // 4]), \
            f"Q 头 {i} 应该用 KV 头 {i // 4}：相邻的 Q 头一组（0 0 0 0 1 1 1 1），不是轮流（0 1 0 1 ...）。用 repeat_interleave"
    hf = x[:, :, None].expand(2, 2, 4, 5, 3).reshape(2, 8, 5, 3)  # Hugging Face 的写法
    assert torch.equal(r, hf)
    assert torch.equal(repeat_kv(x, 1), x), "n_rep = 1 时应该原样返回"


def test_mha_matches_pytorch():
    """TODO 3：不加 GQA、不加 QK-Norm 时，前向和梯度都与 nn.MultiheadAttention 一致。"""
    torch.manual_seed(0)
    D, H, T = 32, 4, 7
    attn = MultiHeadAttention(D, H, qk_norm=False)
    for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
        layer = getattr(attn, name, None)
        assert isinstance(layer, ManualLinear), f"self.{name} 应该是一个 ManualLinear（名字要一字不差）"
        assert tuple(layer.weight.shape) == (D, D), f"{name}.weight 的形状应为 ({D}, {D})"
    n = sum(p.numel() for p in attn.parameters())
    assert n == 4 * D * D, f"不加 QK-Norm 时参数量应为 4D² = {4 * D * D:,}，和 Day 3 一样，得到 {n:,}：拆头不增加参数"

    ref = nn.MultiheadAttention(D, H, bias=False, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight]))
        ref.out_proj.weight.copy_(attn.o_proj.weight)
    x1 = torch.randn(2, T, D, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    out = attn(x1)
    expect, _ = ref(x2, x2, x2, attn_mask=~_causal(T), need_weights=False)
    assert out.shape == (2, T, D)
    assert torch.allclose(out, expect, atol=1e-5), \
        f"和 nn.MultiheadAttention 不一致，最大误差 {(out - expect).abs().max().item():.2e}：检查拆头、合头的顺序"
    g = torch.randn(2, T, D)
    out.backward(g)
    expect.backward(g)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5), "对输入的梯度不一致"


def _reference_gqa(attn, x):
    """用 PyTorch 自带的 GQA 注意力算一遍，当作标准答案。"""
    H, KV, hd = attn.n_heads, attn.n_kv_heads, attn.head_dim
    B, T, _ = x.shape

    def rms(t, w):
        return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * w

    q = rms(x @ attn.q_proj.weight.T, attn.q_norm.weight).view(B, T, H, hd).transpose(1, 2)
    k = rms(x @ attn.k_proj.weight.T, attn.k_norm.weight).view(B, T, KV, hd).transpose(1, 2)
    v = (x @ attn.v_proj.weight.T).view(B, T, KV, hd).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    return out.transpose(1, 2).reshape(B, T, H * hd) @ attn.o_proj.weight.T


def test_gqa_with_qk_norm():
    """TODO 3：8 个 Q 头配 2 个 KV 头、加 QK-Norm 时，形状、参数量、前向和梯度都对。"""
    torch.manual_seed(0)
    D, H, KV = 64, 8, 2
    hd = D // H
    attn = MultiHeadAttention(D, H, n_kv_heads=KV, qk_norm=True)
    shapes = {"q_proj": (D, D), "k_proj": (KV * hd, D), "v_proj": (KV * hd, D), "o_proj": (D, D)}
    for name, shape in shapes.items():
        got = tuple(getattr(attn, name).weight.shape)
        assert got == shape, f"{name}.weight 的形状应为 {shape}，得到 {got}：k_proj、v_proj 只输出 n_kv_heads × head_dim 维"
    for name, width in [("q_norm", H * hd), ("k_norm", KV * hd)]:
        norm = getattr(attn, name, None)
        assert isinstance(norm, RMSNorm), f"qk_norm=True 时，self.{name} 应该是 RMSNorm"
        assert tuple(norm.weight.shape) == (width,), \
            f"{name} 的宽度应为 {width}：OLMo 2 的做法是拆头之前，所有头一起做一次 RMSNorm（不是每个头单独做）"
    n = sum(p.numel() for p in attn.parameters())
    expect_n = 2 * D * D + 2 * D * KV * hd + H * hd + KV * hd
    assert n == expect_n, f"参数量应为 {expect_n:,}，得到 {n:,}"

    with torch.no_grad():  # 换成随机的归一化权重，顺序写错时结果才会不一样
        attn.q_norm.weight.copy_(torch.randn(H * hd))
        attn.k_norm.weight.copy_(torch.randn(KV * hd))
    x1 = torch.randn(2, 6, D, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    try:
        out = attn(x1)
    except RuntimeError as e:
        if "must match the size" not in str(e):
            raise
        raise AssertionError(f"q 有 {H} 个头，k、v 只有 {KV} 个：要先用 repeat_kv 把 k、v 复制成 {H} 个头，"
                             f"再交给 attention。原来的报错：{e}") from None
    expect = _reference_gqa(attn, x2)
    assert out.shape == (2, 6, D)
    assert torch.allclose(out, expect, atol=1e-5), \
        (f"和 F.scaled_dot_product_attention(enable_gqa=True) 不一致，最大误差 {(out - expect).abs().max().item():.2e}："
         "q、k 要先投影、再归一化、再拆头；v 不做归一化")
    g = torch.randn(2, 6, D)
    out.backward(g)
    expect.backward(g)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5), "对输入的梯度不一致"

    plain = MultiHeadAttention(D, H, n_kv_heads=KV, qk_norm=False)
    n_plain = sum(p.numel() for p in plain.parameters())
    assert n_plain == 2 * D * D + 2 * D * KV * hd, "qk_norm=False 时 q_norm、k_norm 不应该有参数：用 nn.Identity()"


def test_qk_norm_fixes_the_scale():
    """TODO 3：加了 QK-Norm，把 W_q、W_k 放大 100 倍，输出不变；不加时输出会变。"""
    torch.manual_seed(0)
    x = torch.randn(2, 8, 64)
    for qk in [True, False]:
        attn = MultiHeadAttention(64, 8, n_kv_heads=2, qk_norm=qk)
        before = attn(x)
        with torch.no_grad():
            attn.q_proj.weight.mul_(100)
            attn.k_proj.weight.mul_(100)
        after = attn(x)
        if qk:
            assert torch.allclose(before, after, atol=1e-5), \
                "加了 QK-Norm 以后，q、k 先被归一化，W_q、W_k 整体放大多少倍都不影响打分：是不是忘了对 q 或 k 做归一化？"
        else:
            assert not torch.allclose(before, after, atol=1e-3), "qk_norm=False 时不该做归一化"


def test_multihead_is_causal():
    """TODO 3 验收：多头、GQA 时，改最后一个字，前面所有位置的输出不变；改第一个字，后面全变。"""
    torch.manual_seed(0)
    attn = MultiHeadAttention(64, 8, n_kv_heads=2)
    x = torch.randn(1, 8, 64)
    x_last = x.clone()
    x_last[0, -1] += 1.0
    diff = (attn(x_last) - attn(x)).abs().amax(dim=-1)[0]
    assert torch.all(diff[:-1] == 0), "改了最后一个字，前面的位置也变了：拆头、合头时把不同位置的数混在一起了吗？"
    x_first = x.clone()
    x_first[0, 0] += 1.0
    diff = (attn(x_first) - attn(x)).abs().amax(dim=-1)[0]
    assert torch.all(diff > 0), "改了第一个字，后面的位置应该都会变"


def test_kv_cache_bytes():
    """TODO 4：KV 缓存的大小。"""
    got = kv_cache_bytes(32, 8, 128, 8192)
    assert got == 2**30, \
        f"Llama 3.1 8B（32 层、8 个 KV 头、head_dim 128）存 8192 个字应为 1 GiB = {2**30:,} 字节，得到 {got:,}：K、V 是两份"
    assert kv_cache_bytes(32, 32, 128, 4096) == 2**31, "OLMo 2 7B（32 个 KV 头）存 4096 个字应为 2 GiB"
    assert kv_cache_bytes(1, 2, 8, 64, batch=32, bytes_per_value=4) == 2 * 2 * 8 * 64 * 32 * 4, "要乘上 batch 和每个数的字节数"


def test_model_matches_day3_and_generates():
    """整个模型：1 个头、不加 QK-Norm 时和 Day 3 一模一样；GQA 的参数量；因果；generate 能跑。"""
    torch.manual_seed(0)
    V, D, Hd = 65, 64, 176
    d3 = Day3LM(V, D, n_layers=2)
    d4 = MinimalLM(V, D, n_layers=2, n_heads=1, qk_norm=False)
    d4.load_state_dict(d3.state_dict())  # 参数名一样：q_proj、k_proj、v_proj、o_proj
    idx = torch.randint(0, V, (2, 10))
    assert torch.allclose(d4(idx), d3(idx), atol=1e-5), "1 个头、不加 QK-Norm 时，应该和 Day 3 的模型输出一样"

    m = MinimalLM(V, D, n_layers=2, n_heads=8, n_kv_heads=2)
    attn_params = 2 * D * D + 2 * D * 16 + D + 16
    per_block = attn_params + 3 * D * Hd + 2 * D
    n = sum(p.numel() for p in m.parameters())
    assert n == V * D + 2 * per_block + D, f"2 层、8 个 Q 头、2 个 KV 头时参数量应为 {V * D + 2 * per_block + D:,}，得到 {n:,}"
    logits = m(idx)
    idx2 = idx.clone()
    idx2[:, -1] = (idx2[:, -1] + 1) % V
    assert torch.allclose(m(idx2)[:, :-1], logits[:, :-1], atol=1e-6), "改了最后一个字，前面位置的 logits 也变了"
    out = m.generate(idx[:, :3], max_new_tokens=4)
    assert out.shape == (2, 7) and torch.equal(out[:, :3], idx[:, :3])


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
    for obj in [split_heads, merge_heads, repeat_kv, MultiHeadAttention, kv_cache_bytes, Block, MinimalLM]:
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
