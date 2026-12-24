"""Day 3 验收：pytest -v test_day3.py

默认测试你写的 day3_skeleton.py。想用参考答案跑：IMPL=solutions.day3_solution pytest -v test_day3.py
"""
import ast
import importlib
import inspect
import os
import textwrap

import torch
import torch.nn as nn
import torch.nn.functional as F

_m = importlib.import_module(os.environ.get("IMPL", "day3_skeleton"))
causal_mask, attention, CausalSelfAttention, Block, MinimalLM = (
    _m.causal_mask, _m.attention, _m.CausalSelfAttention, _m.Block, _m.MinimalLM,
)
ManualLinear = _m.ManualLinear


def test_causal_mask():
    """TODO 1：[T, T] 的 bool 下三角，含对角线。"""
    m3 = causal_mask(3)
    assert isinstance(m3, torch.Tensor) and m3.dtype == torch.bool, "mask 应该是 bool 张量：后面要用 ~mask 取反"
    assert m3.shape == (3, 3)
    expect = torch.tensor([[True, False, False], [True, True, False], [True, True, True]])
    assert torch.equal(m3, expect), "第 i 行第 j 列为 True 表示第 i 位能看第 j 位：只能看自己和前面（下三角）"
    assert torch.equal(causal_mask(64), torch.tril(torch.ones(64, 64, dtype=torch.bool)))


def test_attention_matches_pytorch():
    """TODO 2：前向和梯度都与 F.scaled_dot_product_attention 一致；权重是下三角、每行加起来是 1。"""
    torch.manual_seed(0)
    q1, k1, v1 = (torch.randn(2, 6, 16, requires_grad=True) for _ in range(3))
    q2, k2, v2 = (t.detach().clone().requires_grad_(True) for t in (q1, k1, v1))
    out, w = attention(q1, k1, v1)
    ref = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True)
    assert out.shape == (2, 6, 16) and w.shape == (2, 6, 6), "返回 (out, weights)：out [B, T, d]，weights [B, T, T]"

    upper = ~torch.tril(torch.ones(6, 6, dtype=torch.bool))
    assert torch.all(w[:, upper] == 0), "对角线右上方的权重应该是 0：第 i 位不能看后面的字"
    assert torch.allclose(w.sum(-1), torch.ones(2, 6), atol=1e-5), \
        "每一行的权重加起来应该是 1：mask 要在 softmax 之前加（填 -inf），不能在 softmax 之后把权重清零"
    assert torch.allclose(out, ref, atol=1e-5), "输出和 F.scaled_dot_product_attention 不一致：是不是忘了除以 √d？"

    g = torch.randn(2, 6, 16)
    out.backward(g)
    ref.backward(g)
    for name, a, b in [("q", q1, q2), ("k", k1, k2), ("v", v1, v2)]:
        assert torch.allclose(a.grad, b.grad, atol=1e-5), f"对 {name} 的梯度不一致"

    out_nc, w_nc = attention(q1, k1, v1, causal=False)
    assert torch.allclose(out_nc, F.scaled_dot_product_attention(q1, k1, v1), atol=1e-5), "causal=False 时不加 mask"
    assert torch.all(w_nc > 0), "causal=False 时每一位都能看到所有位置"


def test_attention_whiteboard_examples():
    """TODO 2：白板上的两个例子。"""
    # 例 1：打分全是 0，因果注意力就是"对前面所有位置求平均"
    q = torch.zeros(3, 2)
    v = torch.tensor([[3.0], [6.0], [9.0]])
    out, w = attention(q, q, v)
    assert torch.allclose(w, torch.tensor([[1, 0, 0], [1 / 2, 1 / 2, 0], [1 / 3, 1 / 3, 1 / 3]]), atol=1e-5), \
        "打分全是 0 时，第 i 位应该在自己和前面的位置之间平均分配权重：[1]、[1/2, 1/2]、[1/3, 1/3, 1/3]"
    assert torch.allclose(out, torch.tensor([[3.0], [4.5], [6.0]]), atol=1e-5), "v = [3, 6, 9] 时，输出应为前缀平均 [3, 4.5, 6]"

    # 例 2：Michael Jordan plays
    q = torch.tensor([[0.0, 0, 0, 0], [2, 0, 0, 0], [2, 2, 0, 0]])
    k = torch.tensor([[4.0, 0, 0, 0], [0, 4, 0, 0], [0, 0, 0, 0]])
    v = torch.tensor([[1.0, 0, 0], [0, 1, 0], [0, 0, 0]])
    out, w = attention(q, k, v)
    expect_w = torch.tensor([[1, 0, 0], [0.982, 0.018, 0], [0.495, 0.495, 0.009]])
    assert torch.allclose(w, expect_w, atol=1e-3), "Jordan 那一行应为 [0.982, 0.018, 0]：打分要除以 √4 = 2"
    assert torch.allclose(out, torch.tensor([[1.0, 0, 0], [0.982, 0.018, 0], [0.495, 0.495, 0]]), atol=1e-3)


def test_self_attention_module():
    """TODO 3：4 个线性层的名字和形状；参数量 4D²；前向与参考实现一致。"""
    torch.manual_seed(0)
    D = 32
    attn = CausalSelfAttention(D)
    for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
        layer = getattr(attn, name, None)
        assert isinstance(layer, ManualLinear), f"self.{name} 应该是一个 ManualLinear"
        assert tuple(layer.weight.shape) == (D, D), f"{name}.weight 的形状应为 ({D}, {D})"
    assert sum(p.numel() for p in attn.parameters()) == 4 * D * D

    x = torch.randn(2, 7, D)
    Wq, Wk, Wv, Wo = (getattr(attn, n).weight for n in ["q_proj", "k_proj", "v_proj", "o_proj"])
    expect = F.scaled_dot_product_attention(x @ Wq.T, x @ Wk.T, x @ Wv.T, is_causal=True) @ Wo.T
    out = attn(x)
    assert out.shape == (2, 7, D)
    assert torch.allclose(out, expect, atol=1e-6), "前向输出不一致：o_proj( attention(q_proj(x), k_proj(x), v_proj(x)) )"


def test_attention_is_causal():
    """TODO 3 验收：改最后一个字，前面所有位置的输出不变；改第一个字，后面所有位置都会变。"""
    torch.manual_seed(0)
    D = 32
    attn = CausalSelfAttention(D)
    x = torch.randn(1, 8, D)

    x_last = x.clone()
    x_last[0, -1] += 1.0
    diff = (attn(x_last) - attn(x)).abs().amax(dim=-1)[0]
    assert torch.all(diff[:-1] == 0), "改了最后一个字，前面的位置也变了：mask 没起作用，模型在偷看后面"
    assert diff[-1] > 0

    x_first = x.clone()
    x_first[0, 0] += 1.0
    diff = (attn(x_first) - attn(x)).abs().amax(dim=-1)[0]
    assert torch.all(diff > 0), "改了第一个字，后面的位置应该都会变：注意力要把前面的信息搬过来"


def test_block_two_residuals():
    """TODO 4：先注意力、再 MLP，各自加回残差流；MLP 读到的是加过注意力以后的 x。"""
    torch.manual_seed(0)
    D, H = 32, 96
    blk = Block(D, H)
    with torch.no_grad():  # 换成随机的 RMSNorm 权重，顺序写错时结果才会不一样
        blk.attn_norm.weight.copy_(torch.randn(D))
        blk.mlp_norm.weight.copy_(torch.randn(D))
    x = torch.randn(2, 5, D)
    x1 = x + blk.attn(blk.attn_norm(x))
    expect = x1 + blk.mlp(blk.mlp_norm(x1))
    out = blk(x)
    assert out.shape == x.shape
    parallel = x + blk.attn(blk.attn_norm(x)) + blk.mlp(blk.mlp_norm(x))
    assert not torch.allclose(out, parallel, atol=1e-6), \
        "MLP 读的是原来的 x：要先把注意力的结果加回 x，再让 MLP 读更新后的 x"
    assert torch.allclose(out, expect, atol=1e-6), "应为 x = x + attn(attn_norm(x))；x = x + mlp(mlp_norm(x))"

    with torch.no_grad():
        blk.attn.o_proj.weight.zero_()
        blk.mlp.down_proj.weight.zero_()
    assert torch.allclose(blk(x), x, atol=1e-6), "两个子层输出都是 0 时，block 应该原样输出 x：是不是忘了加回 x？"


def test_model_is_causal_and_generates():
    """TODO 4：参数量；改最后一个字，前面所有位置的 logits 不变；generate 能跑。"""
    torch.manual_seed(0)
    V, D, H = 65, 64, 176
    m = MinimalLM(V, D, n_layers=2)
    assert all(isinstance(b, Block) for b in m.blocks)
    per_block = 4 * D * D + 3 * D * H + 2 * D
    assert sum(p.numel() for p in m.parameters()) == V * D + 2 * per_block + D

    idx = torch.randint(0, V, (2, 10))
    logits = m(idx)
    assert logits.shape == (2, 10, V)
    idx2 = idx.clone()
    idx2[:, -1] = (idx2[:, -1] + 1) % V
    logits2 = m(idx2)
    assert torch.allclose(logits2[:, :-1], logits[:, :-1], atol=1e-6), "改了最后一个字，前面位置的 logits 也变了"
    assert not torch.allclose(logits2[:, -1], logits[:, -1])

    idx3 = idx.clone()
    idx3[:, 0] = (idx3[:, 0] + 1) % V
    assert not torch.allclose(m(idx3)[:, -1], logits[:, -1]), "改了第一个字，最后一位的预测应该跟着变"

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
    for obj in [causal_mask, attention, CausalSelfAttention, Block, MinimalLM]:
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
