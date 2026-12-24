"""Day 2 验收：pytest -v test_day2.py

默认测试你写的 day2_skeleton.py。想用参考答案跑：IMPL=solutions.day2_solution pytest -v test_day2.py
"""
import ast
import importlib
import inspect
import os
import textwrap

import torch
import torch.nn as nn
import torch.nn.functional as F

_m = importlib.import_module(os.environ.get("IMPL", "day2_skeleton"))
ManualLinear, RMSNorm, silu, SwiGLU, MLPBlock, MinimalLM = (
    _m.ManualLinear, _m.RMSNorm, _m.silu, _m.SwiGLU, _m.MLPBlock, _m.MinimalLM,
)


def test_linear_matches_pytorch():
    """TODO 1：weight 的形状是 [out, in]；前向和梯度都与 nn.Linear(bias=False) 一致。"""
    torch.manual_seed(0)
    lin = ManualLinear(32, 48)
    assert isinstance(lin.weight, nn.Parameter), "weight 必须是 nn.Parameter"
    assert tuple(lin.weight.shape) == (48, 32), "weight 的形状应为 [out_features, in_features]"
    ref = nn.Linear(32, 48, bias=False)
    ref.weight.data.copy_(lin.weight.data)

    x1 = torch.randn(4, 10, 32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    g = torch.randn(4, 10, 48)
    out, out_ref = lin(x1), ref(x2)
    assert out.shape == (4, 10, 48)
    assert torch.allclose(out, out_ref, atol=1e-6), "前向输出不一致"
    out.backward(g)
    out_ref.backward(g)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-6), "对输入的梯度不一致"
    assert torch.allclose(lin.weight.grad, ref.weight.grad, atol=1e-5), "对 weight 的梯度不一致"


def test_rmsnorm_matches_pytorch():
    """TODO 2：前向、对输入的梯度、对 weight 的梯度，都与 nn.RMSNorm 一致。"""
    torch.manual_seed(0)
    D = 64
    norm = RMSNorm(D, eps=1e-6)
    assert isinstance(norm.weight, nn.Parameter), "weight 必须是 nn.Parameter"
    assert torch.equal(norm.weight.data, torch.ones(D)), "weight 应该初始化为全 1"
    ref = nn.RMSNorm(D, eps=1e-6)
    with torch.no_grad():  # 换成随机的 weight，梯度才有意义
        norm.weight.copy_(torch.randn(D))
        ref.weight.copy_(norm.weight)

    x1 = (torch.randn(4, 10, D) * 3 + 1).requires_grad_(True)
    x2 = x1.detach().clone().requires_grad_(True)
    g = torch.randn(4, 10, D)
    out, out_ref = norm(x1), ref(x2)
    assert out.shape == (4, 10, D)
    assert torch.allclose(out, out_ref, atol=1e-5), "前向输出不一致"
    out.backward(g)
    out_ref.backward(g)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5), "对输入的梯度不一致"
    assert torch.allclose(norm.weight.grad, ref.weight.grad, atol=1e-4), "对 weight 的梯度不一致"


def test_rmsnorm_scale_invariance_and_fp16():
    """TODO 2：白板上的 [1, 7] → [0.2, 1.4]；放大 10 倍结果不变；fp16 输入不溢出。"""
    norm = RMSNorm(2)
    assert torch.allclose(norm(torch.tensor([1.0, 7.0])), torch.tensor([0.2, 1.4]), atol=1e-5), \
        "[1, 7] 应得 [0.2, 1.4]：是不是用了 sum 而不是 mean？"
    assert torch.allclose(norm(torch.tensor([10.0, 70.0])), torch.tensor([0.2, 1.4]), atol=1e-5)

    torch.manual_seed(0)
    x = torch.randn(3, 64)
    y = RMSNorm(64)(x)
    assert torch.allclose(y.pow(2).mean(-1), torch.ones(3), atol=1e-4), "weight 为 1 时，输出每一行的 RMS 应为 1"

    big = torch.full((2, 64), 300.0, dtype=torch.float16)  # 300² = 90000 > fp16 的上限 65504
    out = RMSNorm(64)(big)
    assert out.dtype == torch.float16, "输出的 dtype 应该和输入一样"
    o = out.float()
    assert torch.isfinite(o).all() and o.abs().max() > 0, "fp16 输入溢出了：要先 .float() 再求平方"
    assert torch.allclose(o, torch.ones(2, 64), atol=1e-3), "fp16 输入的结果应为全 1"


def test_silu_matches_pytorch():
    """TODO 3：silu 与 F.silu 一致；白板上的三个值。"""
    x = torch.linspace(-8, 8, 101)
    assert torch.allclose(silu(x), F.silu(x), atol=1e-6)
    got = silu(torch.tensor([-2.0, 0.0, 2.0]))
    assert torch.allclose(got, torch.tensor([-0.2384, 0.0, 1.7616]), atol=1e-4)


def test_swiglu_matches_reference():
    """TODO 3：三个线性层的形状和参数量；前向与用 F.silu 写的参考实现一致。"""
    torch.manual_seed(0)
    D, H = 64, 176
    mlp = SwiGLU(D, H)
    for name, shape in [("gate_proj", (H, D)), ("up_proj", (H, D)), ("down_proj", (D, H))]:
        layer = getattr(mlp, name, None)
        assert isinstance(layer, ManualLinear), f"self.{name} 应该是一个 ManualLinear"
        assert tuple(layer.weight.shape) == shape, f"{name}.weight 的形状应为 {shape}"
    assert sum(p.numel() for p in mlp.parameters()) == 3 * D * H

    x = torch.randn(2, 7, D)
    Wg, Wu, Wd = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
    expect = (F.silu(x @ Wg.T) * (x @ Wu.T)) @ Wd.T
    out = mlp(x)
    assert out.shape == (2, 7, D)
    assert torch.allclose(out, expect, atol=1e-6), "前向输出不一致：顺序是 down( silu(gate(x)) * up(x) )"


def test_mlp_block_residual_and_positionwise():
    """TODO 4：MLP 输出为 0 时 block 原样通过（残差）；改一个位置不影响其他位置（逐位置）。"""
    torch.manual_seed(0)
    D = 64
    blk = MLPBlock(D, 176)
    x = torch.randn(1, 6, D)
    y = blk(x)
    assert y.shape == x.shape
    assert not torch.allclose(y, x), "block 的输出不应该等于输入：MLP 的增量要加上去"

    with torch.no_grad():
        blk.mlp.down_proj.weight.zero_()
    assert torch.allclose(blk(x), x, atol=1e-6), "MLP 输出为 0 时，block 应该原样输出 x：是不是忘了加回 x？"

    torch.manual_seed(1)
    blk = MLPBlock(D, 176)
    x2 = x.clone()
    x2[0, 3] += 1.0  # 只改第 3 个位置
    diff = (blk(x2) - blk(x)).abs().amax(dim=-1)[0]
    assert diff[3] > 0
    assert torch.all(diff[[0, 1, 2, 4, 5]] == 0), "MLP 是逐位置的：改第 3 位，其他位置的输出不应该变"


def test_model_uses_blocks_and_final_norm():
    """TODO 4：形状、参数量、blocks 和 norm_f 都用上了、generate 能跑。"""
    torch.manual_seed(0)
    V, D, H = 65, 64, 176
    m = MinimalLM(V, D, n_layers=2, tie_weights=True)
    per_block = 3 * D * H + D
    assert sum(p.numel() for p in m.parameters()) == V * D + 2 * per_block + D

    idx = torch.randint(0, V, (2, 9))
    assert m(idx).shape == (2, 9, V)

    with torch.no_grad():
        m.norm_f.weight.zero_()
    assert torch.all(m(idx) == 0), "forward 里要在投影之前过一次 self.norm_f"

    class Boom(nn.Module):
        def forward(self, x):
            raise RuntimeError("forward 应该经过 self.blocks")
    m2 = MinimalLM(V, D, n_layers=0)
    m2.blocks.append(Boom())
    try:
        m2(idx)
        raise AssertionError("forward 没有经过 self.blocks")
    except RuntimeError:
        pass

    untied = MinimalLM(V, D, n_layers=1, tie_weights=False)
    with torch.no_grad():
        untied.lm_head_weight.zero_()
    assert torch.all(untied(idx) == 0), "不共享时应该用 self.lm_head_weight 做输出投影"

    out = MinimalLM(V, D, n_layers=1).generate(idx[:, :3], max_new_tokens=4)
    assert out.shape == (2, 7) and torch.equal(out[:, :3], idx[:, :3])


_FORBIDDEN = {"Linear", "linear", "RMSNorm", "rms_norm", "LayerNorm", "layer_norm", "SiLU", "silu"}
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
    """规则：没有用 nn.Linear / F.linear、nn.RMSNorm / F.rms_norm / nn.LayerNorm、F.silu / nn.SiLU 这些现成的实现。"""
    used = []
    for obj in [ManualLinear, RMSNorm, silu, SwiGLU, MLPBlock, MinimalLM]:
        for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(obj)))):
            if isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN and _dotted(node.value) in _TORCH_BASES:
                used.append(f"{obj.__name__} 里用了 {_dotted(node)}")
    for node in ast.walk(ast.parse(inspect.getsource(_m))):  # from torch.nn.functional import silu 这种写法
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("torch"):
            used += [f"导入了 {node.module}.{a.name}" for a in node.names if a.name in _FORBIDDEN]
    assert not used, "今天要自己写，不能用现成的实现：" + "；".join(used)
