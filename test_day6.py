"""Day 6 验收：pytest -v test_day6.py

默认测试你写的 day6_skeleton.py。想用参考答案跑：IMPL=solutions.day6_solution pytest -v test_day6.py
"""
import ast
import importlib
import inspect
import math
import os
import textwrap

import pytest
import torch
import torch.nn.functional as F

from solutions.day5_solution import Block as Day5Block
from solutions.day5_solution import MinimalLM as Day5LM

_m = importlib.import_module(os.environ.get("IMPL", "day6_skeleton"))
cross_entropy, Block, MinimalLM = _m.cross_entropy, _m.Block, _m.MinimalLM
lr_at, clip_grad_norm, train_step = _m.lr_at, _m.clip_grad_norm, _m.train_step


def test_cross_entropy_matches_pytorch():
    """TODO 1：白板 1.1 节的手算；[B, T, V] 的 logits，前向和梯度都和 F.cross_entropy 一致。"""
    got = cross_entropy(torch.tensor([[2.0, 1.0, 0.0]]), torch.tensor([0]))
    assert got.dim() == 0, f"应该返回一个数（0 维张量），得到形状 {tuple(got.shape)}：最后要对所有位置求平均"
    assert abs(got.item() - 0.408) < 1e-3, f"白板 1.1 节：logits [2, 1, 0]、答案是第 0 个，loss = −ln 0.665 = 0.408，得到 {got.item():.3f}"
    got2 = cross_entropy(torch.tensor([[2.0, 1.0, 0.0]]), torch.tensor([2])).item()
    assert abs(got2 - 2.408) < 1e-3, f"白板 1.1 节：答案是第 2 个时，loss = −ln 0.090 = 2.408，得到 {got2:.3f}"
    torch.manual_seed(0)
    B, T, V = 4, 16, 65
    a = (torch.randn(B, T, V) * 3).requires_grad_(True)
    b = a.detach().clone().requires_grad_(True)
    y = torch.randint(0, V, (B, T))
    out = cross_entropy(a, y)
    expect = F.cross_entropy(b.reshape(-1, V), y.reshape(-1))
    if abs(out.item() - expect.item() * B * T) < 1e-2:
        raise AssertionError("求了和，应该求平均：loss 是每个位置 −ln p 的平均，不同长度的 batch 才能比较")
    if abs(out.item() + expect.item()) < 1e-3:
        raise AssertionError("正负号反了：loss = lse − picked（−ln p），是正数")
    assert abs(out.item() - expect.item()) < 1e-5, f"和 F.cross_entropy 不一致：{out.item():.6f} vs {expect.item():.6f}"
    out.backward()
    expect.backward()
    assert torch.allclose(a.grad, b.grad, atol=1e-6), "梯度和 F.cross_entropy 不一致"


def test_cross_entropy_is_stable():
    """TODO 1：logits 很大时不溢出；全一样时是 ln V；完全确定时接近 0。"""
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


def _ref_block(blk, x, pos):
    """参考写法：用这个 Block 自己的子模块，按三种放法各算一遍。"""
    if pos == "pre":
        x = x + blk.attn(blk.attn_norm(x))
        return x + blk.mlp(blk.mlp_norm(x))
    if pos == "post":
        x = blk.attn_norm(x + blk.attn(x))
        return blk.mlp_norm(x + blk.mlp(x))
    x = x + blk.attn_norm(blk.attn(x))
    return x + blk.mlp_norm(blk.mlp(x))


_NAMES = {"pre": "Pre-Norm：x + F(Norm(x))", "post": "Post-Norm：Norm(x + F(x))", "olmo2": "OLMo 2：x + Norm(F(x))"}


def test_block_pre_matches_day5():
    """TODO 2："pre" 就是 Day 2–5 一直用的写法，和 Day 5 的 Block 一模一样。"""
    torch.manual_seed(0)
    b5 = Day5Block(64, 176, 8, 2)
    with torch.no_grad():  # 两个 Norm 的权重初始都是 1，换成不一样的，才分得出用的是哪一个
        b5.attn_norm.weight.copy_(torch.rand(64) + 0.5)
        b5.mlp_norm.weight.copy_(torch.rand(64) + 0.5)
    b6 = Block(64, 176, 8, 2, norm_pos="pre")
    b6.load_state_dict(b5.state_dict(), strict=True)
    x = torch.randn(2, 10, 64)
    with torch.no_grad():
        assert torch.allclose(b6(x), b5(x), atol=1e-6), "norm_pos=\"pre\" 时应该和 Day 5 的 Block 一模一样：x = x + F(Norm(x))；注意力那一半用 attn_norm，MLP 那一半用 mlp_norm"


def test_block_post_and_olmo2():
    """TODO 2："post" 是 Norm(x + F(x))，"olmo2" 是 x + Norm(F(x))。Post-Norm 每层出口的每个位置，RMS 都是 1。"""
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
                for other in ["pre", "post", "olmo2"]:
                    if other != pos and torch.allclose(out, _ref_block(blk, x, other), atol=1e-5):
                        raise AssertionError(f"norm_pos=\"{pos}\" 写成了 {_NAMES[other]}。应该是 {_NAMES[pos]}")
                raise AssertionError(f"norm_pos=\"{pos}\" 和参考写法不一致。应该是 {_NAMES[pos]}，注意力和 MLP 两半都要这样写；注意力那一半用 attn_norm，MLP 那一半用 mlp_norm")
    with torch.no_grad():
        rms = Block(64, 176, 8, 2, norm_pos="post")(x).pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3), "Post-Norm 每层最后一步是 RMSNorm，出口每个位置的 RMS 应该是 1"


def test_model_stacks_layers():
    """叠多层：pre 和 Day 5 的模型一模一样；Post-Norm 出口前不再补 norm_f；三种放法都能前向、生成。"""
    torch.manual_seed(0)
    d5 = Day5LM(65, 64, n_layers=4, n_heads=8, n_kv_heads=2)
    d6 = MinimalLM(65, 64, n_layers=4, n_heads=8, n_kv_heads=2)
    d6.load_state_dict(d5.state_dict(), strict=True)
    idx = torch.randint(0, 65, (2, 9))
    with torch.no_grad():
        assert torch.allclose(d6(idx), d5(idx), atol=1e-5), "4 层、norm_pos=\"pre\" 时应该和 Day 5 的模型一模一样"
    n = {pos: sum(p.numel() for p in MinimalLM(65, 64, n_layers=4, norm_pos=pos).parameters()) for pos in _NAMES}
    assert n["pre"] == n["olmo2"] == n["post"] + 64, "三种放法的 Norm 一样多，只是 Post-Norm 少一个 norm_f（64 个参数）"
    for pos in _NAMES:
        out = MinimalLM(65, 64, n_layers=4, norm_pos=pos).generate(idx[:, :3], max_new_tokens=20)
        assert out.shape == (2, 23)


def test_lr_at():
    """TODO 3：前 warmup 步线性升到 max_lr，之后沿余弦曲线降到 min_lr，total 步以后一直是 min_lr。"""
    f = lambda s: lr_at(s, 1e-3, 100, 1000, 1e-4)  # noqa: E731
    if f(0) == 0:
        raise AssertionError("第 0 步的学习率是 0，这一步就白走了：预热要用 (step + 1) / warmup")
    expect = {0: 1e-5, 49: 5e-4, 99: 1e-3, 100: 1e-3, 550: 5.5e-4, 1000: 1e-4, 5000: 1e-4}
    got = {s: f(s) for s in expect}
    for s, v in expect.items():
        assert abs(got[s] - v) < 1e-9, f"第 {s} 步应该是 {v:g}，得到 {got[s]:g}。全部：{ {k: round(v, 7) for k, v in got.items()} }"
    seq = [f(s) for s in range(1001)]
    assert all(a < b for a, b in zip(seq[:99], seq[1:100])), "前 100 步应该一路升"
    assert all(a >= b for a, b in zip(seq[100:], seq[101:])), "第 100 步以后应该一路降"
    assert abs(lr_at(0, 1.0, 0, 10) - 1.0) < 1e-9, "warmup = 0 时，第 0 步就是 max_lr"


def test_clip_grad_norm():
    """TODO 4：白板 1.4 节的手算；和 torch.nn.utils.clip_grad_norm_ 一致；不够长的梯度不放大。"""
    a, b = torch.zeros(2, requires_grad=True), torch.zeros(1, requires_grad=True)
    a.grad, b.grad = torch.tensor([3.0, 4.0]), torch.tensor([12.0])
    c = torch.zeros(3, requires_grad=True)  # 没有梯度的参数要跳过
    total = clip_grad_norm([a, b, c], 1.0)
    assert abs(float(total) - 13.0) < 1e-5, f"[3, 4] 和 [12] 拼起来长度是 13，应该返回裁剪之前的长度 13，得到 {float(total)}"
    assert torch.allclose(a.grad, torch.tensor([3 / 13, 4 / 13]), atol=1e-5) and torch.allclose(b.grad, torch.tensor([12 / 13]), atol=1e-5), \
        f"都乘 1/13：应该是 [0.231, 0.308] 和 [0.923]，得到 {a.grad.tolist()} 和 {b.grad.tolist()}。" \
        + ("梯度没变：要原地乘 g.mul_(coef)，g = g * coef 改不了 p.grad" if a.grad[0].item() == 3.0 else "")
    a.grad, b.grad = torch.tensor([0.3, 0.4]), torch.tensor([0.0])
    clip_grad_norm([a, b], 1.0)
    assert torch.allclose(a.grad, torch.tensor([0.3, 0.4])), "长度 0.5 没超过 1，梯度应该不变：系数最大只取 1，不放大"
    torch.manual_seed(0)
    m1 = MinimalLM(65, 32, n_layers=2, n_heads=4, n_kv_heads=2)
    m2 = MinimalLM(65, 32, n_layers=2, n_heads=4, n_kv_heads=2)
    m2.load_state_dict(m1.state_dict())
    idx = torch.randint(0, 65, (2, 8))
    for mm in (m1, m2):
        (mm(idx) ** 2).mean().backward()
    t1 = clip_grad_norm(m1.parameters(), 0.01)  # 传进去的是生成器，也要能用
    t2 = torch.nn.utils.clip_grad_norm_(m2.parameters(), 0.01)
    assert abs(float(t1) - float(t2)) < 1e-4 * float(t2), f"总长度和 PyTorch 不一致：{float(t1):.5f} vs {float(t2):.5f}"
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-7), "裁剪后的梯度和 torch.nn.utils.clip_grad_norm_ 不一致"


def test_train_step():
    """TODO 4：设学习率、清空旧梯度、裁剪；返回两个普通的数；一个 batch 反复训练，loss 能压到接近 0。"""
    text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tinyshakespeare.txt"), encoding="utf-8").read()
    tok = _m.CharTokenizer(text)
    data = torch.tensor(tok.encode(text[:8000]))
    starts = [1000, 3000, 5000, 7000]  # 4 段，每段 32 个字，开头各不相同
    x = torch.stack([data[i: i + 32] for i in starts])
    y = torch.stack([data[i + 1: i + 33] for i in starts])
    torch.manual_seed(0)
    model = MinimalLM(tok.vocab_size, 64, n_layers=2, n_heads=8, n_kv_heads=2)
    opt = torch.optim.AdamW(model.parameters(), lr=123.0)
    calls = []
    real_clip = _m.clip_grad_norm
    _m.clip_grad_norm = lambda params, max_norm: calls.append(max_norm) or real_clip(params, max_norm)
    try:
        before = [p.detach().clone() for p in model.parameters()]
        r1 = train_step(model, opt, x, y, lr=0.0, max_norm=1e9)  # max_norm 很大，这两步不裁剪
        r2 = train_step(model, opt, x, y, lr=0.0, max_norm=1e9)
    except NotImplementedError:
        raise
    except Exception:
        if calls and all(p.grad is None for p in model.parameters()):  # 调到了 clip_grad_norm，可一个梯度也没有
            raise AssertionError("算完 backward 以后梯度全没了：opt.zero_grad() 要放在 loss.backward() 之前，不然刚算好的梯度就被清掉了") from None
        raise
    finally:
        _m.clip_grad_norm = real_clip
    assert isinstance(r1, tuple) and len(r1) == 2 and all(isinstance(v, float) for v in r1), \
        f"应该返回 (loss, 梯度长度) 两个普通的数（用 .item()），得到 {r1!r}"
    assert opt.param_groups[0]["lr"] == 0.0, "没有把 lr 写进 opt.param_groups"
    assert all(torch.equal(a, p) for a, p in zip(before, model.parameters())), "学习率是 0，参数不应该变"
    assert calls == [1e9, 1e9], "train_step 里要调用 clip_grad_norm(model.parameters(), max_norm)，在 backward 之后、step 之前"
    assert abs(r1[0] - math.log(tok.vocab_size)) < 0.1, f"刚初始化时 loss 应该接近 ln 65 = 4.17，得到 {r1[0]:.3f}"
    assert r1[1] > 0, "梯度长度是 0：opt.zero_grad() 要放在 loss.backward() 之前，不然刚算好的梯度就被清掉了"
    if abs(r2[1] - 2 * r1[1]) < 1e-3 * r1[1]:
        raise AssertionError("第二步的梯度长度翻倍了：backward 之前要 opt.zero_grad()，不然梯度会累加")
    assert abs(r2[1] - r1[1]) < 1e-4 * r1[1], "参数没变、batch 一样，两步的梯度长度应该一样"
    seen = []  # opt.step() 的时候，梯度有多长
    real_step = opt.step
    opt.step = lambda *a, **k: seen.append(math.sqrt(sum(float((p.grad ** 2).sum()) for p in model.parameters()
                                                         if p.grad is not None))) or real_step(*a, **k)
    try:
        train_step(model, opt, x, y, lr=0.0, max_norm=1e-3)
    finally:
        del opt.step
    assert seen, "train_step 里没有调用 opt.step()"
    assert seen[0] <= 1.001e-3, f"opt.step() 的时候梯度长度是 {seen[0]:.3g}，还没裁到 1e-3。先看 test_clip_grad_norm 过没过；过了的话，clip_grad_norm 要放在 opt.step() 之前"
    losses = [train_step(model, opt, x, y, lr=lr_at(s, 3e-3, 10, 150)) for s in range(150)]
    assert losses[-1][0] < 0.05, f"同一个 batch 训练 150 步，loss 应该压到接近 0（< 0.05），得到 {losses[-1][0]:.3f}"


_FORBIDDEN_ANY = {"scaled_dot_product_attention", "MultiheadAttention", "softmax", "Softmax", "log_softmax",
                  "logsumexp", "cross_entropy", "CrossEntropyLoss", "nll_loss", "NLLLoss",
                  "clip_grad_norm_", "clip_grad_value_", "lr_scheduler"}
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
    """规则：交叉熵、梯度裁剪、学习率表都自己写；也没有用现成的注意力、softmax、线性层。"""
    used = []
    for obj in [cross_entropy, Block, MinimalLM, lr_at, clip_grad_norm, train_step]:
        for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(obj)))):
            if not isinstance(node, ast.Attribute):
                continue
            if node.attr in _FORBIDDEN_ANY or (node.attr in _FORBIDDEN_TORCH and _dotted(node.value) in _TORCH_BASES):
                used.append(f"{obj.__name__} 里用了 {_dotted(node) or '.' + node.attr}")
    for node in ast.walk(ast.parse(inspect.getsource(_m))):  # from torch.nn.functional import cross_entropy 这种写法
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("torch"):
            used += [f"导入了 {node.module}.{a.name}" for a in node.names
                     if a.name in _FORBIDDEN_ANY | _FORBIDDEN_TORCH]
    assert not used, "今天要自己写，不能用现成的实现：" + "；".join(used)


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="没有 GPU 或 MPS")
def test_runs_on_accelerator():
    """模型能放到 GPU / MPS 上训练一步，结果和 CPU 上差不多。"""
    dev = "cuda" if torch.cuda.is_available() else "mps"
    torch.manual_seed(0)
    cpu = MinimalLM(65, 64, n_layers=2, n_heads=8, n_kv_heads=2)
    acc = MinimalLM(65, 64, n_layers=2, n_heads=8, n_kv_heads=2)
    acc.load_state_dict(cpu.state_dict())
    acc = acc.to(dev)
    x, y = torch.randint(0, 65, (2, 16)), torch.randint(0, 65, (2, 16))
    l1, _ = train_step(cpu, torch.optim.AdamW(cpu.parameters()), x, y, lr=1e-3)
    l2, _ = train_step(acc, torch.optim.AdamW(acc.parameters()), x.to(dev), y.to(dev), lr=1e-3)
    assert abs(l1 - l2) < 1e-3, f"同样的模型和 batch，{dev} 上的 loss {l2:.5f} 和 CPU 上的 {l1:.5f} 应该差不多"
