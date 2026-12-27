"""加餐 MoE 验收：pytest -v test_moe.py

默认测试你写的 moe_skeleton.py。想用参考答案跑：IMPL=solutions.moe_solution pytest -v test_moe.py
"""
import ast
import importlib
import inspect
import math
import os
import textwrap

import pytest
import torch

from solutions.day2_solution import SwiGLU

_m = importlib.import_module(os.environ.get("IMPL", "moe_skeleton"))
Router, MoE, load_balance_loss = _m.Router, _m.MoE, _m.load_balance_loss
MinimalLM, train_step = _m.MinimalLM, _m.train_step

# 白板 1.2 节：4 个特征 [元音, 辅音, 空格或标点, 大写]，4 个专家
W_R = torch.tensor([[2.0, 0, 0, 0.5], [0, 2, 0, 0.5], [0, 0, 2, 0], [0, 0, 0, 2]])
FEAT = {"T": [0, 1, 0, 1], "o": [1, 0, 0, 0], " ": [0, 0, 1, 0], "b": [0, 1, 0, 0], "e": [1, 0, 0, 0]}
X_TOBE = torch.tensor([FEAT[c] for c in "To be"], dtype=torch.float)


def _hand_router(top_k):
    r = Router(4, 4, top_k)
    with torch.no_grad():
        r.proj.weight.copy_(W_R)
    return r


def test_router_hand_example():
    """TODO 1：白板 1.2 节的手算："T" 的概率是 [0.074, 0.548, 0.045, 0.333]，挑 1 个是专家 1，挑 2 个是专家 1 和 3。"""
    out = _hand_router(1)(X_TOBE[:1])
    assert isinstance(out, tuple) and len(out) == 3, "应该返回 (weights, idx, probs) 三样"
    weights, idx, probs = out
    assert probs.shape == (1, 4), f"probs 应该是 [N, E] = [1, 4]，得到 {tuple(probs.shape)}"
    if torch.allclose(probs, torch.tensor([[0.5, 2.5, 0.0, 2.0]])):
        raise AssertionError("probs 是打分本身（logits）：还要过一次 stable_softmax，每一行加起来才是 1")
    assert torch.allclose(probs, torch.tensor([[0.074, 0.548, 0.045, 0.333]]), atol=1e-3), \
        f"打分 [0.5, 2.5, 0, 2] 过 softmax 应该是 [0.074, 0.548, 0.045, 0.333]，得到 {[round(v, 3) for v in probs[0].tolist()]}"
    assert idx.shape == (1, 1) and weights.shape == (1, 1), \
        f"top_k = 1 时，weights 和 idx 都应该是 [N, k] = [1, 1]，得到 {tuple(weights.shape)}、{tuple(idx.shape)}"
    assert idx.item() == 1, f"概率最大的是专家 1（0.548），得到 {idx.item()}"
    if abs(weights.item() - 1.0) < 1e-6:
        raise AssertionError("权重是 1：不要把挑出来的权重再归一化。只挑 1 个时，归一化以后永远是 1，路由器就学不到东西了")
    assert abs(weights.item() - 0.548) < 1e-3, f"权重就是它的概率 0.548，得到 {weights.item():.3f}"
    weights, idx, probs = _hand_router(2)(X_TOBE[:1])
    assert idx.tolist() == [[1, 3]], f"top_k = 2：应该挑专家 1 和 3（0.548、0.333），从大到小，得到 {idx.tolist()}"
    assert torch.allclose(weights, torch.tensor([[0.548, 0.333]]), atol=1e-3), \
        f"权重是 [0.548, 0.333]（加起来 0.881，不再归一化），得到 {[round(v, 3) for v in weights[0].tolist()]}"
    weights, idx, probs = _hand_router(1)(X_TOBE)
    assert idx.flatten().tolist() == [1, 0, 2, 1, 0], f'"To be" 5 个字挑的专家应该是 [1, 0, 2, 1, 0]，得到 {idx.flatten().tolist()}'
    assert torch.allclose(probs.sum(-1), torch.ones(5), atol=1e-6), "probs 每一行加起来应该是 1：沿最后一维做 softmax"


def _ref_moe(moe, x):
    """参考写法：一个字一个字地算，每个字把挑中的专家的输出按权重加起来。"""
    flat = x.reshape(-1, x.shape[-1])
    weights, idx, _ = moe.router(flat)
    rows = []
    for i in range(flat.shape[0]):
        rows.append(sum(weights[i, j] * moe.experts[int(idx[i, j])](flat[i]) for j in range(idx.shape[1])))
    return torch.stack(rows).reshape(x.shape)


def test_moe_one_expert_is_swiglu():
    """TODO 2：只有 1 个专家时，路由器的概率永远是 1，MoE 就是 Day 2 的 SwiGLU。"""
    torch.manual_seed(0)
    moe = MoE(16, 24, n_experts=1, top_k=1)
    x = torch.randn(2, 5, 16)
    out = moe(x)
    assert out.shape == x.shape, f"输出形状应该和输入一样 {tuple(x.shape)}，得到 {tuple(out.shape)}：最后要 reshape 回去"
    assert torch.allclose(out, moe.experts[0](x), atol=1e-6), "1 个专家时，输出应该和这个专家（一个 SwiGLU）直接算的一样"


def test_moe_matches_per_token_reference():
    """TODO 2：4 个专家挑 2 个，和"一个字一个字算"的参考写法一致；batch 里的每个字互不影响。"""
    torch.manual_seed(0)
    moe = MoE(16, 24, n_experts=4, top_k=2)
    x = torch.randn(3, 7, 16)
    out = moe(x)
    ref = _ref_moe(moe, x)
    if not torch.allclose(out, ref, atol=1e-5):
        flat = x.reshape(-1, 16)
        weights, idx, _ = moe.router(flat)
        no_w = torch.stack([sum(moe.experts[int(idx[i, j])](flat[i]) for j in range(2)) for i in range(flat.shape[0])])
        if torch.allclose(out.reshape(-1, 16), no_w, atol=1e-5):
            raise AssertionError("没有乘权重：每个专家的输出要乘上 weights[rows, slot, None] 再加回去")
        j_last = idx.argmax(dim=-1)   # 按专家编号循环时，最后处理的是编号大的那个
        last = torch.stack([moe.experts[int(idx[i, j_last[i]])](flat[i]) * weights[i, j_last[i]] for i in range(flat.shape[0])])
        if torch.allclose(out.reshape(-1, 16), last, atol=1e-5):
            raise AssertionError("每个字只剩下一个专家的输出：要用 out.index_add_ 把两个专家的输出加起来，不能用 out[rows] = … 覆盖")
        raise AssertionError("和一个字一个字算的结果不一致")
    x2 = x.clone()
    x2[1, 3] += 5.0
    out2 = moe(x2)
    changed = (out2 - out).abs().amax(dim=-1) > 1e-6
    assert changed.sum().item() == 1 and changed[1, 3], "只改了一个字，只有这个字的输出应该变：每个字的路由和计算都是自己的"


def test_moe_only_runs_chosen_experts():
    """TODO 2：每个专家只算挑中它的字：一共算 N × k 次，不是 N × E 次。"""
    torch.manual_seed(0)
    moe = MoE(16, 24, n_experts=4, top_k=1)
    seen = []
    for e, ex in enumerate(moe.experts):
        ex.register_forward_hook(lambda mod, inp, out, e=e: seen.append((e, inp[0].reshape(-1, 16).shape[0])))
    x = torch.randn(2, 10, 16)
    moe(x)
    total = sum(n for _, n in seen)
    assert total != 20 * 4, "每个专家把 20 个字全算了一遍（20 × 4 = 80 次）：只算挑中它的那些字，x[rows]"
    assert total == 20, f"20 个字、每个字挑 1 个专家，专家们一共应该算 20 个字，得到 {total}"
    _, idx, _ = moe.router(x.reshape(-1, 16))
    for e, n in seen:
        assert n == int((idx == e).sum()), f"专家 {e} 应该算 {int((idx == e).sum())} 个字（挑中它的），得到 {n}"


def test_moe_router_learns():
    """TODO 2：路由器的权重乘进了输出，反向传播时路由器有梯度；probs、idx 存了下来。"""
    torch.manual_seed(0)
    moe = MoE(16, 24, n_experts=4, top_k=1)
    x = torch.randn(2, 6, 16)
    (moe(x) ** 2).sum().backward()
    g = moe.router.proj.weight.grad
    assert g is not None and g.abs().sum() > 1e-8, \
        "路由器没有梯度（或者小到只剩舍入误差）：输出要乘上 weights（路由器给的概率），路由器才知道该怎么改；" \
        "weights 不能 .detach()，也不能再归一化（k = 1 时归一化以后永远是 1）"
    assert moe.probs is not None and moe.idx is not None, "前向里要存下 self.probs, self.idx = probs, idx，算负载均衡 loss 要用"
    assert tuple(moe.probs.shape) == (12, 4) and tuple(moe.idx.shape) == (12, 1), \
        f"存下的 probs 应该是 [N, E] = [12, 4]，idx 是 [N, k] = [12, 1]，得到 {tuple(moe.probs.shape)}、{tuple(moe.idx.shape)}"


def test_load_balance_loss():
    """TODO 3：白板 1.4 节的手算 1.203；分得完全平均是 1，全挤到一个专家是 E；梯度只从 P 走。"""
    _, idx, probs = _hand_router(1)(X_TOBE)
    got = load_balance_loss(probs, idx, 4)
    assert got.dim() == 0, f"应该返回一个数，得到形状 {tuple(got.shape)}"
    assert abs(got.item() - 1.203) < 1e-3, \
        f'白板 1.4 节："To be" 的 f = [0.4, 0.4, 0.2, 0]，P = [0.338, 0.310, 0.209, 0.144]，loss = 4 × Σ f × P = 1.203，得到 {got.item():.3f}'
    flat = torch.full((8, 4), 0.25)
    even = load_balance_loss(flat, torch.arange(8).remainder(4).view(8, 1), 4)
    assert abs(even.item() - 1.0) < 1e-6, f"分得完全平均（f、P 都是 1/4）时应该是 1，得到 {even.item():.4f}"
    one = torch.zeros(8, 4)
    one[:, 0] = 1.0
    full = load_balance_loss(one, torch.zeros(8, 1, dtype=torch.long), 4)
    assert abs(full.item() - 4.0) < 1e-6, f"全挤到专家 0（f = P = [1, 0, 0, 0]）时应该是 E = 4，得到 {full.item():.4f}"
    torch.manual_seed(0)
    logits = torch.randn(10, 4, requires_grad=True)
    p = torch.softmax(logits, dim=-1)
    idx2 = p.topk(2, dim=-1).indices
    got2 = load_balance_loss(p, idx2, 4)
    f = torch.stack([(idx2 == e).float().sum() for e in range(4)]) / idx2.numel()
    expect = 4 * (f * p.mean(0)).sum()
    if abs(got2.item() - 2 * expect.item()) < 1e-5:
        raise AssertionError("挑 2 个时大了一倍：f 要除以所有名额 N × k（idx.numel()），不是 N，f 加起来才是 1")
    assert abs(got2.item() - expect.item()) < 1e-5, f"挑 2 个时和公式不一致：{got2.item():.5f} vs {expect.item():.5f}"
    got2.backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0, "梯度要能从 P（probs 的平均）传回去：P 不能 .detach()"


def test_model_and_aux_loss():
    """现成的 MinimalLM：每层的 MLP 换成了 MoE；aux_loss() 把各层的负载均衡 loss 加起来，前向之后才能取。"""
    torch.manual_seed(0)
    model = MinimalLM(65, 32, n_layers=3, n_heads=4, n_kv_heads=2, n_experts=4, top_k=1)
    x = torch.randint(0, 65, (2, 16))
    logits = model(x)
    assert logits.shape == (2, 16, 65)
    aux = model.aux_loss()
    assert 2.7 <= aux.item() < 3 * 4, f"刚初始化时每层的负载均衡 loss 接近 1（最大是 E = 4），3 层加起来应该接近 3，得到 {aux.item():.3f}"
    out = model.generate(x[:, :4], max_new_tokens=5)
    assert out.shape == (2, 9), "生成循环直接继承 Day 1 的，应该能用"


def test_train_step():
    """TODO 4：loss 里加上 aux_coef × 负载均衡 loss；返回三个普通的数；一个 batch 反复训练，loss 能压下来。"""
    text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tinyshakespeare.txt"), encoding="utf-8").read()
    tok = _m.CharTokenizer(text)
    data = torch.tensor(tok.encode(text[:8000]))
    starts = [1000, 3000, 5000, 7000]
    x = torch.stack([data[i: i + 32] for i in starts])
    y = torch.stack([data[i + 1: i + 33] for i in starts])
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
    # 对照：同样的模型，手算交叉熵、各层负载均衡 loss 的和，和 100 × 负载均衡 loss 的梯度（lr = 0，参数没变）
    m3 = MinimalLM(tok.vocab_size, 32, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=4, top_k=1)
    m3.load_state_dict(m1.state_dict())
    ce3 = _m.cross_entropy(m3(x), y)
    aux3 = m3.aux_loss()
    assert abs(r2[0] - ce3.item()) < 1e-4, \
        f"第一个返回值应该是交叉熵 {ce3.item():.4f}，得到 {r2[0]:.4f}：返回 ce.item()，不是总 loss（总 loss 里有 aux_coef × aux）"
    assert abs(r2[1] - aux3.item()) < 1e-4, \
        f"第二个返回值应该是各层负载均衡 loss 加起来 {aux3.item():.4f}，得到 {r2[1]:.4f}：model.aux_loss() 原样返回，不要再除"
    (100.0 * aux3).backward()
    g3 = m3.blocks[0].mlp.router.proj.weight.grad
    assert torch.allclose(g2 - g1, g3, rtol=1e-3, atol=1e-6), \
        "aux_coef = 100 比 aux_coef = 0 多出来的梯度，应该正好是 100 × model.aux_loss() 的梯度：loss = ce + aux_coef × aux，aux 不要除以层数，也不要 .detach()"
    torch.manual_seed(0)
    model = MinimalLM(tok.vocab_size, 64, n_layers=2, n_heads=8, n_kv_heads=2, n_experts=4, top_k=1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = [train_step(model, opt, x, y, lr=_m.lr_at(s, 3e-3, 10, 150))[0] for s in range(150)]
    assert losses[-1] < 0.1, f"同一个 batch 训练 150 步，交叉熵应该压到 0.1 以下，得到 {losses[-1]:.3f}"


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


def test_no_forbidden_apis():
    """规则：路由器的 softmax 用 Day 1 的 stable_softmax；没有用现成的线性层、交叉熵。"""
    used = []
    for obj in [Router, MoE, load_balance_loss, train_step]:
        for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(obj)))):
            if not isinstance(node, ast.Attribute):
                continue
            if node.attr in _FORBIDDEN_ANY or (node.attr in _FORBIDDEN_TORCH and _dotted(node.value) in _TORCH_BASES):
                used.append(f"{obj.__name__} 里用了 {_dotted(node) or '.' + node.attr}")
    for node in ast.walk(ast.parse(inspect.getsource(_m))):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("torch"):
            used += [f"导入了 {node.module}.{a.name}" for a in node.names if a.name in _FORBIDDEN_ANY | _FORBIDDEN_TORCH]
    assert not used, "今天要自己写，不能用现成的实现：" + "；".join(used)


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="没有 GPU 或 MPS")
def test_runs_on_accelerator():
    """模型能放到 GPU / MPS 上训练一步，结果和 CPU 上差不多。"""
    dev = "cuda" if torch.cuda.is_available() else "mps"
    torch.manual_seed(0)
    cpu = MinimalLM(65, 32, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=4, top_k=1)
    acc = MinimalLM(65, 32, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=4, top_k=1)
    acc.load_state_dict(cpu.state_dict())
    acc = acc.to(dev)
    x, y = torch.randint(0, 65, (2, 16)), torch.randint(0, 65, (2, 16))
    l1 = train_step(cpu, torch.optim.AdamW(cpu.parameters()), x, y, lr=1e-3)[0]
    l2 = train_step(acc, torch.optim.AdamW(acc.parameters()), x.to(dev), y.to(dev), lr=1e-3)[0]
    assert abs(l1 - l2) < 1e-3, f"同样的模型和 batch，{dev} 上的 loss {l2:.5f} 和 CPU 上的 {l1:.5f} 应该差不多"
