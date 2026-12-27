"""加餐 优化器与学习率 验收：pytest -v test_optim.py

默认测试你写的 optim_skeleton.py。想用参考答案跑：IMPL=solutions.optim_solution pytest -v test_optim.py
"""
import ast
import copy
import importlib
import inspect
import math
import os
import textwrap

import pytest
import torch

from solutions.day6_solution import MinimalLM, cross_entropy

_m = importlib.import_module(os.environ.get("IMPL", "optim_skeleton"))
SGDMomentum, AdamW, newton_schulz, Muon = _m.SGDMomentum, _m.AdamW, _m.newton_schulz, _m.Muon
wsd_lr, split_params, train_step = _m.wsd_lr, _m.split_params, _m.train_step


def _feed(opt, p, grads):
    """把梯度一个一个喂给优化器，每喂一个走一步，记下每一步以后的参数。"""
    out = []
    for g in grads:
        p.grad = torch.tensor(g, dtype=torch.float)
        opt.step()
        out.append(p.detach().clone().tolist())
    return out


def _tiny(seed=0):
    torch.manual_seed(seed)
    return MinimalLM(65, 32, n_layers=2, n_heads=4, n_kv_heads=2)


def _run(model, opts, steps, seed=1):
    torch.manual_seed(seed)
    x, y = torch.randint(0, 65, (4, 16)), torch.randint(0, 65, (4, 16))
    for _ in range(steps):
        for o in opts:
            o.zero_grad()
        cross_entropy(model(x), y).backward()
        for o in opts:
            o.step()
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def test_sgd_momentum_hand_example():
    """TODO 1：白板 1.2 节。lr = 0.1，μ = 0.9，梯度一直是 1：m = 1、1.9、2.71，w = −0.1、−0.29、−0.561。"""
    p = torch.zeros(1, requires_grad=True)
    ws = _feed(SGDMomentum([p], lr=0.1, momentum=0.9), p, [[1.0]] * 3)
    if abs(ws[0][0] - 0.1) < 1e-6:
        raise AssertionError("第一步 w 变成了 +0.1：方向反了，梯度下降是 w ← w − lr·m")
    assert abs(ws[0][0] + 0.1) < 1e-6, f"第一步：m = 1，w = 0 − 0.1 × 1 = −0.1，得到 {ws[0][0]:.4f}"
    if abs(ws[1][0] + 0.2) < 1e-6:
        raise AssertionError("第二步 w = −0.2：m 没有记下来。要原地改 self.state 里的 m（m.mul_(μ).add_(g)），"
                             "写成 m = μ * m + g 只是换了一个新张量，下一步拿到的还是旧的")
    assert abs(ws[1][0] + 0.29) < 1e-6, f"第二步：m = 0.9 × 1 + 1 = 1.9，w = −0.1 − 0.19 = −0.29，得到 {ws[1][0]:.4f}"
    assert abs(ws[2][0] + 0.561) < 1e-6, f"第三步：m = 0.9 × 1.9 + 1 = 2.71，w = −0.29 − 0.271 = −0.561，得到 {ws[2][0]:.4f}"
    p = torch.zeros(1, requires_grad=True)
    ws = _feed(SGDMomentum([p], lr=0.1, momentum=0.9), p, [[1.0], [-1.0], [1.0]])
    assert abs(ws[2][0] + 0.181) < 1e-6, \
        f"梯度来回翻（1、−1、1）：m = 1、−0.1、0.91，w = −0.1、−0.09、−0.181，得到 {ws[2][0]:.4f}"
    p = torch.zeros(1, requires_grad=True)
    ws = _feed(SGDMomentum([p], lr=0.1, momentum=0.0), p, [[1.0]] * 3)
    assert abs(ws[2][0] + 0.3) < 1e-6, f"μ = 0 就是普通的梯度下降：每步走 0.1，三步以后 −0.3，得到 {ws[2][0]:.4f}"


def test_sgd_momentum_matches_torch():
    """TODO 1：一个小模型走 10 步，和 torch.optim.SGD(momentum=0.9) 一样。再走 10 步，学习率每步都变（像预热），也要一样。"""
    a, b = _tiny(), _tiny()
    oa, ob = SGDMomentum(a.parameters(), lr=0.1, momentum=0.9), torch.optim.SGD(b.parameters(), lr=0.1, momentum=0.9)
    pa, pb = _run(a, [oa], 10), _run(b, [ob], 10)
    assert torch.allclose(pa, pb, atol=1e-5), f"10 步以后和 torch.optim.SGD 差了 {(pa - pb).abs().max():.2e}"
    for k in range(10):
        for o in (oa, ob):
            o.param_groups[0]["lr"] = 0.01 * (k + 1)
        pa, pb = _run(a, [oa], 1), _run(b, [ob], 1)
    assert torch.allclose(pa, pb, atol=1e-5), \
        (f"学习率每步在变（0.01、0.02……0.1）时，和 torch.optim.SGD 差了 {(pa - pb).abs().max():.2e}。"
         "m 里只攒梯度（m ← μ·m + g），lr 在更新 w 时才乘；把 lr 乘进 m，学习率一变就不对了")


def test_adamw_hand_example():
    """TODO 2：白板 1.3 节。梯度 [0.5, −0.001, 20] 差了 2 万倍，第一步每个参数却都正好走 lr = 0.01。"""
    p = torch.zeros(3, requires_grad=True)
    opt = AdamW([p], lr=0.01, weight_decay=0.0)
    ws = _feed(opt, p, [[0.5, -0.001, 20.0]])
    if all(abs(abs(w) - 0.0316) < 1e-3 for w in ws[0]):
        raise AssertionError("第一步走了 0.0316 = 0.01 × 0.1 / √0.001：少了偏差修正。"
                             "m̂ = m / (1 − β1^t)，v̂ = v / (1 − β2^t)，t 从 1 开始")
    if abs(abs(ws[0][1]) - 0.00995) < 2e-6:
        raise AssertionError("梯度小的那个参数只走了 0.00995：eps 加错了地方。是 √v̂ + eps（开方以后再加），"
                             "不是 √(v̂ + eps)：v̂ = 1e-6 时，√(1e-6 + 1e-8) 比 √1e-6 大了 0.5%")
    assert all(abs(abs(w) - 0.01) < 1e-5 for w in ws[0]), \
        f"第一步 m̂ = g，v̂ = g²，每个参数都走 lr × g / |g| = ±0.01，得到 {[round(w, 5) for w in ws[0]]}"
    assert ws[0][0] < 0 and ws[0][1] > 0 and ws[0][2] < 0, f"方向和梯度相反：应该是 [−0.01, +0.01, −0.01]，得到 {ws[0]}"
    st = opt.state[p]
    assert st.get("t") == 1, '第一步以后 self.state[p]["t"] 应该是 1'
    assert torch.allclose(st["m"], torch.tensor([0.05, -0.0001, 2.0]), rtol=1e-4), \
        f"m = 0.9 × 0 + 0.1 × g = [0.05, −0.0001, 2.0]，得到 {st['m'].tolist()}"
    assert torch.allclose(st["v"], torch.tensor([0.00025, 1e-9, 0.4]), rtol=1e-4), \
        f"v = 0.999 × 0 + 0.001 × g² = [0.00025, 1e-9, 0.4]，得到 {st['v'].tolist()}"
    ws = _feed(opt, p, [[0.5, 0.001, 20.0]])
    assert abs(ws[0][0] + 0.02) < 1e-5 and abs(ws[0][2] + 0.02) < 1e-5, \
        f"第二步梯度没变的两个参数又走了 0.01，到 −0.02，得到 {ws[0][0]:.5f}、{ws[0][2]:.5f}"
    assert abs(ws[0][1] - 0.009474) < 2e-5, \
        f"第二个参数的梯度反了号：m̂ 只有 5.3e-5，只往回走 0.00053，到 0.009474，得到 {ws[0][1]:.6f}"


def test_adamw_weight_decay():
    """TODO 2：权重衰减和梯度分开。梯度是 0 时，每一步正好缩小 (1 − lr × weight_decay) 倍：lr = 0.1，weight_decay = 0.5，缩小 5%。"""
    p = torch.tensor([4.0, -0.2], requires_grad=True)
    w = _feed(AdamW([p], lr=0.1, weight_decay=0.5), p, [[0.0, 0.0]])[0]
    if abs(w[0] - 3.9) < 1e-4 and abs(w[1] + 0.1) < 1e-4:
        raise AssertionError("w 变成了 [3.9, −0.1]：weight_decay × w 被当成了梯度（L2），又被 Adam 除成了 ±lr。"
                             "AdamW 是直接缩小参数：w ← w × (1 − lr × weight_decay)")
    if abs(w[0] - 4.0) < 1e-6:
        raise AssertionError("梯度是 0，参数一点没变：忘了权重衰减 w ← w × (1 − lr × weight_decay)")
    if abs(w[0] - 2.0) < 1e-4:
        raise AssertionError("w 缩小了一半：比例是 1 − lr × weight_decay，不是 1 − weight_decay")
    assert abs(w[0] - 3.8) < 1e-5 and abs(w[1] + 0.19) < 1e-5, \
        f"梯度是 0：w ← w × (1 − 0.1 × 0.5) = 0.95 × w，应该是 [3.8, −0.19]，得到 {[round(v, 5) for v in w]}"


def test_adamw_matches_torch():
    """TODO 2：一个小模型走 10 步，两组参数（weight_decay 0.1 和 0），和 torch.optim.AdamW 一样。"""
    a, b = _tiny(), _tiny()
    groups = lambda m: [{"params": [p for p in m.parameters() if p.ndim == 2], "weight_decay": 0.1},  # noqa: E731
                        {"params": [p for p in m.parameters() if p.ndim < 2], "weight_decay": 0.0}]
    pa = _run(a, [AdamW(groups(a), lr=1e-2)], 10)
    pb = _run(b, [torch.optim.AdamW(groups(b), lr=1e-2)], 10)
    assert torch.allclose(pa, pb, atol=1e-5), f"10 步以后和 torch.optim.AdamW 差了 {(pa - pb).abs().max():.2e}"


def _ns_ref(G, steps=5):
    """参考写法：同样的迭代，用 float64 算。"""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.double() / G.double().norm()
    tall = X.shape[0] > X.shape[1]
    X = X.T if tall else X
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return (X.T if tall else X).float()


def test_newton_schulz():
    """TODO 3：白板 1.4 节。diag(3, 0.1) 迭代 5 轮，变成 diag(0.697, 1.129)：两个方向原来差 30 倍，现在差不多大。"""
    out = newton_schulz(torch.diag(torch.tensor([3.0, 0.1])))
    assert out.shape == (2, 2), f"形状不变，应该是 [2, 2]，得到 {tuple(out.shape)}"
    if torch.isnan(out).any() or out.abs().max() > 100:
        raise AssertionError("结果炸了：迭代之前要先除以 G.norm()，奇异值都小于等于 1，迭代才收得住")
    assert torch.allclose(out, torch.diag(torch.tensor([0.6970, 1.1288])), atol=1e-3), \
        f"应该是 diag(0.697, 1.129)（白板 1.4 节的表），得到 {[[round(v, 4) for v in r] for r in out.tolist()]}"
    torch.manual_seed(0)
    for shape in [(24, 64), (64, 24), (32, 32)]:
        G = torch.randn(*shape)
        try:
            out = newton_schulz(G)
        except RuntimeError as e:
            raise AssertionError(f"{shape} 的矩阵算不下去（{str(e)[:60]}）：A = X·Xᵀ 是方的，"
                                 "(b·A + c·A·A) 要乘在 X 的左边：X ← a·X + (b·A + c·A·A) @ X") from e
        assert out.shape == shape, f"形状不变，应该是 {shape}，得到 {tuple(out.shape)}"
        assert torch.allclose(out, _ns_ref(G), atol=1e-4), \
            f"{shape} 的矩阵和参考写法差了 {(out - _ns_ref(G)).abs().max():.2e}：X ← a·X + (b·A + c·A·A)·X，A = X·Xᵀ，迭代 5 轮"
        s = torch.linalg.svdvals(out)
        assert s.min() > 0.6 and s.max() < 1.2, f"{shape}：奇异值应该都在 0.68 到 1.13 之间，得到 {s.min():.3f} 到 {s.max():.3f}"
    G = torch.randn(16, 8)
    assert torch.allclose(newton_schulz(5 * G), newton_schulz(G), atol=1e-5), "G 乘 5，结果应该不变：第一步就除掉了大小"
    G = torch.randn(16, 8)
    G0 = G.clone()
    newton_schulz(G)
    assert torch.equal(G, G0), "newton_schulz 改掉了传进来的 G：第一步要写 X = G / ……，得到一个新张量，不能原地除（G /= ……）"
    Z = newton_schulz(torch.zeros(4, 6))
    assert torch.isfinite(Z).all() and Z.abs().max() == 0, \
        "G 全是 0 时应该得到全 0，得到了 nan：除以长度时要 clamp(min=eps)，不然是 0 / 0"


def test_muon_matches_torch():
    """TODO 3：Muon 管 Block 里的矩阵，走 3 步，和 torch.optim.Muon 的更新方向一致（它在 bfloat16 下算，差 1% 左右）。"""
    a, b = _tiny(), _tiny()
    ma, _ = split_params(a)
    mb, _ = split_params(b)
    w0 = torch.cat([p.detach().flatten().clone() for p in ma])
    _run(a, [Muon(ma, lr=0.02, weight_decay=0.1)], 3)
    _run(b, [torch.optim.Muon(mb, lr=0.02, weight_decay=0.1)], 3)
    da = torch.cat([p.detach().flatten() for p in ma]) - w0
    db = torch.cat([p.detach().flatten() for p in mb]) - w0
    rel = ((da - db).norm() / db.norm()).item()
    assert rel < 0.03, f"3 步的更新和 torch.optim.Muon 差了 {rel:.1%}（应该在 3% 以内）"


def test_wsd_lr():
    """TODO 4：白板 1.5 节。total = 1000，warmup = 100，最后 200 步从 3e-3 线性降到 3e-4。"""
    f = lambda s: wsd_lr(s, 3e-3, 100, 1000, 200, 3e-4)  # noqa: E731
    cases = [(0, 3e-5, "预热第一步：3e-3 × 1/100"), (50, 1.53e-3, "预热到一半：3e-3 × 51/100"), (99, 3e-3, "预热最后一步"),
             (100, 3e-3, "平台开始"), (500, 3e-3, "平台：一直是 max_lr"), (799, 3e-3, "平台最后一步"),
             (800, 3e-3, "开始降：第 800 步还是 max_lr"), (900, 1.65e-3, "降到一半：3e-3 和 3e-4 的正中间"),
             (950, 9.75e-4, "降了 3/4"), (999, 3.135e-4, "最后一步"), (1000, 3e-4, "训练完：min_lr"), (5000, 3e-4, "再往后：min_lr")]
    for s, want, why in cases:
        got = f(s)
        assert abs(got - want) < 1e-8, f"第 {s} 步（{why}）应该是 {want:.4e}，得到 {got:.4e}"
    assert abs(wsd_lr(150, 1.0, 100, 1000, 0, 0.1) - 1.0) < 1e-9 and abs(wsd_lr(999, 1.0, 100, 1000, 0, 0.1) - 1.0) < 1e-9, \
        "decay_steps = 0：一直是平台，不降"
    try:
        end = wsd_lr(1000, 1.0, 100, 1000, 0, 0.1)
    except ZeroDivisionError:
        raise AssertionError("decay_steps = 0、第 1000 步（训练完）时除以了 0：step >= total 就该直接返回 min_lr，"
                             "这个判断要放在算降的那一段之前，而且是 >=") from None
    assert abs(end - 0.1) < 1e-9, f"decay_steps = 0、第 1000 步（训练完）应该是 min_lr = 0.1，得到 {end}"


@pytest.mark.parametrize("name", ["SGDMomentum", "AdamW", "Muon"])
def test_train_one_batch(name):
    """三个优化器都能用：同一个 batch 训练 100 步，交叉熵压到 0.5 以下（模型背下这一个 batch）。"""
    model = _tiny()
    if name == "SGDMomentum":
        opts = [SGDMomentum(model.parameters(), lr=0.5, momentum=0.9)]
    elif name == "AdamW":
        opts = [AdamW(model.parameters(), lr=1e-2)]
    else:
        mu, rest = split_params(model)
        opts = [Muon(mu, lr=0.05), AdamW(rest, lr=1e-2)]
    torch.manual_seed(1)
    x, y = torch.randint(0, 65, (2, 16)), torch.randint(0, 65, (2, 16))
    for _ in range(100):
        loss, _ = train_step(model, opts, x, y, lr_scale=1.0)
    assert math.isfinite(loss) and loss < 0.5, f"{name}：同一个 batch 训练 100 步，交叉熵应该压到 0.5 以下，得到 {loss:.3f}"


_FORBIDDEN = {"SGD", "Adam", "AdamW", "Muon", "lr_scheduler", "svd", "svdvals", "pinv", "eigh", "qr"}


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def test_no_forbidden_apis():
    """规则：优化器自己写，不能用 torch.optim 里现成的；正交化用 Newton–Schulz，不能用 SVD、QR。"""
    used = []
    for obj in [SGDMomentum, AdamW, newton_schulz, Muon, wsd_lr]:
        for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(obj)))):
            if isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN:
                used.append(f"{obj.__name__} 里用了 {_dotted(node)}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr.startswith("_foreach"):
                used.append(f"{obj.__name__} 里用了 {_dotted(node.func)}")
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("torch"):
                used += [f"{obj.__name__} 里导入了 {node.module}.{a.name}" for a in node.names if a.name in _FORBIDDEN]
    for node in ast.parse(inspect.getsource(_m)).body:   # 模块顶层的 import；函数里的上面已经查过
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("torch"):
            used += [f"导入了 {node.module}.{a.name}" for a in node.names if a.name in _FORBIDDEN]
    assert not used, "今天要自己写，不能用现成的实现：" + "；".join(used)


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="没有 GPU 或 MPS")
def test_runs_on_accelerator():
    """Muon + AdamW 能在 GPU / MPS 上训练，结果和 CPU 上差不多。"""
    dev = "cuda" if torch.cuda.is_available() else "mps"
    cpu, acc = _tiny(), copy.deepcopy(_tiny()).to(dev)
    torch.manual_seed(1)
    x, y = torch.randint(0, 65, (2, 16)), torch.randint(0, 65, (2, 16))
    losses = []
    for model, xx, yy in [(cpu, x, y), (acc, x.to(dev), y.to(dev))]:
        mu, rest = split_params(model)
        opts = [Muon(mu, lr=0.02), AdamW(rest, lr=3e-3)]
        for _ in range(3):
            loss, _ = train_step(model, opts, xx, yy, lr_scale=1.0)
        losses.append(loss)
    assert abs(losses[0] - losses[1]) < 2e-3, f"同样的模型和 batch，{dev} 上的 loss {losses[1]:.5f} 和 CPU 上的 {losses[0]:.5f} 应该差不多"
