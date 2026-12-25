"""Day 7 验收：pytest -v test_day7.py

默认测试你写的 day7_skeleton.py。想用参考答案跑：IMPL=solutions.day7_solution pytest -v test_day7.py
"""
import ast
import importlib
import inspect
import os
import textwrap

import pytest
import torch

from solutions.day5_solution import rope_cos_sin, apply_rope
from solutions.day4_solution import split_heads
from solutions.day6_solution import MultiHeadAttention as Day6MHA
from solutions.day6_solution import MinimalLM as Day6LM

_m = importlib.import_module(os.environ.get("IMPL", "day7_skeleton"))
causal_mask, KVCache, MultiHeadAttention, MinimalLM = _m.causal_mask, _m.KVCache, _m.MultiHeadAttention, _m.MinimalLM
generate_cached, capture_residuals, add_to_residual = _m.generate_cached, _m.capture_residuals, _m.add_to_residual


def _tiny(seed: int = 0, n_layers: int = 2) -> "MinimalLM":
    torch.manual_seed(seed)
    return MinimalLM(65, 64, n_layers=n_layers, n_heads=8, n_kv_heads=2).eval()


def _hooks_left(model) -> int:
    return sum(len(mod._forward_hooks) for mod in model.modules())


def test_causal_mask():
    """TODO 1（上）：白板 1.3 节的 2 × 5；t_q = t_k 时是 Day 3 的下三角；只来一个字时全能看。"""
    got = causal_mask(2, 5)
    assert got.dtype == torch.bool, f"应该是 bool（True = 能看），得到 {got.dtype}"
    assert tuple(got.shape) == (2, 5), f"形状应该是 [t_q, t_k] = [2, 5]，得到 {list(got.shape)}"
    expect = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    if torch.equal(got, torch.ones(2, 5, dtype=torch.bool).tril()):
        raise AssertionError("对角线没挪：新来的 2 个字前面还有 3 个字在缓存里，位置 3 要能看 0–3。"
                             "tril(diagonal=t_k − t_q)")
    assert torch.equal(got, expect), f"白板 1.3 节：causal_mask(2, 5) 应该是 {expect.int().tolist()}，得到 {got.int().tolist()}"
    assert torch.equal(causal_mask(4, 4), torch.ones(4, 4, dtype=torch.bool).tril()), "t_q = t_k 时应该就是 Day 3 的下三角"
    assert bool(causal_mask(1, 6).all()), "只来一个字时，它能看缓存里所有的字和它自己：应该全是 True"


def test_kv_cache_update():
    """TODO 1（下）：接在字数那一维的后面；存回去；只动这一层。"""
    torch.manual_seed(0)
    c = KVCache(2)
    k1, v1, k2, v2 = torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4), torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4)
    k, v = c.update(0, k1, v1)
    assert torch.equal(k, k1) and torch.equal(v, v1), "第一次存：缓存是空的，返回的就是传进来的 k、v"
    assert c.length(0) == 3, f"存了 3 个字，length(0) 应该是 3，得到 {c.length(0)}：要存回 self.k[layer]、self.v[layer]"
    try:
        k, v = c.update(0, k2, v2)
    except RuntimeError as e:
        raise AssertionError(f"接的时候出错了（{str(e)[:60]}……）：要接在字数那一维，torch.cat([存着的, 新的], dim=-2)") from e
    assert tuple(k.shape) == (1, 2, 4, 4), (f"第二次又来 1 个字：k 应该是 [1, 2, 4, 4]（3 + 1 个字），得到 {list(k.shape)}。"
                                            "要接在字数那一维（dim=-2）")
    if torch.equal(k, torch.cat([k2, k1], dim=-2)):
        raise AssertionError("接反了：新来的字要接在后面，torch.cat([存着的, 新的], dim=-2)")
    assert torch.equal(k, torch.cat([k1, k2], dim=-2)) and torch.equal(v, torch.cat([v1, v2], dim=-2)), \
        "返回的 k、v 应该是 torch.cat([存着的, 新的], dim=-2)"
    assert c.length(0) == 4, f"接好以后要存回去：length(0) 应该是 4，得到 {c.length(0)}"
    assert c.length(1) == 0 and c.k[1] is None, "只存到第 layer 层，别的层不动"


def test_attention_with_cache_matches_full():
    """TODO 2：分几次喂（5、1、1、1、1、3 个字）和一次喂完，输出一样；缓存里存的是转过的、没复制的 k。"""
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
        assert tuple(inc.shape) == (2, 12, 64), f"每次返回 [B, 新来的字数, D]，接起来应该是 [2, 12, 64]，得到 {list(inc.shape)}"
        assert c.k[0] is not None, "缓存是空的：cache 不是 None 时，要 k, v = cache.update(layer_idx, k, v)"
        assert tuple(c.k[0].shape) == (2, 2, 12, 8), (
            f"缓存里的 k 应该是 [2, 2, 12, 8]（batch，2 个 KV 头，12 个字，head_dim），得到 {list(c.k[0].shape)}。"
            "存的是 repeat_kv 之前的：只存 2 个头，省 4 倍" if c.k[0].shape[1] == 8 else
            f"缓存里的 k 应该是 [2, 2, 12, 8]（batch，2 个 KV 头，12 个字，head_dim），得到 {list(c.k[0].shape)}")
        err = (full - inc).abs().max().item()
        if err > 1e-5 and rope:
            raise AssertionError(f"关掉 RoPE 时对，打开就差 {err:.3g}：新来的字在位置 start、start + 1、……，"
                                 "cos、sin 要算到 start + T 那么长，取 [start:]；而且要先转再存进缓存")
        assert err < 1e-5, (f"分几次喂和一次喂完，输出最多差 {err:.3g}。先看 test_causal_mask、test_kv_cache_update 过没过；"
                            "都过了的话，缓存里要是前面所有字的 k、v，新来的 q 和它们一起打分")
    with torch.no_grad():
        k = split_heads(mha.k_norm(mha.k_proj(x)), 2)
        cos, sin = rope_cos_sin(12, 8)
        stored_ok = torch.allclose(c.k[0], apply_rope(k, cos, sin), atol=1e-5)
    assert stored_ok, "输出是对的，可缓存里存的不是转过的 k：先转再存，以后每一步就不用把缓存里的 k 再转一遍"


def test_model_with_cache_matches_full():
    """整个模型（2 层）：先喂 7 个字，再一个一个喂，logits 和一次算完一样；不用缓存时和 Day 6 一样。"""
    model = _tiny()
    ref = Day6LM(65, 64, n_layers=2, n_heads=8, n_kv_heads=2).eval()
    ref.load_state_dict(model.state_dict())
    torch.manual_seed(2)
    idx = torch.randint(0, 65, (3, 20))
    with torch.no_grad():
        full = model(idx)
        assert torch.allclose(full, ref(idx), atol=1e-5), "不传 cache 时，要和 Day 6 的模型一模一样"
        c = KVCache(2)
        inc = torch.cat([model(idx[:, :7], c)] + [model(idx[:, t : t + 1], c) for t in range(7, 20)], dim=1)
    assert c.length(0) == 20 and c.length(1) == 20, f"两层各存了 {c.length(0)}、{c.length(1)} 个字，都应该是 20"
    err = (full - inc).abs().max().item()
    assert err < 1e-5, f"先喂 7 个、再一个一个喂，logits 和一次算完最多差 {err:.3g}"
    if os.path.exists("data/day6_model.pt"):
        big = _m.load_model("data/day6_model.pt")
        x = torch.randint(0, 65, (1, 64))
        with torch.no_grad():
            c = KVCache(len(big.blocks))
            inc = torch.cat([big(x[:, :32], c)] + [big(x[:, t : t + 1], c) for t in range(32, 64)], dim=1)
            err = (big(x) - inc).abs().max().item()
        assert err < 1e-4, f"Day 6 训练好的模型（6 层）：有缓存和没缓存的 logits 最多差 {err:.3g}"


def test_generate_cached_matches_generate():
    """TODO 3：随机种子一样，写出来的字和 model.generate 一个不差；先喂整段前文，之后每次只喂 1 个字。"""
    model = _tiny()
    torch.manual_seed(3)
    prompt = torch.randint(0, 65, (2, 5))
    calls = []
    real_forward = model.forward

    def spy(idx, cache=None):
        calls.append((idx.shape[1], cache))
        return real_forward(idx, cache)

    model.forward = spy
    try:
        torch.manual_seed(4)
        got = generate_cached(model, prompt, 30)
    finally:
        del model.forward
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
        expect = model.generate(prompt, 30, temperature=temp)
        torch.manual_seed(4)
        got = generate_cached(model, prompt, 30, temperature=temp)
        assert torch.equal(got, expect), (f"温度 {temp}：写出来的字和 model.generate 不一样。"
                                          "每一步：用最后一个位置的 logits 和 temperature 算概率，torch.multinomial 抽一个，"
                                          "接到 idx 后面，再把它喂给模型")


def test_capture_residuals():
    """TODO 4（上）：层数 + 1 个残差流；最后一个接上 norm_f 和 LM Head 就是 logits；用完 hook 都摘掉。"""
    model = _tiny()
    torch.manual_seed(5)
    idx = torch.randint(0, 65, (2, 10))
    rs = capture_residuals(model, idx)
    assert isinstance(rs, list) and len(rs) == 3, (f"2 层的模型应该记下 3 个（Embedding 出来的 1 个 + 每层出口各 1 个），"
                                                   f"得到 {len(rs) if isinstance(rs, list) else type(rs).__name__}")
    assert _hooks_left(model) == 0, "用完要把 hook 摘掉：每个 handle.remove()，不然以后每次调用模型都会记"
    if torch.equal(rs[0], idx):
        raise AssertionError("记成了模块的输入：hook 函数 save(module, inputs, output) 要记第 3 个参数 output")
    shapes = [tuple(r.shape) for r in rs]
    assert all(sh == (2, 10, 64) for sh in shapes), f"每个都应该是 [B, T, D] = [2, 10, 64]，得到 {shapes}"
    with torch.no_grad():
        h0 = model.embed(idx)
        assert torch.allclose(rs[0], h0), "第 0 个应该是 Embedding 出来的：model.embed 上也要挂 hook"
        h1 = model.blocks[0](h0)
        assert torch.allclose(rs[1], h1, atol=1e-6), "第 1 个应该是第 1 层（blocks[0]）出口的残差流"
        assert torch.allclose(rs[2], model.blocks[1](h1), atol=1e-6), "第 2 个应该是第 2 层（blocks[1]）出口的残差流"
        logits = model.norm_f(rs[-1]) @ model.embed.weight.T
        assert torch.allclose(logits, model(idx), atol=1e-5), "最后一个接上 norm_f 和 LM Head，应该就是模型的 logits"
    assert len(capture_residuals(model, idx)) == 3, "再调用一次，还是 3 个"
    with pytest.raises(Exception):
        capture_residuals(model, torch.tensor([[999]]))   # 没有第 999 个字：Embedding 会报错
    assert _hooks_left(model) == 0, "模型出错时也要把 hook 摘掉：model(idx) 放在 try 里，remove 放在 finally 里"


def test_add_to_residual():
    """TODO 4（下）：第 layer 层出口加上 vec；第 0 层是 Embedding；摘掉以后恢复原样；生成时也起作用。"""
    model = _tiny()
    torch.manual_seed(6)
    idx = torch.randint(0, 65, (2, 10))
    vec = torch.randn(64)
    W = model.embed.weight

    def manual(layer):
        h = model.embed(idx)
        for i, blk in enumerate([None] + list(model.blocks)):
            if blk is not None:
                h = blk(h)
            if i == layer:
                h = h + vec
        return model.norm_f(h) @ W.T

    with torch.no_grad():
        base = model(idx)
        expect = {layer: manual(layer) for layer in range(3)}
        for layer in range(3):
            handle = add_to_residual(model, layer, vec)
            assert handle is not None and hasattr(handle, "remove"), "要返回 register_forward_hook 给的 handle"
            got = model(idx)
            again = model(idx)
            handle.remove()
            if torch.allclose(got, base, atol=1e-6):
                raise AssertionError("hook 没起作用，logits 没变：hook 函数要 return output + vec")
            for other in range(3):
                if other != layer and torch.allclose(got, expect[other], atol=1e-5):
                    raise AssertionError(f"layer = {layer} 加到了第 {other} 层出口：第 0 层挂 model.embed，"
                                         "第 i 层挂 model.blocks[i − 1]")
            assert torch.allclose(got, expect[layer], atol=1e-5), f"layer = {layer}：应该在第 {layer} 层出口加上 vec"
            assert torch.allclose(again, got, atol=1e-6), "没摘之前，每次调用模型都要加，而且只加一次"
            assert torch.allclose(model(idx), base, atol=1e-6), "handle.remove() 以后应该恢复原样"
    assert _hooks_left(model) == 0, "handle.remove() 以后，模型上不该再有 hook"
    with torch.no_grad():   # 先不挂 hook：缓存本身要是对的
        c = KVCache(2)
        inc = torch.cat([model(idx[:, :4], c)] + [model(idx[:, t : t + 1], c) for t in range(4, 10)], dim=1)
        ok = c.length(0) == 10 and c.length(1) == 10 and (model(idx) - inc).abs().max().item() < 1e-5
    assert ok, "不挂 hook 时，有缓存和没缓存就不一样：先把 test_model_with_cache_matches_full 改对"
    handle = add_to_residual(model, 1, vec)
    try:
        with torch.no_grad():
            full = model(idx)
            c = KVCache(2)
            inc = torch.cat([model(idx[:, :4], c)] + [model(idx[:, t : t + 1], c) for t in range(4, 10)], dim=1)
        torch.manual_seed(7)
        a = model.generate(idx[:, :4], 20)
        torch.manual_seed(7)
        b = generate_cached(model, idx[:, :4], 20)
    finally:
        handle.remove()
    assert c.length(0) == 10 and c.length(1) == 10, (f"挂着 hook 时，两层的缓存存了 {c.length(0)}、{c.length(1)} 个字，"
                                                      "都应该是 10：hook 不能把 cache 弄丢")
    assert (full - inc).abs().max().item() < 1e-5, "挂着 hook 时，有缓存和没缓存的 logits 应该一样"
    assert torch.equal(a, b), "挂着 hook 时，有缓存和没缓存生成的字应该一样（先看 test_generate_cached_matches_generate 过没过）"


_FORBIDDEN_ANY = {"scaled_dot_product_attention", "MultiheadAttention", "softmax", "Softmax", "log_softmax"}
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
    """规则：没有用现成的注意力、softmax、线性层；generate_cached 里没有调用 model.generate。"""
    used = []
    for obj in [causal_mask, KVCache, _m.attention, MultiHeadAttention, generate_cached, capture_residuals, add_to_residual]:
        for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(obj)))):
            if not isinstance(node, ast.Attribute):
                continue
            if node.attr in _FORBIDDEN_ANY or (node.attr in _FORBIDDEN_TORCH and _dotted(node.value) in _TORCH_BASES):
                used.append(f"{obj.__name__} 里用了 {_dotted(node) or '.' + node.attr}")
            if obj is generate_cached and node.attr == "generate":
                used.append("generate_cached 里调用了 model.generate：要自己写循环，每次只喂新来的字")
    for node in ast.walk(ast.parse(inspect.getsource(_m))):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("torch"):
            used += [f"导入了 {node.module}.{a.name}" for a in node.names if a.name in _FORBIDDEN_ANY | _FORBIDDEN_TORCH]
    assert not used, "今天要自己写，不能用现成的实现：" + "；".join(used)


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="没有 GPU 或 MPS")
def test_runs_on_accelerator():
    """模型放到 GPU / MPS 上：有缓存的 logits 和 CPU 上一样；generate_cached、add_to_residual 都能用。"""
    dev = "cuda" if torch.cuda.is_available() else "mps"
    cpu = _tiny()
    acc = _tiny().to(dev)
    torch.manual_seed(8)
    idx = torch.randint(0, 65, (2, 12))
    with torch.no_grad():
        full = cpu(idx)
        c = KVCache(2)
        inc = torch.cat([cpu(idx[:, :6], c)] + [cpu(idx[:, t : t + 1], c) for t in range(6, 12)], dim=1)
        assert (inc - full).abs().max().item() < 1e-4, "CPU 上有缓存和没缓存就不一样：先把上面 test_model_with_cache_matches_full 改对"
        c = KVCache(2)
        x = idx.to(dev)
        try:
            inc = torch.cat([acc(x[:, :6], c)] + [acc(x[:, t : t + 1], c) for t in range(6, 12)], dim=1)
        except RuntimeError as e:
            raise AssertionError(f"在 {dev} 上出错了（{str(e)[:80]}……）：cos、sin 表要搬到 x 所在的设备上，.to(x.device)") from e
        err = (inc.cpu() - full).abs().max().item()
    assert err < 1e-3, f"{dev} 上用缓存算的 logits 和 CPU 上的差 {err:.3g}"
    handle = add_to_residual(acc, 1, torch.randn(64, device=dev))
    try:
        out = generate_cached(acc, x[:, :4], 10)
    finally:
        handle.remove()
    assert out.device.type == dev and tuple(out.shape) == (2, 14), f"在 {dev} 上生成，应该返回 {dev} 上的 [2, 14]"
