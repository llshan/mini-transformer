"""Day 1 验收：pytest -v test_day1.py

默认测试你写的 day1_skeleton.py。想用参考答案跑：IMPL=solutions.day1_solution pytest -v test_day1.py
"""
import importlib
import os

import torch
import torch.nn as nn

_m = importlib.import_module(os.environ.get("IMPL", "day1_skeleton"))
CharTokenizer, ManualEmbedding, MinimalLM, stable_softmax = (
    _m.CharTokenizer, _m.ManualEmbedding, _m.MinimalLM, _m.stable_softmax,
)


def test_tokenizer_roundtrip():
    """TODO 1：编码再解码，要能还原成原来的字符串。"""
    corpus = "Transformers are residual-stream machines.\n"
    tok = CharTokenizer(corpus)
    sample = "residual stream"
    ids = tok.encode(sample)
    assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
    assert tok.decode(ids) == sample
    assert tok.vocab_size == len(set(corpus))


def test_manual_embedding_matches_pytorch():
    """TODO 2：前向输出和反向梯度都要和 nn.Embedding 一致。"""
    torch.manual_seed(42)
    V, D = 50, 32
    my_emb = ManualEmbedding(V, D)
    assert isinstance(my_emb.weight, nn.Parameter), "weight 必须是 nn.Parameter，否则优化器看不到它"
    ref_emb = nn.Embedding(V, D)
    ref_emb.weight.data.copy_(my_emb.weight.data)

    idx = torch.randint(0, V, (4, 12))
    upstream_grad = torch.randn(4, 12, D)

    out_my = my_emb(idx)
    out_ref = ref_emb(idx)
    assert out_my.shape == (4, 12, D)
    assert torch.allclose(out_my, out_ref, atol=1e-6), "前向输出不一致"

    out_my.backward(upstream_grad)
    out_ref.backward(upstream_grad)
    assert torch.allclose(my_emb.weight.grad, ref_emb.weight.grad, atol=1e-6), "反向梯度不一致"


def test_stable_softmax_overflow_and_accuracy():
    """TODO 3：logits 很大时不能出 NaN，结果要和 torch.softmax 一致。"""
    torch.manual_seed(0)
    logits = torch.randn(3, 20) + 1e4  # 不先减最大值，exp(1e4) 直接变 inf
    for temp in [0.1, 1.0, 2.5]:
        probs = stable_softmax(logits, temperature=temp)
        ref = torch.softmax(logits / temp, dim=-1)
        assert not torch.isnan(probs).any(), f"temperature={temp} 出现 NaN"
        assert torch.allclose(probs, ref, atol=1e-6)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-6)


def test_whiteboard_cat_example():
    """白板上 "cat" 的手算例子（V=4, D=2），用你写的 stable_softmax 再算一遍。"""
    W_E = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0], [2.0, 1.0]])  # a c s t
    h_last = W_E[torch.tensor([1, 0, 3])][-1]  # "cat" 最后一位 't' 的向量
    logits = h_last @ W_E.T
    assert logits.tolist() == [2.0, 1.0, 6.0, 5.0]

    p1 = stable_softmax(logits, temperature=1.0)
    assert torch.allclose(p1, torch.tensor([0.0131, 0.0048, 0.7179, 0.2641]), atol=1e-4)
    p02 = stable_softmax(logits, temperature=0.2)
    assert p02[2] > 0.993


def test_minimal_lm_shapes_tying_and_generate():
    """TODO 4：形状、权重共享时的参数量、生成循环的输出长度。"""
    torch.manual_seed(7)
    tok = CharTokenizer("Attention is all you need, but residual streams carry the truth. ")
    V, D = tok.vocab_size, 64

    tied = MinimalLM(vocab_size=V, d_model=D, tie_weights=True)
    untied = MinimalLM(vocab_size=V, d_model=D, tie_weights=False)
    assert sum(p.numel() for p in tied.parameters()) == V * D, "共享权重时只应有一份 V×D 矩阵"
    assert sum(p.numel() for p in untied.parameters()) == 2 * V * D

    prompt = torch.tensor([tok.encode("Attention")], dtype=torch.long)
    assert tied(prompt).shape == (1, len("Attention"), V)

    batch = torch.tensor([tok.encode("cat"), tok.encode("sat")], dtype=torch.long)  # B=2
    out = tied.generate(batch, max_new_tokens=5, temperature=1.0)
    assert out.shape == (2, 3 + 5) and out.dtype == torch.long
    assert torch.equal(out[:, :3], batch), "生成时不能改动原来的输入"
