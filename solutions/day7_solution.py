"""Day 7 参考答案。先自己写，写完或卡住再看。"""
import math

import torch
import torch.nn as nn

from solutions.day1_solution import CharTokenizer, ManualEmbedding, stable_softmax  # noqa: F401
from solutions.day2_solution import ManualLinear, RMSNorm, SwiGLU, swiglu_hidden_dim  # noqa: F401
from solutions.day4_solution import split_heads, merge_heads, repeat_kv  # noqa: F401
from solutions.day5_solution import rotate_half, rope_cos_sin, apply_rope  # noqa: F401
from solutions.day6_solution import cross_entropy  # noqa: F401
from solutions.day6_solution import MultiHeadAttention as Day6MHA
from solutions.day6_solution import Block as Day6Block
from solutions.day6_solution import MinimalLM as Day6LM


def causal_mask(t_q: int, t_k: int, device=None) -> torch.Tensor:
    return torch.ones(t_q, t_k, dtype=torch.bool, device=device).tril(diagonal=t_k - t_q)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    mask = causal_mask(q.shape[-2], k.shape[-2], q.device)
    scores = scores.masked_fill(~mask, float("-inf"))
    weights = stable_softmax(scores)
    return weights @ v, weights


class KVCache:
    def __init__(self, n_layers: int):
        self.k = [None] * n_layers
        self.v = [None] * n_layers

    def length(self, layer: int) -> int:
        return 0 if self.k[layer] is None else self.k[layer].shape[-2]

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        if self.k[layer] is not None:
            k = torch.cat([self.k[layer], k], dim=-2)
            v = torch.cat([self.v[layer], v], dim=-2)
        self.k[layer], self.v[layer] = k, v
        return k, v


class MultiHeadAttention(Day6MHA):
    def forward(self, x: torch.Tensor, cache: KVCache | None = None, layer_idx: int = 0) -> torch.Tensor:
        start = cache.length(layer_idx) if cache is not None else 0
        q = split_heads(self.q_norm(self.q_proj(x)), self.n_heads)
        k = split_heads(self.k_norm(self.k_proj(x)), self.n_kv_heads)
        v = split_heads(self.v_proj(x), self.n_kv_heads)
        if self.rope:
            cos, sin = rope_cos_sin(start + x.shape[1], self.head_dim, self.rope_base)
            cos, sin = cos[start:].to(x.device), sin[start:].to(x.device)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            k, v = cache.update(layer_idx, k, v)
        n_rep = self.n_heads // self.n_kv_heads
        out, _ = attention(q, repeat_kv(k, n_rep), repeat_kv(v, n_rep))
        return self.o_proj(merge_heads(out))


class Block(Day6Block):
    def __init__(self, d_model: int, hidden_dim: int, n_heads: int, n_kv_heads: int | None = None,
                 qk_norm: bool = True, rope: bool = True, rope_base: float = 10000.0, norm_pos: str = "pre"):
        super().__init__(d_model, hidden_dim, n_heads, n_kv_heads, qk_norm, rope, rope_base, norm_pos)
        self.attn = MultiHeadAttention(d_model, n_heads, n_kv_heads, qk_norm, rope, rope_base)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None, layer_idx: int = 0) -> torch.Tensor:
        def attn(h):
            return self.attn(h, cache, layer_idx)
        if self.norm_pos == "pre":
            x = x + attn(self.attn_norm(x))
            return x + self.mlp(self.mlp_norm(x))
        if self.norm_pos == "post":
            x = self.attn_norm(x + attn(x))
            return self.mlp_norm(x + self.mlp(x))
        x = x + self.attn_norm(attn(x))
        return x + self.mlp_norm(self.mlp(x))


class MinimalLM(Day6LM):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 1, n_heads: int = 8,
                 n_kv_heads: int | None = None, qk_norm: bool = True, rope: bool = True,
                 rope_base: float = 10000.0, hidden_dim: int | None = None, tie_weights: bool = True,
                 norm_pos: str = "pre"):
        super().__init__(vocab_size, d_model, n_layers=0, n_heads=n_heads, n_kv_heads=n_kv_heads, qk_norm=qk_norm,
                         rope=rope, rope_base=rope_base, hidden_dim=hidden_dim, tie_weights=tie_weights,
                         norm_pos=norm_pos)
        hidden_dim = hidden_dim or swiglu_hidden_dim(d_model)
        self.blocks = nn.ModuleList([Block(d_model, hidden_dim, n_heads, n_kv_heads, qk_norm, rope, rope_base, norm_pos)
                                     for _ in range(n_layers)])

    def forward(self, idx: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        x = self.embed(idx)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cache, i)
        x = self.norm_f(x)
        w = self.embed.weight if self.tie_weights else self.lm_head_weight
        return x @ w.T


@torch.no_grad()
def generate_cached(model: MinimalLM, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0) -> torch.Tensor:
    cache = KVCache(len(model.blocks))
    logits = model(idx, cache)
    for _ in range(max_new_tokens):
        probs = stable_softmax(logits[:, -1, :], temperature)
        nxt = torch.multinomial(probs, 1)
        idx = torch.cat([idx, nxt], dim=1)
        logits = model(nxt, cache)
    return idx


@torch.no_grad()
def capture_residuals(model: MinimalLM, idx: torch.Tensor) -> list[torch.Tensor]:
    saved = []
    def save(module, inputs, output):
        saved.append(output)
    handles = [model.embed.register_forward_hook(save)] + [blk.register_forward_hook(save) for blk in model.blocks]
    try:
        model(idx)
    finally:
        for h in handles:
            h.remove()
    return saved


def add_to_residual(model: MinimalLM, layer: int, vec: torch.Tensor):
    target = model.embed if layer == 0 else model.blocks[layer - 1]
    return target.register_forward_hook(lambda module, inputs, output: output + vec)


def load_model(path: str, device: str = "cpu") -> MinimalLM:
    ckpt = torch.load(path, map_location="cpu")
    model = MinimalLM(**ckpt["config"])
    model.load_state_dict(ckpt["model"])
    model.config = ckpt["config"]
    return model.to(device).eval()
