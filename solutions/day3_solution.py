"""Day 3 参考答案。先自己写，写完或卡住再看。"""
import math

import torch
import torch.nn as nn

from solutions.day1_solution import CharTokenizer, ManualEmbedding, stable_softmax  # noqa: F401
from solutions.day2_solution import ManualLinear, RMSNorm, SwiGLU, MLPBlock, silu, swiglu_hidden_dim  # noqa: F401
from solutions.day2_solution import MinimalLM as Day2LM


def causal_mask(T: int) -> torch.Tensor:
    return torch.tril(torch.ones(T, T, dtype=torch.bool))


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if causal:
        mask = causal_mask(q.shape[-2]).to(q.device)
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = stable_softmax(scores)
    return weights @ v, weights


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.q_proj = ManualLinear(d_model, d_model)
        self.k_proj = ManualLinear(d_model, d_model)
        self.v_proj = ManualLinear(d_model, d_model)
        self.o_proj = ManualLinear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = attention(self.q_proj(x), self.k_proj(x), self.v_proj(x))
        return self.o_proj(out)


class Block(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model)
        self.mlp_norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class MinimalLM(Day2LM):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 1,
                 hidden_dim: int | None = None, tie_weights: bool = True):
        super().__init__(vocab_size, d_model, n_layers=0, hidden_dim=hidden_dim, tie_weights=tie_weights)
        hidden_dim = hidden_dim or swiglu_hidden_dim(d_model)
        self.blocks = nn.ModuleList([Block(d_model, hidden_dim) for _ in range(n_layers)])
