"""Day 5 参考答案。先自己写，写完或卡住再看。"""
import torch
import torch.nn as nn

from solutions.day1_solution import CharTokenizer, ManualEmbedding, stable_softmax  # noqa: F401
from solutions.day2_solution import ManualLinear, RMSNorm, SwiGLU, swiglu_hidden_dim  # noqa: F401
from solutions.day3_solution import attention, causal_mask  # noqa: F401
from solutions.day4_solution import split_heads, merge_heads, repeat_kv  # noqa: F401
from solutions.day4_solution import MultiHeadAttention as Day4MHA
from solutions.day4_solution import MinimalLM as Day4LM


def rotate_2d(v: torch.Tensor, angle) -> torch.Tensor:
    angle = torch.as_tensor(angle, dtype=v.dtype)
    c, s = torch.cos(angle), torch.sin(angle)
    x, y = v[..., 0], v[..., 1]
    return torch.stack([x * c - y * s, x * s + y * c], dim=-1)


def rope_cos_sin(seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))  # [hd/2]
    angles = torch.arange(seq_len).float()[:, None] * inv_freq[None, :]          # [T, hd/2]
    angles = torch.cat([angles, angles], dim=-1)                                  # [T, hd]
    return angles.cos(), angles.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + rotate_half(x) * sin


class MultiHeadAttention(Day4MHA):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int | None = None, qk_norm: bool = True,
                 rope: bool = True, rope_base: float = 10000.0):
        super().__init__(d_model, n_heads, n_kv_heads, qk_norm)
        self.rope, self.rope_base = rope, rope_base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = split_heads(self.q_norm(self.q_proj(x)), self.n_heads)
        k = split_heads(self.k_norm(self.k_proj(x)), self.n_kv_heads)
        v = split_heads(self.v_proj(x), self.n_kv_heads)
        if self.rope:
            cos, sin = rope_cos_sin(x.shape[1], self.head_dim, self.rope_base)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        n_rep = self.n_heads // self.n_kv_heads
        out, _ = attention(q, repeat_kv(k, n_rep), repeat_kv(v, n_rep))
        return self.o_proj(merge_heads(out))


class Block(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, n_heads: int, n_kv_heads: int | None = None,
                 qk_norm: bool = True, rope: bool = True, rope_base: float = 10000.0):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, n_kv_heads, qk_norm, rope, rope_base)
        self.mlp_norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class MinimalLM(Day4LM):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 1, n_heads: int = 8,
                 n_kv_heads: int | None = None, qk_norm: bool = True, rope: bool = True,
                 rope_base: float = 10000.0, hidden_dim: int | None = None, tie_weights: bool = True):
        super().__init__(vocab_size, d_model, n_layers=0, n_heads=n_heads, n_kv_heads=n_kv_heads,
                         qk_norm=qk_norm, hidden_dim=hidden_dim, tie_weights=tie_weights)
        hidden_dim = hidden_dim or swiglu_hidden_dim(d_model)
        self.blocks = nn.ModuleList([Block(d_model, hidden_dim, n_heads, n_kv_heads, qk_norm, rope, rope_base)
                                     for _ in range(n_layers)])
