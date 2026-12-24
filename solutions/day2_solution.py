"""Day 2 参考答案。先自己写，写完或卡住再看。"""
import torch
import torch.nn as nn

from solutions.day1_solution import CharTokenizer, ManualEmbedding, stable_softmax  # noqa: F401
from solutions.day1_solution import MinimalLM as Day1LM


def swiglu_hidden_dim(d_model: int, multiple_of: int = 16) -> int:
    hidden = int(8 * d_model / 3)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


class ManualLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 * self.weight).to(x.dtype)


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = ManualLinear(d_model, hidden_dim)
        self.up_proj = ManualLinear(d_model, hidden_dim)
        self.down_proj = ManualLinear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))


class MLPBlock(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.norm(x))


class MinimalLM(Day1LM):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 1,
                 hidden_dim: int | None = None, tie_weights: bool = True):
        super().__init__(vocab_size, d_model, tie_weights)
        hidden_dim = hidden_dim or swiglu_hidden_dim(d_model)
        self.blocks = nn.ModuleList([MLPBlock(d_model, hidden_dim) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.embed(idx)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm_f(x)
        w = self.embed.weight if self.tie_weights else self.lm_head_weight
        return x @ w.T
