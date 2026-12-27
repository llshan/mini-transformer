"""加餐 MoE 参考答案。先自己写，写完或卡住再看。"""
import torch
import torch.nn as nn

from solutions.day1_solution import CharTokenizer, ManualEmbedding, stable_softmax  # noqa: F401
from solutions.day2_solution import ManualLinear, RMSNorm, SwiGLU, swiglu_hidden_dim  # noqa: F401
from solutions.day6_solution import cross_entropy, lr_at, clip_grad_norm  # noqa: F401
from solutions.day6_solution import Block as Day6Block
from solutions.day6_solution import MinimalLM as Day6LM


class Router(nn.Module):
    def __init__(self, d_model: int, n_experts: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.proj = ManualLinear(d_model, n_experts)

    def forward(self, x: torch.Tensor):
        probs = stable_softmax(self.proj(x))
        weights, idx = probs.topk(self.top_k, dim=-1)
        return weights, idx, probs


class MoE(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, n_experts: int = 4, top_k: int = 1):
        super().__init__()
        self.router = Router(d_model, n_experts, top_k)
        self.experts = nn.ModuleList([SwiGLU(d_model, hidden_dim) for _ in range(n_experts)])
        self.probs = self.idx = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        weights, idx, probs = self.router(x)
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            rows, slot = torch.where(idx == e)
            out.index_add_(0, rows, weights[rows, slot, None] * expert(x[rows]))
        self.probs, self.idx = probs, idx
        return out.reshape(shape)


def load_balance_loss(probs: torch.Tensor, idx: torch.Tensor, n_experts: int) -> torch.Tensor:
    f = torch.bincount(idx.reshape(-1), minlength=n_experts).float() / idx.numel()
    P = probs.mean(dim=0)
    return n_experts * (f * P).sum()


class Block(Day6Block):
    def __init__(self, d_model: int, hidden_dim: int, n_heads: int, n_kv_heads: int | None = None,
                 n_experts: int = 4, top_k: int = 1, norm_pos: str = "pre"):
        super().__init__(d_model, hidden_dim, n_heads, n_kv_heads, norm_pos=norm_pos)
        self.mlp = MoE(d_model, hidden_dim, n_experts, top_k)


class MinimalLM(Day6LM):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 1, n_heads: int = 8,
                 n_kv_heads: int | None = None, n_experts: int = 4, top_k: int = 1,
                 hidden_dim: int | None = None, norm_pos: str = "pre"):
        super().__init__(vocab_size, d_model, n_layers=0, n_heads=n_heads, n_kv_heads=n_kv_heads,
                         hidden_dim=hidden_dim, norm_pos=norm_pos)
        hidden_dim = hidden_dim or swiglu_hidden_dim(d_model)
        self.blocks = nn.ModuleList([Block(d_model, hidden_dim, n_heads, n_kv_heads, n_experts, top_k, norm_pos)
                                     for _ in range(n_layers)])

    def aux_loss(self) -> torch.Tensor:
        return sum(load_balance_loss(blk.mlp.probs, blk.mlp.idx, len(blk.mlp.experts)) for blk in self.blocks)


def train_step(model, opt, x, y, lr: float, aux_coef: float = 0.01, max_norm: float = 1.0):
    for group in opt.param_groups:
        group["lr"] = lr
    ce = cross_entropy(model(x), y)
    aux = model.aux_loss()
    loss = ce + aux_coef * aux
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = clip_grad_norm(model.parameters(), max_norm)
    opt.step()
    return ce.item(), aux.item(), gnorm.item()
