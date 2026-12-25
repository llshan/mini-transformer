"""Day 6 参考答案。先自己写，写完或卡住再看。"""
import math

import torch
import torch.nn as nn

from solutions.day1_solution import CharTokenizer, ManualEmbedding, stable_softmax  # noqa: F401
from solutions.day2_solution import ManualLinear, RMSNorm, SwiGLU, swiglu_hidden_dim  # noqa: F401
from solutions.day3_solution import attention, causal_mask  # noqa: F401
from solutions.day4_solution import split_heads, merge_heads, repeat_kv  # noqa: F401
from solutions.day5_solution import rotate_half, rope_cos_sin, apply_rope  # noqa: F401
from solutions.day5_solution import MultiHeadAttention as Day5MHA
from solutions.day5_solution import MinimalLM as Day5LM


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = logits.reshape(-1, logits.shape[-1])
    targets = targets.reshape(-1)
    m = logits.max(dim=-1, keepdim=True).values
    lse = m.squeeze(-1) + torch.log(torch.exp(logits - m).sum(dim=-1))
    picked = logits[torch.arange(len(targets), device=logits.device), targets]
    return (lse - picked).mean()


class MultiHeadAttention(Day5MHA):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = split_heads(self.q_norm(self.q_proj(x)), self.n_heads)
        k = split_heads(self.k_norm(self.k_proj(x)), self.n_kv_heads)
        v = split_heads(self.v_proj(x), self.n_kv_heads)
        if self.rope:
            cos, sin = rope_cos_sin(x.shape[1], self.head_dim, self.rope_base)
            cos, sin = cos.to(x.device), sin.to(x.device)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        n_rep = self.n_heads // self.n_kv_heads
        out, _ = attention(q, repeat_kv(k, n_rep), repeat_kv(v, n_rep))
        return self.o_proj(merge_heads(out))


class Block(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, n_heads: int, n_kv_heads: int | None = None,
                 qk_norm: bool = True, rope: bool = True, rope_base: float = 10000.0, norm_pos: str = "pre"):
        super().__init__()
        assert norm_pos in ("pre", "post", "olmo2")
        self.norm_pos = norm_pos
        self.attn_norm = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, n_kv_heads, qk_norm, rope, rope_base)
        self.mlp_norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm_pos == "pre":
            x = x + self.attn(self.attn_norm(x))
            return x + self.mlp(self.mlp_norm(x))
        if self.norm_pos == "post":
            x = self.attn_norm(x + self.attn(x))
            return self.mlp_norm(x + self.mlp(x))
        x = x + self.attn_norm(self.attn(x))
        return x + self.mlp_norm(self.mlp(x))


class MinimalLM(Day5LM):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 1, n_heads: int = 8,
                 n_kv_heads: int | None = None, qk_norm: bool = True, rope: bool = True,
                 rope_base: float = 10000.0, hidden_dim: int | None = None, tie_weights: bool = True,
                 norm_pos: str = "pre"):
        super().__init__(vocab_size, d_model, n_layers=0, n_heads=n_heads, n_kv_heads=n_kv_heads,
                         qk_norm=qk_norm, rope=rope, rope_base=rope_base, hidden_dim=hidden_dim,
                         tie_weights=tie_weights)
        hidden_dim = hidden_dim or swiglu_hidden_dim(d_model)
        self.blocks = nn.ModuleList([Block(d_model, hidden_dim, n_heads, n_kv_heads, qk_norm, rope, rope_base, norm_pos)
                                     for _ in range(n_layers)])
        if norm_pos == "post":
            self.norm_f = nn.Identity()  # 每一层的出口已经归一化过了


def lr_at(step: int, max_lr: float, warmup: int, total: int, min_lr: float = 0.0) -> float:
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    progress = (step - warmup) / (total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def clip_grad_norm(params, max_norm: float) -> torch.Tensor:
    grads = [p.grad for p in params if p.grad is not None]
    total = torch.sqrt(sum((g * g).sum() for g in grads))
    coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
    for g in grads:
        g.mul_(coef)
    return total


def train_step(model, opt, x, y, lr: float, max_norm: float = 1.0) -> tuple[float, float]:
    for group in opt.param_groups:
        group["lr"] = lr
    loss = cross_entropy(model(x), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = clip_grad_norm(model.parameters(), max_norm)
    opt.step()
    return loss.item(), gnorm.item()
