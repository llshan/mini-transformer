"""加餐：优化器与学习率 参考答案。先自己写，写完或卡住再看。"""
import math

import torch

from solutions.day1_solution import CharTokenizer  # noqa: F401
from solutions.day6_solution import MinimalLM, cross_entropy, lr_at, clip_grad_norm  # noqa: F401


class SGDMomentum(torch.optim.Optimizer):
    """带动量的梯度下降：m ← μ·m + g；w ← w − lr·m。μ = 0 就是最普通的梯度下降。"""

    def __init__(self, params, lr: float = 0.1, momentum: float = 0.9):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "m" not in state:
                    state["m"] = torch.zeros_like(p)
                m = state["m"]
                m.mul_(group["momentum"]).add_(p.grad)
                p.add_(m, alpha=-group["lr"])


class AdamW(torch.optim.Optimizer):
    """m：梯度的平均（动量）；v：梯度平方的平均。每个参数的步长 = lr × m̂ / (√v̂ + eps)。
    权重衰减和梯度分开：每一步先把参数缩小一点，w ← w × (1 − lr × weight_decay)。"""

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["t"], state["m"], state["v"] = 0, torch.zeros_like(p), torch.zeros_like(p)
                state["t"] += 1
                t, m, v, g = state["t"], state["m"], state["v"], p.grad
                p.mul_(1 - lr * wd)
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).add_(g * g, alpha=1 - b2)
                m_hat = m / (1 - b1 ** t)
                v_hat = v / (1 - b2 ** t)
                p.sub_(lr * m_hat / (v_hat.sqrt() + eps))


NS_COEF = (3.4445, -4.7750, 2.0315)


def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """把矩阵 G 的奇异值都推到 1 附近，方向不变：近似 U·Vᵀ（G = U·S·Vᵀ）。只用矩阵乘法，不做 SVD。"""
    a, b, c = NS_COEF
    X = G / G.norm().clamp(min=eps)
    tall = G.shape[0] > G.shape[1]
    if tall:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tall else X


class Muon(torch.optim.Optimizer):
    """只管二维的矩阵参数。动量（和 SGDMomentum 一样）→ 正交化 → 按形状放大一点 → 更新。"""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, weight_decay: float = 0.0,
                 nesterov: bool = True):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mu, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "m" not in state:
                    state["m"] = torch.zeros_like(p)
                m = state["m"]
                m.mul_(mu).add_(p.grad)
                u = p.grad + mu * m if group["nesterov"] else m   # Nesterov：再往前看一步
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                p.mul_(1 - lr * wd)
                p.add_(newton_schulz(u), alpha=-lr * scale)


def split_params(model):
    """Muon 管 Block 里的矩阵（q、k、v、o、gate、up、down）；AdamW 管 embedding（也当 LM head）和 RMSNorm 的 g。"""
    muon, rest = [], []
    for name, p in model.named_parameters():
        (muon if p.ndim == 2 and name.startswith("blocks.") else rest).append(p)
    return muon, rest


def wsd_lr(step: int, max_lr: float, warmup: int, total: int, decay_steps: int, min_lr: float = 0.0) -> float:
    """WSD：预热（和 Day 6 一样）→ 平台（一直是 max_lr）→ 最后 decay_steps 步线性降到 min_lr。"""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    start = total - decay_steps
    if step < start:
        return max_lr
    return max_lr + (min_lr - max_lr) * (step - start) / decay_steps


def train_step(model, opts, x, y, lr_scale: float, max_norm: float = 1.0) -> tuple[float, float]:
    """和 Day 6 的一样，只是可以有好几个优化器（Muon + AdamW）。每组参数第一次进来时记下自己的最大学习率，
    以后每一步的学习率 = 最大学习率 × lr_scale（学习率表给的比例，0 到 1）。"""
    for opt in opts:
        for group in opt.param_groups:
            group.setdefault("max_lr", group["lr"])
            group["lr"] = group["max_lr"] * lr_scale
    loss = cross_entropy(model(x), y)
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = clip_grad_norm(model.parameters(), max_norm)
    for opt in opts:
        opt.step()
    return loss.item(), gnorm.item()
