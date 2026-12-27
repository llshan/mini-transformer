"""加餐：优化器与学习率。带动量的梯度下降、AdamW、Muon 的正交化、WSD 学习率表。

规则：优化器自己写，不能用 torch.optim 里现成的 SGD、Adam、AdamW、Muon 和 lr_scheduler；
正交化用 Newton–Schulz 迭代，不能用 SVD、QR。可以继承 torch.optim.Optimizer（它只管参数分组和 zero_grad）。
把 4 个 TODO 填完（记得删掉 raise）。
验收：pytest -v test_optim.py，然后 python train_optim.py
"""
import math

import torch

# Day 1–6 的部件直接用参考答案，保证今天的结果不受前几天代码的影响。
from solutions.day1_solution import CharTokenizer  # noqa: F401
from solutions.day6_solution import MinimalLM, cross_entropy, lr_at, clip_grad_norm  # noqa: F401


class SGDMomentum(torch.optim.Optimizer):
    """带动量的梯度下降：m ← μ·m + g；w ← w − lr·m。μ = 0 就是最普通的梯度下降。__init__ 是现成的。"""

    def __init__(self, params, lr: float = 0.1, momentum: float = 0.9):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        """例子（白板 1.2 节）：lr = 0.1，μ = 0.9，梯度一直是 1：m = 1、1.9、2.71，w = −0.1、−0.29、−0.561。"""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]          # 每个参数自己的小本子，下一步还在
                if "m" not in state:
                    state["m"] = torch.zeros_like(p)
                m = state["m"]
                # TODO 1: 两行，都要原地改（带下划线的 mul_、add_），self.state 里的 m 才会跟着变：
                # 1) m ← μ·m + g          μ 是 group["momentum"]，g 是 p.grad
                # 2) w ← w − lr·m         lr 是 group["lr"]；p.add_(m, alpha=-lr)
                raise NotImplementedError


class AdamW(torch.optim.Optimizer):
    """m：梯度的平均（动量）；v：梯度平方的平均。每个参数的步长 = lr × m̂ / (√v̂ + eps)。
    权重衰减和梯度分开：每一步先把参数缩小一点，w ← w × (1 − lr × weight_decay)。__init__ 是现成的。"""

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        """例子（白板 1.3 节）：lr = 0.01，第一步梯度 [0.5, −0.001, 20]，参数变成 [−0.01, +0.01, −0.01]：
        梯度差了 2 万倍，每个参数却都正好走 lr。"""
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
                # TODO 2: 五步（白板 1.3 节），m、v、p 都要原地改：
                # 1) 权重衰减：w ← w × (1 − lr × wd)                    p.mul_(...)
                # 2) m ← β1·m + (1 − β1)·g                               m.mul_(b1).add_(g, alpha=1 - b1)
                # 3) v ← β2·v + (1 − β2)·g²
                # 4) 偏差修正：m̂ = m / (1 − β1^t)，v̂ = v / (1 − β2^t)   （新张量，不用存）
                # 5) w ← w − lr × m̂ / (√v̂ + eps)
                raise NotImplementedError


NS_COEF = (3.4445, -4.7750, 2.0315)


def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """把矩阵 G 的奇异值都推到 1 附近，方向不变：近似 U·Vᵀ（G = U·S·Vᵀ）。只用矩阵乘法，不做 SVD。

    例子（白板 1.4 节）：G = diag(3, 0.1)，除以长度以后是 diag(0.9994, 0.0333)，
    迭代 5 轮变成 diag(0.697, 1.129)：原来差 30 倍，现在差不多大。
    """
    a, b, c = NS_COEF
    # TODO 3: 三步：
    # 1) X = G / G.norm().clamp(min=eps)：先缩到长度 1，奇异值都不超过 1，迭代才收得住
    # 2) 如果 G 是"高"的（行比列多），先转置成"宽"的：A = X·Xᵀ 就小一些，算得快；最后再转回来
    # 3) 迭代 steps 轮：A = X·Xᵀ；X ← a·X + (b·A + c·A·A)·X
    #    每个奇异值 s 都变成 a·s + b·s³ + c·s⁵：小的放大约 3.4 倍，大的压回 1 附近
    raise NotImplementedError


class Muon(torch.optim.Optimizer):
    """只管二维的矩阵参数。动量（和 SGDMomentum 一样）→ 正交化 → 按形状放大一点 → 更新。整个类是现成的。"""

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
    """WSD：预热（和 Day 6 一样）→ 平台（一直是 max_lr）→ 最后 decay_steps 步线性降到 min_lr。

    例子（白板 1.5 节）：max_lr = 3e-3，warmup = 100，total = 1000，decay_steps = 200，min_lr = 3e-4：
    第 50 步 1.53e-3，第 500 步 3e-3，第 800 步 3e-3，第 900 步 1.65e-3，第 999 步 3.135e-4，第 1000 步以后 3e-4。
    """
    # TODO 4: 四段：
    # 1) step < warmup：max_lr × (step + 1) / warmup（和 Day 6 的 lr_at 一样）
    # 2) step >= total：min_lr
    # 3) 开始降之前（step < total − decay_steps）：max_lr
    # 4) 最后 decay_steps 步：从 max_lr 线性降到 min_lr，走了几成就降几成
    raise NotImplementedError


def train_step(model, opts, x, y, lr_scale: float, max_norm: float = 1.0) -> tuple[float, float]:
    """和 Day 6 的一样，只是可以有好几个优化器（Muon + AdamW）。每组参数第一次进来时记下自己的最大学习率，
    以后每一步的学习率 = 最大学习率 × lr_scale（学习率表给的比例，0 到 1）。整个函数是现成的。"""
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
