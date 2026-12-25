"""Day 6：组装与训练。手写交叉熵；Block 的三种归一化放法；学习率预热和衰减；梯度裁剪和一步完整的训练。

规则：禁用 F.cross_entropy / nn.CrossEntropyLoss / F.log_softmax / torch.logsumexp / F.nll_loss、
torch.nn.utils.clip_grad_norm_、torch.optim.lr_scheduler，以及前几天禁用的 F.scaled_dot_product_attention、
现成的 softmax、nn.Linear。优化器用现成的 torch.optim.AdamW。
把 4 个 TODO 填完（记得删掉 raise）。
验收：pytest -v test_day6.py，然后 python train_day6.py
"""
import math

import torch
import torch.nn as nn

# Day 1–5 的部件直接用参考答案，保证今天的结果不受前几天代码的影响。
from solutions.day1_solution import CharTokenizer, ManualEmbedding, stable_softmax  # noqa: F401
from solutions.day2_solution import ManualLinear, RMSNorm, SwiGLU, swiglu_hidden_dim  # noqa: F401
from solutions.day3_solution import attention, causal_mask  # noqa: F401
from solutions.day4_solution import split_heads, merge_heads, repeat_kv  # noqa: F401
from solutions.day5_solution import rotate_half, rope_cos_sin, apply_rope  # noqa: F401
from solutions.day5_solution import MultiHeadAttention as Day5MHA
from solutions.day5_solution import MinimalLM as Day5LM


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """logits: [..., V]，targets: [...]（每个位置正确答案的编号）。返回所有位置 −ln p(正确答案) 的平均，一个数。

    例子：logits = [2, 1, 0]，正确答案是第 0 个：p = softmax = [0.665, 0.245, 0.090]，loss = −ln 0.665 = 0.408。
    """
    # TODO 1: 四步（白板 1.1 节）：
    # 1) 摊平：logits.reshape(-1, V)、targets.reshape(-1)，变成 N 行，N = B × T
    # 2) m = 每一行的最大值（keepdim=True）
    # 3) lse = m + ln Σ exp(logits − m)：就是 ln Σ exp(logits)，先减掉最大值，exp 才不会溢出
    # 4) picked = 每一行正确答案那一格：logits[torch.arange(N), targets]
    #    loss = (lse − picked) 的平均。注意 m 是 [N, 1]，lse 要是 [N]
    raise NotImplementedError


class MultiHeadAttention(Day5MHA):
    """Day 5 的多头注意力。只多一处：cos、sin 表搬到 x 所在的设备上，模型才能放到 GPU、MPS 上训练。（现成的）"""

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
    """一层 Transformer：注意力 + MLP，各带一个 RMSNorm。norm_pos 决定 RMSNorm 放在哪儿。__init__ 是现成的。"""

    def __init__(self, d_model: int, hidden_dim: int, n_heads: int, n_kv_heads: int | None = None,
                 qk_norm: bool = True, rope: bool = True, rope_base: float = 10000.0, norm_pos: str = "pre"):
        super().__init__()
        assert norm_pos in ("pre", "post", "olmo2")
        self.norm_pos = norm_pos
        self.attn_norm = RMSNorm(d_model)  # 注意力那一半用的 RMSNorm
        self.attn = MultiHeadAttention(d_model, n_heads, n_kv_heads, qk_norm, rope, rope_base)
        self.mlp_norm = RMSNorm(d_model)   # MLP 那一半用的 RMSNorm
        self.mlp = SwiGLU(d_model, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, T, D]"""
        # TODO 2: 三种放法（白板 1.2 节）。F 是 attn 或 mlp，两半的写法一样：
        #   "pre"   ：x = x + F(Norm(x))     GPT-2、Llama，Day 2–5 一直这样写
        #   "post"  ：x = Norm(x + F(x))     2017 年的原版 Transformer、BERT
        #   "olmo2" ：x = x + Norm(F(x))     OLMo 2
        # 注意力那一半用 self.attn_norm，MLP 那一半用 self.mlp_norm
        raise NotImplementedError


class MinimalLM(Day5LM):
    """Day 5 的模型，blocks 换成今天的 Block，可以叠任意多层。forward、generate 都直接继承。（现成的）"""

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
            self.norm_f = nn.Identity()  # Post-Norm 每一层的出口已经归一化过了，出口前不用再补一次


def lr_at(step: int, max_lr: float, warmup: int, total: int, min_lr: float = 0.0) -> float:
    """第 step 步（从 0 数）的学习率：前 warmup 步从小线性升到 max_lr，之后沿余弦曲线降到 min_lr，total 步以后一直是 min_lr。

    例子：max_lr = 1e-3，warmup = 100，total = 1000，min_lr = 1e-4：
      第 0 步 1e-5，第 49 步 5e-4，第 99 步 1e-3，第 550 步 5.5e-4（正好一半），第 1000 步 1e-4。
    """
    # TODO 3: 三段（白板 1.3 节）：
    # 1) step < warmup：max_lr × (step + 1) / warmup。加 1 是为了第 0 步不是 0
    # 2) step >= total：min_lr
    # 3) 中间：progress = (step − warmup) / (total − warmup)，从 0 走到 1
    #    min_lr + 0.5 × (max_lr − min_lr) × (1 + cos(π × progress))
    raise NotImplementedError


def clip_grad_norm(params, max_norm: float) -> torch.Tensor:
    """把所有参数的梯度看成一个长向量。它的长度超过 max_norm，就整体缩小到 max_norm；方向不变。返回缩小之前的长度。

    例子：两个参数的梯度是 [3, 4] 和 [12]，长度 √(9 + 16 + 144) = 13。max_norm = 1：都乘 1/13，变成 [0.23, 0.31] 和 [0.92]。
    """
    # TODO 4（上）: 三步（白板 1.4 节）：
    # 1) grads = [p.grad for p in params if p.grad is not None]
    # 2) total = √(所有梯度每个数的平方加起来)
    # 3) coef = max_norm / (total + 1e-6)，最大只取 1（torch.clamp(..., max=1.0)），不够长的不放大
    #    每个梯度原地乘 coef：g.mul_(coef)。返回 total
    raise NotImplementedError


def train_step(model, opt, x, y, lr: float, max_norm: float = 1.0) -> tuple[float, float]:
    """训练一步：设学习率 -> 前向算 loss -> 清空旧梯度 -> 反向 -> 裁剪梯度 -> 更新。返回 (loss, 裁剪前的梯度长度)，都是普通的数。"""
    # TODO 4（下）: 六行：
    # 1) for group in opt.param_groups: group["lr"] = lr
    # 2) loss = cross_entropy(model(x), y)
    # 3) opt.zero_grad(set_to_none=True)；loss.backward()
    # 4) gnorm = clip_grad_norm(model.parameters(), max_norm)
    # 5) opt.step()
    # 6) return loss.item(), gnorm.item()
    raise NotImplementedError
