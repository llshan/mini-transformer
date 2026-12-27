"""加餐：混合专家（MoE）。路由器挑专家；按专家分组计算；负载均衡 loss；带辅助 loss 的一步训练。

规则：前几天禁用的照旧：现成的 softmax、nn.Linear、F.cross_entropy、clip_grad_norm_ 等，也不能用现成的 MoE 实现。
torch.topk、torch.where、index_add_、torch.bincount 可以用。
把 4 个 TODO 填完（记得删掉 raise）。
验收：pytest -v test_moe.py，然后 python train_moe.py
"""
import torch
import torch.nn as nn

# Day 1–6 的部件直接用参考答案，保证今天的结果不受前几天代码的影响。
from solutions.day1_solution import CharTokenizer, ManualEmbedding, stable_softmax  # noqa: F401
from solutions.day2_solution import ManualLinear, RMSNorm, SwiGLU, swiglu_hidden_dim  # noqa: F401
from solutions.day6_solution import cross_entropy, lr_at, clip_grad_norm  # noqa: F401
from solutions.day6_solution import Block as Day6Block
from solutions.day6_solution import MinimalLM as Day6LM


class Router(nn.Module):
    """路由器：给每个字的 E 个专家各打一个分，挑出分最高的 top_k 个。__init__ 是现成的。"""

    def __init__(self, d_model: int, n_experts: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.proj = ManualLinear(d_model, n_experts)   # W_r：[E, D]，一行管一个专家

    def forward(self, x: torch.Tensor):
        """x: [N, D]（N 个字）。返回 (weights [N, k], idx [N, k], probs [N, E])。

        例子（白板 1.2 节）："T" 的打分是 [0.5, 2.5, 0, 2]，probs = [0.074, 0.548, 0.045, 0.333]。
        top_k = 1：idx = [1]，weights = [0.548]；top_k = 2：idx = [1, 3]，weights = [0.548, 0.333]。
        """
        # TODO 1: 三步（白板 1.2 节）：
        # 1) logits = self.proj(x)：[N, E]
        # 2) probs = stable_softmax(logits)：每一行加起来是 1
        # 3) weights, idx = probs.topk(self.top_k, dim=-1)：每一行挑最大的 k 个，weights 是它们的概率（不再归一化）
        raise NotImplementedError


class MoE(nn.Module):
    """混合专家层：一个路由器 + n_experts 个 SwiGLU。每个字只送给 top_k 个专家，输出按权重加起来。__init__ 是现成的。"""

    def __init__(self, d_model: int, hidden_dim: int, n_experts: int = 4, top_k: int = 1):
        super().__init__()
        self.router = Router(d_model, n_experts, top_k)
        self.experts = nn.ModuleList([SwiGLU(d_model, hidden_dim) for _ in range(n_experts)])
        self.probs = self.idx = None         # 最近一次前向的路由结果：算负载均衡 loss、看分工都用它

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, T, D]"""
        # TODO 2: 按专家分组算（白板 1.3 节）：
        # 1) 摊平：shape = x.shape；x = x.reshape(-1, shape[-1])，变成 [N, D]
        # 2) weights, idx, probs = self.router(x)
        # 3) out = torch.zeros_like(x)
        # 4) 对每个专家 e：
        #      rows, slot = torch.where(idx == e)   # 哪些字挑中了 e（rows），e 是它的第几个选择（slot）
        #      out.index_add_(0, rows, weights[rows, slot, None] * expert(x[rows]))   # 只算这些字，乘上权重，加回原来的行
        # 5) self.probs, self.idx = probs, idx：存下来，算负载均衡 loss 要用
        # 6) return out.reshape(shape)
        raise NotImplementedError


def load_balance_loss(probs: torch.Tensor, idx: torch.Tensor, n_experts: int) -> torch.Tensor:
    """负载均衡 loss：E × Σ_e f_e × P_e。分得完全平均时是 1，全挤到一个专家时是 E。

    probs: [N, E]，路由器给每个字的概率；idx: [N, k]，每个字挑中的专家。
    f_e：所有被挑中的名额（N × k 个）里，专家 e 占几成；P_e：probs 第 e 列的平均。
    例子（白板 1.4 节）："To be" 5 个字，f = [0.4, 0.4, 0.2, 0]，P = [0.338, 0.310, 0.209, 0.144]，loss = 1.203。
    """
    # TODO 3: 三行（白板 1.4 节）：
    # 1) f = torch.bincount(idx.reshape(-1), minlength=n_experts).float() / idx.numel()：数一数，没有梯度
    # 2) P = probs.mean(dim=0)：[E]，有梯度
    # 3) return n_experts * (f * P).sum()
    raise NotImplementedError


class Block(Day6Block):
    """Day 6 的 Block，MLP 换成 MoE。forward 直接继承。（现成的）"""

    def __init__(self, d_model: int, hidden_dim: int, n_heads: int, n_kv_heads: int | None = None,
                 n_experts: int = 4, top_k: int = 1, norm_pos: str = "pre"):
        super().__init__(d_model, hidden_dim, n_heads, n_kv_heads, norm_pos=norm_pos)
        self.mlp = MoE(d_model, hidden_dim, n_experts, top_k)


class MinimalLM(Day6LM):
    """Day 6 的模型，每一层的 Block 换成上面的 Block。多一个 aux_loss()：各层的负载均衡 loss 加起来。（现成的）"""

    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 1, n_heads: int = 8,
                 n_kv_heads: int | None = None, n_experts: int = 4, top_k: int = 1,
                 hidden_dim: int | None = None, norm_pos: str = "pre"):
        super().__init__(vocab_size, d_model, n_layers=0, n_heads=n_heads, n_kv_heads=n_kv_heads,
                         hidden_dim=hidden_dim, norm_pos=norm_pos)
        hidden_dim = hidden_dim or swiglu_hidden_dim(d_model)
        self.blocks = nn.ModuleList([Block(d_model, hidden_dim, n_heads, n_kv_heads, n_experts, top_k, norm_pos)
                                     for _ in range(n_layers)])

    def aux_loss(self) -> torch.Tensor:
        """各层的负载均衡 loss 加起来。用的是最近一次前向存下的 probs、idx，所以要在前向之后调用。"""
        return sum(load_balance_loss(blk.mlp.probs, blk.mlp.idx, len(blk.mlp.experts)) for blk in self.blocks)


def train_step(model, opt, x, y, lr: float, aux_coef: float = 0.01, max_norm: float = 1.0):
    """训练一步，和 Day 6 一样，只是 loss 多加一项 aux_coef × 负载均衡 loss。
    返回 (交叉熵, 各层负载均衡 loss 之和, 裁剪前的梯度长度)，都是普通的数。"""
    # TODO 4: 在 Day 6 的 train_step 上改两行：
    # 1) for group in opt.param_groups: group["lr"] = lr
    # 2) ce = cross_entropy(model(x), y)；aux = model.aux_loss()（必须在前向之后取）
    # 3) loss = ce + aux_coef * aux
    # 4) opt.zero_grad(set_to_none=True)；loss.backward()
    # 5) gnorm = clip_grad_norm(model.parameters(), max_norm)；opt.step()
    # 6) return ce.item(), aux.item(), gnorm.item()
    raise NotImplementedError
