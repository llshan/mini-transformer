"""Day 3：因果自注意力（单头）。每个位置终于能看到前文了。

规则：禁用 F.scaled_dot_product_attention / nn.MultiheadAttention、torch.softmax / F.softmax / x.softmax、
nn.Linear / F.linear。softmax 用 Day 1 写的 stable_softmax，线性层用 Day 2 写的 ManualLinear。
只用 @、transpose、masked_fill、torch.tril、math.sqrt 这些基础操作，把 4 个 TODO 填完（记得删掉 raise）。
验收：pytest -v test_day3.py，然后 python train_day3.py
"""
import math

import torch
import torch.nn as nn

# Day 1、Day 2 的部件直接用参考答案，保证今天的结果不受前两天代码的影响。
from solutions.day1_solution import CharTokenizer, ManualEmbedding, stable_softmax  # noqa: F401
from solutions.day2_solution import ManualLinear, RMSNorm, SwiGLU, swiglu_hidden_dim  # noqa: F401
from solutions.day2_solution import MinimalLM as Day2LM


def causal_mask(T: int) -> torch.Tensor:
    """因果 mask：[T, T] 的 bool 矩阵。第 i 行第 j 列为 True，表示第 i 位可以看第 j 位。

    T = 3 时：
        [[True,  False, False],
         [True,  True,  False],
         [True,  True,  True ]]
    """
    # TODO 1: 一行。torch.ones(T, T, dtype=torch.bool) 再用 torch.tril 取下三角（含对角线）
    raise NotImplementedError


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True):
    """缩放点积注意力。

    q, k: [..., T, d]    v: [..., T, d_v]
    返回 (out, weights)：out [..., T, d_v]，weights [..., T, T]（第 i 行是第 i 位分给各位置的权重）
    causal=False 时不加 mask（只在训练脚本的"偷看答案"实验里用）。
    """
    # TODO 2:
    # 1) 打分：scores = q @ k 的转置 / √d，d 是 q 的最后一维。
    #    转置用 k.transpose(-2, -1)：只交换最后两维。k.T 会把 batch 那一维也翻过来
    # 2) causal 为 True 时：mask 为 False 的地方填 -inf。用 scores.masked_fill(~mask, float("-inf"))
    #    mask 要放到和 scores 同一个设备上：causal_mask(T).to(q.device)
    # 3) weights = stable_softmax(scores)：Day 1 写的，沿最后一维。exp(-inf) = 0，被挡住的位置权重正好是 0
    # 4) out = weights @ v，返回 (out, weights)
    raise NotImplementedError


class CausalSelfAttention(nn.Module):
    """单头的因果自注意力：每个位置用 q 去找前面位置的 k，按匹配程度取走它们的 v。"""

    def __init__(self, d_model: int):
        super().__init__()
        # TODO 3: 用 ManualLinear 建 4 个 D -> D 的线性层（名字和 Hugging Face 一致）：
        #   self.q_proj：我在找什么      self.k_proj：我是什么
        #   self.v_proj：我能提供什么    self.o_proj：把取回来的东西整理一下，再加回残差流
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, T, D]"""
        # TODO 3:
        # 1) 用三个投影分别算出 q、k、v，形状都是 [B, T, D]
        # 2) out, _ = attention(q, k, v)：weights 这里用不上
        # 3) 返回 self.o_proj(out)
        raise NotImplementedError


class Block(nn.Module):
    """完整的 Transformer block：先注意力（位置之间交流），再 MLP（各自消化），各自加回残差流。"""

    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model)
        self.mlp_norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, T, D]"""
        # TODO 4: 两行，都是 Day 2 学的 Pre-Norm 残差：
        # 1) x 加上 注意力(attn_norm(x))
        # 2) 再加上 MLP(mlp_norm(x))：这里的 x 是第 1 步加完以后的，MLP 要读到注意力搬来的信息
        raise NotImplementedError


class MinimalLM(Day2LM):
    """Day 2 的模型，blocks 换成今天的 Block。forward、generate 都直接继承，不用改。（现成的）"""

    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 1,
                 hidden_dim: int | None = None, tie_weights: bool = True):
        super().__init__(vocab_size, d_model, n_layers=0, hidden_dim=hidden_dim, tie_weights=tie_weights)
        hidden_dim = hidden_dim or swiglu_hidden_dim(d_model)
        self.blocks = nn.ModuleList([Block(d_model, hidden_dim) for _ in range(n_layers)])
