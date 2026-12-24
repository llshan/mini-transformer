"""Day 2：残差流与逐位置的 MLP。RMSNorm → SwiGLU → 残差相加，插进 Day 1 的 blocks。

规则：禁用 nn.Linear / F.linear、nn.RMSNorm / F.rms_norm / nn.LayerNorm、F.silu / nn.SiLU，
只用 nn.Parameter、@、pow、mean、rsqrt、sigmoid 这些基础操作，把 4 个 TODO 填完（记得删掉 raise）。
验收：pytest -v test_day2.py，然后 python train_day2.py
"""
import torch
import torch.nn as nn

# Day 1 的部件直接用参考答案，保证今天的结果不受 Day 1 代码的影响。
# 想用自己写的，把 solutions.day1_solution 换成 day1_skeleton（前提是 day1 的测试全部通过）。
from solutions.day1_solution import CharTokenizer, ManualEmbedding, stable_softmax  # noqa: F401
from solutions.day1_solution import MinimalLM as Day1LM


def swiglu_hidden_dim(d_model: int, multiple_of: int = 16) -> int:
    """SwiGLU 的中间层宽度：8/3 × d_model，再向上取到 multiple_of 的倍数。d_model=64 时是 176。（现成的，不用写）"""
    hidden = int(8 * d_model / 3)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


class ManualLinear(nn.Module):
    """手写无偏置的线性层（禁用 nn.Linear）。Llama、OLMo 2 里的线性层都不带偏置。"""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        # TODO 1: 创建形状为 (out_features, in_features) 的可学习参数 self.weight
        # 和 Day 1 一样：标准正态分布乘 0.02，再包进 nn.Parameter
        # 形状写成 [out, in]，和 nn.Linear、Hugging Face 的权重文件一致，加餐时可以直接装载 OLMo 2 的权重
        self.weight = None
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., in_features] -> [..., out_features]"""
        # TODO 1: 一行：x 乘以 weight 的转置
        raise NotImplementedError


class RMSNorm(nn.Module):
    """手写 RMSNorm（禁用 nn.RMSNorm / F.rms_norm）。

    y = x / sqrt(mean(x²) + eps) * weight，mean 沿最后一维求。
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # TODO 2: 创建可学习的缩放参数 self.weight，形状 (d_model,)，初始化为全 1
        self.weight = None
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., D] -> [..., D]，dtype 和输入一样"""
        # TODO 2:
        # 1) 先转成 float32 再算：x.float()。fp16 里 300² = 90000 已经超过 65,504，会变成 inf
        # 2) 沿最后一维求 x² 的均值（keepdim=True），加 eps，用 torch.rsqrt 求 1/sqrt
        # 3) x 乘以这个系数，再乘 self.weight
        # 4) 转回输入的 dtype：.to(x.dtype)
        raise NotImplementedError


def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU（也叫 Swish）：x · sigmoid(x)。禁用 F.silu / nn.SiLU，可以用 torch.sigmoid。"""
    # TODO 3: 一行
    raise NotImplementedError


class SwiGLU(nn.Module):
    """Llama / OLMo 2 的 MLP：down_proj( silu(gate_proj(x)) * up_proj(x) )。"""

    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        # TODO 3: 用 ManualLinear 建三个线性层（名字和 Hugging Face 一致）：
        #   self.gate_proj: D -> H     self.up_proj: D -> H     self.down_proj: H -> D
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, T, D]"""
        # TODO 3:
        # 1) gate = silu(gate_proj(x))     [B, T, H]
        # 2) up = up_proj(x)               [B, T, H]
        # 3) 逐元素相乘，再用 down_proj 投影回 D 维
        raise NotImplementedError


class MLPBlock(nn.Module):
    """今天的 block：Pre-Norm 残差块。x → x + MLP(RMSNorm(x))"""

    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, T, D]"""
        # TODO 4: 一行：先归一化，再过 MLP，结果加回 x（残差相加）
        raise NotImplementedError


class MinimalLM(Day1LM):
    """Day 1 的底盘 + n_layers 个 MLPBlock + 最后一层 RMSNorm。generate 直接继承 Day 1 的。"""

    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 1,
                 hidden_dim: int | None = None, tie_weights: bool = True):
        super().__init__(vocab_size, d_model, tie_weights)
        hidden_dim = hidden_dim or swiglu_hidden_dim(d_model)
        self.blocks = nn.ModuleList([MLPBlock(d_model, hidden_dim) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)  # Pre-Norm 的残差流本身从不归一化，所以出口前要补一次

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: [B, T] -> logits: [B, T, V]"""
        # TODO 4: 和 Day 1 一样，只多一步：
        # 1) x = self.embed(idx)，依次流过 self.blocks
        # 2) 新增：x = self.norm_f(x)
        # 3) 投影回词表：共享时用 self.embed.weight，否则用 self.lm_head_weight
        raise NotImplementedError
