"""Day 5：位置信息 RoPE。按位置把 q、k 转一个角度，打分就只取决于两个字隔了多远。

规则：禁用 F.scaled_dot_product_attention / nn.MultiheadAttention、torch.softmax / F.softmax / x.softmax、
nn.Linear / F.linear。cos、sin 用 torch.cos / torch.sin（或 x.cos()、x.sin()）自己算。
注意力直接调用 Day 3 的 attention，拆头、合头、复制 KV 头用 Day 4 的函数。
把 4 个 TODO 填完（记得删掉 raise）。
验收：pytest -v test_day5.py，然后 python train_day5.py
"""
import torch
import torch.nn as nn

# Day 1–4 的部件直接用参考答案，保证今天的结果不受前几天代码的影响。
from solutions.day1_solution import CharTokenizer, ManualEmbedding, stable_softmax  # noqa: F401
from solutions.day2_solution import ManualLinear, RMSNorm, SwiGLU, swiglu_hidden_dim  # noqa: F401
from solutions.day3_solution import attention, causal_mask  # noqa: F401
from solutions.day4_solution import split_heads, merge_heads, repeat_kv  # noqa: F401
from solutions.day4_solution import MultiHeadAttention as Day4MHA
from solutions.day4_solution import MinimalLM as Day4LM


def rotate_2d(v: torch.Tensor, angle) -> torch.Tensor:
    """把平面上的向量 v = (x, y) 逆时针转 angle 弧度。v: [..., 2]；angle 是一个数，或者能和 v[..., 0] 广播的张量。

    例子：(1, 0) 转 90°（π/2 弧度）变成 (0, 1)；(0, 1) 再转 90° 变成 (-1, 0)。
    """
    # TODO 1: 旋转公式（白板 1.2 节）：
    #   x' = x·cos θ − y·sin θ
    #   y' = x·sin θ + y·cos θ
    # 1) angle = torch.as_tensor(angle, dtype=v.dtype)，c、s = torch.cos(angle)、torch.sin(angle)
    # 2) x, y = v[..., 0], v[..., 1]
    # 3) 用 torch.stack([x', y'], dim=-1) 拼回 [..., 2]
    raise NotImplementedError


def rope_cos_sin(seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE 的 cos、sin 表，形状都是 [seq_len, head_dim]。第 m 行是位置 m 上每一维要转的角度的 cos、sin。

    head_dim = 8 时有 4 对数，第 i 对每个位置转 θ_i = base^(−2i / head_dim) 弧度：1、0.1、0.01、0.001。
    """
    # TODO 2: 三步（白板 1.4、1.5 节）：
    # 1) inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))     -> [head_dim/2]，就是 θ_i
    # 2) angles = 位置 × θ：torch.arange(seq_len).float()[:, None] * inv_freq[None, :]   -> [seq_len, head_dim/2]
    # 3) 第 i 维和第 i + head_dim/2 维是一对，转同一个角度，所以把 angles 自己接一遍：
    #    torch.cat([angles, angles], dim=-1) -> [seq_len, head_dim]，再返回它的 cos()、sin()
    raise NotImplementedError


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """把最后一维切成前后两半 x1、x2，拼成 [−x2, x1]。

    例子：[1, 2, 3, 4, 5, 6, 7, 8] -> [−5, −6, −7, −8, 1, 2, 3, 4]
    """
    # TODO 3: 两行。x1, x2 = x.chunk(2, dim=-1)，再 torch.cat([-x2, x1], dim=-1)
    raise NotImplementedError


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, hd]；cos、sin: [T, hd]。把位置 t 上的每一对 (x_i, x_{i+hd/2}) 都转一个角度。"""
    # TODO 3: 一行：x * cos + rotate_half(x) * sin
    # 对一对数 (x1, x2) 展开看：前一半得到 x1·cos − x2·sin，后一半得到 x2·cos + x1·sin，正是 rotate_2d 的公式
    # cos、sin 是 [T, hd]，会自动广播到 [B, H, T, hd]
    raise NotImplementedError


class MultiHeadAttention(Day4MHA):
    """Day 4 的多头注意力（GQA、QK-Norm），q、k 加上 RoPE。__init__ 是现成的，没有新参数。"""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int | None = None, qk_norm: bool = True,
                 rope: bool = True, rope_base: float = 10000.0):
        super().__init__(d_model, n_heads, n_kv_heads, qk_norm)  # q_proj、k_proj、v_proj、o_proj、q_norm、k_norm
        self.rope, self.rope_base = rope, rope_base               # rope=False 时就是 Day 4 的模型

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, T, D]"""
        # TODO 4: 在 Day 4 的 forward 里加两行。顺序和 OLMo 2 一样：
        # 1) q = split_heads(q_norm(q_proj(x)), n_heads)；k 同理，用 k_norm、n_kv_heads；v = split_heads(v_proj(x), n_kv_heads)
        # 2) 如果 self.rope：cos, sin = rope_cos_sin(T, self.head_dim, self.rope_base)，T = x.shape[1]
        #    q、k 各自 apply_rope。v 不转：位置只影响"看谁"，不影响"取回什么"
        # 3) 后面和 Day 4 一样：k、v 用 repeat_kv 复制成 n_heads 个头 -> attention -> merge_heads -> o_proj
        raise NotImplementedError


class Block(nn.Module):
    """和 Day 4 一样，只是注意力换成了带 RoPE 的。（现成的）"""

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
    """Day 4 的模型，blocks 换成今天的 Block。forward、generate 都直接继承。（现成的）"""

    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 1, n_heads: int = 8,
                 n_kv_heads: int | None = None, qk_norm: bool = True, rope: bool = True,
                 rope_base: float = 10000.0, hidden_dim: int | None = None, tie_weights: bool = True):
        super().__init__(vocab_size, d_model, n_layers=0, n_heads=n_heads, n_kv_heads=n_kv_heads,
                         qk_norm=qk_norm, hidden_dim=hidden_dim, tie_weights=tie_weights)
        hidden_dim = hidden_dim or swiglu_hidden_dim(d_model)
        self.blocks = nn.ModuleList([Block(d_model, hidden_dim, n_heads, n_kv_heads, qk_norm, rope, rope_base)
                                     for _ in range(n_layers)])
