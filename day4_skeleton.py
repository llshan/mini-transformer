"""Day 4：多头注意力、GQA、QK-Norm。把 Day 3 的单头拆成多个头，让几个 Q 头共用一份 K、V，再给 q、k 加上 RMSNorm。

规则：禁用 F.scaled_dot_product_attention / nn.MultiheadAttention、torch.softmax / F.softmax / x.softmax、
nn.Linear / F.linear。注意力直接调用 Day 3 的 attention（它本来就支持任意多的前置维度），线性层用 ManualLinear，
归一化用 Day 2 的 RMSNorm。拆头、合头只用 view、reshape、transpose；复制 KV 头用 repeat_interleave。
把 4 个 TODO 填完（记得删掉 raise）。
验收：pytest -v test_day4.py，然后 python train_day4.py
"""
import torch
import torch.nn as nn

# Day 1–3 的部件直接用参考答案，保证今天的结果不受前几天代码的影响。
from solutions.day1_solution import CharTokenizer, ManualEmbedding, stable_softmax  # noqa: F401
from solutions.day2_solution import ManualLinear, RMSNorm, SwiGLU, swiglu_hidden_dim  # noqa: F401
from solutions.day3_solution import attention, causal_mask  # noqa: F401
from solutions.day3_solution import MinimalLM as Day3LM


def split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    """拆头：[B, T, H * hd] -> [B, H, T, hd]。

    D = 6、拆成 3 个头时，每个位置的向量 [a0, a1, b0, b1, c0, c1] 切成三段：
    头 0 拿 [a0, a1]，头 1 拿 [b0, b1]，头 2 拿 [c0, c1]。
    """
    # TODO 1: 两步，可以写成一行。
    # 1) x.view(B, T, n_heads, -1)：把最后一维切成 n_heads 段，每段 hd 维 -> [B, T, H, hd]
    # 2) .transpose(1, 2) -> [B, H, T, hd]：把"头"挪到 T 前面。attention 把 B、H 都当成 batch，每个头各算各的
    # 不能直接 x.view(B, n_heads, T, -1)：形状对了，但会把不同位置的数混进同一个头
    raise NotImplementedError


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    """合头：[B, H, T, hd] -> [B, T, H * hd]，split_heads 反过来。"""
    # TODO 1: 先 transpose(1, 2) 换回 [B, T, H, hd]，再 reshape(B, T, H * hd)
    # transpose 以后，张量在内存里不再是连续的，view 会报错，所以这里用 reshape
    raise NotImplementedError


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA：[B, n_kv, T, hd] -> [B, n_kv * n_rep, T, hd]，每个 KV 头连续复制 n_rep 份。

    2 个 KV 头、n_rep = 4 时，8 个 Q 头用到的 KV 头依次是 0 0 0 0 1 1 1 1：相邻的 Q 头一组。
    """
    # TODO 2: 一行。x.repeat_interleave(n_rep, dim=1)
    # 不要用 x.repeat(1, n_rep, 1, 1)：它排成 0 1 0 1 0 1 0 1，分组错了，装不进 Llama、OLMo 2 的权重
    raise NotImplementedError


class MultiHeadAttention(nn.Module):
    """多头因果自注意力，支持 GQA（几个 Q 头共用一份 K、V）和 QK-Norm（OLMo 2 的做法）。"""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int | None = None, qk_norm: bool = True):
        super().__init__()
        n_kv_heads = n_kv_heads or n_heads  # 不指定就是普通的多头：每个 Q 头都有自己的 K、V
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        # TODO 3: 先建 4 个线性层（ManualLinear），名字和 Hugging Face 一致：
        #   self.q_proj：D -> n_heads * head_dim
        #   self.k_proj、self.v_proj：D -> n_kv_heads * head_dim（GQA 省下的就是这两个）
        #   self.o_proj：n_heads * head_dim -> D
        # 再建 self.q_norm、self.k_norm：
        #   qk_norm 为 True 时是 RMSNorm，宽度分别和 q_proj、k_proj 的输出一样
        #   （OLMo 2 的做法：拆头之前，所有头一起做一次 RMSNorm）
        #   qk_norm 为 False 时用 nn.Identity()：原样输出，什么都不做
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, T, D]"""
        # TODO 3:
        # 1) q = q_norm(q_proj(x))，k = k_norm(k_proj(x))，v = v_proj(x)。v 不做归一化
        # 2) 拆头：q 拆成 n_heads 个头，k、v 拆成 n_kv_heads 个头
        # 3) k、v 用 repeat_kv 复制成 n_heads 个头：n_rep = n_heads // n_kv_heads
        # 4) out, _ = attention(q, k, v)：Day 3 写的那个，一行都不用改
        # 5) 合头，再过 o_proj
        raise NotImplementedError


def kv_cache_bytes(n_layers: int, n_kv_heads: int, head_dim: int, seq_len: int,
                   batch: int = 1, bytes_per_value: int = 2) -> int:
    """生成时把每一层、每个位置的 K、V 都存下来（Day 7 的 KV 缓存），一共要多少字节。bf16 每个数 2 字节。"""
    # TODO 4: 一行。K、V 两份 × 层数 × KV 头数 × 每个头的维数 × 序列长度 × batch × 每个数的字节数
    raise NotImplementedError


class Block(nn.Module):
    """和 Day 3 一样，只是注意力换成了多头。（现成的）"""

    def __init__(self, d_model: int, hidden_dim: int, n_heads: int, n_kv_heads: int | None = None,
                 qk_norm: bool = True):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, n_kv_heads, qk_norm)
        self.mlp_norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class MinimalLM(Day3LM):
    """Day 3 的模型，blocks 换成今天的 Block。forward、generate 都直接继承。（现成的）"""

    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 1, n_heads: int = 8,
                 n_kv_heads: int | None = None, qk_norm: bool = True,
                 hidden_dim: int | None = None, tie_weights: bool = True):
        super().__init__(vocab_size, d_model, n_layers=0, hidden_dim=hidden_dim, tie_weights=tie_weights)
        hidden_dim = hidden_dim or swiglu_hidden_dim(d_model)
        self.blocks = nn.ModuleList([Block(d_model, hidden_dim, n_heads, n_kv_heads, qk_norm)
                                     for _ in range(n_layers)])
