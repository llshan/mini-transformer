"""Day 7：推理与可解释性。KV 缓存：生成时新来一个字，只算它自己；hook：读取、改写模型中间的残差流。

规则：前几天禁用的照旧：F.scaled_dot_product_attention、现成的 softmax、nn.Linear。
generate_cached 里不能调用 model.generate。hook 用 PyTorch 的 register_forward_hook。
把 4 个 TODO 填完（记得删掉 raise）。
验收：pytest -v test_day7.py，然后 python run_day7.py
"""
import math

import torch
import torch.nn as nn

# Day 1–6 的部件直接用参考答案，保证今天的结果不受前几天代码的影响。
from solutions.day1_solution import CharTokenizer, ManualEmbedding, stable_softmax  # noqa: F401
from solutions.day2_solution import ManualLinear, RMSNorm, SwiGLU, swiglu_hidden_dim  # noqa: F401
from solutions.day4_solution import split_heads, merge_heads, repeat_kv  # noqa: F401
from solutions.day5_solution import rotate_half, rope_cos_sin, apply_rope  # noqa: F401
from solutions.day6_solution import cross_entropy  # noqa: F401
from solutions.day6_solution import MultiHeadAttention as Day6MHA
from solutions.day6_solution import Block as Day6Block
from solutions.day6_solution import MinimalLM as Day6LM


def causal_mask(t_q: int, t_k: int, device=None) -> torch.Tensor:
    """[t_q, t_k] 的 bool 矩阵，True = 能看。新来的 t_q 个字排在最后：它们之前还有 t_k − t_q 个字（存在缓存里）。

    例子：缓存里有 3 个字，又来了 2 个：causal_mask(2, 5) =
      [[1, 1, 1, 1, 0],     位置 3 能看 0–3
       [1, 1, 1, 1, 1]]     位置 4 能看 0–4
    t_q = t_k 时就是 Day 3 的下三角。
    """
    # TODO 1（上）: 一行（白板 1.3 节）：全是 True 的 [t_q, t_k] 矩阵，只留下三角，对角线往右挪 t_k − t_q 格。
    #   torch.ones(t_q, t_k, dtype=torch.bool, device=device).tril(diagonal=...)
    raise NotImplementedError


class KVCache:
    """每一层存一份 k、v：[B, KV 头数, 已经有的字数, head_dim]。还没存过是 None。"""

    def __init__(self, n_layers: int):
        self.k = [None] * n_layers
        self.v = [None] * n_layers

    def length(self, layer: int) -> int:
        """第 layer 层已经存了几个字。（现成的）"""
        return 0 if self.k[layer] is None else self.k[layer].shape[-2]

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """把新来的 k、v（[B, KV 头数, T_新, head_dim]）接在第 layer 层已有的后面，存起来，返回接好的整段 k、v。"""
        # TODO 1（下）: 白板 1.2 节：
        # 1) 这一层存过的话：k = torch.cat([存着的 k, 新的 k], dim=-2)，v 也一样（dim=-2 是字数那一维）
        # 2) 存回 self.k[layer]、self.v[layer]，返回 k, v
        raise NotImplementedError


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """Day 3 的注意力，mask 换成 causal_mask(t_q, t_k)：q 可以比 k 短。（现成的）"""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    mask = causal_mask(q.shape[-2], k.shape[-2], q.device)
    scores = scores.masked_fill(~mask, float("-inf"))
    weights = stable_softmax(scores)
    return weights @ v, weights


class MultiHeadAttention(Day6MHA):
    """Day 6 的多头注意力，多了一个可选的 cache。"""

    def forward(self, x: torch.Tensor, cache: KVCache | None = None, layer_idx: int = 0) -> torch.Tensor:
        """x: [B, T, D]，T 是这次新来的字数。cache 是 None 时和 Day 6 一模一样。"""
        start = cache.length(layer_idx) if cache is not None else 0   # 缓存里已经有几个字：新来的字从位置 start 开始
        q = split_heads(self.q_norm(self.q_proj(x)), self.n_heads)
        k = split_heads(self.k_norm(self.k_proj(x)), self.n_kv_heads)
        v = split_heads(self.v_proj(x), self.n_kv_heads)
        # TODO 2: 接着写（白板 1.2、1.3 节）：
        # 1) RoPE：新来的字在位置 start、start + 1、……。cos、sin 表算到 start + T 那么长，只取第 start 行以后的：
        #    cos, sin = rope_cos_sin(start + T, self.head_dim, self.rope_base)
        #    cos, sin = cos[start:].to(x.device), sin[start:].to(x.device)；q、k 都转（if self.rope:）
        # 2) cache 不是 None：k, v = cache.update(layer_idx, k, v)。存的是转过的 k，而且是 repeat_kv 之前的
        # 3) 后面和 Day 6 一样：repeat_kv，attention(q, k, v)，merge_heads，o_proj
        raise NotImplementedError


class Block(Day6Block):
    """Day 6 的 Block，注意力换成今天的，把 cache、layer_idx 传进去。（现成的）"""

    def __init__(self, d_model: int, hidden_dim: int, n_heads: int, n_kv_heads: int | None = None,
                 qk_norm: bool = True, rope: bool = True, rope_base: float = 10000.0, norm_pos: str = "pre"):
        super().__init__(d_model, hidden_dim, n_heads, n_kv_heads, qk_norm, rope, rope_base, norm_pos)
        self.attn = MultiHeadAttention(d_model, n_heads, n_kv_heads, qk_norm, rope, rope_base)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None, layer_idx: int = 0) -> torch.Tensor:
        def attn(h):
            return self.attn(h, cache, layer_idx)
        if self.norm_pos == "pre":
            x = x + attn(self.attn_norm(x))
            return x + self.mlp(self.mlp_norm(x))
        if self.norm_pos == "post":
            x = self.attn_norm(x + attn(x))
            return self.mlp_norm(x + self.mlp(x))
        x = x + self.attn_norm(attn(x))
        return x + self.mlp_norm(self.mlp(x))


class MinimalLM(Day6LM):
    """Day 6 的模型。forward 多了一个可选的 cache，第 i 层用缓存的第 i 格。generate（不用缓存）直接继承。（现成的）"""

    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 1, n_heads: int = 8,
                 n_kv_heads: int | None = None, qk_norm: bool = True, rope: bool = True,
                 rope_base: float = 10000.0, hidden_dim: int | None = None, tie_weights: bool = True,
                 norm_pos: str = "pre"):
        super().__init__(vocab_size, d_model, n_layers=0, n_heads=n_heads, n_kv_heads=n_kv_heads, qk_norm=qk_norm,
                         rope=rope, rope_base=rope_base, hidden_dim=hidden_dim, tie_weights=tie_weights,
                         norm_pos=norm_pos)
        hidden_dim = hidden_dim or swiglu_hidden_dim(d_model)
        self.blocks = nn.ModuleList([Block(d_model, hidden_dim, n_heads, n_kv_heads, qk_norm, rope, rope_base, norm_pos)
                                     for _ in range(n_layers)])

    def forward(self, idx: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        x = self.embed(idx)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cache, i)
        x = self.norm_f(x)
        w = self.embed.weight if self.tie_weights else self.lm_head_weight
        return x @ w.T


@torch.no_grad()
def generate_cached(model: MinimalLM, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0) -> torch.Tensor:
    """和 model.generate 一样：从 idx（[B, T]）开始接着写 max_new_tokens 个字，返回整段。只是用了 KV 缓存。

    随机种子一样时，写出来的字和 model.generate 一个不差。
    """
    # TODO 3: 白板 1.1 节：
    # 1) cache = KVCache(len(model.blocks))；logits = model(idx, cache)：整段前文先过一遍，缓存就满了
    # 2) 循环 max_new_tokens 次：
    #      probs = stable_softmax(logits[:, -1, :], temperature)；nxt = torch.multinomial(probs, 1)   # [B, 1]
    #      idx 后面接上 nxt；logits = model(nxt, cache)：只喂新来的这一个字
    # 3) return idx
    raise NotImplementedError


@torch.no_grad()
def capture_residuals(model: MinimalLM, idx: torch.Tensor) -> list[torch.Tensor]:
    """跑一遍 model(idx)，记下残差流：第 0 个是 Embedding 出来的，第 i 个是第 i 层出口的。一共 层数 + 1 个，都是 [B, T, D]。"""
    # TODO 4（上）: 白板 1.4 节：
    # 1) saved = []；hook 函数 save(module, inputs, output)：saved.append(output)
    # 2) 挂到 model.embed 和每一个 model.blocks[i] 上：handle = 模块.register_forward_hook(save)，handle 都记下来
    # 3) model(idx)；然后每个 handle.remove()（放在 try/finally 里，出错也要摘掉）
    # 4) return saved
    raise NotImplementedError


def add_to_residual(model: MinimalLM, layer: int, vec: torch.Tensor):
    """挂一个 hook：第 layer 层出口的残差流，每个位置都加上 vec（[D]）。layer = 0 是 Embedding 出来的。

    返回 handle，用完调用 handle.remove() 摘掉。没摘之前，每次调用模型都会加。
    """
    # TODO 4（下）: 白板 1.5 节：
    # 1) 挂在哪儿：layer = 0 挂 model.embed，否则挂 model.blocks[layer − 1]（第 1 层是 blocks[0]）
    # 2) hook 函数 return output + vec：forward hook 返回一个张量，就用它代替这个模块的输出
    # 3) return 那个模块.register_forward_hook(...) 返回的 handle
    raise NotImplementedError


def load_model(path: str, device: str = "cpu") -> MinimalLM:
    """读 Day 6 存下的模型（{"model": 参数, "config": 结构}），放到 device 上，切到 eval 模式。（现成的）"""
    ckpt = torch.load(path, map_location="cpu")
    model = MinimalLM(**ckpt["config"])
    model.load_state_dict(ckpt["model"])
    model.config = ckpt["config"]
    return model.to(device).eval()
