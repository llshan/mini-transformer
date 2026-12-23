"""Day 1 参考答案。先自己写，写完或卡住再看。"""
import torch
import torch.nn as nn


class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


class ManualEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab_size, d_model) * 0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.weight[idx]


def stable_softmax(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    assert temperature > 0
    z = logits / temperature
    z = z - z.max(dim=-1, keepdim=True).values
    e = torch.exp(z)
    return e / e.sum(dim=-1, keepdim=True)


class MinimalLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, tie_weights: bool = True):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embed = ManualEmbedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([])
        self.tie_weights = tie_weights
        if not tie_weights:
            self.lm_head_weight = nn.Parameter(torch.randn(vocab_size, d_model) * 0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.embed(idx)
        for blk in self.blocks:
            x = blk(x)
        w = self.embed.weight if self.tie_weights else self.lm_head_weight
        return x @ w.T

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            probs = stable_softmax(self(idx)[:, -1, :], temperature)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx
