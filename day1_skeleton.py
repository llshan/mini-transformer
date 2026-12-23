"""Day 1：最小生成骨架。Tokenizer → Embedding → (blocks, 今天为空) → LM Head → 温度采样。

规则：禁用 nn.Embedding、nn.Linear、F.softmax / torch.softmax，
只用 nn.Parameter、索引和基础张量算子，把 4 个 TODO 填完（记得删掉 raise）。
验收：pytest -v test_day1.py，然后 python train_day1.py
"""
import torch
import torch.nn as nn


class CharTokenizer:
    """极简字符级分词器：建立字符串与整数 ID 序列的双射。"""

    def __init__(self, text: str):
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        # TODO 1: 构建字符到整数 (stoi) 和整数到字符 (itos) 的字典
        self.stoi: dict[str, int] = {}
        self.itos: dict[int, str] = {}
        raise NotImplementedError

    def encode(self, s: str) -> list[int]:
        # TODO 1: 将字符串转为 token id 列表
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        # TODO 1: 将 token id 列表还原为字符串
        raise NotImplementedError


class ManualEmbedding(nn.Module):
    """手写查表嵌入层（禁用 nn.Embedding）。"""

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        # TODO 2: 创建形状为 (vocab_size, d_model) 的可学习参数 self.weight
        # 提示：用标准正态分布初始化再乘 0.02（GPT/Llama 常用尺度）
        # 注意：先乘 0.02，再包进 nn.Parameter；顺序反了，得到的就不再是 Parameter
        self.weight = None
        raise NotImplementedError

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        idx: LongTensor, shape [B, T]
        return: FloatTensor, shape [B, T, D]
        """
        # TODO 2: 通过张量索引查表，返回对应的词向量
        raise NotImplementedError


def stable_softmax(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """
    手写数值稳定、带温度的 Softmax（禁用 torch.softmax / F.softmax）。
    logits: shape [..., V]
    """
    assert temperature > 0, "temperature 必须大于 0"
    # TODO 3:
    # 1) 用 temperature 缩放 logits
    # 2) 沿最后一维减去最大值（keepdim=True），防止 exp() 上溢成 inf
    # 3) 求 exp 并归一化成概率分布
    raise NotImplementedError


class MinimalLM(nn.Module):
    """Day 1 的最小语言模型底盘（Day 2–7 的模块都会放进 self.blocks）。"""

    def __init__(self, vocab_size: int, d_model: int, tie_weights: bool = True):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embed = ManualEmbedding(vocab_size, d_model)

        # 之后几天写的 TransformerBlock 放进这里；今天先留空
        self.blocks = nn.ModuleList([])

        self.tie_weights = tie_weights
        if not tie_weights:
            self.lm_head_weight = nn.Parameter(torch.randn(vocab_size, d_model) * 0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        idx: [B, T] -> logits: [B, T, V]
        """
        # TODO 4:
        # 1) 用 self.embed 得到残差流的初始状态 x: [B, T, D]
        # 2) 依次流经 self.blocks 里的每一层
        # 3) 投影回词表维度 [B, T, V]：tie_weights=True 时直接复用 self.embed.weight
        raise NotImplementedError

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0
    ) -> torch.Tensor:
        """自回归逐词生成循环。"""
        # TODO 4: 循环 max_new_tokens 次：
        # 1) 前向计算 logits: [B, T, V]
        # 2) 只取最后一个时间步的打分 next_logits: [B, V]
        # 3) 用 stable_softmax 得到概率分布 probs: [B, V]
        # 4) 用 torch.multinomial(probs, num_samples=1) 采样 next_id: [B, 1]
        # 5) 沿 dim=1 拼到 idx 末尾
        raise NotImplementedError
