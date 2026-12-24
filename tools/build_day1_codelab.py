"""生成 day1_codelab.ipynb（学生版）。

用法（在仓库根目录）：
    python tools/build_day1_codelab.py
    python tools/build_day1_codelab.py --filled /tmp/day1_filled.ipynb   # 再生成一份填好答案的，用来验证
"""
import sys
import nbformat as nbf

DAY = "day1"
import argparse
from pathlib import Path

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--filled", metavar="PATH", help="另外生成一份填好参考答案的 notebook，用来从头跑一遍做验证")
_args = _ap.parse_args()
repo = str(Path(__file__).resolve().parent.parent)
out_learner, out_filled = f"{repo}/{DAY}_codelab.ipynb", _args.filled
solution_src = open(f"{repo}/solutions/day1_solution.py", encoding="utf-8").read()
solution_body = solution_src.split("\n", 1)[1].replace("import torch\nimport torch.nn as nn\n", "").strip()

def md(s): return nbf.v4.new_markdown_cell(s.strip("\n"))
def code(s, **meta):
    c = nbf.v4.new_code_cell(s.strip("\n"))
    if meta:
        c.metadata.update(meta)
    return c

# ---------------------------------------------------------------- learner TODO cells
TODO_TOKENIZER = '''
class CharTokenizer:
    """极简字符级分词器：字符串 <-> 整数 ID 列表。"""

    def __init__(self, text: str):
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        # TODO 1: 构建 stoi（字符 -> ID）和 itos（ID -> 字符）两个字典
        self.stoi: dict[str, int] = {}
        self.itos: dict[int, str] = {}
        raise NotImplementedError

    def encode(self, s: str) -> list[int]:
        # TODO 1: 字符串 -> ID 列表
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        # TODO 1: ID 列表 -> 字符串
        raise NotImplementedError
'''

TODO_EMBEDDING = '''
class ManualEmbedding(nn.Module):
    """手写查表嵌入层（不能用 nn.Embedding）。"""

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        # TODO 2: 创建形状为 (vocab_size, d_model) 的可学习参数 self.weight
        # 标准正态分布初始化再乘 0.02；注意先乘 0.02，再包进 nn.Parameter
        self.weight = None
        raise NotImplementedError

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: [B, T] 的整数张量 -> 返回 [B, T, D]"""
        # TODO 2: 用张量索引查表
        raise NotImplementedError
'''

TODO_SOFTMAX = '''
def stable_softmax(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """数值稳定、带温度的 softmax（不能用 torch.softmax / F.softmax）。logits: [..., V]"""
    assert temperature > 0, "temperature 必须大于 0"
    # TODO 3:
    # 1) 用 temperature 缩放 logits
    # 2) 沿最后一维减去最大值（keepdim=True）
    # 3) 求 exp 并归一化
    raise NotImplementedError
'''

TODO_MODEL = '''
class MinimalLM(nn.Module):
    """Day 1 的最小语言模型底盘。Day 2–7 的组件都会放进 self.blocks。"""

    def __init__(self, vocab_size: int, d_model: int, tie_weights: bool = True):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embed = ManualEmbedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([])          # 今天为空
        self.tie_weights = tie_weights
        if not tie_weights:
            self.lm_head_weight = nn.Parameter(torch.randn(vocab_size, d_model) * 0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: [B, T] -> logits: [B, T, V]"""
        # TODO 4:
        # 1) x = self.embed(idx)                 -> [B, T, D]
        # 2) 依次流过 self.blocks 里的每一层
        # 3) 投影回词表：共享时用 self.embed.weight，否则用 self.lm_head_weight
        raise NotImplementedError

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0) -> torch.Tensor:
        # TODO 4: 循环 max_new_tokens 次：
        # 1) 前向得到 logits，只取最后一位 -> [B, V]
        # 2) stable_softmax 得到 probs
        # 3) torch.multinomial(probs, num_samples=1) 抽出 next_id -> [B, 1]
        # 4) 沿 dim=1 拼到 idx 末尾
        raise NotImplementedError
'''

# ---------------------------------------------------------------- solution versions (for the filled copy)
import re
def grab(name):
    m = re.search(rf"^(class|def) {name}\b.*?(?=^(class|def) |\Z)", solution_body, re.S | re.M)
    return m.group(0).strip()
SOL = {
    "todo1": grab("CharTokenizer"),
    "todo2": grab("ManualEmbedding"),
    "todo3": grab("stable_softmax"),
    "todo4": grab("MinimalLM"),
}

# ---------------------------------------------------------------- shared cells
SETUP = '''
import math, os, time, urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F   # 只在第 6 步借用 F.cross_entropy，Day 6 会手写它

DATA = "data/tinyshakespeare.txt"
if not os.path.exists(DATA):       # 在 Colab 里第一次运行时自动下载语料
    os.makedirs("data", exist_ok=True)
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", DATA)
print("PyTorch", torch.__version__, "| 语料", f"{os.path.getsize(DATA):,}", "字节")
'''

CHECKS = '''
#@title 检查工具（运行即可，不用看代码） { display-mode: "form" }
import inspect, re

def _report(title, checks):
    ok = True
    for desc, fn in checks:
        try:
            fn()
            print(f"  ✅ {desc}")
        except NotImplementedError:
            ok = False
            print(f"  ⏳ {desc}：还有 TODO 没写完（记得删掉 raise NotImplementedError）")
        except AssertionError as e:
            ok = False
            print(f"  ❌ {desc}：{e}")
        except Exception as e:
            ok = False
            print(f"  ❌ {desc}：{type(e).__name__}: {e}")
    print(f"\\n🎉 {title}全部通过，进入下一步。" if ok else "\\n改好后，先重新运行上面的代码单元，再运行这个检查。")

def _uses(objs, *names):
    """在函数源码里找禁用的写法（忽略注释和文档字符串）。"""
    src = ""
    for o in objs:
        try:
            src += inspect.getsource(o)
        except (OSError, TypeError):
            pass
    for q in ('"' * 3, "'" * 3):
        src = re.sub(re.escape(q) + r"[\\s\\S]*?" + re.escape(q), "", src)
    src = re.sub(r"#.*", "", src)
    return [n for n in names if n in src]

def check_tokenizer(CharTokenizer):
    def roundtrip():
        tok = CharTokenizer("hello world")
        ids = tok.encode("hello")
        assert isinstance(ids, list) and all(isinstance(i, int) for i in ids), "encode 应该返回整数列表"
        assert tok.decode(ids) == "hello", f"decode(encode('hello')) 得到的是 {tok.decode(ids)!r}"
    def vocab():
        tok = CharTokenizer("hello world")
        assert tok.vocab_size == 8, f"'hello world' 有 8 个不同字符，得到 {tok.vocab_size}"
        assert tok.stoi[" "] == 0 and tok.stoi["w"] == 7, "ID 要按排序后的顺序分配：空格最小，w 最大"
        assert all(tok.itos[tok.stoi[c]] == c for c in "helo wrd"), "itos 应该是 stoi 反过来的字典"
    _report("分词器", [("编码再解码能还原", roundtrip), ("词表大小和 ID 顺序", vocab)])

def check_embedding(ManualEmbedding):
    def param():
        emb = ManualEmbedding(50, 32)
        assert isinstance(emb.weight, nn.Parameter), "self.weight 必须是 nn.Parameter：先乘 0.02，再包进 nn.Parameter"
        assert tuple(emb.weight.shape) == (50, 32), f"weight 形状应为 (50, 32)，得到 {tuple(emb.weight.shape)}"
        s = emb.weight.std().item()
        assert 0.015 < s < 0.025, f"初始化的标准差应约为 0.02，得到 {s:.4f}"
    def same_as_pytorch():
        torch.manual_seed(42)
        emb = ManualEmbedding(50, 32)
        ref = nn.Embedding(50, 32)
        ref.weight.data.copy_(emb.weight.data)
        idx, g = torch.randint(0, 50, (4, 12)), torch.randn(4, 12, 32)
        out, out_ref = emb(idx), ref(idx)
        assert tuple(out.shape) == (4, 12, 32), f"输出形状应为 (4, 12, 32)，得到 {tuple(out.shape)}"
        assert torch.allclose(out, out_ref, atol=1e-6), "前向结果和 nn.Embedding 不一致"
        out.backward(g)
        out_ref.backward(g)
        assert torch.allclose(emb.weight.grad, ref.weight.grad, atol=1e-6), "梯度和 nn.Embedding 不一致"
    def rule():
        bad = _uses([ManualEmbedding.__init__, ManualEmbedding.forward], "nn.Embedding", "F.embedding")
        assert not bad, f"规则：不能用 {bad}"
    _report("Embedding", [("weight 是 Parameter，形状和初始化正确", param),
                          ("前向和梯度都与 nn.Embedding 一致", same_as_pytorch),
                          ("没有用现成的 Embedding", rule)])

def check_softmax(stable_softmax):
    def overflow():
        torch.manual_seed(0)
        logits = torch.randn(3, 20) + 1e4
        for t in (0.1, 1.0, 2.5):
            p = stable_softmax(logits, temperature=t)
            assert not torch.isnan(p).any(), f"τ={t} 时出现 NaN：是不是忘了先减最大值？"
            assert torch.allclose(p, torch.softmax(logits / t, dim=-1), atol=1e-6), f"τ={t} 时结果和 torch.softmax 不一致"
            assert torch.allclose(p.sum(-1), torch.ones(3), atol=1e-6), "每一行的概率加起来应该是 1"
    def cat():
        W_E = torch.tensor([[1., 0.], [0., 1.], [2., 2.], [2., 1.]])
        z = W_E[3] @ W_E.T
        p = stable_softmax(z, temperature=1.0)
        assert torch.allclose(p, torch.tensor([0.0131, 0.0048, 0.7179, 0.2641]), atol=1e-4), \\
            f"白板例子应得 [1.3%, 0.5%, 71.8%, 26.4%]，得到 {[round(v, 4) for v in p.tolist()]}"
        assert stable_softmax(z, temperature=0.2)[2] > 0.993, "τ=0.2 时 s 的概率应约为 99.3%"
    def rule():
        bad = _uses([stable_softmax], "torch.softmax", "F.softmax", ".softmax(")
        assert not bad, f"规则：不能直接调用 {bad}"
    _report("softmax", [("logits 很大时不溢出，结果与 torch.softmax 一致", overflow),
                        ("白板上 cat 的例子算对了", cat),
                        ("没有直接调用现成的 softmax", rule)])

def check_model(MinimalLM, CharTokenizer):
    try:
        tok = CharTokenizer("Attention is all you need, but residual streams carry the truth. ")
        tok.encode("cat")
    except NotImplementedError:
        print("  ⏳ 先完成第 2 步的分词器，这一步的检查要用到它。")
        return
    V, D = tok.vocab_size, 64
    def shapes():
        out = MinimalLM(V, D)(torch.tensor([tok.encode("Attention")]))
        assert tuple(out.shape) == (1, 9, V), f"logits 形状应为 (1, 9, {V})，得到 {tuple(out.shape)}"
    def tying():
        n1 = sum(p.numel() for p in MinimalLM(V, D, tie_weights=True).parameters())
        n2 = sum(p.numel() for p in MinimalLM(V, D, tie_weights=False).parameters())
        assert n1 == V * D, f"共享权重时参数量应为 V×D = {V * D}，得到 {n1}"
        assert n2 == 2 * V * D, f"不共享时参数量应为 2×V×D = {2 * V * D}，得到 {n2}"
    def head():
        m = MinimalLM(V, D, tie_weights=False)
        with torch.no_grad():
            m.lm_head_weight.zero_()
        assert torch.all(m(torch.tensor([tok.encode("cat")])) == 0), "不共享时应该用 self.lm_head_weight 做输出投影"
    def blocks():
        class PlusOne(nn.Module):
            def forward(self, x):
                return x + 1.0
        m = MinimalLM(V, D)
        m.blocks.append(PlusOne())
        idx = torch.tensor([tok.encode("cat")])
        expect = (m.embed(idx) + 1.0) @ m.embed.weight.T
        assert torch.allclose(m(idx), expect, atol=1e-6), "forward 要让 x 依次流过 self.blocks 里的每一层，后面几天的组件都插在这里"
    def generate():
        torch.manual_seed(0)
        batch = torch.tensor([tok.encode("cat"), tok.encode("sat")])
        out = MinimalLM(V, D).generate(batch, max_new_tokens=5, temperature=1.0)
        assert tuple(out.shape) == (2, 8), f"输入 [2, 3]、生成 5 个，输出应为 (2, 8)，得到 {tuple(out.shape)}"
        assert out.dtype == torch.long, "输出应该是整数 ID（torch.long）"
        assert torch.equal(out[:, :3], batch), "生成时不能改动原来的输入"
    def rule():
        bad = _uses([MinimalLM.forward, MinimalLM.generate], "nn.Linear", "F.linear", "torch.softmax", "F.softmax", ".softmax(")
        assert not bad, f"规则：不能用 {bad}"
    _report("MinimalLM", [("输出形状 [B, T, V]", shapes), ("共享与不共享时的参数量", tying),
                          ("不共享时用 lm_head_weight", head), ("forward 会经过 blocks", blocks),
                          ("生成循环", generate), ("没有用 nn.Linear 或现成的 softmax", rule)])

print("检查工具已就绪。")
'''

WARMUP = '''
W_E = torch.tensor([[1., 0.],    # 0: a
                    [0., 1.],    # 1: c
                    [2., 2.],    # 2: s
                    [2., 1.]])   # 3: t
chars = "acst"

idx = torch.tensor([[1, 0, 3]])  # "cat"，形状 [B, T] = [1, 3]
x = W_E[idx]                     # 查表，形状 [1, 3, 2]
logits = x @ W_E.T               # 和每个字符的向量做点积，形状 [1, 3, 4]
print("x 的形状:", tuple(x.shape), "  logits 的形状:", tuple(logits.shape))
print("最后一位的得分:", logits[0, -1].tolist())

tau = 1.0                        # ← 改成 0.2、5，重新运行，看概率怎么变
probs = torch.softmax(logits[0, -1] / tau, dim=-1)   # 热身先借用现成的；第 4 步你会自己写
for ch, p in zip(chars, probs.tolist()):
    print(f"  {ch}  {'█' * round(p * 40):<40} {p:6.1%}")
'''

TRAIN = '''
text = open(DATA, encoding="utf-8").read()
tok = CharTokenizer(text)
V = tok.vocab_size
data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]          # 前 90% 训练，后 10% 验证

def get_batch(split, B=32, T=64):
    """随机切 B 段长度为 T 的文字。y 是 x 右移一位：第 t 位的答案就是第 t+1 个字符。"""
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    x = torch.stack([d[i:i + T] for i in ix])
    y = torch.stack([d[i + 1:i + T + 1] for i in ix])
    return x, y

def lm_loss(model, x, y):
    logits = model(x)                                  # [B, T, V]
    return F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))

@torch.no_grad()
def val_loss(model, iters=50):
    torch.manual_seed(1)
    return sum(lm_loss(model, *get_batch("val")).item() for _ in range(iters)) / iters

def train(models, steps=2000, lr=1e-2, log_every=500):
    """用同样的 batch 同时训练几个模型，方便对比。"""
    opts = {k: torch.optim.AdamW(m.parameters(), lr=lr) for k, m in models.items()}
    torch.manual_seed(0)
    if log_every:
        print("  step   " + "   ".join(models))
    for step in range(steps + 1):
        x, y = get_batch("train")
        row = []
        for k, m in models.items():
            loss = lm_loss(m, x, y)
            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            opts[k].step()
            row.append(loss.item())
        if log_every and step % log_every == 0:
            print(f"{step:6d}   " + "   ".join(f"{v:7.3f}" for v in row))

@torch.no_grad()
def top_next(model, ch, temperature=1.0, k=5):
    """字符 ch 后面最可能跟的 k 个字符，以及整个分布的熵。"""
    p = stable_softmax(model(torch.tensor([tok.encode(ch)]))[0, -1], temperature)
    top = torch.topk(p, k)
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum().item()
    pairs = "  ".join(f"{tok.decode([i])!r}:{v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))
    return f"{pairs}   熵={ent:.2f}"

torch.manual_seed(0); tied = MinimalLM(V, 64, tie_weights=True)
torch.manual_seed(0); untied = MinimalLM(V, 64, tie_weights=False)
models = {"共享权重": tied, "不共享": untied}

print(f"词表 V = {V}，完全瞎猜的 loss = ln V = {math.log(V):.3f}")
for k, m in models.items():
    print(f"  {k}：训练前 val loss = {val_loss(m):.3f}")
print()
t0 = time.time()
train(models)
print(f"\\n用时 {time.time() - t0:.0f} 秒。最终 val loss：" + "，".join(f"{k} {val_loss(m):.3f}" for k, m in models.items()))
print("\\n'h' 后面最可能跟什么（τ = 1）：")
for k, m in models.items():
    print(f"  {k}：{top_next(m, 'h')}")
'''

TEMP = '''
tau = 0.5   # ← 改成 1.0、1.5、0.1、3.0，重新运行这个单元

def sample(model, n_chars, temperature, seed=0):
    torch.manual_seed(seed)
    out = model.generate(torch.tensor([tok.encode("\\n")]), max_new_tokens=n_chars, temperature=temperature)
    return tok.decode(out[0].tolist())

print(f"τ = {tau}")
print("'h' 后面：", top_next(untied, "h", tau))
print("-" * 60)
print(sample(untied, 300, tau))
'''

THINK = '''
# 先猜：D 从 64 降到 2，不共享权重的 Bigram 最终 loss 会怎样？再运行（约 15 秒）。
for d in [2, 4, 16, 64]:
    torch.manual_seed(0)
    m = MinimalLM(V, d, tie_weights=False)
    train({f"D={d}": m}, steps=1500, log_every=0)
    print(f"D = {d:>2}：val loss = {val_loss(m):.3f}")
'''

SOLUTION_CELL = '#@title 参考答案（先自己写！） { display-mode: "form" }\n' \
    'show_solution = False   # 改成 True 再运行这个单元\n\n' \
    f"SOLUTION = r'''\n{solution_body}\n'''\n\n" \
    'print(SOLUTION if show_solution else "把 show_solution 改成 True 再运行，就能看到参考答案。")'

# ---------------------------------------------------------------- notebook
def build(filled: bool):
    t = (lambda k, s: SOL[k]) if filled else (lambda k, s: s)
    cells = [
        md('''
# Codelab · Day 1：从一段文字到"下一个字"

这是 Day 1 教程（`docs/day1.html`）的动手部分。白板讲解（10 分钟）先按教程讲完，再从这里开始。

**做法：** 每一步先读说明，在代码单元里把 TODO 填完，然后运行下面的检查单元。全部 ✅ 再进入下一步。

**你将构建：** 一个最小的语言模型。它把文字切成字符、查表变成向量、给每个候选字符打分，再按温度抽出下一个字。最后在莎士比亚文本上把它训练成一个 Bigram 模型。

**你将学到：**
- 每一步张量的形状：`[B, T]` → `[B, T, D]` → `[B, T, V]`
- Embedding 为什么就是查表；LM Head 为什么是点积；权重共享的代价
- 怎样写出不会溢出的 softmax；温度怎样控制输出

**需要什么：** Python 和 PyTorch，不需要 GPU。

| 步 | 内容 | 时间 |
|---|---|---|
| 0 | 准备环境 | 1 分钟 |
| 1 | 热身：用代码跑一遍白板上的例子 | 2 分钟 |
| 2 | TODO 1：分词器 | 5 分钟 |
| 3 | TODO 2：Embedding | 5 分钟 |
| 4 | TODO 3：数值稳定的 softmax | 5 分钟 |
| 5 | TODO 4：MinimalLM | 10 分钟 |
| 6 | 训练成 Bigram | 4 分钟 |
| 7 | 温度实验 | 3 分钟 |
| 8 | 收尾和思考题 | 2 分钟 |

**规则：** 不能用 `nn.Embedding`、`nn.Linear`、`torch.softmax` / `F.softmax`。只用 `nn.Parameter`、索引、`@`、`exp`、`max`、`sum`、`cat`、`multinomial` 这些基础操作。检查单元会核对这一点。
'''),
        md('''
## 第 0 步：准备环境 ⏱ 1 分钟

- **本地：** `cd ~/src/mini-transformer && .venv/bin/jupyter lab day1_codelab.ipynb`；或者用 VS Code 打开，内核选 `.venv`。
- **Google Colab：** 打开 colab.research.google.com，选"文件 → 上传笔记本"，上传这个文件。Colab 自带 PyTorch，语料会自动下载。

运行下面两个单元。第二个单元是检查工具，在 Colab 里代码默认折叠。
'''),
        code(SETUP),
        code(CHECKS, cellView="form"),
        md('''
## 第 1 步：热身 ⏱ 2 分钟

用代码把白板上的玩具例子跑一遍：词表只有 a、c、s、t 4 个字符，每个字符 2 个数，输入是 "cat"。

运行后试两件事：
1. 把 `tau` 改成 0.2 和 5，重新运行，看概率条怎么变。
2. 把 `idx` 改成 `[[0, 1, 3]]`（"act"），最后一位的得分变了吗？为什么？
'''),
        code(WARMUP),
        md('''
> 第 2 个问题的答案：不变。今天的模型里，最后一位只看得到它自己（'t'），看不到前面是什么。让每个位置能看到前文，是 Day 3 注意力的工作。
'''),
        md('''
## 第 2 步：分词器 ⏱ 5 分钟

**TODO 1：** 建两个字典，`stoi`（字符 → ID）和 `itos`（ID → 字符），再写 `encode` 和 `decode`。

- 字符先 `sorted`，保证同一份语料每次得到同样的 ID。
- 写完删掉 3 处 `raise NotImplementedError`。
'''),
        code(t("todo1", TODO_TOKENIZER), codelab="todo1"),
        code("check_tokenizer(CharTokenizer)"),
        md('''
## 第 3 步：Embedding ⏱ 5 分钟

**TODO 2：**
- `__init__`：`self.weight` 形状 `[V, D]`，标准正态分布初始化后乘 0.02，再包成 `nn.Parameter`。
- `forward`：返回 `self.weight[idx]`。`idx` 是 `[B, T]` 的整数张量，每个 ID 取出一整行，结果是 `[B, T, D]`。

**常见错误：** 写成 `nn.Parameter(torch.randn(V, D)) * 0.02`。乘法放在包装之后，结果就变成一个普通张量，优化器找不到它，也就不会训练它。

**为什么乘 0.02：** 初始值很小，所有得分都接近 0，模型一开始等于均匀瞎猜，loss 正好是 ln V。第 6 步会看到这一点。
'''),
        code(t("todo2", TODO_EMBEDDING), codelab="todo2"),
        code("check_embedding(ManualEmbedding)"),
        md('''
## 第 4 步：数值稳定的 softmax ⏱ 5 分钟

**TODO 3：** 三步：除以温度；沿最后一维减去最大值；取 exp 后除以总和。

- **坑 1：** `logits.max(dim=-1, keepdim=True)` 返回 `(values, indices)` 两样东西，要取 `.values`。
- **坑 2：** 加了 `keepdim=True`，形状才是 `[..., 1]`，才能和 `[..., V]` 直接相减。求和时也一样。

**为什么要减最大值：** fp16 能表示的最大数是 65,504，ln 65,504 ≈ 11.09。exp 的输入一超过 11.09 就变成 inf，接着 inf / inf 得到 NaN。减掉最大值，结果不变，但 exp 的输入都 ≤ 0，不会溢出。
'''),
        code(t("todo3", TODO_SOFTMAX), codelab="todo3"),
        code("check_softmax(stable_softmax)"),
        md('''
## 第 5 步：MinimalLM ⏱ 10 分钟

**TODO 4，forward：**
1. `x = self.embed(idx)`，得到 `[B, T, D]`。
2. `for block in self.blocks: x = block(x)`。今天这个循环一次也不执行，但检查会塞进一个测试用的层，确认你写了这一步。
3. 共享时用 `self.embed.weight`，否则用 `self.lm_head_weight`，两者都是 `[V, D]`；`x @ W.T` 得到 `[B, T, V]`。

**TODO 4，generate**（循环 `max_new_tokens` 次）：
1. `self(idx)` 取 `[:, -1, :]`，得到 `[B, V]`。只有最后一位在预测还不知道的字。
2. `stable_softmax` 得到 `probs`。
3. `torch.multinomial(probs, num_samples=1)` 抽出下一个 ID，形状 `[B, 1]`。
4. `torch.cat([idx, next_id], dim=1)`。

每一轮都把越来越长的 `idx` 整段重新算一遍，这个浪费留到 Day 7 用 KV Cache 解决。
'''),
        code(t("todo4", TODO_MODEL), codelab="todo4"),
        code("check_model(MinimalLM, CharTokenizer)"),
        md('''
## 第 6 步：训练成 Bigram ⏱ 4 分钟

下面的代码是现成的，直接运行。它用你写的 `CharTokenizer` 和 `MinimalLM`，在莎士比亚文本上同时训练两个模型：一个共享输入输出权重，一个不共享。CPU 上约 10 秒。

loss 这里先借用 `F.cross_entropy`，Day 6 会手写它。
'''),
        code(TRAIN),
        md('''
**看三件事：**

1. **训练前的 loss ≈ ln 65 = 4.174。** 模型一开始等于均匀瞎猜。以后每次训练前都先看这个数，对不上就说明初始化有问题。
2. **共享权重的模型卡在 3.06 左右，不共享的降到 2.49 左右。** 2.49 是本周的起点，之后每加一个组件都和它比。
3. **'h' 后面：** 不共享的模型学到了 he、ha、hi、ho；共享的模型却把 'h' 自己排在前面。原因见第 8 步。
'''),
        md('''
## 第 7 步：温度实验 ⏱ 3 分钟

用不共享权重的模型（真正的 Bigram）。把 `tau` 改成不同的值，反复运行：

- **低温（0.1、0.5）：** 分布更尖，熵更小，反复出现 "the"、"he"。
- **高温（1.5、3.0）：** 分布更平，开始乱入大写字母和标点。
- **熵**衡量"不确定程度"：均匀分布时最大，等于 ln 65 = 4.17；只选一个字时为 0。
'''),
        code(TEMP),
        md('''
## 第 8 步：收尾 ⏱ 2 分钟

**blocks 为空，模型就是一个 Bigram。** 第 t 位的输出只取决于第 t 个字符本身，所以它只能学到"某个字后面通常跟什么字"：拼得出 "the"，连不成句子。

**为什么共享权重的模型卡住了？**
- 共享时，"a 后面接 b" 的得分是 e_a · e_b，和 "b 后面接 a" 一模一样，左右对称。
- "a 后面接 a" 的得分是 ‖e_a‖²，天然偏大。
- 英文里 'h' 后面常跟 'e'，'e' 后面却很少跟 'h'，"hh" 几乎不出现。对称的打分表达不了这些。
- 不共享时得分是 e_a · w_b，输入、输出各用一套向量，就没有这个限制。
- 真实的大模型共享权重没问题，因为中间几十层会把 h_t 变得和输入向量很不一样。

**接下来：** 之后每天往 `blocks` 里加组件，再训练一次，看 loss 降多少。Day 2 是 RMSNorm 和 SwiGLU，Day 3 是因果自注意力，第一次让模型看到前文。

### 思考题（课后）

把 `d_model` 从 64 降到 2，不共享权重的 Bigram 最终 loss 会怎样？先猜，再运行。

提示：所有"a 后面接 b"的得分组成一张 65×65 的表，它等于 W_E · W_Uᵀ，这张表的秩最多是 D。
'''),
        code(THINK),
        md('''
**参考结果：** D = 2 时约 2.87，D = 4 时约 2.62，D = 16 和 64 都在 2.49 左右。

D 太小时，65×65 的打分表的秩不够，表达不了所有字符之间的搭配；D 到 16 左右就够用了，再加也不会更好。这也说明 2.49 已经接近 Bigram 这种结构的极限：要再往下走，必须让模型看到更多前文。
'''),
        md('''
## 完成 🎉

你写出了整周的底盘：分词器、Embedding、数值稳定的 softmax、带温度的生成循环，并训练出第一个模型。记下今天的 val loss，明天和 Day 2 的结果比。

同样的代码也有 `.py` 版本：`day1_skeleton.py`、`test_day1.py`、`train_day1.py`。
'''),
        code(SOLUTION_CELL, cellView="form"),
    ]
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    for i, c in enumerate(nb.cells):   # 固定 id，重建时 diff 只显示真正改了的内容
        c.id = f"{DAY}-{i:02d}"
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["colab"] = {"provenance": [], "toc_visible": True}
    return nb

nbf.write(build(False), out_learner)
print("wrote", out_learner)
if out_filled:
    nbf.write(build(True), out_filled)
    print("wrote", out_filled)
