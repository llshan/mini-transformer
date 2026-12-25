# Day 7：推理与可解释性

> 45 分钟。最后一天不训练了，拿 Day 6 训练好的模型做两件事。一是让它生成得快一点：KV 缓存。二是看看它里面在干什么：用 hook 读出、改写残差流。
> 先说结果：生成 1000 个字，CPU 上从 40 秒左右降到 4 秒左右，写出来的字一个不差。逐层读残差流，"hear me spea" 后面的 k 到第 4 层才冒出来。找到一个"人名行"的方向，加进第 2 层，模型就一行接一行地写起人名来。

## 今天结束时

- 能说清楚生成时哪些是重复算的：因果 mask 让前面的字看不到后面的字，所以前面每个字每一层的 k、v 永远不变，存起来就行。
- 会算缓存的形状和大小：每层存 [B, KV 头数, 字数, head_dim] 的 k 和 v；Day 6 的模型每个字 1,536 字节。
- 会画带偏移的因果 mask，说得出新来的字 RoPE 用第几行。
- 会用 `register_forward_hook` 读出每一层的残差流，接上最后的 RMSNorm 和 LM Head，看模型在第几层"想好了"。
- 亲手写出 4 个部件：`causal_mask` + `KVCache.update`、带缓存的多头注意力、`generate_cached`、`capture_residuals` + `add_to_residual`。有缓存和没缓存，logits 最多差 1e-5，生成的字一个不差。
- 实验看到三件事：
  - 生成 1000 个字，不用缓存要把 506,500 个字喂进模型，用缓存只要 1,006 个。CPU 上快了 9 倍多。
  - 逐层读残差流："hear me spea" 的下一个字，第 1–3 层都猜 r，第 4 层才换成 k（0.84）。
  - "人名方向"：人名行里的大写字母减去台词里的小写字母，两组残差流平均值的差。在没见过的文本上，它能分开 96% 的人名字母和 99.9% 的台词字母。把它加进第 2 层，"my good " 后面是大写字母的概率从 0.15 升到 0.90。

## 课前（可选，不占 45 分钟）

- 回看 Day 3 的验收："改最后一个字，前面所有位置的输出一点都不变"；Day 4 白板 1.3 节 KV 缓存的公式。
- 想一想：生成第 100 个字时，前 99 个字在第 1 层的 k，和生成第 99 个字时算的一样吗？

## 准备

```bash
cd mini-transformer
git pull                  # 拿到今天的文件
source .venv/bin/activate
```

| 文件 | 用途 |
|---|---|
| `day7_skeleton.py` | 今天要填的 4 个 TODO |
| `test_day7.py` | 验收测试 |
| `run_day7.py` | 实验，现成的，不用写 |
| `data/day6_model.pt` | Day 6 训练好的模型（参考答案训练的，验证集 1.55） |
| `solutions/day7_solution.py` | 参考答案，写完或卡住再看 |
| `day7_codelab.ipynb` | 同样的内容做成 codelab，二选一 |
| `day7_guide.html` | 课后看：参考答案逐行精讲 |

Day 1–6 的部件直接从参考答案导入。模型用仓库里的 `data/day6_model.pt`，大家拿到的是同一个，下面的数才对得上。想用自己 Day 6 训练的：`python run_day7.py --ckpt checkpoints/day6.pt`，数会差一点。

## 时间安排

| 时间 | 做什么 |
|---|---|
| 0–16 分钟 | 白板：生成时重复算了什么、缓存里存什么、新来的字在第几个位置、用 hook 读残差流、加一个方向。不碰键盘 |
| 16–32 分钟 | 写代码：4 个 TODO |
| 32–35 分钟 | 跑测试 |
| 35–45 分钟 | 实验（脚本约 3 分钟，边跑边讲），收尾讨论 |

---

## 一、白板（16 分钟）

### 1.1 生成时，哪些是重复算的（4 分钟）

Day 1 写的生成循环，Day 6 还在用：

```python
for _ in range(max_new_tokens):
    probs = stable_softmax(self(idx)[:, -1, :], temperature)    # 整段前文过一遍模型，只用最后一个位置
    idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)  # 抽一个字，接到后面
```

**每一步都把整段喂进去。** 从 "ROMEO:\n"（7 个字）开始写：

| 第几步 | 喂进模型的字 | 用到的 |
|---|---|---|
| 1 | 7 个：R O M E O : \n | 第 7 个位置的 logits |
| 2 | 8 个：R O M E O : \n T | 第 8 个位置的 logits |
| 3 | 9 个 | 第 9 个 |
| … | … | … |
| 1000 | 1006 个 | 第 1006 个 |

写 1000 个字，一共喂进去 7 + 8 + … + 1006 = **506,500** 个字，每一步却只用最后一个位置。

**前面那些位置，算的和上一步一样吗？** 一样。因果 mask 让每个位置只看自己和前面的字（Day 3 的验收："改最后一个字，前面所有位置的输出一点都不变"）。后面接一个字也一样：前 7 个位置每一层的 x、q、k、v，第 2 步和第 1 步算的一模一样。

**新来的字要什么？** 第 8 个字（T）在每一层要做的事：

- 算它自己的 q、k、v：要它自己这一层的输入，只和它自己有关。
- 拿它的 q 去和**前面所有字的 k** 打分，再按分数把**前面所有字的 v** 加起来。

前面字的 q 不要了：它们的输出上一步已经算过了。所以每一层把每个字的 k、v 存起来，新来一个字时只算它自己：这就是 **KV 缓存**（Day 4 白板 1.3 节）。

```
没有缓存，第 2 步                         有缓存，第 2 步
喂进去：R O M E O : \n T（8 个字）         喂进去：T（1 个字）
每一层：算 8 个 q、k、v                    每一层：算 1 个 q、k、v，k、v 接到缓存后面
        打分 8 × 8                                打分 1 × 8
```

**两个阶段：**

- **预填充（prefill）：** 第一次把整段前文喂进去，每一层的缓存都存满前文的 k、v，顺便拿到最后一个位置的 logits。
- **解码（decode）：** 之后每一步只喂新抽出来的那 1 个字。

写 1000 个字，喂进模型的字从 506,500 个降到 7 + 999 = **1,006** 个。可每一步的注意力还是要看前面所有的 k，再加上 Python 循环这些固定开销，实际快不了 500 倍（实验 2）。

### 1.2 缓存里存什么（3 分钟）

**每一层一份 k、一份 v，形状都是 [B, KV 头数, 字数, head_dim]。** Day 6 的模型 6 层，2 个 KV 头，head_dim = 16。生成时 B = 1：

| 这一步 | 形状 |
|---|---|
| 缓存里的 k（已经有 7 个字） | [1, 2, 7, 16] |
| 新来的字：x | [1, 1, 128] |
| 它的 q / k、v | [1, 8, 1, 16] / [1, 2, 1, 16] |
| k 接到缓存后面：`torch.cat([存着的, 新的], dim=-2)` | [1, 2, 8, 16] |
| `repeat_kv` 复制成 8 个头 | [1, 8, 8, 16] |
| 打分 q @ kᵀ | [1, 8, 1, 8]：1 个字和 8 个字打分 |
| 乘 v，合头，W_o | [1, 8, 1, 16] → [1, 1, 128] |

- **dim=-2 是字数那一维**，新来的接在后面。
- **存的是 RoPE 转过的 k。** 每个字的 k 只按它自己的位置转一次，以后不用再转。
- **存的是 `repeat_kv` 之前的。** 只存 2 个头，打分前再复制成 8 个。先复制再存，缓存大 4 倍，结果一样（Day 4 的 GQA）。

**有多大：** 每个字每层 k、v 各 2 个头 × 16 个数，6 层一共 2 × 6 × 2 × 16 = 384 个数。float32 每个数 4 字节，每个字 **1,536 字节**，1000 个字 1.54 MB。模型本身是 4.27 MB。先复制再存就是 6.14 MB。

Day 4 算过：Llama 3.1 8B 存满 128K 个 token 要 16 GiB，和整个模型差不多大。大模型生成时，KV 缓存是显存里的大头。

### 1.3 新来的字在第几个位置：RoPE 和 mask（3 分钟）

注意力里有两处和位置有关，有了缓存都要改。

**RoPE：** 每个字的 q、k 按它的位置转（Day 5）。缓存里已经有 start 个字（位置 0 到 start − 1），新来的字就在位置 start。

- 缓存里有 "ROMEO:\n" 7 个字，新来的 T 在位置 7，要用 cos、sin 表的**第 7 行**（从 0 数）。
- 写法：表算到 start + T 那么长，取第 start 行以后的：`cos[start:]`、`sin[start:]`。
- **不挪会怎样：** 直接用 `rope_cos_sin(1, …)`，拿到的是第 0 行，模型以为 T 在位置 0。缓存里 R 的 k 按位置 0 转过，T 的 q 也按位置 0 转：打分时两个字的距离成了 0，实际是 7。
- 为什么前面的 k 不用重转：打分只取决于两个字的距离 m − n（Day 5）。T 的 q 按 7 转，R 的 k 按 0 转，距离 7，对了。

**因果 mask：** 以前 q、k 一样多，mask 是 T × T 的下三角。现在新来 t_q 个字，加上缓存一共 t_k 个，打分矩阵是 t_q × t_k。新来的字排在最后：第 i 行是位置 t_k − t_q + i，能看第 0 到 t_k − t_q + i 个字。

例子：缓存里有 3 个字（位置 0、1、2），又来了 2 个（位置 3、4）。`causal_mask(2, 5)`：

| | 位置 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 位置 3 | 1 | 1 | 1 | 1 | 0 |
| 位置 4 | 1 | 1 | 1 | 1 | 1 |

- 就是把下三角的对角线往右挪 t_k − t_q = 3 格：`torch.ones(t_q, t_k).tril(diagonal=t_k - t_q)`。`tril(diagonal=d)` 留下第 j 列 ≤ 第 i 行 + d 的格子。
- t_q = t_k（预填充）：d = 0，就是 Day 3 的下三角。
- t_q = 1（解码）：只有一行，全是 1。新来的字排在最后，什么都能看。
- 一次来好几个字（比如前文太长，分几段预填充）时，mask 才真正用得上。

### 1.4 hook：把残差流读出来（3 分钟）

**残差流（Day 2）：** Embedding 出来是 x₀；第 i 层在上面加东西：x_i = x_{i−1} + 注意力 + MLP；最后 RMSNorm、乘 LM Head 得到 logits。每一层出口都是一个 [B, T, 128] 的张量，所有层都往这一条"流"里写。

**hook：** 不改模型的代码，在某个模块算完时，让 PyTorch 顺便调用一下我们的函数。

```python
saved = []
def save(module, inputs, output):      # 模块、它的输入（一个 tuple）、它的输出
    saved.append(output)

handle = model.blocks[2].register_forward_hook(save)
model(idx)          # 第 3 层（blocks[2]）一算完，PyTorch 就调用 save
handle.remove()     # 用完摘掉，不然以后每次都调用
```

- hook 函数返回 None：输出不变，只是"看"。返回一个张量：用它**代替**这个模块的输出（1.5 节）。
- 今天挂在 `model.embed` 和每个 `model.blocks[i]` 上，一次记下 7 个：Embedding 出来的 1 个，加上 6 层出口各 1 个。

**每一层在"想"什么：** 把第 i 层出口的残差流直接接上最后的 RMSNorm 和 LM Head，就当模型在这一层就停了，看它会猜哪个字。这叫 **logit lens**。实验 3 的一个例子，"hear me spea" 的下一个字：

| 读哪儿 | P(k) | 最可能的字 |
|---|---|---|
| Embedding | 0.00 | a 1.00 |
| 第 1 层 | 0.01 | r 0.93 |
| 第 2 层 | 0.01 | r 0.76 |
| 第 3 层 | 0.28 | r 0.35，k 0.28 |
| 第 4 层 | 0.84 | k 0.84 |
| 第 5、6 层 | 0.99 | k 0.99 |

- **Embedding 那一行猜的是 a，就是当前这个字。** 只看到当前的字，又共享权重：Norm(E[a]) 和 E[a] 自己的点积最大（Day 1 讲共享权重时说过）。
- **第 1–3 层猜 r：** "ea" 后面常接 r（hear、near、year）。只看了最后几个字。
- **第 4 层换成 k：** 要看出是 "spea"，再加上前面的 "hear me"，才想到 speak。
- 中间层没被训练成"拿去接 LM Head"，所以这只是个近似。可所有层共用一条残差流，读出来的东西往往说得通。

### 1.5 改残差流：加一个方向（2 分钟）

**找一个方向。** 剧本里说话人的名字单独一行，全大写，后面跟冒号：

```
ROMEO:
I do not know what you mean, my good lord.
```

在训练集的前 30 万个字上，记下第 2 层出口的残差流，分两组：

- A：人名行里的大写字母（R、O、M、E、O），15,256 个。
- B：台词里的小写字母，204,319 个。

**v = A 组的平均 − B 组的平均**，也是 128 维，叫它"人名方向"。

**先读：** 验证集（训练时没见过）里每个位置的残差流，减掉两组平均值的中点，投影到 v 上（点乘 v 的单位向量）。人名字母 96% 是正的，台词字母 99.9% 是负的。第 2 层的残差流里，"我在人名行里"这件事是看得出来的。

**再改：** 挂一个 hook，第 2 层出口每个位置都加上 α × v。α = 1 正好把台词字母的平均搬到人名字母的平均那儿。看 "…my good " 的下一个字：

| α | P(大写字母) | 最可能的字 |
|---|---|---|
| 0（不加） | 0.15 | l 0.55（lord） |
| 0.5 | 0.25 | l 0.59 |
| 1 | 0.90 | I、G、L、P、E，都是大写 |
| 1.5 | 1.00 | I 0.53，O 0.18 |

这叫 **activation steering**（激活引导）：不改参数，只在推理时往残差流里加一个方向，就能改变模型的行为。研究大模型的人就这样找"诚实""拒绝""某个话题"对应的方向。

### 1.6 快问快答（1 分钟，挑 2–3 道问）

1. 前面已经有 100 个字，要生成第 101 个。不用缓存，要喂进模型几个字？用缓存呢？
2. 为什么缓存 k、v，不缓存 q？
3. 缓存里的 k 是 RoPE 之前的还是之后的？`repeat_kv` 之前的还是之后的？
4. 缓存里有 10 个字，又来 3 个。`causal_mask(3, 13)` 第 0 行有几个 True？
5. 新来的字在位置 10，cos、sin 表用哪一行？
6. hook 函数返回 None 和返回一个张量，有什么区别？
7. logit lens 读 Embedding 出来的残差流，为什么总是猜当前这个字？

<details>
<summary>答案</summary>

1. 不用缓存喂 100 个（整段）；用缓存喂 1 个（新抽出来的那个字）。
2. 以前位置的 q 已经用完了，以后没人再用；以前位置的 k、v，以后每个新字都要来查。
3. RoPE 之后（转好了，以后不用再转）；`repeat_kv` 之前（只存 2 个头，省 4 倍）。
4. 11 个：第 0 行是位置 10，能看位置 0–10。
5. 第 10 行（从 0 数）。
6. 返回 None，输出不变，只是"看"；返回张量，就用它代替这个模块的输出。
7. 这时只有当前这个字的 Embedding，又共享权重：logits = Norm(E[当前字]) · E[每个字]，和自己的点积最大。

</details>

---

## 二、写代码（16 分钟）

打开 `day7_skeleton.py`，把 4 个 TODO 填完。

**规则：**

- 前几天的规则照旧：不能用 `F.scaled_dot_product_attention`、现成的 softmax、`nn.Linear`。
- `generate_cached` 里不能调用 `model.generate`，要自己写循环。
- hook 用 PyTorch 的 `register_forward_hook`。
- 每写完一个 TODO，删掉那一行 `raise NotImplementedError`。

建议节奏：TODO 1 用 3 分钟，TODO 2 用 5 分钟，TODO 3 用 3 分钟，TODO 4 用 5 分钟。

### TODO 1：`causal_mask`、`KVCache.update`（3 分钟）

```python
def causal_mask(t_q, t_k, device=None):
    return torch.ones(t_q, t_k, dtype=torch.bool, device=device).tril(diagonal=t_k - t_q)


class KVCache:
    def update(self, layer, k, v):
        if self.k[layer] is not None:
            k = torch.cat([self.k[layer], k], dim=-2)
            v = torch.cat([self.v[layer], v], dim=-2)
        self.k[layer], self.v[layer] = k, v
        return k, v
```

- `causal_mask` 就是 1.3 节那张表。写完拿 `causal_mask(2, 5)` 对一下。
- **坑 1：** 对角线不挪（`.tril()`）。一次只来一个字时，第一行只剩第 0 格是 True，新来的字只能看到第 0 个字。
- **坑 2：** 接反了，`torch.cat([新的, 存着的])`。一个一个喂时碰巧没事：新来的字什么都能看，打分、加权求和不管顺序（RoPE 在存之前就转好了）。一次喂好几个字时就错了：mask 是按位置挡的，顺序一反就挡错了字。测试会直接查顺序。
- **坑 3：** 只返回接好的，忘了存回 `self.k[layer]`。下一步缓存里还是旧的。
- `__init__`、`length` 是现成的。缓存是空的时候，`self.k[layer]` 是 None。

### TODO 2：带缓存的 `MultiHeadAttention.forward`（5 分钟）

前 4 行（`start` 和 q、k、v）是现成的，接着写：

```python
if self.rope:
    cos, sin = rope_cos_sin(start + x.shape[1], self.head_dim, self.rope_base)
    cos, sin = cos[start:].to(x.device), sin[start:].to(x.device)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
if cache is not None:
    k, v = cache.update(layer_idx, k, v)
n_rep = self.n_heads // self.n_kv_heads
out, _ = attention(q, repeat_kv(k, n_rep), repeat_kv(v, n_rep))
return self.o_proj(merge_heads(out))
```

- 和 Day 6 比只多两处：cos、sin 取 `[start:]`；中间插一句 `cache.update`。`cache` 是 None 时，`start = 0`，和 Day 6 一模一样。
- **顺序：** 先转（RoPE），再存（`cache.update`），再复制（`repeat_kv`）。
- **坑 1：** RoPE 不挪：`rope_cos_sin(x.shape[1], …)`，新来的字都当成从位置 0 开始。测试会先关掉 RoPE 试一次：关掉时对、打开就错，就是这里。
- **坑 2：** 先存再转。缓存里存的是没转过的 k，每一步都得把整段缓存再转一遍。要是只转新来的那一个，结果就错了。
- **坑 3：** 先 `repeat_kv` 再存。结果一样，可缓存大了 4 倍。测试会查缓存里的 k 是不是 2 个头。
- **坑 4：** 忘了 `.to(x.device)`。CPU 上没事，模型放到 GPU、MPS 上就报错：cos、sin 在 CPU 上，q、k 在 GPU 上。

`attention` 是现成的：Day 3 的注意力，mask 换成 `causal_mask(t_q, t_k)`。`Block`、`MinimalLM` 也是现成的，只是把 `cache` 和第几层（`layer_idx`）一路传下去。

### TODO 3：`generate_cached`（3 分钟）

```python
cache = KVCache(len(model.blocks))
logits = model(idx, cache)                                  # 预填充：整段前文过一遍，缓存就满了
for _ in range(max_new_tokens):
    probs = stable_softmax(logits[:, -1, :], temperature)
    nxt = torch.multinomial(probs, 1)                        # [B, 1]
    idx = torch.cat([idx, nxt], dim=1)
    logits = model(nxt, cache)                               # 解码：只喂新来的这一个字
return idx
```

- 抽字的写法和 Day 1 的 `generate` 一样，随机数用的顺序也一样。所以随机种子一样时，两个写出来的字一个不差。测试就这样查。
- **坑 1：** 循环里写成 `model(idx, cache)`，又把整段喂了一遍。缓存里的字越存越多，结果全错。测试会数每次喂了几个字。
- **坑 2：** 在循环里新建 `KVCache`。每一步缓存都是空的，前文全丢了。
- 最后一次 `model(nxt, cache)` 算出的 logits 没用上，白算了一步。想省掉也行，测试允许调用 30 或 31 次。

### TODO 4：`capture_residuals`、`add_to_residual`（5 分钟）

```python
def capture_residuals(model, idx):
    saved = []
    def save(module, inputs, output):
        saved.append(output)
    handles = [model.embed.register_forward_hook(save)] + [blk.register_forward_hook(save) for blk in model.blocks]
    try:
        model(idx)
    finally:
        for h in handles:
            h.remove()
    return saved


def add_to_residual(model, layer, vec):
    target = model.embed if layer == 0 else model.blocks[layer - 1]
    return target.register_forward_hook(lambda module, inputs, output: output + vec)
```

- `saved` 的顺序就是模块算完的顺序：先 Embedding，再第 1、2、……层。
- **坑 1：** 忘了 `remove`。hook 一直挂着，以后每次调用模型，`saved` 那个旧列表都会被追加。
- **坑 2：** `remove` 没放在 `finally` 里。模型中途出错（比如字的编号超出范围），hook 就摘不掉了。测试会故意让它出错，再查 hook 摘没摘。
- **坑 3：** hook 函数里写了 `output + vec`，可没有 `return`。返回 None，输出不变，等于没加。
- **坑 4：** 层数差一。第 1 层是 `blocks[0]`，第 0 层是 Embedding。测试会认出加到了哪一层。
- 写成 `output += vec`、不返回，测试也能过：原地改了输出，效果一样。可原地修改有时会出问题：要是这个输出反向传播时还要用（比如 sigmoid 的输出），训练时就报错。还是 `return output + vec` 清楚。
- `vec` 要和模型在同一个设备上。

`load_model` 是现成的：读 Day 6 存下的参数和结构，放到设备上。

---

## 三、验收（3 分钟）

```bash
pytest -v test_day7.py
```

| 测试 | 检查什么 |
|---|---|
| `test_causal_mask` | TODO 1：1.3 节的 2 × 5；t_q = t_k 时是下三角；只来一个字时全是 True |
| `test_kv_cache_update` | TODO 1：接在字数那一维后面，没接反；存回去了；别的层不动 |
| `test_attention_with_cache_matches_full` | TODO 2：分 6 次喂（5、1、1、1、1、3 个字）和一次喂完，输出一样（关掉、打开 RoPE 各试一次）；不传 cache 时和 Day 6 一样；缓存里是转过的、2 个头的 k |
| `test_model_with_cache_matches_full` | 整个模型：先喂 7 个、再一个一个喂，logits 和一次算完一样；Day 6 训练好的模型也一样 |
| `test_generate_cached_matches_generate` | TODO 3：随机种子一样，和 `model.generate` 写出来的字一个不差（温度 1 和 0.5）；第一次喂整段前文，之后每次只喂 1 个字，用的是同一个缓存 |
| `test_capture_residuals` | TODO 4：层数 + 1 个；每一个都对得上；最后一个接上 norm_f 和 LM Head 就是 logits；hook 都摘掉了，出错时也摘掉了 |
| `test_add_to_residual` | TODO 4：第 0、1、2 层各加一次，和手算的一样，加错了层会说加到了哪层；摘掉以后恢复原样；挂着 hook 时，缓存照样存满，有缓存和没缓存的 logits、生成的字都一样 |
| `test_no_forbidden_apis` | 规则：没有用现成的注意力、softmax、线性层；`generate_cached` 里没有调用 `model.generate` |
| `test_runs_on_accelerator` | 有 GPU 或 MPS 时：用缓存算的 logits 和 CPU 上一样；`generate_cached`、`add_to_residual` 都能用。没有就跳过 |

9 个全部通过（没有 GPU 时 8 个通过、1 个跳过）后继续。

---

## 四、实验（10 分钟）

> **停一下，先猜：** 跑之前先猜三件事，写下来再对答案。
> 1. 生成 1000 个字，喂进模型的字少了 500 倍。实际能快多少倍？
> 2. "hear me spea" 的下一个字是 k。第几层才能看出来？
> 3. 把"人名方向"加进第 2 层，模型会写出什么？

```bash
python run_day7.py
```

约 3 分钟，可以边跑边讲。有 GPU 或 MPS 时，实验 2 在 CPU 和 GPU（MPS）上各测一次。下面是参考答案在一台 Mac（Apple 芯片）上的实际输出。秒数每台机器都不一样，别的数应该一模一样。

**0. 手算的例子。**

```
0. 手算的例子
   带偏移的因果 mask：缓存里已经有 3 个字（位置 0、1、2），又来了 2 个（位置 3、4）
   causal_mask(2, 5)：行是新来的字，列是它能看的所有字（1 = 能看）
     位置 3：[1, 1, 1, 1, 0]
     位置 4：[1, 1, 1, 1, 1]

   KV 缓存有多大：每个字每层存 k、v 各 2 个头 × 16 个数，6 层一共 2 × 6 × 2 × 16 = 384 个数
     float32 每个数 4 字节：每个字 1,536 字节，1000 个字 1.54 MB（模型本身 4.27 MB）
     如果先复制成 8 个头再存：6.14 MB，是 4 倍
```

- 就是 1.3 节的表和 1.2 节的算式。

**1. 有缓存和没缓存，算出来的一样吗？**

```
1. 有缓存和没缓存，算出来的一样吗？（参数 1,067,712 个，6 层）
   验证集的一段 128 个字：
     不用缓存：整段一次算完
     用缓存：先喂前 64 个字，再一个一个喂后 64 个
     两种算法的 logits 最多差 1.1e-05（logits 本身在 ±14 以内）
     每个位置最可能的下一个字：128/128 个一样
     缓存里存了多少：第 0 层的 k 是 [1, 2, 128, 16]（batch，KV 头，字数，head_dim）

   从 'ROMEO:\n' 开始生成 120 个字，随机种子一样：
     一个字不差：True
     ROMEO:
     Thy father have you made a merry brother,
     Therefore humble thither records of bleed
     For soul him; that's your way, a whi
```

- **logits 最多差 1e-5，不是 0：** 两种算法做加法的顺序不一样（一次算 128 个字，和一次算 1 个字，矩阵乘法内部分块不同），float32 的舍入误差不一样。128 个位置最可能的字都一样。
- **生成的字一个不差：** 每一步抽字用的概率只在小数点后五六位上不一样，同样的随机数，抽到的是同一个字。
- **为什么只写 120 个字：** 前文 7 个 + 120 个 = 127 个，不超过训练时的 128。再长，模型没见过那么远的距离（Day 6），就开始乱。

**2. 快多少？**

```
2. 快多少？从 'ROMEO:\n'（7 个字）开始，生成 N 个字
   设备：cpu
     N             不用缓存          用缓存    快了    一样
     100            0.56 秒         0.20 秒  2.7 倍    True
     500           10.34 秒         1.83 秒  5.6 倍    True
     1000          39.01 秒         4.15 秒  9.4 倍    True
   设备：mps
     N             不用缓存          用缓存    快了    一样
     100            2.39 秒         1.00 秒  2.4 倍    True
     500           15.73 秒         6.90 秒  2.3 倍    True
     1000          38.65 秒        11.89 秒  3.2 倍    True
   生成 1000 个字，喂进模型的字一共多少个：不用缓存 506,500（7 + 8 + … + 1006），用缓存 1,006
```

- **喂进去的字少了 500 倍，CPU 上只快了 9 倍多。** 每一步还有很多和字数无关的开销：Python 循环、每层十几次小矩阵乘法的调用。这个模型太小（128 维），这些开销比真正的计算还多。注意力那部分也省不掉：新来的字要和前面所有的字打分。
- **字数多 10 倍，不用缓存慢了 70 倍左右，用缓存慢了 20 倍左右。** 不用缓存，每一步都算整段，总时间大约和字数的平方成正比。用缓存理想情况下和字数成正比，可 `torch.cat` 每一步都把整个缓存复制一遍，越长越慢。真正的推理框架会先开好一大块内存，往里写，不复制。
- **Mac 上 MPS 反而比 CPU 慢：** 一次只生成 1 个字，每一步的计算很小，GPU 每次启动的开销占了大头。大模型、一次生成很多条时，GPU 才占优。
- **两种方法写出来的字都一样（最后一列）。** 只要随机种子一样，缓存只改变快慢，不改变结果。

**3. 读残差流。**

```
3. 读残差流：每一层出口的残差流，直接接上最后的 RMSNorm 和 LM Head，看它会猜哪个字
   ' further, hear me spea' 的下一个字，正确答案 'k'
     Embedding  P(k) = 0.00    最可能的 3 个：a 1.00  e 0.00  o 0.00
     第 1 层    P(k) = 0.01    最可能的 3 个：r 0.93  d 0.02  g 0.01
     第 2 层    P(k) = 0.01    最可能的 3 个：r 0.76  y 0.05  c 0.05
     第 3 层    P(k) = 0.28    最可能的 3 个：r 0.35  k 0.28  i 0.13
     第 4 层    P(k) = 0.84    最可能的 3 个：k 0.84  s 0.07  i 0.03
     第 5 层    P(k) = 0.99    最可能的 3 个：k 0.99  r 0.00  s 0.00
     第 6 层    P(k) = 0.99    最可能的 3 个：k 0.99  r 0.01  l 0.00
   'w what you mean.\n\nJULI' 的下一个字，正确答案 'E'
     Embedding  P(E) = 0.00    最可能的 3 个：I 1.00  E 0.00  O 0.00
     第 1 层    P(E) = 0.07    最可能的 3 个：I 0.76  N 0.10  E 0.07
     第 2 层    P(E) = 0.18    最可能的 3 个：I 0.61  E 0.18  N 0.07
     第 3 层    P(E) = 0.48    最可能的 3 个：E 0.48  I 0.21  N 0.10
     第 4 层    P(E) = 0.45    最可能的 3 个：E 0.45  a 0.29  I 0.11
     第 5 层    P(E) = 0.94    最可能的 3 个：E 0.94  a 0.03  p 0.01
     第 6 层    P(E) = 1.00    最可能的 3 个：E 1.00  N 0.00  M 0.00
   'eo! wherefore art thou' 的下一个字，正确答案 ' '
     Embedding  P(␣) = 0.00    最可能的 3 个：u 1.00  o 0.00  r 0.00
     第 1 层    P(␣) = 0.00    最可能的 3 个：g 0.60  s 0.14  r 0.08
     第 2 层    P(␣) = 0.00    最可能的 3 个：g 0.69  s 0.09  u 0.04
     第 3 层    P(␣) = 0.00    最可能的 3 个：g 0.87  n 0.04  r 0.01
     第 4 层    P(␣) = 0.07    最可能的 3 个：g 0.73  ␣ 0.07  n 0.05
     第 5 层    P(␣) = 0.13    最可能的 3 个：g 0.63  ␣ 0.13  r 0.06
     第 6 层    P(␣) = 0.76    最可能的 3 个：␣ 0.76  , 0.12  ? 0.04
```

- **"spea"：** 第 1–3 层都猜 r（"ea" 后面常接 r），第 4 层才换成 k。光看最后几个字不够，要看出是 "hear me spea"。
- **"JULI"：** 第 1–2 层猜 I，第 3 层 E 追上来，第 5 层 E 已经 0.94。前文里有 ROMEO，后面的 JULI 多半是 JULIET。
- **"wherefore art thou"：** 一直猜 g（thought？），最后一层才改成空格（0.76）。前面每一层都没想好，最后一层翻了过来。
- 第 0 行都是当前这个字自己（a、I、u）：1.4 节说过，只有 Embedding 时，和自己的点积最大。

**4. 改残差流。**

```
4. 改残差流：第 2 层
   训练集前 30 万个字：人名行里的大写字母 15,256 个，台词里的小写字母 204,319 个
   人名方向 v = 两组残差流平均值的差。长度 8.1；一个位置的残差流平均长度 16.4
   先读：验证集前 5 万个字，每个位置的残差流投影到 v 上（减掉两组的中点，正的像人名，负的像台词）
     人名行里的大写字母：平均 +3.2，96% 是正的
     台词里的小写字母：  平均 -4.0，99.9% 是负的

   再改：每个位置第 2 层出口都加上 α × v，看 't you mean, my good ' 的下一个字
     α        P(大写字母)   最可能的 5 个
     0               0.15   l 0.55  f 0.06  s 0.05  L 0.04  c 0.03
     0.5             0.25   l 0.59  L 0.07  C 0.03  P 0.03  c 0.02
     1               0.90   I 0.15  G 0.10  L 0.10  P 0.08  E 0.08
     1.5             1.00   I 0.53  O 0.18  L 0.06  E 0.06  G 0.04
     2               1.00   I 0.63  O 0.21  L 0.04  E 0.04  A 0.02
   去掉 hook 以后又回到原样：P(大写字母) = 0.15

   接着生成 80 个字（随机种子一样，温度 0.8）：
     α = 0：'contract.\n\nARCHBISHOP OF GAUNT:\nAy, in the strenges of Buckingham,\nThat the othe'
     α = 1：'LunIZENENIA:\nWhy:\nLeTHURD:\nTen:\nAy, I wINIUS:\nBe you are.\n\nKING EDWARD IV:\nSomY '
     α = 2：'I:\nNARUTUS:\nROLIXI:\nWeLHELLIURE:\nULINIUS:\nVIRLIUMERLARIO:\nOLINUS:\nGrURIO:\nKIRIOL'

总共用时 164 秒
```

- **先读：** 在没见过的验证集上，人名字母 96% 投影是正的，台词字母 99.9% 是负的。一个方向就分开了两类，说明第 2 层的残差流里确实有"现在在人名行里"这个信息。
- **再改：** α = 0.5 时变化不大（0.15 → 0.25）；α = 1 时跳到 0.90，最可能的 5 个字全是大写；α = 1.5 以后就是 1.00。去掉 hook，又回到 0.15。
- **生成：** α = 0 时正常写台词。α = 1 时台词里混进了人名和冒号。α = 2 时一行接一行全是编出来的人名，每个都以冒号结尾：模型以为自己一直在人名行里。
- 模型的参数一个没动，只是推理时往第 2 层的残差流里加了一个 128 维的向量。

---

## 五、收尾讨论（2 分钟）

**今天学到了什么？**

- KV 缓存：因果 mask 让前面字的 k、v 永远不变，存起来，新来一个字只算它自己。先转再存、复制之前存；RoPE 和 mask 都要从缓存的长度开始数。
- 缓存只改变快慢，不改变结果：随机种子一样，写出来的字一个不差。
- hook：不改模型代码，读出、改写中间的残差流。
- 模型里面不是黑箱：逐层读，看得到答案在哪一层冒出来；找到一个方向，加进去，就能改它的行为。

**这一周：**

| 天 | 写了什么 | val loss |
|---|---|---|
| 1 | 分词器、Embedding、LM Head、softmax、生成循环 | 2.49（Bigram） |
| 2 | 线性层、RMSNorm、SwiGLU、残差 | 2.49 |
| 3 | 因果注意力 | 2.37 |
| 4 | 多头、GQA、QK-Norm | 2.35 |
| 5 | RoPE | 1.82 |
| 6 | 交叉熵、三种归一化放法、学习率表、梯度裁剪，叠 6 层 | 1.55 |
| 7 | KV 缓存、hook | （不训练） |

一个 Llama / OLMo 2 结构的语言模型，从分词到生成，每一行都是自己写的。和真的大模型比，只是小：OLMo 2 1B 有 16 层、d_model = 2048，参数是我们的 1000 多倍，训练数据也多得多。

**加餐：** 把 OLMo 2 1B 的权重装进自己写的模型（`norm_pos="olmo2"`），logits 和 Hugging Face 的实现对齐。

---

## 课后（可选）

- 《Fast Transformer Decoding: One Write-Head is All You Need》（Shazeer, 2019）：KV 缓存为什么吃内存，多个 Q 头共用一份 K、V（GQA 的前身）。
- 《Efficient Memory Management for Large Language Model Serving with PagedAttention》（Kwon 等, 2023）：vLLM 怎么管理很多条序列的 KV 缓存。
- 《interpreting GPT: the logit lens》（nostalgebraist, 2020）：一篇博客，logit lens 就出自这里。
- 《Steering Language Models With Activation Engineering》（Turner 等, 2023）：往残差流里加一个方向来改变模型的行为。
- `day7_guide.html`：参考答案逐行精讲。

**动手试试：**

1. 换一层：`run_day7.py` 里 `LAYER = 2` 改成 1、4、6（方向也在那一层找）。要多大的 α，P(大写字母) 才过 0.9？
2. 反过来加：前文换成 `"ROMEO:\nI do not know what you mean.\n\n"`（下一行本该是人名），α 取 −1、−2。模型还写人名吗？
3. 自己找一个方向：比如"问句里的字"减"陈述句里的字"，加进去，看模型是不是更爱写问号。
4. Day 6 生成时只看最近 128 个字。有了缓存，还能这样截断吗？

<details>
<summary>参考结果</summary>

1. 我们试过：每一层都在 α = 1 到 1.5 之间过 0.9。第 1、2、3、5、6 层 α = 1 时已经是 0.90–0.96，第 4 层要 1.5（0.97）。每一层的方向都是在那一层找的，长短跟着残差流变，所以 α 差不多。
2. α = 0 时下一个字是大写的概率是 1.00，接着写 "LEONTES:"。α = −1 时还是写人名，可写成了 "Clown:"：大写开头、后面小写的那种名字。α = −2 时 P(大写字母) 降到 0.04，最可能的是换行，接着写出来的是一串小写的乱字。
3. 没有标准答案。提示：用 `labels()` 那样的函数给每个字分组，`collect()` 收集残差流，两组平均值相减。
4. 不能直接截。截断以后，窗口里第一个字的位置变成了 0，后面的字看到的前文也变了，每一层的 k、v 都要重算，缓存里存的全作废。只扔掉最老的 k、v、别的不动（滑动窗口），是另一种算法，结果和"截断后整段重算"不完全一样。真正的大模型训练时就用很长的上下文（OLMo 2 是 4096），不用截。

</details>
