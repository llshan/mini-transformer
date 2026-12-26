# Day 4：多头注意力、GQA、QK-Norm

> 45 分钟。Day 3 的注意力只有一个头：每个位置一次只能按一种标准去前文里找。今天把它拆成 8 个头，再加上现代模型都在用的两个改进：几个 Q 头共用一份 K、V（GQA），省下生成时的显存；给 q、k 加上 RMSNorm（QK-Norm），不让打分失控。
> 先说结果：8 个头确实分了工，loss 却只从 2.37 降到 2.35，原因留到课后思考题。GQA 让每个字要存的 K、V 少了 3/4，loss 几乎不变。学习率调大 10 倍时，不加 QK-Norm 的打分涨到几千，加了以后一直在 15 以内。

## 今天结束时

- 能讲清楚为什么要多个头：一次 softmax 只能得到一种加权平均，8 个头就能同时按 8 种标准去找。
- 会拆头、合头，说得出每一步的形状：`[B, T, D]` → `[B, H, T, hd]` → `[B, T, D]`。拆头不增加参数。
- 会算 KV 缓存：Llama 3.1 8B 存满 128K 个 token 要 16 GiB；如果每个 Q 头都有自己的 K、V，要 64 GiB。
- 亲手写出 4 个部件：拆头与合头、`repeat_kv`、带 GQA 和 QK-Norm 的多头注意力、KV 缓存公式。前向和梯度与 `nn.MultiheadAttention`、`F.scaled_dot_product_attention(enable_gqa=True)` 一致。
- 训练后看到三件事：
  - 8 个头分了工：一个专找前面的 'q'，一个专找标点。
  - GQA（8 个 Q 头配 2 个 KV 头）的 loss 是 2.345，和 8 个头的 2.341 几乎一样，KV 缓存只有 1/4。
  - 学习率 3e-2 时，Day 3 的单头模型打分涨到 5,672，loss 3.14；加上 QK-Norm，打分 10，loss 2.62。

## 课前（可选，不占 45 分钟）

- 3Blue1Brown 深度学习系列第 6 章《Attention in transformers, step-by-step》的后半段：多个头并行。
- 《GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints》（Ainslie 等, 2023）开头的示意图：一张图看懂普通多头、GQA、MQA 的区别。

## 准备

```bash
cd mini-transformer
git pull                  # 拿到今天的文件
source .venv/bin/activate
```

| 文件 | 用途 |
|---|---|
| `day4_skeleton.py` | 今天要填的 4 个 TODO |
| `test_day4.py` | 验收测试 |
| `train_day4.py` | 训练和实验，现成的，不用写 |
| `solutions/day4_solution.py` | 参考答案，写完或卡住再看 |
| `day4_codelab.ipynb` | 同样的内容做成 codelab，二选一 |
| `docs/day4_guide.html` | 课后看：参考答案逐行精讲，带互动图解 |

Day 1–3 的部件（分词器、Embedding、softmax、线性层、RMSNorm、SwiGLU、Day 3 的 `attention`）直接从参考答案导入，今天的结果不受前几天代码的影响。

## 时间安排

| 时间 | 做什么 |
|---|---|
| 0–12 分钟 | 白板：为什么要多个头、拆头与合头的形状、KV 缓存与 GQA、QK-Norm。不碰键盘 |
| 12–35 分钟 | 写代码：4 个 TODO |
| 35–38 分钟 | 跑测试 |
| 38–45 分钟 | 训练和实验（脚本约 70 秒，边跑边讲），收尾讨论 |

白板只讲正文。折叠起来的"课后读"课上跳过，留到课后自己看。

---

## 一、白板（12 分钟）

### 1.1 一个头不够（2 分钟）

Day 3 的注意力，每个位置只有一个 q，做一次 softmax，得到一种加权平均。也就是说，一次只能按一种标准去找。

可是一个位置往往想同时知道好几件事。还是看 'u'：

- 前面有没有 'q'？有的话，当前多半是 "qu" 里的那个 u，下一个字多半是 e、i、a。
- 前面有没有 'o'？"ou" 后面最常接的是空格和 r（you、thou、your），和 "qu" 完全不一样。
- 这是不是一句话的开头？

一个头要么把注意力集中在 q 上，要么集中在 o 上，要么摊平了各看一点，没法同时把几件事都看清楚。

**办法：** 把 D = 64 维切成 8 份，每份 8 维，各做各的注意力。每个头有自己的 q、k、v，按自己的标准去找，取回自己的结果。8 个头的结果拼起来还是 64 维，再过 `o_proj` 混合一下，加回残差流。

打个比方：Day 3 是全体开一个大会，一次只能讨论一个问题。今天分成 8 个小组，每组讨论自己的问题，最后汇总。

第四部分的实验 2 会看到，训练出来的 8 个头真的分了工：

| 头 | 当前字是 'u' 时最想看 | 当前字是空格时最想看 |
|---|---|---|
| 头 4 | **'q'** | 逗号、分号 |
| 头 0 | **'o'**、'f'、'r' | 大写字母 |
| 头 1 | 'I'、'i' | **冒号、句号、问号、感叹号** |

### 1.2 拆头与合头（3 分钟）

拆头不需要新的参数。`q_proj` 还是那个 D × D 的矩阵，只是把它输出的 64 维**看成** 8 段，每段 8 维：

```
x [B, T, D]
  │ q_proj（和 Day 3 一样，D × D）
  ▼
q [B, T, D]
  │ view(B, T, H, hd)          最后一维切成 H 段，每段 hd = D / H 维
  ▼
  [B, T, H, hd]
  │ transpose(1, 2)            把"头"挪到 T 前面
  ▼
  [B, H, T, hd]
  │ attention（Day 3 写的，一行都不用改）
  │   打分 [B, H, T, T]：每个头一张 T × T 的表
  ▼
out [B, H, T, hd]
  │ transpose(1, 2)，reshape(B, T, D)   合头：拼回 64 维
  ▼
  [B, T, D]
  │ o_proj（D × D）            把 8 个头取回的东西混合起来
  ▼
输出 [B, T, D]
```

一个能手算的例子：D = 6，拆成 3 个头，每个头 2 维。

| | 位置 0 的向量 | 位置 1 的向量 |
|---|---|---|
| 拆头之前 | [0, 1, 2, 3, 4, 5] | [6, 7, 8, 9, 10, 11] |
| 头 0 | [0, 1] | [6, 7] |
| 头 1 | [2, 3] | [8, 9] |
| 头 2 | [4, 5] | [10, 11] |

- **为什么要 transpose：** Day 3 的 `attention` 只在最后两维 `[T, d]` 上算，前面的维度都当成 batch。把形状变成 `[B, H, T, hd]`，每个头就各算各的，一行代码都不用改。
- **不能直接 `view(B, H, T, hd)`：** 形状一样，但数据是按 `[B, T, D]` 的顺序排的，这样切会把不同位置的数混进同一个头。
- **每个头除以 √hd = √8。** Day 3 的 `attention` 用的是 `q.shape[-1]`，自动就对了。
- **参数量不变，还是 4D²。** 乘法次数也一样：8 个头各算 8 维的点积，加起来还是 64 维。多出来的是打分表：8 个头就有 8 张 T × T 的表，`[32, 8, 64, 64]` 共 100 万个数，是单头的 8 倍。所以 CPU 上 8 个头每步要 11 毫秒，单头不到 5 毫秒。

### 1.3 KV 缓存与 GQA（4 分钟）

**生成时要存什么。** Day 1 的生成循环每一步都把整段前文重新算一遍。Day 7 会改成：每一层、每个位置的 k、v 算出来以后存着，新来一个字时只算它自己的 q、k、v，再拿它的 q 去和存着的所有 k 打分。这就是 **KV 缓存**。

- 为什么只存 K、V，不存 Q？以前位置的 q 已经用完了；而以前位置的 k、v，以后每个新字都要来查。
- 要存多少：

$$\text{KV 缓存} = 2 \times \text{层数} \times \text{KV 头数} \times \text{head\_dim} \times \text{长度} \times \text{每个数的字节数}$$

  前面的 2 是 K 和 V 两份。bf16 每个数 2 字节。

**算一算（今天的验收）：**

| 模型 | 层 | Q 头 | KV 头 | head_dim | 上下文 | KV 缓存 | 每个 Q 头都有自己的 KV |
|---|---|---|---|---|---|---|---|
| Llama 3.1 8B | 32 | 32 | 8 | 128 | 131,072 | **16 GiB** | 64 GiB |
| OLMo 2 7B | 32 | 32 | 32 | 128 | 4,096 | 2 GiB | 2 GiB |
| OLMo 2 32B | 64 | 40 | 8 | 128 | 4,096 | 1 GiB | 5 GiB |

Llama 3.1 8B 的权重本身约 15 GiB。上下文拉满时，光一条序列的 KV 缓存就和整个模型差不多大。要是每个 Q 头都配自己的 K、V，就是模型的 4 倍。

**GQA（分组查询注意力）：** 让几个 Q 头共用一份 K、V。还是 Day 3 那张数据流图，换成 D = 64、8 个 Q 头、2 个 KV 头。拆头以后，每个头写成一个数字：q 有 8 个头 0–7；k、v 只有 2 个头 0、1，`repeat_kv` 把每个复制 4 份，正好和 8 个 Q 头一个对一个。

```
x ─┬─ q_proj ─► q_norm ─► split_heads ─────────────────────► 0 1 2 3 4 5 6 7 ─┐
   ├─ k_proj ─► k_norm ─► split_heads ─► 0 1 ─► repeat_kv ─► 0 0 0 0 1 1 1 1 ─┴─► scores = q @ kᵀ / √8
   │                                                                                  │  挡住右上角（填 −∞）
   │                                                                                  │  softmax
   │                                                                                  ▼
   │                                                                              weights
   └─ v_proj ───────────► split_heads ─► 0 1 ─► repeat_kv ─► 0 0 0 0 1 1 1 1 ───────► weights @ v
                                                                                      │  merge_heads
                                                                                      │  o_proj
                                                                                      ▼
                                                                                     输出
```

- 和 Day 3 比，打分、挡住右上角、softmax、乘 v 都没变。多出来的是拆头与合头（1.2 节）、QK-Norm 的 `q_norm`、`k_norm`（1.4 节），还有 GQA 的 `repeat_kv`。
- `q_proj` 输出 64 维，拆成 8 个头 [B,8,T,8]。`k_proj`、`v_proj` 只输出 2 × 8 = 16 维，拆成 2 个头 [B,2,T,8]，这两个矩阵也从 D × D 变成 D × 16，参数少了一点。
- `repeat_kv` 把每个 KV 头复制 4 份，排成 0 0 0 0 1 1 1 1：相邻的 4 个 Q 头一组，Q 头 0–3 用 KV 头 0，Q 头 4–7 用 KV 头 1。凑够 8 个头，再交给 Day 3 的 `attention`。
- 同一组的 Q 头还是各问各的问题，只是看的是同一套名牌（k）、取的是同一套内容（v）。
- 生成时缓存的是复制之前的 k、v，只有 2 个头，所以 KV 缓存从 8 份降到 2 份，省了 3/4。
- 极端情况：所有 Q 头共用 1 份 K、V，叫 MQA（Shazeer, 2019）。省得最多，但大模型上质量会下降。GQA（Ainslie 等, 2023）是折中：质量接近普通多头，速度接近 MQA。

| 模型 | Q 头 | KV 头 |
|---|---|---|
| OLMo 2 1B、7B、13B | 16、32、40 | 同 Q 头（普通多头） |
| OLMo 2 32B | 40 | 8 |
| Llama 3.1 8B、Qwen3 8B | 32 | 8 |

### 1.4 QK-Norm：不让打分失控（2 分钟）

Day 3 的 1.5 节：除以 √d，是假设 q、k 的每个数都在 1 左右，这样打分的标准差是 1。可训练过程中，`W_q`、`W_k` 可能越变越大，q、k 跟着变大，打分就会涨到几百、几千。打分一大，softmax 几乎只选一个位置，梯度几乎为 0，注意力就学不动了。学习率越大，越容易出现。（Day 3 把学习率从 1e-2 降到 3e-3，就是因为单头注意力用 1e-2 训不动。）

**办法：** 打分之前，先给 q、k 各做一次 RMSNorm：

```python
q = q_norm(q_proj(x))      # 每个数的均方根变回 1，再乘上可学习的权重
k = k_norm(k_proj(x))
v = v_proj(x)              # v 不用
```

- 不管 `W_q` 变得多大，归一化以后 q 都回到同样的大小。测试会检查：把 `W_q`、`W_k` 放大 100 倍，输出不变。
- 打分的大小交给 `q_norm`、`k_norm` 的权重来管，不会再不知不觉地失控。
- **OLMo 2 的做法：** 拆头之前，所有头一起做一次 RMSNorm，`q_norm` 的宽度是 n_heads × head_dim。Qwen3、Gemma 3 是拆头以后每个头单独做。今天跟 OLMo 2。

第四部分的实验 3 把学习率调大 10 倍（3e-2）：

| 训练 300 步 | val loss | 最大的打分 |
|---|---|---|
| 1 头（就是 Day 3 的模型） | 3.137 | 5,672 |
| 1 头 + QK-Norm | 2.622 | 10 |
| 8 头 | 2.558 | 1,073 |
| 8 头 + QK-Norm | 2.480 | 13 |

这不是小模型才有的问题。Wortsman 等（2023）专门研究过：大模型训练中"注意力打分越涨越大"导致的崩溃，在小模型上把学习率调大就能复现，加上 QK-Norm 就好了。实验 3 就是一个缩小版。

### 1.5 快问快答（1 分钟，挑 2–3 道问）

1. D = 64、8 个头时，每个头的 q 是几维？打分除以多少？
2. 拆成 8 个头，注意力层的参数多了多少？
3. 8 个 Q 头、2 个 KV 头，Q 头 5 用的是哪个 KV 头？
4. KV 缓存为什么只存 K、V，不存 Q？
5. 加了 QK-Norm，把 `W_q` 放大 10 倍，打分会变吗？

<details>
<summary>答案</summary>

1. 64 / 8 = 8 维，除以 √8 ≈ 2.83。
2. 一个都没多，还是 4D²。拆头只是把 64 维的输出看成 8 段。（加上 QK-Norm 会多 2 × 64 个归一化权重。）
3. 5 // 4 = 1，KV 头 1。
4. 新来的字要拿自己的 q 去和以前所有位置的 k 比、取它们的 v；以前位置的 q 不会再用到。
5. 不会。RMSNorm 会把 q 除以它自己的均方根，放大多少倍都抵消掉。

</details>

---

## 二、写代码（23 分钟）

打开 `day4_skeleton.py`，把 4 个 TODO 填完。

**规则：**

- 不能用 `F.scaled_dot_product_attention`、`nn.MultiheadAttention`、`torch.softmax` / `F.softmax` / `x.softmax`、`nn.Linear` / `F.linear`。
- 注意力直接调用 Day 3 的 `attention`，线性层用 `ManualLinear`，归一化用 Day 2 的 `RMSNorm`。
- 拆头、合头只用 `view`、`reshape`、`transpose`；复制 KV 头用 `repeat_interleave`。
- 每写完一个 TODO，删掉那一行 `raise NotImplementedError`。

建议节奏：TODO 1 用 5 分钟，TODO 2 用 3 分钟，TODO 3 用 12 分钟，TODO 4 用 3 分钟。

### TODO 1：`split_heads`、`merge_heads`（5 分钟）

```python
def split_heads(x, n_heads):          # [B, T, H * hd] -> [B, H, T, hd]
    B, T, _ = x.shape
    return x.view(B, T, n_heads, -1).transpose(1, 2)

def merge_heads(x):                   # [B, H, T, hd] -> [B, T, H * hd]
    B, H, T, hd = x.shape
    return x.transpose(1, 2).reshape(B, T, H * hd)
```

- **坑 1：** `x.view(B, n_heads, T, -1)`。形状对了，内容错了：不同位置的数混进了同一个头。测试会检查"头 1、位置 2 拿到的是不是位置 2 那个向量的第 3、4、5 个数"。
- **坑 2：** 合头时用 `view`。`transpose` 以后张量在内存里不再连续，`view` 会报错，要用 `reshape`。
- **坑 3：** 合头时忘了先 `transpose`，直接 `reshape(B, T, D)`。不报错，但不同位置的数又混在了一起。

### TODO 2：`repeat_kv`（3 分钟）

一行：`x.repeat_interleave(n_rep, dim=1)`。2 个 KV 头复制成 8 个，排成 0 0 0 0 1 1 1 1。

- **坑：** `x.repeat(1, n_rep, 1, 1)` 排成 0 1 0 1 0 1 0 1。形状一样，分组错了：Q 头 1 本该和 Q 头 0 一组，却用了 KV 头 1。在自己的模型里训练不出问题，但装不进 Llama、OLMo 2 训练好的权重（Hugging Face 用的是 0 0 0 0 1 1 1 1）。

### TODO 3：`MultiHeadAttention`（12 分钟）

**`__init__`：**

| 名字 | 是什么 | D = 64、8 个 Q 头、2 个 KV 头时的形状 |
|---|---|---|
| `q_proj` | `ManualLinear(D, n_heads * head_dim)` | [64, 64] |
| `k_proj`、`v_proj` | `ManualLinear(D, n_kv_heads * head_dim)` | [16, 64] |
| `o_proj` | `ManualLinear(n_heads * head_dim, D)` | [64, 64] |
| `q_norm` | `qk_norm` 为 True：`RMSNorm(n_heads * head_dim)`；否则 `nn.Identity()` | 64 个权重 |
| `k_norm` | `qk_norm` 为 True：`RMSNorm(n_kv_heads * head_dim)`；否则 `nn.Identity()` | 16 个权重 |

**`forward`：**

```python
q = split_heads(self.q_norm(self.q_proj(x)), self.n_heads)
k = split_heads(self.k_norm(self.k_proj(x)), self.n_kv_heads)
v = split_heads(self.v_proj(x), self.n_kv_heads)
n_rep = self.n_heads // self.n_kv_heads
out, _ = attention(q, repeat_kv(k, n_rep), repeat_kv(v, n_rep))
return self.o_proj(merge_heads(out))
```

- **坑 1：** 忘了 `repeat_kv`。q 有 8 个头，k 只有 2 个，打分时形状对不上，会报错。
- **坑 2：** `k_proj`、`v_proj` 也写成 D × D。能跑，但 GQA 什么都没省。
- **坑 3：** 拆头以后每个头单独归一化（Qwen3 的做法）。也是一种合理的设计，但和 OLMo 2 不一样，测试按 OLMo 2 检查。
- **坑 4：** 给 v 也做了归一化。QK-Norm 只管打分，v 是取回来的内容，不用管。

### TODO 4：`kv_cache_bytes`（3 分钟）

一行：`2 * n_layers * n_kv_heads * head_dim * seq_len * batch * bytes_per_value`。别忘了最前面的 2：K、V 是两份。

`Block` 和 `MinimalLM` 是现成的：和 Day 3 一样，只是注意力换成了多头。

---

## 三、验收（3 分钟）

```bash
pytest -v test_day4.py
```

| 测试 | 检查什么 |
|---|---|
| `test_split_merge_heads` | TODO 1：头 h 拿到每个位置向量里的第 h 段；合回去和原来一模一样 |
| `test_repeat_kv` | TODO 2：Q 头 i 用的是 KV 头 i // n_rep；和 Hugging Face 的写法一致 |
| `test_mha_matches_pytorch` | TODO 3：不加 GQA、不加 QK-Norm 时，参数量 4D²，前向和梯度都与 `nn.MultiheadAttention` 一致 |
| `test_gqa_with_qk_norm` | TODO 3：8 个 Q 头配 2 个 KV 头、加 QK-Norm 时，形状和参数量对，前向和梯度都与 `F.scaled_dot_product_attention(enable_gqa=True)` 一致 |
| `test_qk_norm_fixes_the_scale` | TODO 3：加了 QK-Norm，把 `W_q`、`W_k` 放大 100 倍，输出不变 |
| `test_multihead_is_causal` | TODO 3：多头、GQA 时，改最后一个字，前面不变；改第一个字，后面全变 |
| `test_kv_cache_bytes` | TODO 4：Llama 3.1 8B 存 8192 个字是 1 GiB；OLMo 2 7B 存 4096 个字是 2 GiB |
| `test_model_matches_day3_and_generates` | 1 个头、不加 QK-Norm 时，和 Day 3 的模型输出一模一样；GQA 的参数量；generate 能跑 |
| `test_no_forbidden_apis` | 规则：源码里没有用现成的注意力、softmax、线性层 |

9 个全部通过后继续。

---

## 四、训练与实验（5 分钟）

> **停一下，先猜：** 跑之前先猜三件事，写下来再对答案。
> 1. 8 个头比 1 个头能好多少？
> 2. 8 个 Q 头只配 2 个 KV 头，loss 会差多少？
> 3. 学习率调大 10 倍（3e-2），不加 QK-Norm 的模型会怎样？

```bash
python train_day4.py
```

CPU 上约 70 秒，可以边跑边讲。下面是参考答案在一台 Mac 上的实际输出。换一台机器，loss 的第三位小数可能不一样，这不说明代码写错了。学习率和 Day 3 一样，都是 3e-3。

**0. 手算的例子。**

```
0. 手算的例子
   x 的形状 (1, 2, 6)：位置 0 是 [0, 1, 2, 3, 4, 5]，位置 1 是 [6, 7, 8, 9, 10, 11]
   拆成 3 个头以后 (1, 3, 2, 2)：
     头 0：位置 0 [0, 1]，位置 1 [6, 7]
     头 1：位置 0 [2, 3]，位置 1 [8, 9]
     头 2：位置 0 [4, 5]，位置 1 [10, 11]
   合回去和原来一样：True

   GQA：8 个 Q 头共用 2 个 KV 头。repeat_kv 以后，Q 头 0–7 用到的 KV：[10, 10, 10, 10, 20, 20, 20, 20]

   KV 缓存有多大（bf16，每个数 2 字节；一条序列）
   模型             层  Q 头  KV 头   上下文     KV 缓存    每个 Q 头都有自己的 KV
   Llama 3.1 8B     32    32      8  131,072      16 GiB                    64 GiB
   OLMo 2 7B        32    32     32    4,096       2 GiB                     2 GiB
   OLMo 2 32B       64    40      8    4,096       1 GiB                     5 GiB
   （Llama 3.1 8B 的权重本身约 15 GiB：上下文拉满时，KV 缓存和整个模型差不多大）
```

拆头、合头、`repeat_kv` 的结果和 1.2、1.3 节手算的一样。KV 缓存那张表就是今天的验收。

**1. 主实验：1 个头 vs 8 个头 vs GQA。**

```
1. 主实验：1 个头 vs 8 个头；8 个头再让几个 Q 头共用 KV。Day 4 的两个都带 QK-Norm
                 Q 头  KV 头     参数   每个字存的 K、V
   Day3 单头        1      1   54,528          128 个数
   8 头             8      8   54,656          128 个数
   8 头 GQA         8      2   48,464           32 个数

   验证集 loss（训练了多少步之后）
  step       Day3 单头            8 头        8 头 GQA
     0           4.195           4.194           4.182
   500           2.424           2.417           2.412
  1000           2.400           2.393           2.389
  1500           2.393           2.368           2.372
  2000           2.365           2.341           2.345

最终 val loss：Day3 单头 2.365，8 头 2.341，8 头 GQA 2.345
```

- **参数：** 8 个头只比单头多 128 个，那是 `q_norm`、`k_norm` 的权重。GQA 的 `k_proj`、`v_proj` 小了，少了 6,192 个。
- **GQA 几乎不掉分：** 2.345 对 2.341，每个字要存的 K、V 却从 128 个数降到 32 个。
- **8 个头只比 1 个头好 0.02。** 换几个随机种子试过，差距一直在 0.01–0.02 左右，和随机波动差不多大。为什么？先看实验 2，原因留到课后思考题。

**2. 每个头各找什么。**

```
2. 每个头各找什么：8 个头各有一张打分表（只有一层、没有位置信息，打分只取决于两个字各是什么）
         当前字是 'u'，最想看前面的……            当前字是空格，最想看前面的……
   头 0  'o'(4.0) 'f'(3.3) 'r'(2.8) 's'(2.4)     'Q'(4.5) 'D'(4.4) 'J'(4.4) 'G'(4.0)
   头 1  'I'(2.0) 'i'(1.7) 'e'(1.4) ' '(1.3)     ':'(6.8) '.'(6.2) '?'(6.2) '!'(6.0)
   头 2  "'"(1.3) 'i'(1.0) 'u'(0.9) '.'(0.7)     'C'(2.1) 'V'(1.7) '-'(1.5) 'X'(1.3)
   头 3  ';'(0.7) ','(0.6) '3'(0.5) 'Z'(0.5)     ','(2.0) ';'(2.0) 'k'(1.5) 'p'(1.1)
   头 4  'q'(4.1) 'M'(2.1) 'z'(1.8) 'j'(1.7)     ';'(1.5) ','(1.4) 's'(1.3) ' '(1.2)
   头 5  'Q'(2.9) 'Z'(2.8) 'J'(2.6) 'Y'(2.4)     "'"(1.3) ' '(1.2) 'h'(1.2) ','(1.2)
   头 6  'T'(1.7) 'R'(1.6) 'N'(1.3) 'c'(1.2)     't'(1.5) 's'(1.3) 'w'(1.3) 'e'(1.1)
   头 7  'B'(2.3) 'b'(1.9) 'Y'(1.6) 'p'(1.2)     ':'(4.3) 'K'(4.1) 'R'(3.0) 'E'(2.9)
```

和 Day 3 一样，只有一层、没有位置信息时，打分只取决于两个字各是什么，每个头可以列成一张 65 × 65 的表。上面是 8 张表里 'u' 和空格那两行的前 4 名。

- **头 4 专找 'q'**（4.1，远高于第二名）：Day 3 那个单头的本事，现在由一个头专门负责。
- **头 0 找 'o'、'f'、'r'：** "ou" 后面多半是空格或 r（you、your），"fu" 后面 77% 是 l（full），都和 "qu" 很不一样。
- **空格时，头 1 专找标点**（冒号、句号、问号、感叹号，6 分以上），头 7 找冒号和大写字母（"ROMEO:" 这样的人名行）。
- 也有的头对某个字打分很平，比如头 3 对 'u'，最高才 0.7，等于没在找什么特别的东西。

**3. QK-Norm：学习率调大 10 倍。**

```
3. QK-Norm：学习率从 3e-3 调大到 3e-2，各训练 300 步
                       val loss  最大的打分    最后一位只盯一个字
   1 头                   3.137       5,672                   16%
   1 头 + QK-Norm         2.622          10                    0%
   8 头                   2.558       1,073                   29%
   8 头 + QK-Norm         2.480          13                    0%
   （1 头、不加 QK-Norm 的就是 Day 3 的模型。Bigram 天花板 2.48）
```

"最大的打分"是 q·k / √hd 的最大值；"最后一位只盯一个字"是最后一位（能看 64 个字）把 99% 以上的注意力给了同一个字的比例。

- **不加 QK-Norm，打分失控：** 单头涨到 5,672，8 个头涨到 1,073。这么大的打分，softmax 就是"只选最大的"，很多时候一个字独占 99% 以上的注意力。
- **Day 3 的模型训崩了：** loss 3.14，比 Bigram 天花板 2.48 差得多。
- **加上 QK-Norm，打分一直在 15 以内**，没有一行被一个字独占，loss 也好得多。
- 1.4 节说过，这正是大模型训练崩溃的一种原因，OLMo 2 加 QK-Norm 就是为了训练更稳。

---

## 五、收尾讨论（2 分钟）

**今天学到了什么？**

- 多头：把 D 维切成 H 份，各做各的注意力，同时按 H 种标准去找。参数量不变。
- GQA：几个 Q 头共用一份 K、V。生成时的 KV 缓存按比例变小，质量几乎不变。
- QK-Norm：打分之前先给 q、k 做 RMSNorm，打分不会失控，大学习率也训得动。

**还差什么？**

- **顺序。** 每个头都只能按内容去找，还是分不清哪个字紧挨着当前位置。课后思考题会看到这个限制有多大。Day 5 用 RoPE 把位置告诉模型。

**loss 阶梯更新：**

| 天 | 模型 | val loss |
|---|---|---|
| — | Bigram 天花板（直接数数） | 2.48 |
| 1 | Bigram，共享权重 | 3.06 |
| 1 | Bigram，不共享权重 | 2.49 |
| 2 | + RMSNorm + SwiGLU（共享权重） | 2.49 |
| 3 | + 因果注意力（单头，还没有位置信息） | 2.37 |
| 4 | + 多头（8 个 Q 头、2 个 KV 头）+ QK-Norm | 2.35 |

---

## 课后（可选）

- 《Fast Transformer Decoding: One Write-Head is All You Need》（Shazeer, 2019）：MQA 的出处，也讲清楚了为什么生成时内存带宽是瓶颈。
- 《GQA》（Ainslie 等, 2023）：GQA 的出处。
- 《Small-scale proxies for large-scale Transformer training instabilities》（Wortsman 等, 2023）：小模型调大学习率，复现大模型"注意力打分越涨越大"的崩溃，再用 QK-Norm 修好。实验 3 就是它的迷你版。
- 《2 OLMo 2 Furious》（OLMo 团队, 2024）：OLMo 2 为了训练稳定做的几处改动，QK-Norm 是其中之一。
- `docs/day4_guide.html`：参考答案逐行精讲，可以点着看拆头、`repeat_kv` 怎么搬数据。
- **思考题：** 实验 2 里，8 个头分了工；可实验 1 里，loss 只比 1 个头好 0.02。分了工，为什么没好多少？

  提示：头 0 找 'o'。当前字是 "you" 里的 'u'，前面有好几个 'o'，头 0 知道哪个 'o' 是紧挨着的吗？

  <details>
  <summary>答案</summary>

  每个头都只能按"是什么字"去找，不知道"在哪儿"。codelab 的最后一步可以亲眼看到：在 "quoth the queen to you" 里，看最后那个 'u'：

  - 头 0 把注意力平分给了前面三个 'o'（各 0.24），分不清哪个才是紧挨着的那个。
  - 头 4 把注意力平分给了两个 'q'（各 0.44），可它们离得很远，和这个 'u' 没关系。

  分工再细，前文也还是"一袋字"。多几个头，只是从这袋字里多看出几种统计。

  加上位置以后就不一样了：一个头可以专门看"上一个字"，另一个看"上两个字"。我们提前用 Day 5 的 RoPE 试过（同样训练 2000 步）：1 个头 1.91，8 个头 1.82，差距从 0.02 变成了 0.08。Day 5 会重做这个对比。

  </details>
