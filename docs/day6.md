# Day 6：组装与训练

> 45 分钟。到 Day 5 为止，模型只有 1 层，loss 还借用着 `F.cross_entropy`，学习率从头到尾一个数。今天把训练这一半补齐：手写交叉熵；比较三种归一化放法，把 Block 叠成多层；学习率先预热、再慢慢降；梯度裁剪。先拿一个 batch 检查代码，再正式训练一个 6 层、约 100 万参数的模型。
> 先说结果：验证集 loss 从 1.82 降到 1.548，生成的文本有了人名、台词的格式和像样的句子。学习率调大一点，Post-Norm 就训不动了，卡在"只按字频猜"的 3.34；Pre-Norm 的残差流越叠越大；OLMo 2 的放法两头都顾上了。

## 今天结束时

- 能手算交叉熵：logits → softmax → −ln p(正确答案)；说清楚为什么要先减最大值，为什么梯度是 softmax − one-hot。
- 能画出三种归一化放法（Pre-Norm、Post-Norm、OLMo 2），用一个简单的算式说清楚：Post-Norm 打断了残差流这条直通的路；Pre-Norm 的残差流越叠越大；OLMo 2 两头都顾上。
- 会算学习率表（预热 + 余弦衰减），会手算梯度裁剪。
- 亲手写出 4 个部件：`cross_entropy`、Block 的三种放法、`lr_at`、`clip_grad_norm` + `train_step`。交叉熵的前向和梯度与 `F.cross_entropy` 一致，梯度裁剪与 `torch.nn.utils.clip_grad_norm_` 一致。
- 训练后看到三件事：
  - 一个 batch 反复训练，100 步就背下来了，loss 降到 0.0046，给开头 8 个字能一字不差地接出原文；可验证集 loss 是 7.76，比瞎猜还差。
  - 8 层、学习率 1e-2：Post-Norm 卡在 3.34；Pre-Norm 训得动，可残差流从第 1 层的 44.33 长到第 8 层的 86.80；OLMo 2 训得最好，残差流只到 5.33。
  - 正式训练 6 层、1,067,712 个参数：验证集 loss 1.548（每段 64 个字，和前几天比），训练集 1.183。

## 课前（可选，不占 45 分钟）

- 回看 Day 1 训练循环里的 `F.cross_entropy`，和 Day 2 白板 1.5 节"归一化放在哪儿"（当时是课后读的）。
- 想一想：loss 4.17 和 1.5 各是什么意思？

## 准备

```bash
cd mini-transformer
git pull                  # 拿到今天的文件
source .venv/bin/activate
```

| 文件 | 用途 |
|---|---|
| `day6_skeleton.py` | 今天要填的 4 个 TODO |
| `test_day6.py` | 验收测试 |
| `train_day6.py` | 训练和实验，现成的，不用写 |
| `solutions/day6_solution.py` | 参考答案，写完或卡住再看 |
| `day6_codelab.ipynb` | 同样的内容做成 codelab，二选一 |
| `docs/day6_guide.html` | 课后看：参考答案逐行精讲 |

Day 1–5 的部件（分词器、Embedding、softmax、线性层、RMSNorm、SwiGLU、`attention`、拆头合头、`repeat_kv`、RoPE、Day 5 的多头注意力）直接从参考答案导入。今天的多头注意力只多一行：把 cos、sin 表搬到 x 所在的设备上，模型才能放到 GPU 或 Apple 芯片（MPS）上训练。

## 时间安排

| 时间 | 做什么 |
|---|---|
| 0–16 分钟 | 白板：交叉熵、三种归一化放法、学习率表、梯度裁剪、先背一个 batch。不碰键盘 |
| 16–32 分钟 | 写代码：4 个 TODO |
| 32–35 分钟 | 跑测试 |
| 35–45 分钟 | 训练和实验（脚本约 4 分钟，边跑边讲），收尾讨论 |

---

## 一、白板（16 分钟）

### 1.1 交叉熵：从 logits 到一个数（4 分钟）

**一句话：** 每个位置，看模型给**正确答案**的概率 p，算 −ln p；所有位置求平均，就是 loss。这就叫交叉熵。下面先算一个位置（①②），再讲两个让它算得稳的改写（③④），然后一个 batch 一起算（⑤），最后是梯度。

**① 一个位置：logits → 概率 → −ln p。** 模型在每个位置给 65 个字各打一个分，叫 logits。为了好算，假设只有 3 个字 [空格, o, y]。模型看到 "to"，打分 [2, 1, 0]。先用 softmax 变成概率：取 e 的次方（都变成正数），再除以它们的和（加起来是 1）：

| | 空格 | o | y |
|---|---|---|---|
| logits z | 2 | 1 | 0 |
| e^z | 7.389 | 2.718 | 1 |
| p = e^z ÷ 11.107（三个 e^z 的和） | **0.665** | 0.245 | 0.090 |

然后只看正确答案那一格：

- **下一个字其实是空格：** loss = −ln 0.665 = **0.408**。模型最看好它，loss 小。
- **其实是 y：** loss = −ln 0.090 = **2.408**。模型最不看好它，loss 大。
- 别的格不用管：p 加起来是 1，答案那一格高了，别的格自然就低了。

**② 为什么是 −ln p。**

| 什么时候 | 给正确答案的概率 p | loss = −ln p |
|---|---|---|
| 完全猜中 | 1 | 0 |
| ① 的例子 | 0.665 | 0.408 |
| 今天训练完 | 0.212 | **1.55** |
| Day 5 训练完 | 0.162 | 1.82 |
| 65 个字一样可能：Day 1 刚初始化 | 1/65 = 0.015 | 4.174 |
| 几乎没想到 | 0.001 | 6.9 |

- p = 1 时 loss 是 0；p 越小 loss 越大，p 接近 0 时 loss 没有上限。越是自信地猜错，罚得越重。
- 一段话的概率是每个位置的概率相乘；取 ln，乘法变成加法。所以能每个位置分开算，再求平均。
- 反过来读：loss 是 L，就是平均每个位置给正确答案 e^(−L) 的概率。今天的 1.55 是 0.21，大约五选一。

**③ 改写一：不先算出 p。** p = e^(z_答案) ÷ Σ e^z，取 −ln，除法变成减法：

$$-\ln p = \ln \textstyle\sum_j e^{z_j} - z_{\text{答案}}$$

- 前一项叫 **logsumexp**（简写 lse），每个位置一个数，和答案是哪个字无关。
- 例子：lse = ln 11.107 = 2.408。答案是空格：2.408 − 2 = 0.408；答案是 y：2.408 − 0 = 2.408。和 ① 一样。
- 为什么不先算 p 再取 ln：模型错得离谱时（答案那一格比最高分低 100 多），p 在 float32 里变成 0，−ln 0 = inf。这样写，答案那一格只是减掉一个数，不会出事。

**④ 改写二：先减最大值，e^z 才不会溢出。** lse 里还有 e^z。float32 最大约 3.4 × 10³⁸，e^89 就超了。logits = [1000, 0, 0] 时，e^1000 直接是 inf。办法是每个位置先减掉自己的最大值 m，算完再加回来：

$$\text{lse} = m + \ln \textstyle\sum_j e^{z_j - m}$$

- 为什么相等：e^(z_j) = e^m × e^(z_j − m)，把 e^m 提到求和外面，取 ln 就是加一个 m。
- 减完以后最大的一项是 e^0 = 1，不会溢出。[1000, 0, 0] 减掉 1000 是 [0, −1000, −1000]，e 的次方是 [1, 0, 0]，加起来是 1，lse = 1000 + ln 1 = 1000。
- 和 Day 1 的 `stable_softmax` 是同一个办法。

**⑤ 写成矩阵：一个 batch 一起算。** 训练时 logits 是 [B, T, 65]：B 段文字，每段 T 个位置，每个位置 65 个分。先摊平成 N = B × T 行，一行一个位置；正确答案 targets 也摊平成 N 个数。例子还是只有 3 个字。一段文字 "to y" 有 3 个位置要猜下一个字：看到 "t" 猜 o，看到 "to" 猜空格，看到 "to " 猜 y。所以 N = 3，中间那一行就是 ① 的例子。

```
第 1 步：logits Z（N × V = 3 × 3）和正确答案 targets（第几列）
             空格 o  y       答案
看到 "t"     [0,  2, 1]      o     targets[0] = 1
看到 "to"    [2,  1, 0]      空格  targets[1] = 0
看到 "to "   [1,  0, 0]      y     targets[2] = 2
```

```
第 2 步：每行减掉自己的最大值 m，取 e 的次方，加起来
             m    Z − m          e^(Z − m)                加起来
看到 "t"     2    [-2,  0, -1]   [0.135, 1,     0.368]    1.503
看到 "to"    2    [ 0, -1, -2]   [1,     0.368, 0.135]    1.503
看到 "to "   1    [ 0, -1, -1]   [1,     0.368, 0.368]    1.736
```

```
第 3 步：lse = m + ln(加起来)；picked = 每行答案那一格的 logit；相减
             lse = m + ln(加起来)  picked         loss = lse − picked
看到 "t"     2 + 0.408 = 2.408     Z[0, 1] = 2    0.408
看到 "to"    2 + 0.408 = 2.408     Z[1, 0] = 2    0.408
看到 "to "   1 + 0.551 = 1.551     Z[2, 2] = 0    1.551
```

- **最后求平均：** (0.408 + 0.408 + 1.551) / 3 = **0.789**。这就是这个 batch 的 loss。
- **第 3 行 loss 大：** 看到 "to " 时，模型最看好空格（1 ÷ 1.736 = 0.576），给正确答案 y 只有 0.368 ÷ 1.736 = 0.212，−ln 0.212 = 1.551。
- **picked 一行挑一格：** 代码里写成 `Z[torch.arange(N), targets]`，第 i 行挑第 targets[i] 列。

**梯度：p − one-hot。** 从 ③ 的式子直接求导，loss = lse − z_答案：

- lse 对 z_k 求导是 e^(z_k) ÷ Σ e^z，正好就是 p_k；
- −z_答案 对答案那一格求导是 −1，对别的格是 0。

所以梯度 = p 减去 one-hot（答案那一格是 1、别的是 0）：

| | 空格 | o | y |
|---|---|---|---|
| p | 0.665 | 0.245 | 0.090 |
| 减去 one-hot（答案是空格） | −1 | 0 | 0 |
| 梯度 | **−0.335** | 0.245 | 0.090 |

- 梯度下降是减去梯度：答案那一格的 logit 往上推，别的往下压，压多少和它的概率成正比。
- 三个数加起来是 0。p 越接近 one-hot，梯度越小：猜对了就不怎么改了。
- 一个 batch 求平均，每一行的梯度再除以 N。`F.cross_entropy` 做的就是这些。今天只自己写前向，梯度交给 autograd。

### 1.2 叠多层：归一化放在哪儿（5 分钟）

Day 2 讲过：每层的两半（注意力、MLP）都是"残差 + 归一化"。Norm 放在哪儿，有三种放法。F 是注意力或 MLP，两半的写法一样：

| 放法 | 一半怎么算 | 谁在用 |
|---|---|---|
| Post-Norm | x ← Norm(x + F(x)) | 2017 年的原版 Transformer、BERT |
| Pre-Norm | x ← x + F(Norm(x)) | GPT-2、Llama、Qwen；Day 2–5 一直这样写 |
| OLMo 2 | x ← x + Norm(F(x)) | OLMo 2 |

```
Pre-Norm                      Post-Norm                      OLMo 2
x ──┬───────────────► + ──►   x ──┬──────────► + ─► Norm ──►  x ──┬───────────────► + ──►
    └─► Norm ─► F ────┘           └─► F ───────┘                   └─► F ─► Norm ────┘
```

**残差流是一条直通的路。** Pre-Norm 和 OLMo 2 里，x 原封不动地往上传，每一半只是往上"加"一点东西。第 8 层出口 = Embedding + 16 个半层各加的东西。反向传播时，梯度也沿这条路原封不动地传回第 1 层。Post-Norm 把这条路打断了：每一半都要把整个 x 过一次 Norm。

**用数算一下 Post-Norm 打断了什么。** 设 x 的 RMS 是 1，F(x) 的 RMS 是 r，两者方向不相关，那 x + F(x) 的 RMS 是 √(1 + r²)。Norm 把它除回 1，x 在输出里只剩下 1/√(1 + r²)：

| F(x) 的大小 r | 过一次 Norm，x 剩下 | 8 层 = 16 次 Norm 以后剩下 |
|---|---|---|
| 0.5 | 0.89 | 0.89¹⁶ = 0.17 |
| 1 | 0.71 | 0.71¹⁶ = 0.004 |
| 3 | 0.32 | 0.32¹⁶ = 0.00000001 |

- 第 1 层送上来的东西，到第 8 层就几乎看不见了；反过来，loss 的梯度传回第 1 层，也要乘上同样这些小数。
- 学习率一大，权重很快变大，r 也跟着变大。下面几层的信号传不上来、梯度传不回去，模型只能学到"哪个字常见"。
- 这是简化的估算，可实验 2 里看到的正是这个样子：学习率 1e-2 时，Post-Norm 卡在 3.34，和只按字频猜一样。学习率 3e-3 时它训得好好的。

**Pre-Norm 的毛病：残差流越叠越大。** F 的输入归一化了，可输出直接加到 x 上，没人管 x 有多大。实验 2（学习率 1e-2）里，残差流的 RMS 第 1 层出口就是 44.33，第 8 层是 86.80。
- 每一半加进去的东西差不多大，可残差流越来越大，后面的层加的东西占比越来越小。
- 出口前要补一个 `norm_f`，把残差流归一化以后再进 LM Head（Day 2）。

**OLMo 2：两头都顾上。** 直通的路还在：x 原封不动地加上去。每一半加进去的是 Norm(F(x))，大小被 Norm 固定住（RMS 等于 Norm 权重的大小，开始是 1）。
- 加 k 个 RMS 为 1、方向不相关的东西，RMS 大约是 √k：16 个半层是 √16 = 4。
- 实验 2 里，第 1 层出口 1.86，第 8 层 5.33，慢慢长。
- OLMo 2 的论文说，这样放（再加上 Day 4 的 QK-Norm）训练更稳定。Gemma 2、Gemma 3 则是前后各放一个 Norm。

**Post-Norm 的出口：** 每一半最后一步就是 Norm，出口的 RMS 已经是 1，所以不用再补 `norm_f`。今天的 `MinimalLM` 在 `norm_pos="post"` 时把 `norm_f` 换成了什么都不做的 `nn.Identity()`。

### 1.3 学习率：先预热，再慢慢降（3 分钟）

Day 1–5 的学习率从头到尾都是 3e-3。今天分三段：

$$\text{lr}(s) = \begin{cases} \text{max\_lr} \cdot \dfrac{s + 1}{\text{warmup}} & s < \text{warmup} \\[2mm] \text{min\_lr} + \dfrac{\text{max\_lr} - \text{min\_lr}}{2}\left(1 + \cos\left(\pi \cdot \dfrac{s - \text{warmup}}{\text{total} - \text{warmup}}\right)\right) & \text{warmup} \le s < \text{total} \\[2mm] \text{min\_lr} & s \ge \text{total} \end{cases}$$

例子：max_lr = 1e-3，warmup = 100，total = 1000，min_lr = 1e-4：

| 第几步 s | 0 | 49 | 99 | 100 | 325 | 550 | 775 | 999 | 1000 |
|---|---|---|---|---|---|---|---|---|---|
| 学习率 | 1e-5 | 5e-4 | **1e-3** | 1e-3 | 8.68e-4 | **5.5e-4** | 2.32e-4 | 1.0e-4 | 1e-4 |

- **预热：** 前 100 步从 1e-5 线性升到 1e-3。第 s 步是 max_lr × (s + 1)/100，加 1 是为了第 0 步不是 0。
- **余弦衰减：** 余弦里的 progress = (s − 100)/900 从 0 走到 1，cos(π × progress) 从 1 走到 −1，学习率从 1e-3 沿半个余弦波降到 1e-4。走到一半（第 550 步）正好是中间值 5.5e-4。
- **为什么要预热：** 刚开始权重是随机的，梯度又大又乱（实验 1 第 0 步的梯度长度是 4.83，后来不到 0.5）。AdamW 估计"每个参数的梯度一般多大"，开头只有几步可以参考，估不准。先迈小步，等它估准了再加速。
- **为什么要衰减：** 快到谷底时，大步子会在谷底两边来回跳。步子越来越小，才能落进去。我们另外试过（8 层、1500 步）：学习率固定 3e-3，三种放法是 1.69–1.74；换成预热 + 余弦衰减，都好了 0.06–0.09（1.62–1.66）。
- **正式训练用的：** max_lr = 3e-3（和前几天一样），warmup = 100，total = 2000，min_lr = 3e-4。

### 1.4 梯度裁剪（2 分钟）

把所有参数的梯度排成一个长向量，算它的长度。超过 max_norm（今天用 1.0），就整体缩小到 max_norm：

| | 参数 a 的梯度 | 参数 b 的梯度 | 总长度 |
|---|---|---|---|
| 裁剪前 | [3, 4] | [12] | √(9 + 16 + 144) = **13** |
| 都乘 1/13 | [0.231, 0.308] | [0.923] | 1 |

- **方向不变**，只是步子短了。长度没超过 max_norm 的，不动（不会放大）。
- **为什么要裁：** 偶尔碰上一个 batch，梯度特别大，一步迈出去，前面学的就毁了。裁剪只管这种时候：正式训练 2000 步里，只有 36 步超过 1，36 步在前 250 步。
- **系数：** coef = max_norm / (总长度 + 1e-6)，最大取 1。加 1e-6 是怕总长度是 0。

### 1.5 先背下一个 batch，再正式训练（2 分钟）

**先背下一个 batch。** 正式训练前，拿同一个 batch（4 段 × 64 个字 = 256 个答案）反复训练。100 万个参数背 256 个答案很容易，loss 应该一路降到接近 0。
- 降不下去，一定是哪里写错了：学习率没设上、梯度没清空、loss 的正负号反了……这一步只要几秒，正式训练要几分钟。
- 背下来不等于学会：拿没见过的文本去测，loss 比瞎猜还差。

**正式训练的模型。** 6 层，d_model = 128，8 个 Q 头（head_dim = 16）、2 个 KV 头，SwiGLU 的中间层 352 维，Pre-Norm：

| 部件 | 参数 |
|---|---|
| Embedding（和 LM Head 共享）：65 × 128 | 8,320 |
| 每层注意力：W_q 128 × 128、W_k 和 W_v 各 128 × 32、W_o 128 × 128，QK-Norm 128 + 32 | 41,120 |
| 每层 SwiGLU：3 个 128 × 352 | 135,168 |
| 每层两个 RMSNorm | 256 |
| 6 层合计 | 1,059,264 |
| norm_f | 128 |
| **一共** | **1,067,712** |

- 每步 32 段 × 128 个字 = 4,096 个字，2000 步一共 820 万个字。训练集只有 100 万个字，每个字平均看 8 遍。看太多遍，模型就开始背书：训练集的 loss 一直降，验证集的不降了。
- MPS（Apple 芯片）上约 100 秒。存到 `checkpoints/day6.pt`，Day 7 接着用。

### 1.6 快问快答（1 分钟，挑 2–3 道问）

1. logits = [2, 1, 0]，正确答案是第 1 个，loss 是多少？
2. loss 对 logits 的梯度，3 个数加起来是多少？为什么？
3. 65 个字一样可能时，loss 是多少？loss = 1.5 时，平均给正确答案多大的概率？
4. Post-Norm 每层出口的残差流 RMS 大约是多少？为什么出口前不用 norm_f？
5. OLMo 2 的放法：加了 16 个 RMS 为 1、方向不相关的东西，残差流大约多大？
6. max_lr = 1e-3，warmup = 100，第 9 步的学习率是多少？
7. 梯度是 [6, 8]，裁到 5，变成什么？裁到 20 呢？

<details>
<summary>答案</summary>

1. lse − z₁ = 2.408 − 1 = 1.408。
2. 0。softmax 加起来是 1，one-hot 加起来也是 1。
3. ln 65 = 4.174；e^(−1.5) = 0.22。
4. 1（乘上最后那个 Norm 的权重）。每一半的最后一步就是 Norm，出口已经归一化过了。
5. √16 = 4。
6. 1e-3 × 10/100 = 1e-4。
7. 长度 10，乘 0.5 变成 [3, 4]；裁到 20 不变，长度没超过。

</details>

---

## 二、写代码（16 分钟）

打开 `day6_skeleton.py`，把 4 个 TODO 填完。

**规则：**

- 不能用 `F.cross_entropy`、`nn.CrossEntropyLoss`、`F.log_softmax`、`torch.logsumexp`、`F.nll_loss`、`torch.nn.utils.clip_grad_norm_`、`torch.optim.lr_scheduler`。
- 前几天的规则照旧：不能用现成的注意力、softmax、线性层。
- 优化器用现成的 `torch.optim.AdamW`。
- 每写完一个 TODO，删掉那一行 `raise NotImplementedError`。

建议节奏：TODO 1 用 5 分钟，TODO 2 用 4 分钟，TODO 3 用 3 分钟，TODO 4 用 4 分钟。

### TODO 1：`cross_entropy`（5 分钟）

就是 1.1 节 ⑤"写成矩阵"的 3 步：

```python
logits = logits.reshape(-1, logits.shape[-1])                       # [N, V]，N = B × T
targets = targets.reshape(-1)                                       # [N]
m = logits.max(dim=-1, keepdim=True).values                         # [N, 1]：每一行的最大值
lse = m.squeeze(-1) + torch.log(torch.exp(logits - m).sum(dim=-1))  # [N]：ln Σ e^z
picked = logits[torch.arange(len(targets), device=logits.device), targets]   # [N]：正确答案那一格
return (lse - picked).mean()
```

- **坑 1：** 不减最大值。平时没事，logits 一大就是 inf。测试会拿 [1000, 0, 0] 去试。
- **坑 2：** 求和不求平均（`.sum()`）。loss 会随 batch 大小变，学习率也就跟着变了。
- **坑 3：** `lse` 留成 [N, 1]，再减 [N] 的 picked，会广播成 N × N。平均下来碰巧还是对的，可中间多了一个 N × N 的矩阵：N = 4,096 时就是 1,677 万个数。
- **坑 4：** `torch.arange` 不写 `device=`，下标就建在 CPU 上。我们在 MPS 上试过，不报错：PyTorch 会自己把下标搬过去。可每一步都多搬一次，写上 `device=logits.device` 更好。

### TODO 2：`Block.forward` 的三种放法（4 分钟）

```python
if self.norm_pos == "pre":
    x = x + self.attn(self.attn_norm(x))
    return x + self.mlp(self.mlp_norm(x))
if self.norm_pos == "post":
    x = self.attn_norm(x + self.attn(x))
    return self.mlp_norm(x + self.mlp(x))
x = x + self.attn_norm(self.attn(x))      # "olmo2"
return x + self.mlp_norm(self.mlp(x))
```

- `"pre"` 就是 Day 2–5 一直写的那两行。测试会拿 Day 5 的 Block 来比。
- **坑：** 把 Post-Norm 和 OLMo 2 写反。两个都是"Norm 放在 F 后面"，区别是 Norm 包住了 x + F(x)，还是只包住 F(x)。测试会认出写成了哪一种。
- 注意力那一半用 `attn_norm`，MLP 那一半用 `mlp_norm`。`__init__` 是现成的，三种放法的参数一样多。

### TODO 3：`lr_at`（3 分钟）

```python
if step < warmup:
    return max_lr * (step + 1) / warmup
if step >= total:
    return min_lr
progress = (step - warmup) / (total - warmup)
return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
```

- **坑：** 写成 `step / warmup`，第 0 步的学习率就是 0，这一步白走了。
- 写完拿 1.3 节的表对一下：第 49 步 5e-4，第 550 步 5.5e-4。

### TODO 4：`clip_grad_norm`、`train_step`（4 分钟）

```python
def clip_grad_norm(params, max_norm):
    grads = [p.grad for p in params if p.grad is not None]
    total = torch.sqrt(sum((g * g).sum() for g in grads))
    coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
    for g in grads:
        g.mul_(coef)
    return total


def train_step(model, opt, x, y, lr, max_norm=1.0):
    for group in opt.param_groups:
        group["lr"] = lr
    loss = cross_entropy(model(x), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = clip_grad_norm(model.parameters(), max_norm)
    opt.step()
    return loss.item(), gnorm.item()
```

- **顺序：** 设学习率 → 前向 → 清空旧梯度 → 反向 → 裁剪 → 更新。裁剪要在 `backward` 之后（这时才有梯度）、`step` 之前（`step` 用的就是裁剪后的梯度）。
- **坑 1：** 写成 `g = g * coef`。这只是让变量 g 指向一个新张量，`p.grad` 没变。要原地乘：`g.mul_(coef)`。
- **坑 2：** 忘了 `zero_grad`，梯度会一步一步累加。测试会认出来：同样的 batch 连跑两步，第二步的梯度长度翻了一倍。
- **坑 3：** `zero_grad` 放在 `backward` 之后，刚算好的梯度就被清掉了，模型一点也不动。
- `torch.clamp(..., max=1.0)`：系数最大取 1，长度没超过 max_norm 的梯度不放大。也可以写成 `if total > max_norm:`，结果一样。可在 GPU 上，`if` 要先把 total 从 GPU 取回来才能比较，每一步都要等一次。

`MultiHeadAttention`、`MinimalLM` 是现成的。`MinimalLM` 多了一个参数 `norm_pos`，传给每一层的 Block。

---

## 三、验收（3 分钟）

```bash
pytest -v test_day6.py
```

| 测试 | 检查什么 |
|---|---|
| `test_cross_entropy_matches_pytorch` | TODO 1：白板 1.1 节的手算（0.408、2.408）；[B, T, V] 的 logits，前向和梯度都和 `F.cross_entropy` 一致；能认出"求了和"和"正负号反了" |
| `test_cross_entropy_is_stable` | TODO 1：logits 有 1000 时不溢出；每一行减自己的最大值；65 个字一样可能时是 ln 65；完全确定时接近 0 |
| `test_block_pre_matches_day5` | TODO 2：`"pre"` 和 Day 5 的 Block 一模一样（两个 Norm 的权重换成不一样的，用错了 Norm 也认得出） |
| `test_block_post_and_olmo2` | TODO 2：`"post"`、`"olmo2"` 和参考写法一致，写反了会说写成了哪一种；Post-Norm 每层出口的 RMS 是 1 |
| `test_model_stacks_layers` | 叠 4 层：`"pre"` 和 Day 5 的模型一样；Post-Norm 少一个 `norm_f`；三种放法都能生成 |
| `test_lr_at` | TODO 3：1.3 节的表；前 100 步一路升，之后一路降 |
| `test_clip_grad_norm` | TODO 4：1.4 节的手算（13 → 1）；和 `torch.nn.utils.clip_grad_norm_` 一致；不够长的不放大 |
| `test_train_step` | TODO 4：设了学习率、清空了旧梯度；裁剪在 `opt.step()` 之前；返回两个普通的数；一个 batch 训练 150 步，loss 降到 0.05 以下 |
| `test_no_forbidden_apis` | 规则：交叉熵、梯度裁剪、学习率表都是自己写的 |
| `test_runs_on_accelerator` | 有 GPU 或 MPS 时：模型放上去训练一步，loss 和 CPU 上一样。没有就跳过 |

10 个全部通过（没有 GPU 时 9 个通过、1 个跳过）后继续。

---

## 四、训练与实验（10 分钟）

> **停一下，先猜：** 跑之前先猜三件事，写下来再对答案。
> 1. 同一个 batch 反复训练，多少步能背下来？背下来以后，拿没见过的文本去测，loss 会怎样？
> 2. 学习率从 3e-3 调到 1e-2，三种放法里哪个会出问题？
> 3. 正式训练（6 层、100 万个参数），验证集 loss 能降到多少？Day 5 是 1.82。

```bash
python train_day6.py
```

有 GPU 或 Apple 芯片（MPS）时约 4 分钟，脚本会自动用上；只有 CPU 时约 13 分钟。可以边跑边讲。下面是参考答案在一台 Mac（Apple 芯片，MPS）上的实际输出。在 GPU、MPS 上每次跑的结果都会有一点点不同，第三位小数对不上，不说明代码写错了。

**0. 手算的例子。**

```
0. 手算的例子
   交叉熵：logits = [2, 1, 0]，softmax = [0.665, 0.245, 0.090]
     正确答案是第 0 个：−ln 0.665 = 0.408
     正确答案是第 2 个：−ln 0.090 = 2.408
     对 logits 的梯度 = softmax − [1, 0, 0] = [-0.335, 0.245, 0.090]：正确答案那格往上推，别的往下压
     logits = [1000, 0, 0]：直接算 exp(1000) = inf；减掉最大值以后，loss = 0.000
     65 个字一样可能：loss = 4.174 = ln 65
   loss 换算成正确答案的概率 e^(−loss)：4.17 -> 0.02，2.5 -> 0.08，1.8 -> 0.17，1.5 -> 0.22

   学习率表：max_lr = 1e-3，warmup = 100，total = 1000，min_lr = 1e-4
     step            0       49       99      100      325      550      775      999     1000
     lr       1.00e-05 5.00e-04 1.00e-03 1.00e-03 8.68e-04 5.50e-04 2.32e-04 1.00e-04 1.00e-04

   梯度裁剪：两个参数的梯度 [3, 4] 和 [12]，长度 √(9 + 16 + 144) = 13
     裁到 1：都乘 1/13 -> [0.231, 0.308] 和 [0.923]，长度 1.000
```

- 就是白板 1.1、1.3、1.4 节的手算，用你写的 `cross_entropy`、`lr_at`、`clip_grad_norm` 跑出来。对不上，就回去看是哪个 TODO 写错了。
- 梯度那一行是 autograd 对你写的 `cross_entropy` 求出来的，正好是 softmax − one-hot。

**1. 先背下一个 batch。**

```
1. 先背下一个 batch（设备：mps）：4 段、每段 64 个字，同一个 batch 反复训练，学习率 3e-3
   step        loss    梯度长度
   0         4.1665        4.83
   25        1.9978        1.60
   50        0.3089        3.76
   75        0.0971        3.98
   100       0.0046        0.02
   125       0.0022        0.01
   150       0.0016        0.00
   给它这段的前 8 个字 't, for h'，让它接着写 56 个字：
     原文：'t, for his purpose in the coronation.\nI have not sounded him, no'
     接着写：'t, for his purpose in the coronation.\nI have not sounded him, no'
     一模一样：True
   可它在验证集上的 loss 是 7.76，比瞎猜（ln 65 = 4.17）还差：只背下了这 4 段
```

- **100 步就背下来了：** loss 从 4.17 降到 0.0046。给它开头 8 个字，它一字不差地接出了后面 56 个字。说明交叉熵、反向传播、优化器这一整套是通的。
- **梯度长度中间又跳上去（第 50、75 步）：** 快背完时，剩下几个难记的字，梯度又大起来；裁剪把每一步限制在长度 1 以内。
- **验证集 7.76，比瞎猜（4.17）还差：** 它只记住了这 4 段，对别的文本信心满满地猜错。这就是**过拟合**：背下来不等于学会。

**2. 三种归一化放法，叠 8 层。**

```
2. 叠 8 层（d_model = 64，和 Day 5 一样宽），三种归一化放法。学习率 1e-2（Day 3–5 是 3e-3），不预热
   最后一列是对照：Post-Norm 用原来的学习率 3e-3
   验证集 loss（训练了多少步之后）
   step      Pre-Norm   Post-Norm      OLMo 2  Post，3e-3
   0            4.191       4.187       4.185       4.187
   100          2.653       3.349       2.642       2.319
   200          2.332       3.341       2.277       2.097
   300          2.200       3.343       2.124       1.983
   400          2.104       3.341       2.023       1.901
   500          2.039       3.341       1.948       1.855
   只按字频猜、完全不看前文，loss 是 3.35

   每一层出口的残差流多大（RMS，平均每个数的大小）：
                   Pre-Norm   Post-Norm      OLMo 2
   Embedding           0.18        0.07        0.18
   第 1 层            44.33        0.97        1.86
   第 2 层            46.11        1.01        2.26
   第 3 层            48.65        1.07        2.67
   第 4 层            59.46        0.95        3.23
   第 5 层            64.54        0.90        3.74
   第 6 层            75.50        0.95        4.33
   第 7 层            77.44        0.99        4.71
   第 8 层            86.80        0.54        5.33
```

- **Post-Norm 从第 100 步起就卡在 3.34，** 和只按字频猜（3.35）一样：前文一点没用上。对照的那一列，同样的 Post-Norm 用学习率 3e-3，训到 1.855，是四列里最好的。所以代码没写错，是学习率一大它就训不动了（1.2 节算过）。
- **Pre-Norm 训得动（2.039），可残差流从第 1 层的 44.33 长到第 8 层的 86.80。** 1e-2 的大步子把权重推大了，每一层加的东西也跟着变大，没人管。
- **OLMo 2 在学习率 1e-2 下最好（1.948），残差流从 1.86 慢慢长到 5.33：** 每一半加进去的是 Norm(F(x))，大小被管住了。
- **Post-Norm 每层出口都是 1 左右：** 每一半的最后一步就是 Norm。最后一层只有 0.5 左右：它后面没有 `norm_f`，这个 Norm 的权重直接决定 logits 有多大，模型把它学小了。
- **为什么大模型不用 Post-Norm：** 学习率合适时它不差，可太娇气，学习率、预热都要调得刚刚好。大模型训一次要几个月，没人敢冒这个险。

**3. 正式训练。**

```
3. 正式训练：6 层，d_model = 128，8 个 Q 头、2 个 KV 头，Pre-Norm，参数 1,067,712
   每步 32 段 × 128 个字 = 4,096 个字；2000 步，学习率预热 100 步到 0.003，再按余弦降到 0.0003；梯度裁到 1.0
   一共看 8.2M 个字，训练集只有 1.0M 个字：每个字平均看 8.2 遍
   step      学习率   训练 loss   验证 loss  梯度长度    用时
   0       3.00e-05           —       4.184         —      1s
   250     2.96e-03       2.184       1.870      0.78     14s
   500     2.72e-03       1.558       1.689      0.48     27s
   750     2.29e-03       1.437       1.633      0.42     39s
   1000    1.76e-03       1.363       1.586      0.39     52s
   1250    1.21e-03       1.307       1.561      0.38     65s
   1500    7.36e-04       1.257       1.538      0.38     77s
   1750    4.14e-04       1.217       1.530      0.40     90s
   2000    3.00e-04       1.183       1.535      0.41    103s

   梯度长度超过 1、被裁剪的有 36 步，其中 36 步在前 250 步
   验证集 loss：每段 64 个字（和前几天比）1.548；每段 128 个字 1.535
   模型存到了 checkpoints/day6.pt，Day 7 接着用

   生成 400 个字（开头给 "ROMEO:\n"，温度 0.8，每次只看最近 128 个字）：

   ROMEO:
   Well, share you perform.
   
   ISABELLA:
   We are the worst in this execution
   of fortune on mine own fair come to be with
   your counsel three against your company.
   
   First Lord:
   Joints that I think yest thou liest this fair;
   Such scareless to the holy captain and for me
   Her true late to criminal as pitched before?
   But stop thy state, we will have a king'd
   To too summer tongue on our tribunes;
   But came I ri
```

- **验证集 loss 1.548**（每段 64 个字，和前几天比；每段 128 个字是 1.535）。Day 5 的 1 层模型是 1.82，今天又降了 0.28。
- **训练 loss 一直降（1.183），验证 loss 在第 1750 步最低（1.530），之后不降了。** 两条线越拉越开：每个字平均看了 8 遍，模型开始背书了。想再好，要更多的数据，或者想办法不让它背（课后第 3 题）。
- **预热和裁剪：** 第 0 步梯度长度 4 以上（实验 1），第 250 步还有 0.78，之后稳定在 0.4 左右。超过 1 被裁剪的 36 步，全在前 250 步。
- **生成的文本：** 有人名、冒号、换行，两段台词之间空一行；大多数是真的英文单词，偶尔编一个（scareless）；句子读起来像那么回事，可意思接不上。Day 1 的 Bigram 只会生成"字母汤"。
- **为什么生成时只看最近 128 个字：** 训练时每段 128 个字，更远的距离模型没见过（Day 5 实验 3）。不截断，过了 128 个字就开始乱。

## 五、收尾讨论（2 分钟）

**今天学到了什么？**

- 交叉熵 = lse − picked：先减最大值，exp 才不会溢出；梯度是 softmax − one-hot。
- 归一化放在哪儿，决定了残差流怎么走：Post-Norm 打断了直通的路，学习率稍大就训不动；Pre-Norm 的残差流越叠越大；OLMo 2 两头都顾上。
- 预热、余弦衰减、梯度裁剪：让训练稳下来的三样东西。
- 正式训练前，先背一个 batch，检查代码是通的。
- 模型完整了：Embedding → 6 × [RMSNorm → 注意力（GQA、QK-Norm、RoPE）→ RMSNorm → SwiGLU] → RMSNorm → LM Head。和 Llama、OLMo 2 的结构一样，只是小。

**还差什么？**

- **生成太慢：** 每生成一个字，都把整段前文重新算一遍。Day 7 用 KV 缓存，新来一个字只算它自己的 q、k、v。
- **模型里面在干什么：** Day 7 读取、改写残差流（hook），看注入一个向量以后，下一个字的概率怎么变。实验对象是今天这样训练出来的模型：仓库里放了一份（`data/day6_model.pt`），大家拿到的一样，数才对得上；也可以换成你今天存下的 `checkpoints/day6.pt`。
- **加餐：** MoE（混合专家，`docs/moe.md`）：每一层的 MLP 换成几个专家，每个字只挑一个算。参数多了，每个字算的不变。优化器与学习率（`docs/optim.md`）：今天用的 AdamW 和学习率表自己写，再写一个 Muon，和 SGD 比一比。以后还有一个加餐：把 OLMo 2 1B 的权重装进自己写的模型，`norm_pos="olmo2"` 就是 OLMo 2 的放法。

**loss 阶梯更新：**

| 天 | 模型 | val loss |
|---|---|---|
| — | Bigram 天花板（直接数数） | 2.48 |
| 1 | Bigram，共享权重 | 3.06 |
| 1 | Bigram，不共享权重 | 2.49 |
| 2 | + RMSNorm + SwiGLU（共享权重） | 2.49 |
| 3 | + 因果注意力（单头，还没有位置信息） | 2.37 |
| 4 | + 多头（8 个 Q 头、2 个 KV 头）+ QK-Norm | 2.35 |
| 5 | + RoPE | 1.82 |
| **6** | **6 层、d_model = 128、预热 + 余弦衰减 + 梯度裁剪** | **1.54** |

---

## 课后（可选）

- 《On Layer Normalization in the Transformer Architecture》（Xiong 等, 2020）：为什么 Post-Norm 离不开预热，Pre-Norm 可以不要。
- 《2 OLMo 2 Furious》（Team OLMo, 2024）：OLMo 2 的技术报告，讲了把 Norm 挪到 F 后面、加 QK-Norm 以后，训练怎么稳下来的。
- 《A Recipe for Training Neural Networks》（Karpathy, 2019）：一篇博客，"先背下一个 batch"就出自这里，还有很多查错的办法。
- 《SGDR: Stochastic Gradient Descent with Warm Restarts》（Loshchilov、Hutter, 2017）：余弦衰减的出处。
- `docs/day6_guide.html`：参考答案逐行精讲。

**动手试试：**

1. 正式训练换成 OLMo 2 的放法：`train_day6.py` 第 3 部分的 `big_model()` 改成 `big_model("olmo2")`。loss 差多少？
2. 实验 2 里，给学习率 1e-2 的 Post-Norm 加上预热：`lr=m.lr_at(step, 1e-2, 100, 500)`。还训不动吗？
3. 过拟合：`python train_day6.py --big-steps 4000`。训练 loss 和验证 loss 各怎么变？
4. 温度：生成时把温度换成 0.5 和 1.2，文本有什么不同？

<details>
<summary>参考结果</summary>

1. 我们试过：验证集 1.539（每段 64 个字），Pre-Norm 是 1.548，差不多。学习率 3e-3 时 OLMo 2 的放法占不了多少便宜，它的长处是学习率大一点也稳（实验 2）。
2. 还是卡在 3.34。我们试过预热 100 步、训 1500 步，也一样：只预热不够，学习率得降下来。
3. 我们试过 3000 步：训练 loss 一直降，验证 loss 在 2000 步左右最低（约 1.55），到 3000 步回升到 1.58。
4. 温度低，文本更保守，常常重复同几个词；温度高，错字和怪名字多起来。

</details>

