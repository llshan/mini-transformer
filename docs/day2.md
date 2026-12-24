# Day 2：残差流与逐位置的 MLP

> 45 分钟。今天往 Day 1 留空的 `blocks` 里放进第一个真正的组件：RMSNorm 加 SwiGLU，用残差连起来。
> 先说结果：loss 几乎不会降。今天要弄明白的，正是它为什么不降，以及为什么"残差 + 归一化"是以后叠几十层的前提。

## 今天结束时

- 能在白板上画出残差流：每个 block 读它、算一个增量、再加回去，也就是 x ← x + F(Norm(x))。
- 亲手写出 4 个部件：不带偏置的线性层、RMSNorm、SwiGLU、Pre-Norm 残差块。前向和梯度都与 PyTorch 自带的实现一致。
- 训练后看到两件事：
  - 共享权重的模型从 Day 1 的 3.06 降到 **2.49**，Day 1 留下的问题解决了。
  - 但不管共享不共享，都突破不了 Bigram 的天花板 **2.48**。
- 用一个"拆零件"实验看清残差和归一化各自的作用：
  - 叠 8 层，去掉残差，loss 卡在 3.3。
  - 去掉 RMSNorm，10 次训练里有 4 次在前几步就变成 NaN。

## 课前（可选，不占 45 分钟）

- 3Blue1Brown 深度学习系列第 7 章《How might LLMs store facts》。讲的正是今天的 MLP：它在每个位置上做什么，为什么大模型的参数大部分在这里。

## 准备

```bash
cd mini-transformer
git pull                  # 拿到今天的文件
source .venv/bin/activate
```

| 文件 | 用途 |
|---|---|
| `day2_skeleton.py` | 今天要填的 4 个 TODO |
| `test_day2.py` | 验收测试 |
| `train_day2.py` | 训练和深度实验，现成的，不用写 |
| `solutions/day2_solution.py` | 参考答案，写完或卡住再看 |
| `day2_codelab.ipynb` | 同样的内容做成 codelab，二选一 |

Day 1 的部件（分词器、Embedding、softmax、生成循环）直接从参考答案导入，今天的结果不受 Day 1 代码的影响。

## 时间安排

| 时间 | 做什么 |
|---|---|
| 0–10 分钟 | 白板：残差流、RMSNorm、SwiGLU，手算两个小例子。不碰键盘 |
| 10–35 分钟 | 写代码：4 个 TODO |
| 35–40 分钟 | 跑测试 |
| 40–45 分钟 | 训练和深度实验（脚本约 40 秒，边跑边讲），收尾讨论 |

---

## 一、白板（10 分钟）

### 1.1 残差流（3 分钟）

把 Day 1 那张图中间的 blocks 展开：

```
x₀ = Embedding(idx)                    [B, T, D]     ← 残差流从这里开始
  │
  ├───────────────┐
  │        RMSNorm → SwiGLU            ← block 1：读残差流，算出一个增量
  │◄──── + ───────┘
x₁ = x₀ + F₁(Norm(x₀))                 [B, T, D]
  │
  ├───────────────┐
  │        RMSNorm → SwiGLU            ← block 2
  │◄──── + ───────┘
x₂ = x₁ + F₂(Norm(x₁))                 [B, T, D]
  │   ……
  ▼
norm_f（最后一次 RMSNorm）→ LM Head → logits [B, T, V]
```

**残差流像一块所有层共用的黑板。**

- 把每一层展开，最后的结果是 $x_L = x_0 + F_1 + F_2 + \dots + F_L$。
- Embedding 先在黑板上写下初稿。之后每一层读一读黑板，再往上添一笔。
- 没有哪一层能擦掉别人写的东西，只能往上加。
- 每一层进出的形状都是 `[B, T, D]`，所以 block 可以随便叠多少层。

**为什么要"加回去"，而不是直接 x ← F(x)？**

- **梯度有一条直通车。** $\dfrac{\partial x_{l+1}}{\partial x_l} = I + \dfrac{\partial F}{\partial x_l}$。不管 F 学成什么样，那个 $I$ 都会把梯度原封不动地传回前一层。叠 8 层、32 层，梯度都不会在半路消失。
- **每层只需要学一个小修正。** 初始化时 F 的输出很小，整个网络接近"什么都不做"，从一个不坏的起点开始。

### 1.2 RMSNorm（3 分钟）

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\text{mean}(x^2) + \varepsilon}} \odot g$$

- 分母叫 RMS（root mean square，平方的平均再开根号），衡量向量整体有多大。
- $\varepsilon$ 是一个很小的数（比如 $10^{-6}$），防止输入全是 0 时除以 0。
- $g$ 是可学习的参数，每一维一个，初始化为 1，让每一维自己决定放大多少。

**手算**（D = 2，g 取 1）：

- x = [1, 7]：平方的平均 = (1 + 49) / 2 = 25，RMS = 5，结果 **[0.2, 1.4]**。
- x = [10, 70]：平方的平均 = 2500，RMS = 50，结果还是 **[0.2, 1.4]**。
- 只保留方向和各维之间的比例，丢掉整体大小。

**为什么 MLP 前面非要有它？** 今天的 SwiGLU 大约是输入的二次函数：输入放大 10 倍，输出放大约 100 倍。

| 输入的 RMS | 0.01 | 0.1 | 1 | 10 | 100 |
|---|---|---|---|---|---|
| SwiGLU 输出的 RMS | 3.5e-7 | 3.5e-5 | 3.5e-3 | 0.45 | 49 |

- 输入太小，输出小得更快，梯度几乎为 0，学不动。
- 输入太大，输出大得更快，叠几层就溢出成 inf。
- RMSNorm 把每个 MLP 的输入固定在 RMS = 1 附近，两头的问题都没了。

**和 LayerNorm 的区别。** LayerNorm 先减去均值，再除以标准差，最后还加一个偏置。RMSNorm 去掉了减均值和偏置，计算更省，效果差不多（Zhang & Sennrich, 2019）。Llama 和 OLMo 2 都用 RMSNorm。

**为什么要先转成 float32 再算？** Day 1 讲过，fp16 能表示的最大数是 65,504。向量里只要有一个数是 300，它的平方 90,000 就已经溢出。所以先转成 float32 算完，再转回原来的类型。Llama 和 OLMo 2 的代码都是这么写的。

### 1.3 SwiGLU（3 分钟）

```
x [B,T,D] ─┬─► gate_proj ─► SiLU ─┐
           │                      ⊙ ─► down_proj ─► [B,T,D]
           └─► up_proj ───────────┘
               [B,T,H]          [B,T,H]
```

**SiLU：** $\text{SiLU}(z) = z \cdot \sigma(z)$，其中 $\sigma$ 是 sigmoid。

| z | −2 | 0 | 2 |
|---|---|---|---|
| SiLU(z) | −0.24 | 0 | 1.76 |

像 ReLU，但处处光滑，负数那一边留了一点点。

**门控（GLU 的 G）：** gate 那一路决定"开多大"，up 那一路提供"内容"，两者逐元素相乘。

- 例：gate = [2, −2]，up = [3, 3]。
- SiLU(gate) = [1.76, −0.24]，乘上 up 得到 [5.28, −0.72]。
- 第一个通道几乎全开，第二个几乎关上。

**中间层宽度 H 为什么是 8D/3？**

- GPT-2 的 MLP 只有两个矩阵，H = 4D，参数量 2 × D × 4D = 8D²。
- SwiGLU 有三个矩阵，参数量 3 × D × H。令它也等于 8D²，得 H = 8D/3。
- D = 64：8 × 64 / 3 ≈ 170.7，向上取到 16 的倍数，得 **176**。
- D = 4096：约 10,923，向上取到 256 的倍数，得 **11,008**，正是 Llama 2 7B 和 OLMo 2 7B 的 MLP 宽度。
- 大模型的参数大部分在 MLP 里。OLMo 2 7B 每层 MLP 有 3 × 4096 × 11008 ≈ 1.35 亿个参数，32 层共约 43 亿，占全部 73 亿的六成左右。

**为什么门控更好？** 提出 SwiGLU 的论文（Shazeer, 2020）结尾写道："We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence." 作者自己也说不清，只知道实验效果好。

**逐位置：** 同一个 MLP 对每个位置各算一遍，位置之间不交流。所以今天的模型里，第 t 位仍然只看得到第 t 个字符。

### 1.4 归一化放在哪儿（1 分钟，Day 6 再细比）

| 放法 | 一层怎么算 | 谁在用 |
|---|---|---|
| Post-Norm | x ← Norm(x + F(x)) | 2017 年原版 Transformer、BERT |
| Pre-Norm | x ← x + F(Norm(x)) | GPT-2、Llama；**今天的写法** |
| OLMo 2 | x ← x + Norm(F(x)) | OLMo 2 |

- **Pre-Norm：** 残差流本身从来不被归一化，所以出口前要补一次，就是 `norm_f`。
- **Post-Norm：** 每一层都把残差流整个归一化一遍，梯度的直通车被打断。层数一多就难训，学习率要很小心地从小慢慢加大（warmup）。
- **OLMo 2：** 把归一化挪到增量上，先把 F 的输出归一化，再加回去。残差流仍然是直通的，每层加进去的量也被控制住了。OLMo 2 的论文说这让训练更稳定。

### 1.5 快问快答（开始写代码前 1 分钟）

1. 今天共享权重的模型，参数是 Day 1 的 9 倍，为什么 loss 还是降不到 2.48 以下？
2. RMSNorm([10, 70]) 和 RMSNorm([1, 7]) 是什么关系？
3. $x_{l+1} = x_l + F(x_l)$ 对 $x_l$ 求导是什么？去掉 "$x_l +$" 之后呢？
4. D = 4096 时，SwiGLU 的 H 取多少？一层 MLP 有多少参数？

<details>
<summary>答案</summary>

1. MLP 是逐位置的，第 t 位只看得到第 t 个字符，所以模型仍然是 Bigram。2.48 是直接数"a 后面接 b"出现的次数算出来的，是只看当前字符时最好的预测。参数再多也越不过它。
2. 一样（忽略 ε）。RMSNorm 只保留方向和比例，整体放大多少倍都会被除掉。
3. 有残差时是 $I + \partial F/\partial x_l$。去掉之后只剩 $\partial F/\partial x_l$，8 层就是 8 个矩阵连乘，很容易整体变得极小或极大。
4. 8 × 4096 / 3 ≈ 10,923，取到 256 的倍数是 11,008。一层 MLP 有 3 × 4096 × 11,008 ≈ 1.35 亿个参数。

</details>

---

## 二、写代码（25 分钟）

打开 `day2_skeleton.py`，把 4 个 TODO 填完。

**规则：**

- 不能用 `nn.Linear` / `F.linear`、`nn.RMSNorm` / `F.rms_norm` / `nn.LayerNorm`、`F.silu` / `nn.SiLU`。
- 只用 `nn.Parameter`、`@`、`pow`、`mean`、`torch.rsqrt`、`torch.sigmoid`、`.float()`、`.to()` 这些基础操作。
- 每写完一个 TODO，删掉那一行 `raise NotImplementedError`。

建议节奏：TODO 1 用 3 分钟，TODO 2 用 8 分钟，TODO 3 和 TODO 4 各 7 分钟。

### TODO 1：`ManualLinear`（3 分钟）

- **做什么：**
  - `__init__` 里创建 `self.weight`，形状 `[out_features, in_features]`，和 Day 1 一样用标准正态分布乘 0.02，再包成 `nn.Parameter`。
  - `forward` 里返回 `x @ self.weight.T`。
- **为什么形状是 `[out, in]`：** 和 `nn.Linear`、Hugging Face 的权重文件一致。加餐时可以直接把 OLMo 2 的权重装进来。
- **为什么没有偏置：** Llama、OLMo 2 这一代模型去掉了线性层的偏置，省参数，效果没有变差。

### TODO 2：`RMSNorm`（8 分钟）

- **`__init__`：** `self.weight = nn.Parameter(torch.ones(d_model))`。
- **`forward` 四步：**
  1. `x32 = x.float()`。
  2. `x32.pow(2).mean(dim=-1, keepdim=True)`，加上 `self.eps`，用 `torch.rsqrt` 求 1/√。
  3. `x32` 乘以这个系数，再乘 `self.weight`。
  4. `.to(x.dtype)` 转回输入的类型。
- **坑 1：** 用 `sum` 代替 `mean`。结果会整体小 √D 倍，测试会报前向不一致。
- **坑 2：** 忘了 `keepdim=True`。形状 `[B, T]` 和 `[B, T, D]` 对不上，广播出错。
- **坑 3：** 跳过第 1 步。平时看不出来，但测试会喂一个 fp16 的 300，你的输出会变成全 0。

### TODO 3：`silu` 和 `SwiGLU`（7 分钟）

- **`silu`：** 一行，`x * torch.sigmoid(x)`。
- **`__init__`：** 三个 `ManualLinear`，名字必须是 `gate_proj`、`up_proj`、`down_proj`，和 Hugging Face 一致：
  - `gate_proj`：D → H
  - `up_proj`：D → H
  - `down_proj`：H → D
- **`forward`：** `self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))`。
- **常见错误：** SiLU 套在 up 那一路上，或者两路都套了。形状都对，结果却不对，测试会和参考实现比出来。

### TODO 4：`MLPBlock.forward` 和 `MinimalLM.forward`（7 分钟）

**MLPBlock：** 一行，`return x + self.mlp(self.norm(x))`。

**常见错误：** 写成两行。

```python
x = self.norm(x)
return x + self.mlp(x)
```

这样加回去的是归一化**以后**的 x，残差流每过一层就被归一化一次，等于偷偷变成了 Post-Norm 的一种变形。测试会把 MLP 的输出置零，检查 block 是否原样输出原来的 x。

**MinimalLM.forward：** 和 Day 1 一样，只在投影之前多一步 `x = self.norm_f(x)`。`generate` 直接继承 Day 1 的，不用改。

---

## 三、验收（5 分钟）

```bash
pytest -v test_day2.py
```

| 测试 | 检查什么 |
|---|---|
| `test_linear_matches_pytorch` | TODO 1：形状是 `[out, in]`；前向和梯度都与 `nn.Linear(bias=False)` 一致 |
| `test_rmsnorm_matches_pytorch` | TODO 2：前向、对输入的梯度、对 weight 的梯度，都与 `nn.RMSNorm` 一致 |
| `test_rmsnorm_scale_invariance_and_fp16` | TODO 2：白板上的 [1, 7] → [0.2, 1.4]；放大 10 倍结果不变；fp16 的 300 不溢出 |
| `test_silu_matches_pytorch` | TODO 3：与 `F.silu` 一致；白板上的 −0.24、0、1.76 |
| `test_swiglu_matches_reference` | TODO 3：三个线性层的名字和形状；参数量 3DH；前向与参考实现一致 |
| `test_mlp_block_residual_and_positionwise` | TODO 4：MLP 输出为 0 时原样通过；改一个位置，其他位置不变 |
| `test_model_uses_blocks_and_final_norm` | TODO 4：参数量、经过 blocks、用了 norm_f、共享与不共享、generate |

7 个全部通过后继续。

---

## 四、训练与深度实验（5 分钟）

```bash
python train_day2.py
```

CPU 上约 40 秒，可以边跑边讲。下面是参考答案的实际输出。

**1. Bigram 的天花板。**

```
1. Bigram 天花板：直接数数得到的 val loss = 2.482
```

- 脚本数了一遍训练集里每一对"a 后面接 b"出现了多少次，换成概率，再到验证集上算 loss。
- 这是只看当前字符时能做到的最好成绩。今天的模型再大，也还是只看当前字符。

**2. 主实验：加一个 MLPBlock。**

```
  step     Day1 共享     Day2 共享   Day2 不共享
     0         4.174         4.191         4.181
   500         3.100         2.523         2.525
  1000         3.071         2.470         2.470
  1500         3.060         2.464         2.463
  2000         3.079         2.474         2.475

最终 val loss：Day1 共享 3.062，Day2 共享 2.493，Day2 不共享 2.491
（Bigram 天花板 2.482）

'h' 后面最可能跟什么：
   Day1 共享：'t':0.15  'h':0.14  ' ':0.13  'e':0.08  'a':0.07
   Day2 共享：'e':0.34  'a':0.17  'i':0.15  'o':0.10  ' ':0.10
```

- **共享权重的模型从 3.06 降到 2.49。** Day 1 说过，共享权重的毛病是打分左右对称，"h 后面接 h" 的得分天然偏大。现在中间多了一个 block，最后一位的向量 $h_t$ 不再等于输入向量 $e_{x_t}$，对称被打破，'h' 后面终于是 'e' 了。
- **不共享的模型没有变好**：2.491，和 Day 1 一模一样，两个都贴着天花板 2.48。

**3. 深度实验：叠 8 层，拆掉零件。**

(a) 训练前，信号能不能传到最后一层，梯度能不能传回第一层：

```
   做法            第 8 层输出的 RMS  第 1 层的梯度  第 8 层的梯度
   标准                      2.2e-02        1.2e-01        9.8e-02
   去掉残差                  3.1e-03        6.8e+00        6.5e-01
   去掉 RMSNorm              2.0e-02        4.3e-05        4.4e-05
   两个都去掉                0.0e+00        0.0e+00        0.0e+00
```

- **标准：** 信号原样传到底，每层的梯度都在 0.1 左右，很均匀。
- **去掉残差：** 梯度从后往前一路变大，第 1 层是第 8 层的 10 倍。各层步调不一致，很难一起训练。
- **去掉 RMSNorm：** 信号靠残差传到了底，但 MLP 的输入只有 0.02 这么大，平方以后更小，梯度只有 0.00004，MLP 几乎学不动。
- **两个都去掉：** 每过一层，信号大约变成 0.0035 × x²，相当于平方一次再缩小几百倍。0.02 → 0.0000014 → 0.000000000000007，到第 3 层已经是 0，梯度也全是 0。

(b) 训练 500 步：

```
  step          标准      去掉残差
     0         4.180         4.176
   250         2.531         3.292
   500         2.525         3.357
```

去掉残差的模型卡在 3.3，比 Day 1 什么都没有的 Bigram 还差。

(c) 稳定性：

```
   标准          10 次里炸了 0 次
   去掉 RMSNorm  10 次里炸了 4 次
```

去掉 RMSNorm 以后，MLP 一旦学大了，二次放大就会失控，几步之内变成 inf，接着是 NaN。能不能训成功全看运气。

---

## 五、收尾讨论（2 分钟）

**今天 loss 为什么不降？**

- MLP 再深再宽，也只是在每个位置上把当前字符"想"得更透。它不知道前面是什么字，所以越不过 Bigram 的天花板。
- 要越过 2.48，模型必须看到前文。这就是明天 Day 3 的因果自注意力。

**那今天写的东西有什么用？**

- **MLP 是大模型的主体。** 大约三分之二的非词表参数在这里。研究发现 MLP 像一张"键值表"：`gate_proj` 和 `up_proj` 的每一行检测某种模式，`down_proj` 的对应列把相关信息写回残差流（Geva 等, 2021）。3Blue1Brown 第 7 章讲的就是这个。
- **残差和归一化让深度成为可能。** 深度实验说明，去掉任何一个，8 层就训不动或者不稳定。Day 6 要叠多层完整的 block，靠的就是今天这套结构。

**loss 阶梯更新：**

| 天 | 模型 | val loss |
|---|---|---|
| — | Bigram 天花板（直接数数） | 2.48 |
| 1 | Bigram，共享权重 | 3.06 |
| 1 | Bigram，不共享权重 | 2.49 |
| 2 | + RMSNorm + SwiGLU（共享权重） | 2.49 |

---

## 课后（可选）

- Shazeer《GLU Variants Improve Transformer》（2020）：只有 4 页，比较了各种门控 MLP，结尾就是那句 "divine benevolence"。
- **思考题：** 一个 block 都不加，只在 LM Head 前面加一个 `norm_f`，共享权重的模型 loss 能到多少？比 3.06 好还是比 2.49 好？为什么？

  提示："a 后面接 b" 的得分变成 $\sum_i g_i\, e_{a,i}\, e_{b,i} \,/\, \text{RMS}(e_a)$。$g_i$ 可以是负数。

  <details>
  <summary>答案</summary>

  实测约 2.71，介于两者之间。

  - $g_i$ 可以是负数，所以 "a 后面接 a" 的得分 $\sum_i g_i\, e_{a,i}^2$ 不再一定最大，"hh" 的问题解决了。
  - 但 $\sum_i g_i\, e_{a,i}\, e_{b,i}$ 对 a、b 仍然是对称的，只差一个只和 a 有关的缩放 $1/\text{RMS}(e_a)$。"h 后面接 e" 和 "e 后面接 h" 还是被绑在一起，所以到不了 2.49。
  - 实测 'h' 后面排第一的是 't'（21%）："th" 非常常见，对称的打分让 "ht" 也跟着变高。

  codelab 的最后一步可以直接跑这个实验。

  </details>
