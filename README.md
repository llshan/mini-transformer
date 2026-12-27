# mini-transformer：一周手写一个现代 Transformer

每天 45 分钟，7 天，只用 PyTorch 的基础张量操作，从零写出一个现代的 decoder-only 语言模型（Llama / OLMo 2 这一路的结构）。

## 每天的节奏

| 时间 | 做什么 |
|---|---|
| 前 12 分钟 | 白板：画数据流，标张量形状，讲清楚为什么要这样设计。不碰键盘 |
| 中间 23 分钟 | 手写当天的组件。不用 `nn.Linear`、`nn.Embedding`、`nn.Transformer` 等现成封装 |
| 最后 10 分钟 | 跑 pytest，和 PyTorch 自带的实现对齐，误差在 1e-5 以内；再训练一次，更新下面的 loss 阶梯 |

## 一周安排

Day 1–7 和两个加餐（MoE、优化器与学习率）全部完成。

| 天 | 主题 | 手写 | 验收 |
|---|---|---|---|
| 1 | 全景：文字怎么变成下一个字 | 字符分词器、Embedding、LM Head、带温度的 softmax、生成循环 | 测试；训练成 Bigram |
| 2 | 残差流与逐位置的 MLP | 无偏置线性层、RMSNorm、SwiGLU、Pre-Norm 残差块 | 前向和梯度与 `nn.RMSNorm` 一致；叠 8 层，拆掉残差或 RMSNorm 看会发生什么 |
| 3 | 因果自注意力（单头） | 缩放点积注意力、下三角 mask | 改动最后一个字，前面所有位置的输出不变 |
| 4 | 多头、GQA、QK-Norm | 拆头与合头、KV 头共享、QK-Norm | 前向和梯度与 `F.scaled_dot_product_attention(enable_gqa=True)` 一致；算清 KV 缓存省了多少 |
| 5 | 位置信息：RoPE | 平面旋转、cos/sin 频率表、`rotate_half` 与 `apply_rope`、带 RoPE 的多头注意力 | 前向和梯度与参考实现一致；打分只取决于相对位置 m − n；打乱前文，预测会变 |
| 6 | 组装与训练 | Block（Pre-Norm、Post-Norm、OLMo 2 三种归一化放法）、堆叠多层、手写交叉熵 | 单个 batch 能把 loss 压到接近 0；正式训练后看 val loss 和生成的文本 |
| 7 | 推理与可解释性 | KV Cache 增量解码；读取和干预残差流的 hook | 有无缓存的输出逐位一致，并比较速度；注入向量后看概率分布的变化 |
| 加餐 | 混合专家（MoE）：参数多，每个字算的不多 | 路由器（softmax + top-k）、按专家分组算的 MoE 层、负载均衡 loss | 只有 1 个专家时和 SwiGLU 一致，4 个挑 2 个时和一个字一个字算的一致；和小 dense、Day 6 比训练结果；不加负载均衡看专家挤在一起；看专家怎么分工 |
| 加餐 | 优化器与学习率 | 按历史顺序，从 1847 年的梯度下降讲到 2024 年的 Muon：SGD + 动量、AdamW（偏差修正、和梯度分开的权重衰减）、Muon（Newton–Schulz 正交化）、WSD 学习率表 | SGD、AdamW 和 `torch.optim` 的一致，Muon 和 `torch.optim.Muon` 只差 bfloat16 的误差；同一个模型换四个优化器训练；AdamW 的学习率扫一遍；WSD 和余弦比 |
| 加餐（计划中） | 对齐真模型 | 把 OLMo 2 1B 的权重装进自己写的模型 | logits 与 Hugging Face 的实现一致 |

## loss 阶梯

数据：Tiny Shakespeare，字符级，验证集取最后 10%。每天加完组件后训练一次，记录在这里。

| 天 | 模型 | val loss |
|---|---|---|
| — | 均匀瞎猜（ln 65） | 4.174 |
| — | Bigram 天花板：直接数数，只看当前字符时的最好成绩 | 2.48 |
| 1 | Bigram，共享权重 | 3.06 |
| 1 | Bigram，不共享权重 | 2.49 |
| 2 | + RMSNorm + SwiGLU（共享权重） | 2.49 |
| 3 | + 因果注意力（单头，还没有位置信息） | 2.37 |
| 4 | + 多头（8 个 Q 头、2 个 KV 头）+ QK-Norm | 2.35 |
| 5 | + RoPE | 1.82 |
| 6 | 6 层、d_model = 128；预热 + 余弦衰减 + 梯度裁剪 | 1.55 |
| 加餐 | 每层的 MLP 换成 4 个小专家（MoE），每个字只算 1 个 | 约 1.54（每段 128 个字，跑了三次 1.537–1.549）：和每个字算得一样多的小 dense 分不出高下；这样算，Day 6 是 1.532 |
| 加餐 | 优化器换成 Muon（Block 里的矩阵用 Muon，其余用 AdamW），只训练 1000 步 | 约 1.52（每段 128 个字；换一个随机种子是 1.505）：同样 1000 步，AdamW 1.554；Day 6 用 AdamW 训练 2000 步是 1.532 |

Day 7 不训练：用 Day 6 的模型做推理（KV 缓存）和可解释性实验。

## 环境

```bash
cd ~/src/mini-transformer
source .venv/bin/activate        # 已装好 torch、pytest、numpy、jupyterlab
jupyter lab day7_codelab.ipynb   # codelab 方式
# 或者用 .py 文件：
pytest -v test_day7.py
python run_day7.py
```

在 Colab 里用：打开 colab.research.google.com，选"文件 → 上传笔记本"，上传当天的 `dayN_codelab.ipynb`。语料会自动下载。Day 1–5 不需要 GPU；Day 6 的训练有 GPU 会快很多（"运行时 → 更改运行时类型"选 GPU），只有 CPU 也能跑完，约 13 分钟。Day 7 不训练，用的模型 `data/day6_model.pt` 在 Colab 里会自动下载。加餐 MoE 要训练两个模型：有 GPU 或 MPS 约 7 分钟；只有 CPU 时 2000 步要 20 分钟以上，可以用 `python train_moe.py --steps 500`（codelab 里把 `STEPS` 改成 500）先看个大概。加餐 优化器与学习率要训练 11 个模型：有 GPU 或 MPS 约 7 分钟；只有 CPU 约 30 分钟，可以用 `python train_optim.py --steps 300`（codelab 里把 `STEPS` 改成 300，约 11 分钟）先看个大概。

在新机器上从头搭环境：

```bash
cd mini-transformer
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/jupyter lab day1_codelab.ipynb
```

需要 Python 3.10 到 3.12。`python3 --version` 显示更新的版本时，PyTorch 可能还没有对应的安装包，可以先用 `brew install python@3.12` 装一个 3.12。语料 `data/tinyshakespeare.txt` 已经包含在项目里。

这台机器默认的 `python3` 是 3.15，没试过能不能装 PyTorch，所以用的是 3.12。这台 Mac 没有 CUDA。从 Day 6 开始模型变大，`train_day6.py` 和 codelab 会自动用 MPS（Apple 芯片的 GPU），约 4 分钟跑完；之前的模型很小，直接用 CPU 更快。

## 文件

| 路径 | 内容 |
|---|---|
| `docs/dayN.md`、`docs/dayN.html` | 每天的教程：白板提纲、编码指引、验收、讨论 |
| `dayN_codelab.ipynb` | 动手版 codelab：每一步填空，运行检查单元即时看到 ✅ / ❌，最后训练和做实验。本地或 Google Colab 都能用 |
| `dayN_codelab_solution.ipynb` | 完成版 codelab：参考答案已经填好，从头运行过，带全部输出。不用跑就能对答案、看每一步的预期结果 |
| `dayN_skeleton.py` | 当天要填的骨架 |
| `test_dayN.py` | 验收测试。默认测骨架；加上 `IMPL=solutions.dayN_solution` 测参考答案 |
| `train_dayN.py` | 当天的训练脚本（Day 7 不训练，是 `run_day7.py`：实验脚本） |
| `solutions/` | 参考答案 |
| `docs/dayN_guide.html` | 逐行代码精讲：参考答案一行一行讲，每处带一个具体的数字例子 |
| `moe_skeleton.py`、`test_moe.py`、`train_moe.py`、`moe_codelab.ipynb`、`moe_codelab_solution.ipynb`、`docs/moe.md`、`docs/moe.html`、`docs/moe_guide.html` | 加餐 MoE 的同一套文件，用法和每天的一样 |
| `optim_skeleton.py`、`test_optim.py`、`train_optim.py`、`optim_codelab.ipynb`、`optim_codelab_solution.ipynb`、`docs/optim.md`、`docs/optim.html`、`docs/optim_guide.html` | 加餐 优化器与学习率的同一套文件 |
| `tools/` | 生成 `docs/day2.html` 到 `docs/day7.html`、`docs/moe.html`、`docs/optim.html` 和各天 codelab 的脚本。改教程内容时用，见 `tools/README.md` |
| `data/` | 语料；`day6_model.pt` 是 Day 6 的参考答案训练出来的模型（验证集 1.55），Day 7 用它做实验、加餐 MoE 拿它来比，大家拿到的是同一个 |
| `checkpoints/` | `train_day6.py` 存下的模型 `day6.pt`。不进 git，自己跑一遍就有；Day 7 想用自己训练的：`python run_day7.py --ckpt checkpoints/day6.pt` |
