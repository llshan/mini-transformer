"""生成 optim_codelab.ipynb（学生版）；加 --filled 再生成一份填好参考答案的，用来从头跑一遍做验证。

用法（在仓库根目录）：
    python tools/build_optim_codelab.py
    python tools/build_optim_codelab.py --filled /tmp/optim_filled.ipynb
"""
import argparse
import re
from pathlib import Path

import nbformat as nbf

# 实验 2–4 一共要训练多久（整数，分钟），量出来再填：
#   TRAIN_MIN：有 GPU 或 Apple 芯片，STEPS = 1000（notebook 默认）
#   CPU_MIN：  只有 CPU，第 7 步的 STEPS 改成 300
# 还是 None 时，notebook 里原样留着 {{TRAIN_MIN}}、{{CPU_MIN}}；两个都填了，build() 才检查没有剩下的 {{…}}。
TRAIN_MIN = 7
CPU_MIN = 11

DAY = "optim"
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--filled", metavar="PATH", help="另外生成一份填好参考答案的 notebook，用来从头跑一遍做验证")
_args = _ap.parse_args()
repo = str(Path(__file__).resolve().parent.parent)
out_learner, out_filled = f"{repo}/{DAY}_codelab.ipynb", _args.filled


def body_of(path):
    src = open(path, encoding="utf-8").read()
    src = src.split('"""', 2)[2] if src.startswith('"""') else src  # 去掉开头的模块说明
    src = re.sub(r"^(import|from) .*\n", "", src, flags=re.M)
    src = re.sub(r"^# Day 1–\d 的部件.*\n", "", src, flags=re.M)
    return src.strip()


d1 = body_of(f"{repo}/solutions/day1_solution.py")
d2 = body_of(f"{repo}/solutions/day2_solution.py")
d3 = body_of(f"{repo}/solutions/day3_solution.py")
d4 = body_of(f"{repo}/solutions/day4_solution.py")
d5 = body_of(f"{repo}/solutions/day5_solution.py")
d6 = body_of(f"{repo}/solutions/day6_solution.py")
# 前几天的 MinimalLM 按名字找 Block、MultiHeadAttention，所以前几天的改名，Day3LM … Day5LM 才不会用错；
# 今天用的 MinimalLM、Block 就是 Day 6 的。Day 6 的 train_step 改名 day6_train_step：今天的 train_step 是新的（可以有好几个优化器）
d3 = re.sub(r"\bBlock\b", "Day3Block", d3)
d4 = re.sub(r"\bBlock\b", "Day4Block", d4)
d4 = re.sub(r"\bMultiHeadAttention\b", "Day4MHA", d4)
d5 = re.sub(r"\bBlock\b", "Day5Block", d5)
d5 = re.sub(r"\bMultiHeadAttention\b", "Day5MHA", d5)
d6 = re.sub(r"\btrain_step\b", "day6_train_step", d6)
do = body_of(f"{repo}/solutions/optim_solution.py")
skel = body_of(f"{repo}/optim_skeleton.py")


def grab(name, src=do):
    """取出一个顶层的 class 或 def（连同它上面的装饰器），到下一个顶层语句为止（NS_COEF = … 不算进 AdamW）。"""
    m = re.search(rf"^(?:@.*\n)*(?:class|def) {name}\b.*?(?=\n[^\s#)]|\Z)", src, re.S | re.M)
    return m.group(0).strip()


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s, **meta):
    c = nbf.v4.new_code_cell(s.strip("\n"))
    c.metadata.update(meta)
    return c


# ---------------------------------------------------------------- TODO 单元：学生版取自 optim_skeleton.py，填好的取自参考答案
NS_COEF = re.search(r"^NS_COEF = .*$", skel, re.M).group(0)
assert NS_COEF in do
TODO = {
    "todo1": grab("SGDMomentum", skel),
    "todo2": grab("AdamW", skel),
    "todo3": NS_COEF + "\n\n\n" + grab("newton_schulz", skel),
    "todo4": grab("wsd_lr", skel),
}
SOL = {
    "todo1": grab("SGDMomentum"),
    "todo2": grab("AdamW"),
    "todo3": NS_COEF + "\n\n\n" + grab("newton_schulz"),
    "todo4": grab("wsd_lr"),
}
for k in TODO:
    assert "raise NotImplementedError" in TODO[k] and "raise NotImplementedError" not in SOL[k], k
    assert "NS_COEF = " not in TODO[k].split("\n", 1)[1] and "split_params" not in TODO[k], k

GIVEN = ('# 现成的：Muon（动量 → newton_schulz → 按形状放大一点 → 更新）、split_params、train_step。运行即可\n'
         + grab("Muon", skel) + "\n\n\n" + grab("split_params", skel) + "\n\n\n" + grab("train_step", skel)
         + '\n\n\nprint("Muon、split_params、train_step 已就绪。")')

# 每个 TODO 的讲解取自 docs/optim.md 的"二、写代码"，和网页版一致
_doc = open(f"{repo}/docs/optim.md", encoding="utf-8").read()
_code = _doc[_doc.index("## 二、写代码"): _doc.index("## 三、验收")]
_parts = re.split(r"^### TODO \d.*\n", _code, flags=re.M)
assert len(_parts) == 5, len(_parts)


def _nb(s):
    return s.replace("测试", "检查").replace("骨架里", "代码里").strip()


INTRO = _nb(_parts[0].split("\n", 1)[1].replace("打开 `optim_skeleton.py`。", ""))
HINT = {f"todo{i}": _nb(p) for i, p in enumerate(_parts[1:], start=1)}
HINT["todo3"], MUON_NOTE = HINT["todo3"].split("`Muon.step` 是现成的", 1)
MUON_NOTE = "`Muon.step` 是现成的" + MUON_NOTE
HINT["todo4"], SPLIT_NOTE = HINT["todo4"].split("`split_params` 和 `train_step` 是现成的", 1)
SPLIT_NOTE = "`split_params` 和 `train_step` 也是现成的" + SPLIT_NOTE
HINT = {k: v.strip() for k, v in HINT.items()}
assert INTRO.startswith("三个优化器都继承") and all(v.startswith("```python") for v in HINT.values()), HINT

# ---------------------------------------------------------------- 共用的单元
SETUP = r'''
import math, os, time, unicodedata, urllib.request
import torch
import torch.nn as nn

if torch.cuda.is_available():
    DEV = "cuda"                   # NVIDIA 显卡（Colab 里选 "运行时 → 更改运行时类型 → GPU"）
elif torch.backends.mps.is_available():
    DEV = "mps"                    # Apple 芯片的 GPU
else:
    DEV = "cpu"

DATA = "data/tinyshakespeare.txt"
os.makedirs("data", exist_ok=True)
if not os.path.exists(DATA):       # 在 Colab 里第一次运行时自动下载语料
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", DATA)

def pad(s, width, right=False):
    """按显示宽度补空格（一个汉字占两格），后面打印的表格才能对齐。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return " " * (width - w) + s if right else s + " " * (width - w)

print("PyTorch", torch.__version__, "| 设备", DEV, "| 语料", f"{os.path.getsize(DATA):,}", "字节")
if not hasattr(torch.optim, "Muon"):
    print("这个 PyTorch 没有 torch.optim.Muon：检查 TODO 3 时跳过和它的对比，别的照常")
'''

PARTS = ('#@title Day 1–6 的部件（已经写好，运行即可） { display-mode: "form" }\n'
         "# 分词器、Embedding、softmax、生成循环、线性层、RMSNorm、SwiGLU、注意力、多头、RoPE、\n"
         "# Day 6 的模型、交叉熵、学习率表 lr_at、梯度裁剪，和 solutions/ 里的参考答案一样\n\n"
         + d1 + "\n\n\nDay1LM = MinimalLM\n\n\n" + d2 + "\n\n\nDay2LM = MinimalLM\n\n\n" + d3
         + "\n\n\nDay3LM = MinimalLM\n\n\n" + d4 + "\n\n\nDay4LM = MinimalLM\n\n\n" + d5
         + "\n\n\nDay5LM = MinimalLM\n\n\n" + d6
         + "\n\n\n# 今天用的 MinimalLM 就是上面 Day 6 的；Day 6 的 train_step 改名叫 day6_train_step，今天的 train_step 在第 4 步\n"
         'print("Day 1–6 的部件已就绪。")')

CHECKS = r'''
#@title 检查工具（运行即可，不用看代码） { display-mode: "form" }
import ast, copy, inspect, textwrap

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
    print(f"\n🎉 {title}全部通过，进入下一步。" if ok else "\n改好后，先重新运行上面的代码单元，再运行这个检查。")

# 规则：优化器自己写，不能用 torch.optim 里现成的；正交化用 Newton–Schulz，不能用 SVD、QR
_FORBIDDEN = {"SGD", "Adam", "AdamW", "Muon", "lr_scheduler", "svd", "svdvals", "pinv", "eigh", "qr"}
_HAS_MUON = hasattr(torch.optim, "Muon")

def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))

def _funcs(obj):
    """一个函数；或者一个类里自己写的每个方法（notebook 里的类拿不到整段源码，一个方法一个方法地看）。"""
    if not inspect.isclass(obj):
        return [obj]
    return [inspect.unwrap(f) for f in vars(obj).values() if inspect.isfunction(inspect.unwrap(f))]

def _rule(*objs):
    """在源码里找现成的实现：torch.optim.SGD / Adam / AdamW / Muon、lr_scheduler、SVD、QR……"""
    def f():
        used = []
        for o in objs:
            for fn in _funcs(o):
                try:
                    src = textwrap.dedent(inspect.getsource(fn))
                except (OSError, TypeError):
                    continue
                for node in ast.walk(ast.parse(src)):
                    if isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN:
                        used.append(f"{o.__name__} 里用了 {_dotted(node)}")
                    if isinstance(node, ast.Name) and node.id in _FORBIDDEN and \
                            (getattr(globals().get(node.id), "__module__", None) or "").startswith("torch"):
                        used.append(f"{o.__name__} 里用了 {node.id}")   # from torch.optim import AdamW 这种
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr.startswith("_foreach"):
                        used.append(f"{o.__name__} 里用了 {_dotted(node.func)}")
                    if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("torch"):
                        used += [f"{o.__name__} 里导入了 {node.module}.{a.name}" for a in node.names if a.name in _FORBIDDEN]
        assert not used, "今天要自己写，不能用现成的实现：" + "；".join(sorted(set(used)))
    return f

def _feed(opt, p, grads):
    """把梯度一个一个喂给优化器，每喂一个走一步，记下每一步以后的参数。"""
    out = []
    for g in grads:
        p.grad = torch.tensor(g, dtype=torch.float)
        opt.step()
        out.append(p.detach().clone().tolist())
    return out

def _tiny(seed=0):
    torch.manual_seed(seed)
    return MinimalLM(65, 32, n_layers=2, n_heads=4, n_kv_heads=2)

def _run(model, opts, steps, seed=1):
    torch.manual_seed(seed)
    x, y = torch.randint(0, 65, (4, 16)), torch.randint(0, 65, (4, 16))
    for _ in range(steps):
        for o in opts:
            o.zero_grad()
        cross_entropy(model(x), y).backward()
        for o in opts:
            o.step()
    return torch.cat([p.detach().flatten() for p in model.parameters()])

def check_sgd(SGDMomentum):
    def hand():
        p = torch.zeros(1, requires_grad=True)
        ws = _feed(SGDMomentum([p], lr=0.1, momentum=0.9), p, [[1.0]] * 3)
        if abs(ws[0][0] - 0.1) < 1e-6:
            raise AssertionError("第一步 w 变成了 +0.1：方向反了，梯度下降是 w ← w − lr·m")
        assert abs(ws[0][0] + 0.1) < 1e-6, f"第一步：m = 1，w = 0 − 0.1 × 1 = −0.1，得到 {ws[0][0]:.4f}"
        if abs(ws[1][0] + 0.2) < 1e-6:
            raise AssertionError("第二步 w = −0.2：m 没有记下来。要原地改 self.state 里的 m（m.mul_(μ).add_(g)），"
                                 "写成 m = μ * m + g 只是换了一个新张量，下一步拿到的还是旧的")
        assert abs(ws[1][0] + 0.29) < 1e-6, f"第二步：m = 0.9 × 1 + 1 = 1.9，w = −0.1 − 0.19 = −0.29，得到 {ws[1][0]:.4f}"
        assert abs(ws[2][0] + 0.561) < 1e-6, f"第三步：m = 0.9 × 1.9 + 1 = 2.71，w = −0.29 − 0.271 = −0.561，得到 {ws[2][0]:.4f}"
    def flip():
        p = torch.zeros(1, requires_grad=True)
        ws = _feed(SGDMomentum([p], lr=0.1, momentum=0.9), p, [[1.0], [-1.0], [1.0]])
        assert abs(ws[2][0] + 0.181) < 1e-6, \
            f"梯度来回翻（1、−1、1）：m = 1、−0.1、0.91，w = −0.1、−0.09、−0.181，得到 {ws[2][0]:.4f}"
        p = torch.zeros(1, requires_grad=True)
        ws = _feed(SGDMomentum([p], lr=0.1, momentum=0.0), p, [[1.0]] * 3)
        assert abs(ws[2][0] + 0.3) < 1e-6, f"μ = 0 就是普通的梯度下降：每步走 0.1，三步以后 −0.3，得到 {ws[2][0]:.4f}"
    def same():
        a, b = _tiny(), _tiny()
        oa, ob = SGDMomentum(a.parameters(), lr=0.1, momentum=0.9), torch.optim.SGD(b.parameters(), lr=0.1, momentum=0.9)
        pa, pb = _run(a, [oa], 10), _run(b, [ob], 10)
        assert torch.allclose(pa, pb, atol=1e-5), f"10 步以后和 torch.optim.SGD 差了 {(pa - pb).abs().max():.2e}"
        for k in range(10):                    # 再走 10 步，学习率每步都变（像预热）
            for o in (oa, ob):
                o.param_groups[0]["lr"] = 0.01 * (k + 1)
            pa, pb = _run(a, [oa], 1), _run(b, [ob], 1)
        assert torch.allclose(pa, pb, atol=1e-5), \
            (f"学习率每步在变（0.01、0.02……0.1）时，和 torch.optim.SGD 差了 {(pa - pb).abs().max():.2e}。"
             "m 里只攒梯度（m ← μ·m + g），lr 在更新 w 时才乘；把 lr 乘进 m，学习率一变就不对了")
    _report("SGDMomentum.step", [
        ("白板 1.2 节：梯度一直是 1，w = −0.1、−0.29、−0.561", hand),
        ("梯度 1、−1、1，w = −0.1、−0.09、−0.181；μ = 0 就是普通的梯度下降", flip),
        ("小模型走 10 步，和 torch.optim.SGD(momentum=0.9) 一样；再走 10 步、学习率每步在变，也一样", same),
        ("没有用 torch.optim 里现成的优化器", _rule(SGDMomentum))])

def check_adamw(AdamW):
    def first():
        p = torch.zeros(3, requires_grad=True)
        opt = AdamW([p], lr=0.01, weight_decay=0.0)
        ws = _feed(opt, p, [[0.5, -0.001, 20.0]])
        if all(abs(abs(w) - 0.0316) < 1e-3 for w in ws[0]):
            raise AssertionError("第一步走了 0.0316 = 0.01 × 0.1 / √0.001：少了偏差修正。"
                                 "m̂ = m / (1 − β1^t)，v̂ = v / (1 − β2^t)，t 从 1 开始")
        if abs(abs(ws[0][1]) - 0.00995) < 2e-6:
            raise AssertionError("梯度小的那个参数只走了 0.00995：eps 加错了地方。是 √v̂ + eps（开方以后再加），"
                                 "不是 √(v̂ + eps)：v̂ = 1e-6 时，√(1e-6 + 1e-8) 比 √1e-6 大了 0.5%")
        assert all(abs(abs(w) - 0.01) < 1e-5 for w in ws[0]), \
            f"第一步 m̂ = g，v̂ = g²，每个参数都走 lr × g / |g| = ±0.01，得到 {[round(w, 5) for w in ws[0]]}"
        assert ws[0][0] < 0 and ws[0][1] > 0 and ws[0][2] < 0, f"方向和梯度相反：应该是 [−0.01, +0.01, −0.01]，得到 {ws[0]}"
        st = opt.state[p]
        assert st.get("t") == 1, '第一步以后 self.state[p]["t"] 应该是 1'
        assert torch.allclose(st["m"], torch.tensor([0.05, -0.0001, 2.0]), rtol=1e-4), \
            f"m = 0.9 × 0 + 0.1 × g = [0.05, −0.0001, 2.0]，得到 {st['m'].tolist()}"
        assert torch.allclose(st["v"], torch.tensor([0.00025, 1e-9, 0.4]), rtol=1e-4), \
            f"v = 0.999 × 0 + 0.001 × g² = [0.00025, 1e-9, 0.4]，得到 {st['v'].tolist()}"
    def second():
        p = torch.zeros(3, requires_grad=True)
        opt = AdamW([p], lr=0.01, weight_decay=0.0)
        _feed(opt, p, [[0.5, -0.001, 20.0]])
        ws = _feed(opt, p, [[0.5, 0.001, 20.0]])
        assert abs(ws[0][0] + 0.02) < 1e-5 and abs(ws[0][2] + 0.02) < 1e-5, \
            f"第二步梯度没变的两个参数又走了 0.01，到 −0.02，得到 {ws[0][0]:.5f}、{ws[0][2]:.5f}"
        assert abs(ws[0][1] - 0.009474) < 2e-5, \
            f"第二个参数的梯度反了号：m̂ 只有 5.3e-5，只往回走 0.00053，到 0.009474，得到 {ws[0][1]:.6f}"
    def decay():
        p = torch.tensor([4.0, -0.2], requires_grad=True)
        w = _feed(AdamW([p], lr=0.1, weight_decay=0.5), p, [[0.0, 0.0]])[0]
        if abs(w[0] - 3.9) < 1e-4 and abs(w[1] + 0.1) < 1e-4:
            raise AssertionError("w 变成了 [3.9, −0.1]：weight_decay × w 被当成了梯度（L2），又被 Adam 除成了 ±lr。"
                                 "AdamW 是直接缩小参数：w ← w × (1 − lr × weight_decay)")
        if abs(w[0] - 4.0) < 1e-6:
            raise AssertionError("梯度是 0，参数一点没变：忘了权重衰减 w ← w × (1 − lr × weight_decay)")
        if abs(w[0] - 2.0) < 1e-4:
            raise AssertionError("w 缩小了一半：比例是 1 − lr × weight_decay，不是 1 − weight_decay")
        assert abs(w[0] - 3.8) < 1e-5 and abs(w[1] + 0.19) < 1e-5, \
            f"梯度是 0：w ← w × (1 − 0.1 × 0.5) = 0.95 × w，应该是 [3.8, −0.19]，得到 {[round(v, 5) for v in w]}"
    def same():
        a, b = _tiny(), _tiny()
        groups = lambda m: [{"params": [p for p in m.parameters() if p.ndim == 2], "weight_decay": 0.1},
                            {"params": [p for p in m.parameters() if p.ndim < 2], "weight_decay": 0.0}]
        pa = _run(a, [AdamW(groups(a), lr=1e-2)], 10)
        pb = _run(b, [torch.optim.AdamW(groups(b), lr=1e-2)], 10)
        assert torch.allclose(pa, pb, atol=1e-5), f"10 步以后和 torch.optim.AdamW 差了 {(pa - pb).abs().max():.2e}"
    _report("AdamW.step", [
        ("白板 1.3 节：第一步每个参数都正好走 0.01；m、v 的值", first),
        ("第二步：梯度没变的又走 0.01；反了号的只往回走 0.00053", second),
        ("权重衰减和梯度分开：梯度是 0 时，w = [4, −0.2] 变成 [3.8, −0.19]", decay),
        ("两组参数（衰减 0.1 和 0），小模型走 10 步，和 torch.optim.AdamW 一样", same),
        ("没有用 torch.optim 里现成的优化器", _rule(AdamW))])

def _ns_ref(G, steps=5):
    """参考写法：同样的迭代，用 float64 算。"""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.double() / G.double().norm()
    tall = X.shape[0] > X.shape[1]
    X = X.T if tall else X
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return (X.T if tall else X).float()

def check_newton_schulz(newton_schulz, Muon):
    def hand():
        out = newton_schulz(torch.diag(torch.tensor([3.0, 0.1])))
        assert out.shape == (2, 2), f"形状不变，应该是 [2, 2]，得到 {tuple(out.shape)}"
        if torch.isnan(out).any() or out.abs().max() > 100:
            raise AssertionError("结果炸了：迭代之前要先除以 G.norm()，奇异值都小于等于 1，迭代才收得住")
        assert torch.allclose(out, torch.diag(torch.tensor([0.6970, 1.1288])), atol=1e-3), \
            f"应该是 diag(0.697, 1.129)（白板 1.4 节的表），得到 {[[round(v, 4) for v in r] for r in out.tolist()]}"
    def shapes():
        torch.manual_seed(0)
        for shape in [(24, 64), (64, 24), (32, 32)]:
            G = torch.randn(*shape)
            try:
                out = newton_schulz(G)
            except NotImplementedError:
                raise
            except RuntimeError as e:
                raise AssertionError(f"{shape} 的矩阵算不下去（{str(e)[:60]}）：A = X·Xᵀ 是方的，"
                                     "(b·A + c·A·A) 要乘在 X 的左边：X ← a·X + (b·A + c·A·A) @ X") from e
            assert out.shape == shape, f"形状不变，应该是 {shape}，得到 {tuple(out.shape)}"
            assert torch.allclose(out, _ns_ref(G), atol=1e-4), \
                f"{shape} 的矩阵和参考写法差了 {(out - _ns_ref(G)).abs().max():.2e}：X ← a·X + (b·A + c·A·A)·X，A = X·Xᵀ，迭代 5 轮"
            s = torch.linalg.svdvals(out)
            assert s.min() > 0.6 and s.max() < 1.2, f"{shape}：奇异值应该都在 0.68 到 1.13 之间，得到 {s.min():.3f} 到 {s.max():.3f}"
        G = torch.randn(16, 8)
        assert torch.allclose(newton_schulz(5 * G), newton_schulz(G), atol=1e-5), "G 乘 5，结果应该不变：第一步就除掉了大小"
    def safe():
        G = torch.randn(16, 8)                 # 新的 G，没有被 newton_schulz 处理过
        G0 = G.clone()
        newton_schulz(G)
        assert torch.equal(G, G0), "newton_schulz 改掉了传进来的 G：第一步要写 X = G / ……，得到一个新张量，不能原地除（G /= ……）"
        Z = newton_schulz(torch.zeros(4, 6))
        assert torch.isfinite(Z).all() and Z.abs().max() == 0, \
            "G 全是 0 时应该得到全 0，得到了 nan：除以长度时要 clamp(min=eps)，不然是 0 / 0"
    def muon():
        if not _HAS_MUON:
            return
        a, b = _tiny(), _tiny()
        ma, _ = split_params(a)
        mb, _ = split_params(b)
        w0 = torch.cat([p.detach().flatten().clone() for p in ma])
        _run(a, [Muon(ma, lr=0.02, weight_decay=0.1)], 3)
        _run(b, [torch.optim.Muon(mb, lr=0.02, weight_decay=0.1)], 3)
        da = torch.cat([p.detach().flatten() for p in ma]) - w0
        db = torch.cat([p.detach().flatten() for p in mb]) - w0
        rel = ((da - db).norm() / db.norm()).item()
        assert rel < 0.03, f"3 步的更新和 torch.optim.Muon 差了 {rel:.1%}（应该在 3% 以内）"
    def one_batch():
        for name in ["SGDMomentum", "AdamW", "Muon"]:
            model = _tiny()
            if name == "SGDMomentum":
                opts = [SGDMomentum(model.parameters(), lr=0.5, momentum=0.9)]
            elif name == "AdamW":
                opts = [AdamW(model.parameters(), lr=1e-2)]
            else:
                mu, rest = split_params(model)
                opts = [Muon(mu, lr=0.05), AdamW(rest, lr=1e-2)]
            torch.manual_seed(1)
            x, y = torch.randint(0, 65, (2, 16)), torch.randint(0, 65, (2, 16))
            for _ in range(100):
                loss, _ = train_step(model, opts, x, y, lr_scale=1.0)
            assert math.isfinite(loss) and loss < 0.5, f"{name}：同一个 batch 训练 100 步，交叉熵应该压到 0.5 以下，得到 {loss:.3f}"
    def device():
        if DEV == "cpu":
            return
        cpu, acc = _tiny(), copy.deepcopy(_tiny()).to(DEV)
        torch.manual_seed(1)
        x, y = torch.randint(0, 65, (2, 16)), torch.randint(0, 65, (2, 16))
        losses = []
        for model, xx, yy in [(cpu, x, y), (acc, x.to(DEV), y.to(DEV))]:
            mu, rest = split_params(model)
            opts = [Muon(mu, lr=0.02), AdamW(rest, lr=3e-3)]
            for _ in range(3):
                loss, _ = train_step(model, opts, xx, yy, lr_scale=1.0)
            losses.append(loss)
        assert abs(losses[0] - losses[1]) < 2e-3, f"同样的模型和 batch，{DEV} 上的 loss {losses[1]:.5f} 和 CPU 上的 {losses[0]:.5f} 应该差不多"
    _report("newton_schulz 和 Muon", [
        ("白板 1.4 节：diag(3, 0.1) 迭代 5 轮，变成 diag(0.697, 1.129)", hand),
        ("宽的、高的、方的矩阵都和参考写法一样，奇异值都在 0.68 到 1.13；G 乘 5 结果不变", shapes),
        ("不改传进来的 G；G 全是 0 时得到全 0", safe),
        ("Muon 走 3 步，和 torch.optim.Muon 差 3% 以内（它用 bfloat16 算）" if _HAS_MUON
         else "（这个 PyTorch 没有 torch.optim.Muon，跳过和它的对比）", muon),
        ("三个优化器各训练同一个 batch 100 步，交叉熵压到 0.5 以下", one_batch),
        (f"Muon + AdamW 能放到 {DEV} 上训练，loss 和 CPU 上差不多" if DEV != "cpu" else "（没有 GPU，跳过 GPU 上的检查）", device),
        ("没有用 SVD、QR，也没有用 torch.optim 里现成的优化器", _rule(newton_schulz, Muon))])

def check_wsd(wsd_lr):
    f = lambda s: wsd_lr(s, 3e-3, 100, 1000, 200, 3e-4)
    cases = [(0, 3e-5, "预热第一步：3e-3 × 1/100"), (50, 1.53e-3, "预热到一半：3e-3 × 51/100"), (99, 3e-3, "预热最后一步"),
             (100, 3e-3, "平台开始"), (500, 3e-3, "平台：一直是 max_lr"), (799, 3e-3, "平台最后一步"),
             (800, 3e-3, "开始降：第 800 步还是 max_lr"), (900, 1.65e-3, "降到一半：3e-3 和 3e-4 的正中间"),
             (950, 9.75e-4, "降了 3/4"), (999, 3.135e-4, "最后一步"), (1000, 3e-4, "训练完：min_lr"), (5000, 3e-4, "再往后：min_lr")]
    def table(cs):
        def g():
            for s, want, why in cs:
                got = f(s)
                assert abs(got - want) < 1e-8, f"第 {s} 步（{why}）应该是 {want:.4e}，得到 {got:.4e}"
        return g
    def flat():
        assert abs(wsd_lr(150, 1.0, 100, 1000, 0, 0.1) - 1.0) < 1e-9 and abs(wsd_lr(999, 1.0, 100, 1000, 0, 0.1) - 1.0) < 1e-9, \
            "decay_steps = 0：一直是平台，不降"
        try:
            end = wsd_lr(1000, 1.0, 100, 1000, 0, 0.1)
        except ZeroDivisionError:
            raise AssertionError("decay_steps = 0、第 1000 步（训练完）时除以了 0：step >= total 就该直接返回 min_lr，"
                                 "这个判断要放在算降的那一段之前，而且是 >=") from None
        assert abs(end - 0.1) < 1e-9, f"decay_steps = 0、第 1000 步（训练完）应该是 min_lr = 0.1，得到 {end}"
    _report("wsd_lr", [
        ("白板 1.5 节：预热 100 步，平台一直到第 800 步", table(cases[:7])),
        ("最后 200 步线性降到 3e-4（第 900 步 1.65e-3），训练完是 min_lr", table(cases[7:])),
        ("decay_steps = 0：一直是平台，不降；第 1000 步（训练完）是 min_lr", flat),
        ("没有用 torch.optim.lr_scheduler", _rule(wsd_lr))])

print("检查工具已就绪。")
'''

WARMUP = r'''
# ① 白板 1.2 节：动量。lr = 0.1，μ = 0.9，w 从 0 开始
for grads in ([1.0, 1.0, 1.0], [1.0, -1.0, 1.0]):
    m = w = 0.0
    row = []
    for g in grads:
        m = 0.9 * m + g          # m ← μ·m + g
        w = w - 0.1 * m          # w ← w − lr·m
        row.append(f"m = {m:.2f}，w = {w:.3f}")
    print(f"梯度 {grads}：" + "；".join(row))
m = 0.0
for _ in range(100):
    m = 0.9 * m + 1.0
print(f"梯度一直是 1，走 100 步：m = {m:.3f}，涨到 1 / (1 − 0.9) = 10，相当于学习率放大了 10 倍")

# ② 白板 1.3 节：Adam 的头两步。lr = 0.01，三个参数从 0 开始
lr, b1, b2, eps = 0.01, 0.9, 0.999, 1e-8
m, v, w = torch.zeros(3), torch.zeros(3), torch.zeros(3)
fmt = lambda t: "[" + ", ".join(f"{x:.4g}" for x in t.tolist()) + "]"
for t, g in enumerate([torch.tensor([0.5, -0.001, 20.0]), torch.tensor([0.5, 0.001, 20.0])], start=1):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    m_hat, v_hat = m / (1 - b1 ** t), v / (1 - b2 ** t)      # 偏差修正
    w = w - lr * m_hat / (v_hat.sqrt() + eps)
    print(f"\n第 {t} 步，梯度 {fmt(g)}：m = {fmt(m)}，v = {fmt(v)}")
    print(f"  m̂ / √v̂ = {fmt(m_hat / v_hat.sqrt())}，w = {fmt(w)}")
print(f"不做偏差修正，第一步走 0.01 × 0.1 / √0.001 = {0.01 * 0.1 / math.sqrt(0.001):.4f}：大了 3 倍多")
w0 = torch.tensor([4.0, -0.2])                 # 权重衰减：lr = 0.1，λ = 0.5，梯度是 0
print(f"\nAdamW：w × (1 − 0.1 × 0.5) = {fmt(w0 * (1 - 0.1 * 0.5))}")
g = 0.5 * w0                                   # L2：把 λ·w 加到梯度上，再交给 Adam
print(f"L2：梯度变成 λ·w = {fmt(g)}，Adam 第一步每个参数都走 0.1，w = {fmt(w0 - 0.1 * g / g.abs())}：小的那个一下缩了一半")

# ③ 白板 1.4 节：Newton–Schulz。G = diag(3, 0.1)，两个方向差 30 倍
a, b, c = 3.4445, -4.7750, 2.0315
G = torch.diag(torch.tensor([3.0, 0.1]))
X = G / G.norm()
print(f"\n‖G‖ = √(9 + 0.01) = {G.norm():.4f}；除以它：diag({X[0, 0]:.4f}, {X[1, 1]:.4f})")
s = X[1, 1].item()
print(f"一轮手算，s = {s:.5f}：a·s = {a * s:.5f}，b·s³ = {b * s ** 3:.5f}，c·s⁵ = {c * s ** 5:.1e}，"
      f"加起来 {a * s + b * s ** 3 + c * s ** 5:.4f}")
A = X @ X.T
X1 = a * X + (b * A + c * A @ A) @ X
print(f"用矩阵算一轮（A = X·Xᵀ，X ← a·X + (b·A + c·A·A)·X）：diag({X1[0, 0]:.4f}, {X1[1, 1]:.4f})，和一个一个奇异值算的一样")
rows = [[X[0, 0].item(), X[1, 1].item()]]
for _ in range(5):
    rows.append([a * s + b * s ** 3 + c * s ** 5 for s in rows[-1]])
print("  轮  " + "".join(f"{i:>8}" for i in range(6)))
for j in range(2):
    print(f"  s{j + 1}  " + "".join(f"{r[j]:>8.4f}" for r in rows))

# ④ 白板 1.5 节：学习率表。max_lr = 3e-3，warmup = 100，total = 1000，最后降到 3e-4
show = [0, 50, 100, 500, 800, 900, 950, 999, 1000]
print("\n  步    " + "".join(f"{s:>9}" for s in show))
print("  余弦  " + "".join(f"{lr_at(s, 3e-3, 100, 1000, 3e-4):>9.2e}" for s in show) + "   （Day 6 的 lr_at）")
print("WSD：预热和余弦一样；第 100 到 799 步一直是 3e-3；最后 200 步（第 800 到 999 步）从 3e-3 直线降到 3e-4：")
for s in [800, 900, 950, 999]:
    frac = (s - 800) / 200
    print(f"  第 {s} 步：降的那段走了 {frac:.3g}，3e-3 + (3e-4 − 3e-3) × {frac:.3g} = {3e-3 + (3e-4 - 3e-3) * frac:.3e}")
'''

VALLEY = r'''
H, START = (1.0, 50.0), (-9.0, 1.5)          # f(x, y) = (x² + 50y²) / 2：y 方向比 x 方向陡 50 倍

def valley(kind, lr, steps=40):
    """用你写的优化器在山谷里走 steps 步，记下每一步的 f 和位置。"""
    xy = torch.tensor(START, requires_grad=True)
    opt = {"梯度下降": lambda: SGDMomentum([xy], lr=lr, momentum=0.0),
           "动量": lambda: SGDMomentum([xy], lr=lr, momentum=0.9),
           "Adam": lambda: AdamW([xy], lr=lr, weight_decay=0.0)}[kind]()
    fs, path = [], [xy.tolist()]
    for _ in range(steps + 1):
        f = 0.5 * (H[0] * xy[0] ** 2 + H[1] * xy[1] ** 2)
        fs.append(f.item())
        if len(fs) > steps:
            break
        opt.zero_grad()
        f.backward()
        opt.step()
        path.append(xy.tolist())
    return fs, path

print(f"从 {START} 出发走 40 步，谷底在 (0, 0)，f = 0。表里是 f：")
print("  " + pad("方法", 10) + pad("学习率", 8, True) + "".join(pad(f"第 {s} 步", 11, True) for s in (10, 20, 40)) + "   最后的位置")
paths = {}
for kind, lr in [("梯度下降", 0.038), ("梯度下降", 0.042), ("动量", 0.01), ("Adam", 0.3)]:
    fs, path = valley(kind, lr)
    paths[kind, lr] = path
    cells = "".join(pad(f"{fs[s]:.3g}", 11, True) for s in (10, 20, 40))
    print("  " + pad(kind, 10) + pad(f"{lr:g}", 8, True) + cells + f"   ({path[-1][0]:.2f}, {path[-1][1]:.2f})")
print("\n梯度下降前 6 步的 y（陡的方向）：")
for lr in (0.038, 0.042):
    print(f"  学习率 {lr}：" + "、".join(f"{p[1]:.2f}" for p in paths["梯度下降", lr][:7]))
'''

COMMON = r'''
text = open(DATA, encoding="utf-8").read()
tok = CharTokenizer(text)
V = tok.vocab_size
data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
B, T = 32, 128
ADAMW_LR = 3e-3       # AdamW 的最大学习率（Day 6 用的）；Muon 管不了的 embedding、RMSNorm 也用它

def get_batch(split, B=32, T=128):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    x = torch.stack([d[i:i + T] for i in ix])
    y = torch.stack([d[i + 1:i + T + 1] for i in ix])
    return x.to(DEV), y.to(DEV)

@torch.no_grad()
def val_loss(model, iters=50, split="val"):
    """估 loss：固定取同样的 50 个 batch 求平均。默认在验证集上；split="train" 在训练集上。"""
    state = torch.get_rng_state()
    torch.manual_seed(1)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(split)
        total += cross_entropy(model(x), y).item()
    torch.set_rng_state(state)
    return total / iters

def new_model():
    """一个新的 Day 6 模型：6 层，d_model = 128，8 个 Q 头、2 个 KV 头。每次都一样的初始化。"""
    torch.manual_seed(0)
    return MinimalLM(V, 128, n_layers=6, n_heads=8, n_kv_heads=2).to(DEV)

def make_opts(kind, model, lr):
    if kind == "SGD":
        return [SGDMomentum(model.parameters(), lr=lr, momentum=0.0)]
    if kind == "SGD + 动量":
        return [SGDMomentum(model.parameters(), lr=lr, momentum=0.9)]
    if kind == "AdamW":
        return [AdamW(model.parameters(), lr=lr)]
    if kind == "Muon":
        mats, rest = split_params(model)
        return [Muon(mats, lr=lr), AdamW(rest, lr=ADAMW_LR)]
    raise ValueError(kind)

def train(kind, lr, steps, schedule, every, hook=None, label=None):
    """训练一个新的 Day 6 模型，每 every 步在验证集上估一次 loss。schedule(step) 给出学习率的比例（0 到 1）。"""
    label = label or kind
    model = new_model()
    opts = make_opts(kind, model, lr)
    torch.manual_seed(0)
    t0, curve, run = time.time(), [], []
    for step in range(steps + 1):
        if step % every == 0 or step == steps:
            v = val_loss(model)
            tr = sum(run) / len(run) if run else float("nan")
            curve.append((step, v))
            tr_s = "—" if tr != tr else f"{tr:.3f}"   # 第 0 步还没训练，没有训练 loss
            print(f"   {pad(label, 12)} {step:>5}  学习率 × {schedule(min(step, steps - 1)):.2f}  训练 {tr_s:>5}  "
                  f"验证 {v:.3f}  {time.time() - t0:>4.0f}s", flush=True)
            run = []
            if not math.isfinite(v) or v > 10:
                print(f"   {pad(label, 12)} loss 炸了，停下", flush=True)
                break
        if step == steps:
            break
        x, y = get_batch("train")
        if hook:
            hook(step, model, opts, x, y)
        loss, _ = train_step(model, opts, x, y, lr_scale=schedule(step))
        run.append(loss)
    return model, curve, time.time() - t0

print(f"训练集 {len(train_data):,} 个字，验证集 {len(val_data):,} 个字；设备 {DEV}；"
      f"模型 {sum(p.numel() for p in new_model().parameters()):,} 个参数")
'''

COMPARE = r'''
STEPS = 1000          # ← 只有 CPU 时可以先改成 300，看个大概
WARMUP = max(STEPS // 10, 1)
cos = lambda s: lr_at(s, 1.0, WARMUP, STEPS, 0.1)    # Day 6 的学习率表：预热 + 余弦，最后降到 1/10
LR = {"SGD": 0.3, "SGD + 动量": 0.1, "AdamW": ADAMW_LR, "Muon": 0.02}    # 最大学习率，每种都是我们试过几个以后挑的
SV_STEP, spectra = STEPS // 2, {}

def grab_spectrum(step, model, opts, x, y):
    """训练到一半时，看第 3 层 up_proj 的梯度矩阵：它的奇异值、过一遍 newton_schulz 以后的奇异值（第 8 步用）。"""
    if step != SV_STEP or spectra:
        return
    model.zero_grad(set_to_none=True)
    cross_entropy(model(x), y).backward()
    G = model.blocks[2].mlp.up_proj.weight.grad.detach().float().cpu()
    spectra["梯度"] = torch.linalg.svdvals(G).tolist()          # 只是拿来看，不在优化器里
    spectra["Muon 的更新"] = torch.linalg.svdvals(newton_schulz(G)).tolist()
    model.zero_grad(set_to_none=True)

print(f"每步 {B} 段 × {T} 个字，{STEPS} 步，学习率预热 {WARMUP} 步，再按余弦降到 1/10（和 Day 6 一样），梯度裁到 1.0")
print("最大学习率：" + "，".join(f"{k} {v:g}" for k, v in LR.items()) + "，都是试过几个以后挑的")
print("Muon 只管 Block 里的矩阵；embedding 和 RMSNorm 用 AdamW，学习率和 AdamW 那一组一样\n")
results = {}
for kind, lr in LR.items():
    model, curve, sec = train(kind, lr, STEPS, cos, max(STEPS // 10, 1), hook=grab_spectrum if kind == "AdamW" else None)
    results[kind] = (curve, val_loss(model, split="train") if math.isfinite(curve[-1][1]) else float("nan"), sec)
    print()
print("训练完，在同样的 50 个 batch 上算 loss：")
print("   " + pad("", 12) + pad("训练集", 10, True) + pad("验证集", 10, True) + pad("用时", 9, True))
for kind, (curve, tr, sec) in results.items():
    print("   " + pad(kind, 12) + f"{tr:>10.3f}{curve[-1][1]:>10.3f}" + pad(f"{sec:.0f} 秒", 9, True))
'''

SPECTRUM = r'''
s, u = spectra["梯度"], spectra["Muon 的更新"]
top = sum(x * x for x in s[:3]) / sum(x * x for x in s)
print(f"第 3 层 up_proj 的梯度（AdamW 训练到第 {SV_STEP} 步），{len(s)} 个奇异值，从大到小：")
print(f"  梯度         最大 " + "、".join(f"{x:.3g}" for x in s[:5]) + f" …… 最小 {s[-1]:.2g}；"
      f"最大的是最小的 {s[0] / s[-1]:.0f} 倍；前 3 个占了 {top:.0%}（按平方算）")
print(f"  Muon 的更新  最大 {u[0]:.3f}，最小 {u[-1]:.3f}")
print("\n从大到小，每 16 个取 1 个（第 1、17、33……113、128 个）；条的长短是梯度的奇异值除以最大的那个：")
print("  第几个  " + pad("梯度", 9, True) + "  " + pad("Muon 的更新", 12, True))
for i in list(range(0, len(s), 16)) + [len(s) - 1]:
    bar = "█" * max(1, round(20 * s[i] / s[0]))
    print(f"  {i + 1:>6}  {s[i]:>9.1e}  {u[i]:>12.3f}   {bar}")
'''

SWEEP = r'''
SWEEP_STEPS = max(STEPS * 3 // 10, 50)
sw_warm = max(SWEEP_STEPS // 10, 1)
sw = lambda s: lr_at(s, 1.0, sw_warm, SWEEP_STEPS, 0.1)
print(f"AdamW，{SWEEP_STEPS} 步，预热 {sw_warm} 步 + 余弦，别的和实验 2 一样\n")
sweep = []
for lr in [1e-4, 1e-3, 3e-3, 1e-2, 1e-1, 1.0]:
    model, curve, sec = train("AdamW", lr, SWEEP_STEPS, sw, max(SWEEP_STEPS // 3, 1), label=f"AdamW {lr:g}")
    sweep.append((lr, curve[-1][1]))
print("\n   " + pad("最大学习率", 12) + "".join(f"{lr:>9g}" for lr, _ in sweep))
print("   " + pad("验证集 loss", 12) + "".join(f"{v:>9.3f}" if math.isfinite(v) and v < 10 else f"{'炸了':>7}" for _, v in sweep))
'''

WSD = r'''
DECAY = int(0.2 * STEPS)     # ← WSD 最后降学习率的那一段：最后两成
wsd = lambda s: wsd_lr(s, 1.0, WARMUP, STEPS, DECAY, 0.1)
print(f"AdamW {ADAMW_LR:g}，{STEPS} 步；WSD 预热 {WARMUP} 步，平台到第 {STEPS - DECAY} 步，最后 {DECAY} 步降到 1/10\n")
model, curve_wsd, sec = train("AdamW", ADAMW_LR, STEPS, wsd, max(STEPS // 20, 1), label="AdamW WSD")
cc, cw = dict(results["AdamW"][0]), dict(curve_wsd)      # 余弦是实验 2 里的 AdamW
show = [s for s in sorted(cc) if s in cw and s >= STEPS // 5 and (s % (STEPS // 5) == 0 or s >= STEPS - DECAY)]
print("\n   验证集 loss：")
print("   " + pad("步", 12) + "".join(f"{s:>8}" for s in show))
print("   " + pad("余弦", 12) + "".join(f"{cc[s]:>8.3f}" for s in show))
print("   " + pad("WSD", 12) + "".join(f"{cw[s]:>8.3f}" for s in show))
print("   " + pad("WSD − 余弦", 12) + "".join(f"{cw[s] - cc[s]:>+8.3f}" for s in show))
print("   训练完，在同样的 50 个 batch 上算 loss：")
print(f"     WSD             训练集 {val_loss(model, split='train'):.3f}  验证集 {curve_wsd[-1][1]:.3f}")
print(f"     余弦（实验 2）  训练集 {results['AdamW'][1]:.3f}  验证集 {cc[STEPS]:.3f}")
'''

SOLUTION_CELL = ('#@title 参考答案（先自己写！） { display-mode: "form" }\n'
                 'show_solution = False   # 改成 True 再运行这个单元\n\n'
                 f"SOLUTION = r'''\n{do}\n'''\n\n"
                 'print(SOLUTION if show_solution else "把 show_solution 改成 True 再运行，就能看到参考答案。")')

# 实验结果的讲解：你跑出来的数和参考答案不会一模一样，这里写的是"约"，括号里是参考答案在一台 Mac（MPS）上的结果。
# 实验 2、4 的差别我们换随机种子重跑过：Muon 比 AdamW 低 0.03–0.05（每次都低）；WSD 比余弦只低 0.005–0.017，算噪声
TEXT = {
    "valley": '''
- **这个实验没有随机数：** 你写的优化器对了，跑出来就和这里一样。
- **梯度下降 0.038：** 40 步以后 f 约 1.84，停在 (−1.91, 0.02)。陡的 y 早就到底了，缓的 x 还剩两成：x 每步只缩 3.8%。
- **梯度下降 0.042：** 学习率只大了一点点，y 每步乘 −1.1，来回跳、越跳越远，40 步以后 f 约 10 万：炸了。学习率的上限是陡的方向定的（2/50 = 0.04）。
- **动量（学习率只有 0.01）：** f 约 0.77。x 方向的梯度一直同号，m 越攒越大，走得比梯度下降快；可是冲过了头，停在 x = +1.24。这就是白板 1.2 节说的代价。
- **Adam（0.3）：** f 约 0.28，离谷底最近，停在 (0.02, −0.11)。除以 √v̂ 以后，x、y 两个方向各走各的，陡的方向不再卡住缓的方向。
''',
    "compare": '''
- **验证集 loss 一个比一个低：** SGD 约 1.85，加上动量约 1.68，AdamW 约 1.55，Muon 约 1.52。训练集也是同样的顺序（约 1.71、1.48、1.30、1.23）。
- **动量帮了 SGD 一大截（约 0.17）：** 学习率 0.1 的动量，攒起来差不多相当于 SGD 的 0.1 / (1 − 0.9) = 1；可 SGD 直接用 1，只有约 1.89。区别在陡的方向：动量的梯度来回翻、互相抵消，走得快，又不容易跳出去。
- **AdamW 又低了一大截（约 0.13）：** 每个参数自己定步长。Day 6 用 AdamW，不是随便挑的。
- **Muon 比 AdamW 再低约 0.03。** 我们又跑过几次（其中一次换了随机种子），Muon 每次都低，低 0.03 到 0.05，比每次跑的出入（0.01 左右）大得多：这个差别是真的。Day 6 用 AdamW 训练了 2000 步，验证集约 1.53；Muon 1000 步就到了差不多的地方。
- **Muon 慢一点：** 看表里的"用时"。每一步，每个矩阵都要多做 5 轮 Newton–Schulz（我们跑的：多了两成左右）。
''',
    "spectrum": '''
- **梯度"偏科"：** 128 个奇异值，最大的约 0.011，最小的约 0.0002，差了约 60 倍。前 3 个占了约 27%（按平方算）；要是平均分，3 个只该占 3/128，约 2%。顺着梯度走，力气大半花在少数几个方向上。
- **过一遍 `newton_schulz`：** 最大约 1.13，最小约 0.68，正好是白板 1.4 节说的范围。128 个方向走得差不多一样远，弱的方向也动起来了。
- **说明：** 这里拿梯度演示；Muon 真正正交化的是动量 m（加上 Nesterov）。这只是一层、一步的梯度，别的层、别的步数，数会不一样。
''',
    "sweep": '''
- **太小（1e-4）：** 约 2.54，300 步还在半山腰：每步走得太少。
- **3e-3 最好（约 1.81）：** 1e-3 约 1.85，1e-2 约 1.94。Day 6 的 3e-3 就是这样挑出来的。
- **太大（0.1）：** 约 2.09，没炸，可比 3e-3 差了一大截：每个参数每步都走 0.1 左右，太大了。
- **1：** 第 100 步验证集 loss 就涨到了约 24，比刚开始的 4.18 还高得多：炸了，停下。
- **按倍数扫：** 和 3e-3 差 3 倍左右（1e-3、1e-2），loss 高 0.04 到 0.13；差 30 倍左右（1e-4、0.1），高 0.3 到 0.7。所以扫学习率按 1e-4、1e-3、1e-2 这样扫，不按 0.001、0.002、0.003。
- **300 步是短跑：** 训练得更久，最好的学习率可能不一样。我们试过 1000 步：1e-2 和 3e-3 差不多（约 1.556 对 1.554）。
''',
    "wsd": '''
- **平台上，WSD 的 loss 比余弦高：** 第 800 步约 1.63 对 1.58。这时余弦的学习率已经降到两成，WSD 还是满的，参数在谷底附近来回晃。
- **最后 200 步，WSD 掉得特别快：** 从约 1.63 降到约 1.55，掉了约 0.08；余弦同样 200 步只掉了约 0.03。学习率一降下来，就落到谷底（白板 1.5 节）。
- **最后 WSD 约 1.546，余弦约 1.554，只低了不到 0.01。** 我们又跑过几次（其中一次换了随机种子），WSD 低 0.005 到 0.017：和每次跑的出入差不多大，是噪声，说不上谁更好。你跑出来两个差不多，就对了。
- **WSD 的好处主要不在 loss 低，在方便：** 平台上随时可以存一份，想要多少步的模型，就从那里接着降一小段；想多训，接着平台往下走。余弦开训之前就要定好总步数。
''',
}
GOALS = '''- 山谷里，梯度下降的学习率从 0.038 改成 0.042 就炸了；Adam 两个方向各走各的，最先到谷底
- 同样训练 1000 步，验证集 loss：SGD 约 1.85，加上动量约 1.68，AdamW 约 1.55，Muon 约 1.52
- 一个梯度矩阵的 128 个奇异值差了约 60 倍；过一遍 Newton–Schulz，都到了 0.68 到 1.13 之间
- 学习率太小走不动，太大会炸；WSD 平台上 loss 比余弦高，最后 200 步追上来，只低一点点'''
DEVICE_NOTE = ('第 7、9、10 步一共训练 11 个模型。有 GPU 或 Apple 芯片约 {{TRAIN_MIN}}（Colab 里选"运行时 → 更改运行时类型 → GPU"）；'
               '只有 CPU 时，把第 7 步的 `STEPS` 改成 300，约 {{CPU_MIN}}。步数少了，loss 都会高一些，和讲解里的数对不上。')
WRAP = '''**今天学到了什么？**

- 梯度下降的学习率被最陡的方向卡住，缓的方向只能走得慢。
- 动量：把梯度攒起来，方向一致越走越快，来回翻就抵消。要原地改 `self.state` 里的 m。
- Adam：每个参数除以自己梯度的大小，每步大约走 lr；偏差修正，是因为 m、v 从 0 开始。AdamW 的权重衰减和梯度分开，直接把参数缩小 (1 − lr · λ) 倍。
- Muon：把动量矩阵的奇异值都推到 1 附近，每个方向走得差不多一样远。不做 SVD，用 Newton–Schulz 迭代，只做矩阵乘法。
- 学习率按倍数扫。WSD 和余弦最后差不多；WSD 方便在不用事先定好总步数。

**动手试试：** 改第 7 步的 `LR`，再跑一遍。我们试过的（1000 步，验证集 loss，各跑了一次）：

| 优化器 | 最大学习率 → 验证集 loss |
|---|---|
| Muon | 0.01 → 约 1.52；0.02 → 约 1.52；0.05 → 约 1.51 |
| SGD + 动量 | 0.01 → 约 2.07；0.03 → 约 1.83；0.1 → 约 1.68；0.3 → 约 1.76；1 → 约 1.87 |
| SGD | 0.3 → 约 1.85；1 → 约 1.89；3 → 约 2.21 |

Muon 不太挑学习率：差 5 倍（0.01 和 0.05），loss 只差 0.01；SGD + 动量差 3 倍（0.03 和 0.1），就差约 0.15。还可以把第 10 步的 `DECAY` 改成 `int(0.1 * STEPS)`，看最后只降一成会怎样。

命令行版 `train_optim.py` 有现成的参数：`--muon-lr`、`--sgd-lr`、`--momentum-lr`、`--adamw-lr`、`--decay`。'''
FILL = {"{{GOALS}}": GOALS, "{{DEVICE_NOTE}}": DEVICE_NOTE, "{{WRAP}}": WRAP}   # 先换这几个：DEVICE_NOTE 里还有 {{…}}
PENDING = []        # 还没填的计时：notebook 里原样留着
for _k, _v in [("{{TRAIN_MIN}}", TRAIN_MIN), ("{{CPU_MIN}}", CPU_MIN)]:
    if _v is None:
        PENDING.append(_k)
    else:
        FILL[_k] = f"{_v} 分钟"


def build(filled: bool):
    t = (lambda k: SOL[k]) if filled else (lambda k: TODO[k])
    cells = [
        md('''
# Codelab · 加餐：优化器与学习率

这是加餐教程（`docs/optim.html`）的动手部分。白板讲解（18 分钟，按历史顺序从梯度下降讲到 Muon）先按教程讲完，再从这里开始。做完 Day 6 再来。

**做法：** 和前几天一样，每一步先读说明，把 TODO 填完，再运行下面的检查单元。全部 ✅ 再进入下一步。

**你将构建：** 带动量的梯度下降（`SGDMomentum`）；`AdamW`；Muon 的正交化（`newton_schulz`）；WSD 学习率表（`wsd_lr`）。前三个和 `torch.optim` 里的 SGD、AdamW、Muon 对得上。

**你将看到：**
{{GOALS}}

| 步 | 内容 | 时间 |
|---|---|---|
| 0 | 准备环境 | 1 分钟 |
| 1 | 热身：把白板上的手算跑一遍 | 2 分钟 |
| 2 | TODO 1：SGDMomentum.step | 2 分钟 |
| 3 | TODO 2：AdamW.step | 5 分钟 |
| 4 | TODO 3：newton_schulz（Muon 是现成的） | 4 分钟 |
| 5 | TODO 4：wsd_lr | 3 分钟 |
| 6 | 实验 1：山谷 | 1 分钟 |
| 7 | 实验 2：换优化器 | 训练 4 个模型 |
| 8 | 梯度矩阵的奇异值 | 1 分钟 |
| 9 | 实验 3：学习率扫一遍 | 训练 6 个模型 |
| 10 | 实验 4：WSD 和余弦 | 训练 1 个模型 |
| 11 | 收尾 | 2 分钟 |

**设备：** {{DEVICE_NOTE}}

**规则：** 优化器自己写，不能用 `torch.optim` 里现成的 SGD、Adam、AdamW、Muon 和 `lr_scheduler`；正交化用 Newton–Schulz 迭代，不能用 SVD、QR。可以继承 `torch.optim.Optimizer`（它只管参数分组和 `zero_grad`）。检查单元会核对这一点，也会拿你写的和 `torch.optim` 里现成的比一比。
'''),
        md('''
## 全景：今天只换优化器和学习率表

模型、数据、交叉熵、梯度裁剪都是 Day 6 的。Day 6 的优化器用的是现成的 `torch.optim.AdamW`，今天把它打开：

```
x, y ─► 模型 ─► loss ─► backward() ─► 梯度裁剪 ─► opt.step() ─► 参数变了
                                                     ▲
                                        今天自己写（TODO 1–3）

学习率表：每一步的学习率 = 最大学习率 × 比例。Day 6 是预热 + 余弦，今天再写一个 WSD（TODO 4）
```

| 优化器 | 哪一年 | 每一步怎么走 | 每个参数多存什么 |
|---|---|---|---|
| 梯度下降 | 1847 | w ← w − lr · g：梯度大的走得远 | 不用 |
| SGD + 动量（TODO 1） | 1964 | m ← μ · m + g；w ← w − lr · m | m |
| AdamW（TODO 2） | 2017（Adam 是 2014） | 先缩小 (1 − lr · λ) 倍；再走 lr · m̂ / (√v̂ + ε)：每个参数大约走 lr | m、v |
| Muon（TODO 3 + 现成的） | 2024 | 动量矩阵的奇异值都推到 1 附近：每个方向走得差不多一样远 | m |
'''),
        md('''
## 第 0 步：准备环境 ⏱ 1 分钟

- **本地：** `cd mini-transformer && git pull`，然后 `.venv/bin/jupyter lab optim_codelab.ipynb`。建议先复制一份 `optim_boxuan.ipynb` 在副本里做，`git pull` 时不会冲突。
- **Google Colab：** "文件 → 上传笔记本"，上传这个文件。语料会自动下载。今天不用 Day 6 训练好的模型：每个实验都从头训练一个新的。

依次运行下面三个单元：环境、Day 1–6 的部件、检查工具。后两个在 Colab 里代码默认折叠。
'''),
        code(SETUP),
        code(PARTS, cellView="form"),
        code(CHECKS, cellView="form"),
        md('''
## 第 1 步：热身 ⏱ 2 分钟

把白板上的手算跑一遍，和你在白板上算的对一下：
1. 1.2 节：动量走三步。梯度一直是 1，w = −0.1、−0.29、−0.561；梯度 1、−1、1，w = −0.1、−0.09、−0.181。
2. 1.3 节：Adam 的头两步，第一步每个参数都正好走 0.01；AdamW 和 L2 的权重衰减不一样。
3. 1.4 节：Newton–Schulz 一轮，s = 0.0333 变成 0.1146；5 轮以后是 diag(0.697, 1.129)。
4. 1.5 节：WSD 学习率表，第 900 步是 1.65e-3。
'''),
        code(WARMUP),
        md("## 第 2 步：SGDMomentum.step ⏱ 2 分钟\n\n" + INTRO + "\n\n**TODO 1：** 白板 1.2 节的两行：\n\n" + HINT["todo1"]),
        code(t("todo1"), codelab="todo1"),
        code("check_sgd(SGDMomentum)"),
        md("## 第 3 步：AdamW.step ⏱ 5 分钟\n\n**TODO 2：** 白板 1.3 节的五步：\n\n" + HINT["todo2"]),
        code(t("todo2"), codelab="todo2"),
        code("check_adamw(AdamW)"),
        md("## 第 4 步：newton_schulz ⏱ 4 分钟\n\n**TODO 3：** 白板 1.4 节的三步：\n\n" + HINT["todo3"]),
        code(t("todo3"), codelab="todo3"),
        md("写完以后，先运行下面这个现成的单元，再运行检查。\n\n" + MUON_NOTE.strip() + "\n\n" + SPLIT_NOTE.strip()),
        code(GIVEN),
        code("check_newton_schulz(newton_schulz, Muon)"),
        md("## 第 5 步：wsd_lr ⏱ 3 分钟\n\n**TODO 4：** 白板 1.5 节的四段：\n\n" + HINT["todo4"]),
        code(t("todo4"), codelab="todo4"),
        code("check_wsd(wsd_lr)"),
        md('''
## 第 6 步：实验 1，山谷 ⏱ 1 分钟

白板 1.1 节的山谷 f(x, y) = (x² + 50y²) / 2，从 (−9, 1.5) 出发，用你写的优化器各走 40 步：

| 方法 | 学习率 |
|---|---|
| 梯度下降 | 0.038（比 2/50 = 0.04 小一点） |
| 梯度下降 | 0.042（比 0.04 大一点） |
| 动量（μ = 0.9） | 0.01 |
| Adam（不加权重衰减） | 0.3 |

> **停一下，先猜：** 梯度下降的学习率只差 0.004，结果会差多少？动量和 Adam，谁离谷底最近？
'''),
        code(VALLEY),
        md(TEXT["valley"].strip()),
        md('''
## 第 7 步：实验 2，换优化器 ⏱ 训练 4 个模型

Day 6 的模型（6 层、d_model = 128、8 个 Q 头、2 个 KV 头），数据、每步的 batch（32 段 × 128 个字）、学习率表（预热 + 余弦）、梯度裁剪都和 Day 6 一样，只换优化器。每个都从同样的初始化开始，训练 1000 步（Day 6 是 2000 步）。

| 优化器 | 最大学习率 | 管哪些参数 |
|---|---|---|
| SGD（μ = 0） | 0.3 | 全部 |
| SGD + 动量（μ = 0.9） | 0.1 | 全部 |
| AdamW | 3e-3（Day 6 用的） | 全部 |
| Muon | 0.02 | Block 里的矩阵；embedding 和 RMSNorm 用 AdamW 3e-3 |

每种优化器的学习率都是我们试过几个以后挑的：各自"一步走多远"的单位不一样，不能直接比（白板 1.6 节）。AdamW 训练到一半时，顺便存下一个梯度矩阵，第 8 步看。

> **停一下，先猜：** 四个优化器，验证集 loss 谁最低、谁最高？Muon 比 AdamW 能低多少？

先运行下一个单元，准备数据和训练用的小工具。
'''),
        code(COMMON),
        code(COMPARE),
        md(TEXT["compare"].strip()),
        md('''
## 第 8 步：梯度矩阵的奇异值 ⏱ 1 分钟

白板 1.4 节说，梯度矩阵往往"偏科"：只有少数几个方向特别强。第 7 步训练 AdamW 到一半时，存下了第 3 层 `up_proj` 的梯度（[352, 128] 的矩阵，128 个奇异值），也算了它过一遍你写的 `newton_schulz` 以后的奇异值。看奇异值用了 `torch.linalg.svdvals`：只是拿来看，优化器里没有用。

> **停一下，先猜：** 128 个奇异值里，最大的 3 个占了几成（按平方算）？
'''),
        code(SPECTRUM),
        md(TEXT["spectrum"].strip()),
        md('''
## 第 9 步：实验 3，学习率扫一遍 ⏱ 训练 6 个模型

AdamW，最大学习率从 1e-4 到 1，每个训练 300 步（`STEPS` 的三成），别的和实验 2 一样。只看最后的验证集 loss。loss 超过 10 就算炸了，停下。

> **停一下，先猜：** 哪个最好？1e-4 和 1 各会怎样？
'''),
        code(SWEEP),
        md(TEXT["sweep"].strip()),
        md('''
## 第 10 步：实验 4，WSD 和余弦 ⏱ 训练 1 个模型

还是 AdamW 3e-3，1000 步，学习率表换成你写的 `wsd_lr`：预热 100 步，平台到第 800 步，最后 200 步直线降到 1/10。拿来和第 7 步的 AdamW（余弦）比，所以要先跑过第 7 步。

> **停一下，先猜：** 平台上，WSD 的 loss 比余弦高还是低？最后谁低，低多少？
'''),
        code(WSD),
        md(TEXT["wsd"].strip()),
        md('''
## 第 11 步：收尾 ⏱ 2 分钟

{{WRAP}}
'''),
        md('''
## 完成 🎉

同样的内容也有 `.py` 版本：`optim_skeleton.py`、`test_optim.py`、`train_optim.py`。课后可以打开 `docs/optim_guide.html`，看参考答案的逐行精讲。
'''),
        code(SOLUTION_CELL, cellView="form"),
    ]
    for c in cells:
        if c.cell_type == "markdown":
            for k, v in FILL.items():
                c.source = c.source.replace(k, v)
            rest = c.source
            for k in PENDING:
                rest = rest.replace(k, "")
            assert "{{" not in rest, c.source[:200]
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
if PENDING:
    print("注意：", "、".join(PENDING), "还没填（改本文件开头的 TRAIN_MIN、CPU_MIN），notebook 里原样留着")
