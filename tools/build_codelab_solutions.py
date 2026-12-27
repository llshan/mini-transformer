"""生成每天的完成版 codelab：dayN_codelab_solution.ipynb（填好参考答案、从头运行过、带输出）。

用法（在仓库根目录）：
    python tools/build_codelab_solutions.py          # Day 1–7 和两个加餐（MoE、优化器）全部
    python tools/build_codelab_solutions.py 3 5      # 只做 Day 3 和 Day 5
    python tools/build_codelab_solutions.py moe      # 只做加餐 MoE
    python tools/build_codelab_solutions.py optim    # 只做加餐 优化器与学习率

每一天做四件事：
  1. 用 tools/build_dayN_codelab.py --filled 生成填好答案的 notebook（学生版 dayN_codelab.ipynb 也会重写一遍，内容不变）；
     加餐的文件名是 moe、optim 而不是 dayN（build_moe_codelab.py、moe_codelab.ipynb，optim 同理）；
  2. 在标题下面加一段说明：这是完成版，自己做请打开 dayN_codelab.ipynb；
  3. 在仓库根目录从头运行一遍（语料用 data/tinyshakespeare.txt）；
  4. 检查：没有报错、没有 ❌、没有 ⏳；把输出里的本机路径换掉，去掉每个单元的运行时间戳。
"""
import os
import subprocess
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

repo = Path(__file__).resolve().parent.parent
days = sys.argv[1:] or ["1", "2", "3", "4", "5", "6", "7", "moe", "optim"]

NOTE = """> **这是完成版：** 参考答案已经填好，每个单元都从头运行过，下面的输出就是预期结果，可以用来对答案。
> 自己做请打开 `{name}_codelab.ipynb`。在这里重新运行，结果的第三位小数可能和下面略有不同，用时也会不一样。"""


def scrub(text: str) -> str:
    """输出里不留本机路径。"""
    for p, rep in [(str(repo), "."), (str(Path.home()), "~")]:
        text = text.replace(p, rep)
    return text


for d in days:
    name = f"day{d}" if d.isdigit() else d   # 加餐的文件名不带 day：moe_codelab.ipynb
    out = repo / f"{name}_codelab_solution.ipynb"
    subprocess.run([sys.executable, f"tools/build_{name}_codelab.py", "--filled", str(out)], cwd=repo, check=True)

    nb = nbf.read(out, as_version=4)
    note = nbf.v4.new_markdown_cell(NOTE.format(name=name))
    note.id = f"{name}-solution-note"
    nb.cells.insert(1, note)

    print(f"{name}: 运行中……", flush=True)
    NotebookClient(nb, timeout=1800, kernel_name="python3", record_timing=False,
                   resources={"metadata": {"path": str(repo)}}).execute()

    problems = []
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code":
            continue
        c.metadata.pop("execution", None)
        for o in c.get("outputs", []):
            if o.output_type == "error":
                problems.append(f"单元 {i} 报错：{o.ename}: {o.evalue}")
            if o.output_type == "stream":
                o.text = scrub(o.text)
                if "❌" in o.text or "⏳" in o.text:
                    problems.append(f"单元 {i} 有 ❌ 或 ⏳")
            for k, v in o.get("data", {}).items():
                if k.startswith("text/") and isinstance(v, str):
                    o.data[k] = scrub(v)
    nbf.write(nb, out)
    left = [s for s in (str(repo), str(Path.home())) if s in out.read_text(encoding="utf-8")]
    if left:
        problems.append(f"还有本机路径：{left}")
    if problems:
        sys.exit(f"{name}：\n  " + "\n  ".join(problems))
    n_ok = sum(o.text.count("✅") for c in nb.cells if c.cell_type == "code"
               for o in c.get("outputs", []) if o.output_type == "stream")
    print(f"{name}: wrote {out.name}，{len(nb.cells)} 个单元，{n_ok} 个 ✅，{os.path.getsize(out):,} 字节")
