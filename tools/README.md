# tools：生成教程的脚本

这里的脚本只在改教程内容时用，上课不需要。都在仓库根目录运行。

| 文件 | 作用 |
|---|---|
| `build_day1_codelab.py` | 生成 `day1_codelab.ipynb` |
| `build_day2_codelab.py` | 生成 `day2_codelab.ipynb` |
| `build_day2_html.py` | 生成 `docs/day2.html`：样式和脚本取自 `docs/day1.html`，正文是 `day2_body.html`，图（SVG）在脚本里画 |
| `day2_body.html` | `docs/day2.html` 的正文。里面的 `{{...}}` 由 `build_day2_html.py` 填上 |
| `day2_train_output.txt` | `train_day2.py` 用参考答案跑出来的输出，`docs/day2.html` 里的训练结果取自这里 |
| `build_day3_codelab.py`、`build_day3_html.py`、`day3_body.html`、`day3_train_output.txt` | Day 3 的同一套，用法和 Day 2 一样 |
| `build_day4_codelab.py`、`build_day4_html.py`、`day4_body.html`、`day4_train_output.txt` | Day 4 的同一套，用法和 Day 2 一样 |
| `build_day5_codelab.py`、`build_day5_html.py`、`day5_body.html`、`day5_train_output.txt` | Day 5 的同一套，用法和 Day 2 一样 |
| `build_day6_codelab.py`、`build_day6_html.py`、`day6_body.html`、`day6_train_output.txt` | Day 6 的同一套，用法和 Day 2 一样。`train_day6.py` 有 GPU 或 MPS 时自动用上，输出里的数字在不同设备上第三位小数会略有不同 |
| `build_day7_codelab.py`、`build_day7_html.py`、`day7_body.html`、`day7_run_output.txt` | Day 7 的同一套。Day 7 不训练，输出来自实验脚本：`python run_day7.py --impl solutions.day7_solution > tools/day7_run_output.txt`。除了秒数，每次跑的输出都一样。白板 1.5 节"多讲一点"的数和图另外来自 `day7_extra.py`：`python tools/day7_extra.py > tools/day7_extra_output.txt`，约 1 分钟 |
| `build_moe_codelab.py`、`build_moe_html.py`、`moe_body.html`、`moe_train_output.txt` | 加餐 MoE 的同一套，用法和 Day 2 一样，把文件名里的 `day2` 换成 `moe`。训练输出：`python train_moe.py --impl solutions.moe_solution > tools/moe_train_output.txt`；完成版：`python tools/build_codelab_solutions.py moe` |
| `build_optim_codelab.py`、`build_optim_html.py`、`optim_body.html`、`optim_train_output.txt` | 加餐 优化器与学习率的同一套，把文件名里的 `day2` 换成 `optim`。训练输出：`python train_optim.py --impl solutions.optim_solution > tools/optim_train_output.txt`；完成版：`python tools/build_codelab_solutions.py optim` |
| `build_codelab_solutions.py` | 生成完成版 `dayN_codelab_solution.ipynb`：填好参考答案，从头运行一遍，检查没有报错、❌、⏳，去掉输出里的本机路径。`python tools/build_codelab_solutions.py 2` 只做 Day 2，`moe`、`optim` 只做那一个加餐，不加参数就做全部 |

## 改 Day 2 的步骤（其他天把文件名里的 2 换成对应的数字）

1. 改 `docs/day2.md`，再把同样的改动写进 `tools/day2_body.html`；codelab 里有对应内容的，也改 `tools/build_day2_codelab.py`。
2. 训练脚本的输出变了，就重新生成输出：

   ```bash
   python train_day2.py --impl solutions.day2_solution > tools/day2_train_output.txt
   ```

   再把新数字更新到 `docs/day2.md`。
3. 重新生成：

   ```bash
   python tools/build_day2_html.py
   python tools/build_codelab_solutions.py 2   # 学生版 day2_codelab.ipynb 和完成版 day2_codelab_solution.ipynb 一起生成
   ```

   完成版会从头跑一遍，Day 2 约几分钟。只想改学生版、先不跑，用 `python tools/build_day2_codelab.py`。

4. 验证：上一步没有报错，就说明完成版从头跑完了，没有 ❌、⏳。测试也应该全部通过：

   ```bash
   IMPL=solutions.day2_solution pytest -q test_day2.py
   ```

notebook 的 cell id 是固定的，重新生成时只有内容真正变了的地方才会出现在 git diff 里。
