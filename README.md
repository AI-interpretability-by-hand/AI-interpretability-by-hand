# AI-interpretability-by-hand

[中英双语教材 · Interactive textbook](https://ai-interpretability-by-hand.chris02.chatgpt.site) · [中文纸书](https://ai-interpretability-by-hand.chris02.chatgpt.site/zh.pdf) · [English edition](https://ai-interpretability-by-hand.chris02.chatgpt.site/en.pdf)

[Experiments by chapter · 34 份独立 Git 练习](LABS.md) · [Chalk talks, code alongs and shorts · 板书、跟写与短片](https://ai-interpretability-by-hand.chris02.chatgpt.site/#films) · [GitHub Project](https://github.com/orgs/AI-interpretability-by-hand/projects/1)

The 24 core experiments and six architecture experiments include 110 numerical checks. Each numbered function is a small, inspectable model. The experiments use constructed examples so you can reproduce the arithmetic on paper.

每一个两位数编号都对应正文的一章。先写下你的预测，再把程序输出和手算结果逐项比较。第 08 章中，两个模型在三张档案卡上打出相同的分数。删去对角线分量后，两条规则给出了不同的答案。

## Start with Chapter 08 · 从第 08 章开始

Python 3.11+ · Standard library only · CPU

```bash
git clone https://github.com/AI-interpretability-by-hand/AI-interpretability-by-hand.git
cd AI-interpretability-by-hand
uv run --no-project --python 3.12 lab.py test
uv run --no-project --python 3.12 lab.py 08
uv run --no-project --python 3.12 lab.py all --seed 8 --out results
```

With an existing interpreter, use `python lab.py 08`. The output directory stores a JSON record with the seed, Python version, chapter and SHA-256 digest of the source. Compare the stored values when changing seeds.

## Experiments · 实验

| Chapters | Questions | 教材 |
| --- | --- | --- |
| 01–04 | What changes during prefill and attention? | [从输入位置读到 logits](https://ai-interpretability-by-hand.chris02.chatgpt.site/#01) |
| 05–08 | What separates prediction from control? | [均值差、PCA、探针、投影](https://ai-interpretability-by-hand.chris02.chatgpt.site/#05) |
| 09–12 | How do we select a direction? | [拒答、筛选、权重正交化、子空间](https://ai-interpretability-by-hand.chris02.chatgpt.site/#09) |
| 13–16 | How do sparse features contribute to a direction? | [叠加、字典、特征审计](https://ai-interpretability-by-hand.chris02.chatgpt.site/#13) |
| 17–20 | Which computations matter? | [替换、路径与归因图](https://ai-interpretability-by-hand.chris02.chatgpt.site/#17) |
| 21–24 | How can an explanation be tested? | [统计、因果和复现](https://ai-interpretability-by-hand.chris02.chatgpt.site/#21) |

The [engineering chapters](https://ai-interpretability-by-hand.chris02.chatgpt.site/#E1) cover project setup, uv, data organization, Hugging Face snapshots, tokenization, run tracking and scoped agent jobs. They include the larger PyTorch and Hugging Face examples.

## Advanced · 进阶架构实验

[Read the architecture chapters](https://ai-interpretability-by-hand.chris02.chatgpt.site/#V1) · [Vector atlas](https://ai-interpretability-by-hand.chris02.chatgpt.site/#atlas) · [Research records](atlas.json)

`advanced.py` declares NumPy as an inline dependency. Select one experiment with its ID, or run the entire set.

```bash
uv run advanced.py V2
uv run advanced.py V4
uv run advanced.py all
uv run advanced.py test
```

| ID | Experiment | 比较对象 |
| --- | --- | --- |
| V1 | Residual branches | 串行、并行、归一化顺序 |
| V2 | Shared KV edits | MHA、GQA、MQA 与 RoPE |
| V3 | Path interaction | SwiGLU 门控分支和数值分支 |
| V4 | Route replay | MoE 路由、专家输出和共享分支 |
| V5 | A memory pulse | 循环状态与当前输出 |
| V6 | Representation alignment | 全局拟合与目标方向迁移 |

Each record in `atlas.json` includes bilingual names, year, example models, representation type, observed count, unit, interpretation and a primary link. The unit identifies what the study counted. [Chapter F5](https://ai-interpretability-by-hand.chris02.chatgpt.site/#F5) computes the rank of a dictionary by hand.

## Reproducing a result · 复跑

Save the original JSON, change a single factor and run again in a fresh output directory. Run `python lab.py test` after editing. Record the chapter ID, seed, code digest, predicted effect and measured result. The book and code share chapter IDs across languages.

先保留基线记录。每次只改一个因素，把结果写到独立目录。委托 agent 时，将允许修改的文件、试验次数、时间预算和停止条件写入任务单，用独立的执行器和评测脚本验收结果。
