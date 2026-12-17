# Engineering labs · 工程实作

| Lesson | Start | Checkpoints |
| --- | --- | --- |
| [E2 · Reproducible measurement](https://ai-interpretability-by-hand.chris02.chatgpt.site/#E2) | [E2.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/E2.bundle) | `before-fix` · `reviewed-base` · `solution` |
| [E4 · Trace a decoder](https://ai-interpretability-by-hand.chris02.chatgpt.site/#E4) | [E4.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/E4.bundle) | `01-tokens` · `02-decoder` · `03-capture` · `04-patch` · `05-trace` · `solution` |

From the folder with your downloaded bundle, clone one lab at a time. Open it in VS Code. Use the integrated terminal to inspect the checkpoints, then make a branch of your own.

在下载目录打开终端，克隆你要做的实验。用 VS Code 打开新目录，在内置终端查看每次提交，随后从起点建自己的分支。

```sh
git clone E2.bundle rep-meter
cd rep-meter
git log --decorate --oneline --all
git switch -c student start
```

For E4 use `git clone E4.bundle trace-decoder`. Each project includes its own tests. To run all checks on a clean solution, make a second worktree.

E4 的克隆命令是 `git clone E4.bundle trace-decoder`。在自己的分支外另开一个工作目录来跑参考测试，这样可以保留写到一半的文件。

```sh
git worktree add --detach ../reference solution
cd ../reference
uv run --offline --locked python -m unittest -v
```

For E2, change one activation by (−4, 3). Predict the result along both axes before rerunning. For E4, keep the donor state fixed and move the receiving token by one position. Record both logits.

E2 中把一条激活平移 (−4, 3)，先预测两个方向上的变化。E4 中保留供体状态，把接收位置挪动一格，记下两个 logit。
