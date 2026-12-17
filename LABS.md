# Labs by chapter · 分章实验

[Open the textbook](https://ai-interpretability-by-hand.chris02.chatgpt.site) · [Course project](https://github.com/orgs/AI-interpretability-by-hand/projects/1) · [All 34 Git repositories in one VS Code workspace](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/Representation-Labs.zip)

Choose a chapter and download its Git bundle. Each bundle contains a starter commit, the reference solution, and the exercise tests. Chapter 08 also includes the intermediate steps you see in the recording. [Work through the least-squares derivation](https://ai-interpretability-by-hand.chris02.chatgpt.site/#A1-code) with pencil and paper. The video lessons use English narration with optional Chinese and English subtitles.

解压整套练习后，进入 Representation-Labs。第一条命令安装全部仓库。只做部分章节时用第二条。用 VS Code 打开生成的工作区，每个仓库都有自己的 student 分支。打开当前章节的 Python 文件，在 VS Code 命令面板选 Tasks: Run Task，按需运行当前实验或测试。

```sh
python install_labs.py
python install_labs.py 05 08 10 V2 M2 F6
```

For a single chapter, start in your downloads folder with the corresponding bundle. The example uses 08.

```sh
git clone 08.bundle archive-lab
cd archive-lab
git switch -c student start
uv sync --locked
git tag --list
```

[Directional ablation on GitHub](https://github.com/AI-interpretability-by-hand/re-06-directional-ablation) · [Typhoon on GitHub](https://github.com/AI-interpretability-by-hand/re-typhoon-steering)

| Lab | Chapter · 正文 | Repository | Video |
|---|---|---|---|
| 01 | [模型从哪个位置开始回答？ · Where does an answer begin?](https://ai-interpretability-by-hand.chris02.chatgpt.site/#01) | [01.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/01.bundle) |  |
| 02 | [注意力头的读取与写入 · What an attention head reads and writes](https://ai-interpretability-by-hand.chris02.chatgpt.site/#02) | [02.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/02.bundle) |  |
| 03 | [用钩子记录残差流 · Capturing the residual stream with hooks](https://ai-interpretability-by-hand.chris02.chatgpt.site/#03) | [03.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/03.bundle) |  |
| 04 | [从中间层读出下一词 · Reading next-token predictions at intermediate layers](https://ai-interpretability-by-hand.chris02.chatgpt.site/#04) | [04.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/04.bundle) |  |
| 05 | [均值差与主成分 · Mean differences and principal components](https://ai-interpretability-by-hand.chris02.chatgpt.site/#05) | [05.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/05.bundle) | [Code along](https://ai-interpretability-by-hand.chris02.chatgpt.site/#05-code) |
| 06 | [探针分对了全部样本，干预却无效 · A perfect probe with no steering effect](https://ai-interpretability-by-hand.chris02.chatgpt.site/#06) | [06.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/06.bundle) |  |
| 07 | [用激活向量调节语气 · Steering tone with activation addition](https://ai-interpretability-by-hand.chris02.chatgpt.site/#07) | [07.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/07.bundle) |  |
| 08 | [投影后，信息去了哪里？ · What survives a projection?](https://ai-interpretability-by-hand.chris02.chatgpt.site/#08) | [08.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/08.bundle) | [Code along](https://ai-interpretability-by-hand.chris02.chatgpt.site/#08-code) |
| 09 | [封存、缺项与误拒 · Sealed records, missing entries and false refusals](https://ai-interpretability-by-hand.chris02.chatgpt.site/#09) | [09.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/09.bundle) |  |
| 10 | [拒答方向的层与位置选择 · Selecting a layer and token for the refusal direction](https://ai-interpretability-by-hand.chris02.chatgpt.site/#10) | [10.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/10.bundle) | [Code along](https://ai-interpretability-by-hand.chris02.chatgpt.site/#10-code) |
| 11 | [方向消融与权重正交化 · Directional ablation and weight orthogonalization](https://ai-interpretability-by-hand.chris02.chatgpt.site/#11) | [11.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/11.bundle) |  |
| 12 | [从单一方向到拒答概念锥 · From a single direction to a refusal cone](https://ai-interpretability-by-hand.chris02.chatgpt.site/#12) | [12.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/12.bundle) |  |
| 13 | [五个特征，两个维度 · Five features in two dimensions](https://ai-interpretability-by-hand.chris02.chatgpt.site/#13) | [13.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/13.bundle) |  |
| 14 | [训练一个稀疏自编码器 · Train a sparse autoencoder](https://ai-interpretability-by-hand.chris02.chatgpt.site/#14) | [14.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/14.bundle) |  |
| 15 | [稀疏特征漏掉的样本 · Examples a sparse feature misses](https://ai-interpretability-by-hand.chris02.chatgpt.site/#15) | [15.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/15.bundle) |  |
| 16 | [把拒答分数分解到特征上 · Decomposing a refusal score into features](https://ai-interpretability-by-hand.chris02.chatgpt.site/#16) | [16.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/16.bundle) |  |
| 17 | [激活替换与分差恢复 · Activation patching and score recovery](https://ai-interpretability-by-hand.chris02.chatgpt.site/#17) | [17.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/17.bundle) |  |
| 18 | [归纳头怎样找回下一个词？ · How an induction head retrieves the next token](https://ai-interpretability-by-hand.chris02.chatgpt.site/#18) | [18.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/18.bundle) |  |
| 19 | [归因图中一条边的含义 · Reading an edge in an attribution graph](https://ai-interpretability-by-hand.chris02.chatgpt.site/#19) | [19.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/19.bundle) |  |
| 20 | [模型为何说「我不能回答」？ · Why does a model say “I can’t answer”?](https://ai-interpretability-by-hand.chris02.chatgpt.site/#20) | [20.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/20.bundle) |  |
| 21 | [换一套提示模板 · Testing on unfamiliar prompts](https://ai-interpretability-by-hand.chris02.chatgpt.site/#21) | [21.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/21.bundle) |  |
| 22 | [用交换干预区分两种解释 · Separating hypotheses with an interchange intervention](https://ai-interpretability-by-hand.chris02.chatgpt.site/#22) | [22.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/22.bundle) |  |
| 23 | [微调后的表征漂移 · Representation drift after fine-tuning](https://ai-interpretability-by-hand.chris02.chatgpt.site/#23) | [23.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/23.bundle) |  |
| 24 | [复现一张拒答率图 · Reproducing a refusal-rate figure](https://ai-interpretability-by-hand.chris02.chatgpt.site/#24) | [24.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/24.bundle) |  |
| V1 | [串行与并行残差块中的归一化 · Residual branches and normalization order](https://ai-interpretability-by-hand.chris02.chatgpt.site/#V1) | [V1.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/V1.bundle) |  |
| V2 | [MHA、GQA 与共享的键值头 · Shared keys and values in MHA, GQA and MQA](https://ai-interpretability-by-hand.chris02.chatgpt.site/#V2) | [V2.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/V2.bundle) | [Code along](https://ai-interpretability-by-hand.chris02.chatgpt.site/#V2-code) |
| V3 | [从 GELU 到 SwiGLU 的路径归因 · Attributing MLP outputs from GELU to SwiGLU](https://ai-interpretability-by-hand.chris02.chatgpt.site/#V3) | [V3.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/V3.bundle) |  |
| V4 | [混合专家模型中的路由效应 · Routing effects in a mixture of experts](https://ai-interpretability-by-hand.chris02.chatgpt.site/#V4) | [V4.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/V4.bundle) |  |
| V5 | [Mamba 与混合架构的状态记忆 · State and memory in Mamba and hybrid models](https://ai-interpretability-by-hand.chris02.chatgpt.site/#V5) | [V5.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/V5.bundle) |  |
| V6 | [跨架构比较与训练条件控制 · Comparing architectures under matched training](https://ai-interpretability-by-hand.chris02.chatgpt.site/#V6) | [V6.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/V6.bundle) |  |
| M1 | [哪一次替换能分清两条回路？ · Which patch tells two circuits apart?](https://ai-interpretability-by-hand.chris02.chatgpt.site/#M1) | [M1.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/M1.bundle) |  |
| M2 | [后备头何时接手？ · When does a backup head take over?](https://ai-interpretability-by-hand.chris02.chatgpt.site/#M2) | [M2.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/M2.bundle) | [Code along](https://ai-interpretability-by-hand.chris02.chatgpt.site/#M2-code) |
| M3 | [三个「绿色」方向会走同一条回路吗？ · Do three directions for green take the same path?](https://ai-interpretability-by-hand.chris02.chatgpt.site/#M3) | [M3.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/M3.bundle) |  |
| F6 | [《台风》里的叙事强度 · Steering a storm in Typhoon](https://ai-interpretability-by-hand.chris02.chatgpt.site/#F6) | [F6.bundle](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/F6.bundle) | [Code along](https://ai-interpretability-by-hand.chris02.chatgpt.site/#F6-code) |
