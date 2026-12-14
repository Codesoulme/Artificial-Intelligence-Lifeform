# 第三处循环注意力的渐进训练与直接替换对照

固定门实验中，零基索引 24 的循环分支占 25% 时保留了两层版的逐题通过标记，占 50% 或完整替换时长前文和开放生成下降。Taylor-Calibrate 强调先局部对齐，Dual-State Linear Attention 将新转换层放到已有转换层之后训练。FlashMorph2 的结果要求最终在离散结构上评估候选。本轮两个训练组共用已经对齐的第三层初始权重、同一个两层教师和同一训练顺序。 [固定门结果](spora-third-recurrent-gate-20261128.md) · [Taylor-Calibrate](https://arxiv.org/abs/2606.16429) · [Dual-State Linear Attention](https://arxiv.org/abs/2506.09316) · [FlashMorph2](https://arxiv.org/abs/2611.24809)

从既有训练分区选 24 对中文更正场景。每对只改动会改变正确答复的事实。前文有四种干扰长度，每四步各取一个长度，首步先跑最长组。两组各 24 步，AdamW 学习率 0.0005，只更新第 24 层循环核。直接组全程使用完整替换，渐进组以 25%、50%、100% 各训练 8 步。除了参考答复和配对值的对比目标，两组均用两层教师的答复词元分布与第 24 层的指定位置作对齐。分布 KL 权重为 0.35，提示末端和事实字段对应位置的隐藏状态权重为 0.15。

训练只保存第 24 层。两份候选由独立进程重新加载，始终以完整第三层替换进行生成和读回评测。旧两层及未训练的三层对照复用固定门试验，程序核对来源与个体摘要。四组另外在同一批 24 条 CrossWOZ 官方测试答复上测词元似然，词元指标与实际生成分开记录。开发更正题和开放对话用于比较结构变化，回放中的 32 次新旧值读取使用受控个体状态。

## 结果

每组处理 42,289 个输入词元和 689 个监督词元，24 步逐步长度一致，训练峰值 CUDA 分配约 4.18 GiB。两组使用不同的保存权重。训练阶段含教师计算约 843 秒，重新加载及验收约 363 秒。

| 配置 | CrossWOZ 词元 NLL | 短前文更正 | 约 700 词元 | 约 1,400 词元 | 开放题逐轮 | 完整开放对话 | 新旧值读回 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 两层循环 | 4.71256 | 8/10 | 7/10 | 2/10 | 8/18 | 2/6 | 32/32 |
| 未续训的三层 | 4.75882 | 8/10 | 5/10 | 2/10 | 4/18 | 0/6 | 32/32 |
| 直接训练后的三层 | 4.75806 | 8/10 | 6/10 | 1/10 | 4/18 | 0/6 | 32/32 |
| 渐进训练后的三层 | 4.75800 | 8/10 | 6/10 | 1/10 | 4/18 | 0/6 | 32/32 |

两种训练后的 30 条更正答复完全相同，18 个开放轮次有 17 个文本相同，逐题通过标记均相同。四个条件的 32 条读回结果及终止标记也一致。在 700 词元组，两种训练都多读出一次新值、少复述一次旧值。最长组的新值仍只出现两次，未改字段出现率从未续训时的 4/10 降到 3/10。两组 CrossWOZ 首选词元均匹配 150/538，两层为 152/538。NLL 小幅变化没有对应到生成恢复。开发题及单种子预算限制了结论范围。 [逐题结果](/D:/SPORA/runs/research/spora-third-recurrent-schedule-v1/result.json)

训练中渐进组前 16 步对教师的分布差较小，最后八步使用完整替换时，两组平均 KL 为 0.1063 和 0.1078。进入离散结构后这项差异基本消失。冻住的第 19、22 层张量逐项核对，21 个输入摘要和原个体一致，47 项相关回归通过。两份第三层权重留在本地研究目录。 [训练记录](/D:/SPORA/runs/research/spora-third-recurrent-schedule-v1/training.json)

## 后续方向

正式候选保留两层布局。第 24 层已测过固定比例、渐进训练、选择性历史和保留两个精确头。此前两个精确头按正确值首次分歧词元的分差筛选，留出更正总分没有改善。若继续做第 24 层，新的筛选应同时要求保留更新值与另一字段，并让两者的证据距离分别变化，否则难以判断读到一个字段后失去另一个字段的原因。优先对照两层版在远近两个字段都用上时的真实生成，再决定是否值得重开第三层训练。 [既有精确头对照](spora-recurrent-retrieval-heads-20261126.md) · [Retrieval-Aware Distillation](https://arxiv.org/abs/2602.11374) · [已复核的其他层位](spora-hybrid-position-recovery-20261126.md)

## 复现

```powershell
$out = 'runs/research/spora-third-recurrent-schedule-new'
$inputs = @('runs/spora-composition-late-gates-20-23-24-v1/candidate.pt',
            'runs/research/spora-third-recurrent-gate-v1/result.json',
            'runs/research/crosswoz-df82c9f/test.json.zip', $out,
            'runs/spora-gelu24-recurrent-layer19-v2', 'runs/spora-gelu24-recurrent-layer22-v1',
            'runs/spora-gelu24-recurrent-layer24-gated-morph-v1')
.\.venv\Scripts\python.exe -u -m scripts.train_spora_third_recurrent_schedule @inputs
.\.venv\Scripts\python.exe -u -m scripts.train_spora_third_recurrent_schedule @inputs --evaluate
```
