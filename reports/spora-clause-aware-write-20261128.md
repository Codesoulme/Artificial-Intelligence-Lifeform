# 自然写入的分句取值对照

上轮骨干对照中，原版 DeepSeek 和孢子迁移路径都能在 43/48 组对照中给应写句更高分，整条正确提案仍只有 4 条。孢子在句内出现另一事项时，即使提供了正确地址，也只选对 2/12 个原词。本轮先分辨两个问题：错误是否来自跨度越过分句，以及值的表示能否通过同一分句内的后文得到修正。 [上轮记录](spora-open-vocabulary-trained-write-20261128.md)

联网查阅 Lost with a Map、LLM2Vec、SpanBERT 和跨段问答的共享归一化研究。它们分别提供提及位置取值、双向上下文、跨度边界和多候选竞争的实验依据。本轮冻结孢子语言路径，新增读出层仅处理已经可见的对话。标点用于划分候选分句，同一轮内所有候选继续共用一次跨度归一化。 [Lost with a Map](https://arxiv.org/abs/2609.33883) · [LLM2Vec](https://arxiv.org/abs/2404.05961) · [SpanBERT](https://arxiv.org/abs/1907.10529) · [跨段问答](https://arxiv.org/abs/1710.10723)

三个条件共享冻结特征、训练样本、已有参数的初始化与采样顺序。第一组沿用整轮跨度，第二组只限制跨度在一个分句，第三组额外将同分句的前后位置聚合到各词元。用固定阈值和独立校准阈值报告整条提案，并测给定地址时的选词、授权排序和同句竞争子集。另用 RiSAWOZ 的 118 个有字面区间的任务槽值测取词，输入仅包含截至目标用户回合的对话和目标字段，值仅作为评分答案。该组不训练、不选择阈值，也不计授权或持久写入。

单人逐条审核了其中 15 条带跨轮共指的候选。15 条都属于查询、比较、假设或转题。个别原话中的「先记下」指向前一个对象，与候选的新槽值无关。将这些候选登记为长期写入的负例，剩余 103 条尚无该项人工判断。审核标注保留在本机，后续可独立验证误授权。 [本地审核记录](/D:/SPORA/runs/research/risawoz-1e2d3be/natural-write-negative-review-v1.json)

## 分句对照结果

| 指标 | 整轮 | 分句限制 | 分句上下文 |
|---|---:|---:|---:|
| 自编新题，给定地址后选对值 | 20/48 | 19/48 | 21/48 |
| 其中同句双值选对 | 3/12 | 3/12 | 7/12 |
| 固定阈值的正确、错误提案 | 4、19 | 4、19 | 6、19 |
| 校准阈值通过的提案 | 0 | 0 | 0 |
| RiSAWOZ 选对原词且选对来源回合 | 6/118 | 7/118 | 1/118 |

三组在自编正反对照中的授权排序均为 43/48。真实对话组中，114/118 个答案能用当前词元跨度表示，三组一致。分句上下文的收益仅出现在自编双值子集，真实对话成绩下降。三组继续保留为对照。实机耗时约 434 秒，重载权重复现自编新题分数，隔离库重载后摘要一致。 [完整实测](/D:/SPORA/runs/research/spora-clause-write-v1/result.json)

## 真实措辞的跨度监督

补查 Description-Driven Task-Oriented Dialog Modeling 和 Don't Stop Pretraining。前者发现字段描述能改善跨任务泛化，后者研究领域适应。本轮先固定字段文本，单独比较更换监督来源的作用。扫描了官方 10,000 段训练对话，找到 2,084 个有唯一字面跨度的变化，剔除 1 个与开发队列逐字相同的对话前缀后，按字段分层抽取 192 段不同训练对话，覆盖 27 个字段。开发队列的 118 条继续仅用于评分。 [字段描述](https://arxiv.org/abs/2201.08904) · [领域适应](https://arxiv.org/abs/2004.10964) · [抽样清单](/D:/SPORA/runs/research/spora-risawoz-span-training-v1/manifest.json)

从整轮头的保存权重出发，冻结语言路径、地址归属、写入意图及共享表示。只训练取值指针，比较相同步数的自编跨度、真实任务跨度以及交替训练。自然监督只在最后用户回合的标注区间匹配，推理仍在完整可见对话中选择跨度。记录 118 条真实题、自编留出和上轮回归题的精确取值，并验证授权分数不因取值训练改变。15 条人工核验的反例只做误授权诊断。

训练候选与开发题使用不同的官方对话编号。对已选训练前缀与这 118 条开发前缀额外计算带角色标记的四字符集合相似度，最高 0.439。该检查只度量当前文本重合。训练的 192 个自然标注中有 180 个能以冻结词表精确定位到目标回合，进入跨度损失。 [前缀相似度](/D:/SPORA/runs/research/spora-risawoz-span-training-v1/holdout-overlap.json)

| 取值训练条件 | 真实开发题原词与来源回合 | 自编新题原词 | 上轮应写题原词 |
|---|---:|---:|---:|
| 起点 | 6/118 | 20/48 | 5/11 |
| 继续自编跨度 | 6/118 | 20/48 | 5/11 |
| 只用真实任务跨度 | 95/118 | 17/48 | 5/11 |
| 自编与真实交替 | 84/118 | 22/48 | 5/11 |

三组各训练 120 步，共约 229 秒。已加载保存的权重并核对摘要，变更均在跨度投影的四个张量。各组在同一输入上的地址和意图分数逐项相同，15 条人工反例均未产生更新提案。真实组取值测试给定目标字段，开发题曾用于诊断，仍需在独立来源验证泛化。后续以交替训练版作取值候选，单独补齐多轮明确授权和指代冲突的正反例，再进入隔离写入测试。 [权重与逐题实测](/D:/SPORA/runs/research/spora-task-span-transfer-v1/result.json)

```powershell
$risa = 'runs/research/risawoz-1e2d3be'
.\.venv\Scripts\python.exe -u scripts/audit_spora_clause_write.py --output runs/research/spora-clause-write-v2 --review "$risa/natural-write-review-v1.jsonl"
.\.venv\Scripts\python.exe -u scripts/audit_spora_task_span_transfer.py --training runs/research/spora-risawoz-span-training-v1 --held "$risa/natural-write-review-v1.jsonl" --negatives "$risa/natural-write-negative-review-v1.json" --parent runs/research/spora-clause-write-v1/whole_turn/head.pt --output runs/research/spora-task-span-transfer-v2
```
