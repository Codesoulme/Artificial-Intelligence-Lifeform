# 在同一用户分句内预测多个动作范围

上一轮更换候选名称会改变动作读出，三个强标点分句中还各含多个动作。此次把「一个分句一个标签」改为对用户原话的词元标注，可在一个分句里输出多处动作。SpanBERT 用连续片段建立边界表示，MAC-SLU 测真实同句多意图，*Counterfactual Matters* 用同语义换值对照检验状态跟踪。 [上轮结果](spora-clause-name-invariance-20261128.md) · [SpanBERT](https://arxiv.org/abs/1907.10529) · [MAC-SLU](https://www.isca-archive.org/interspeech_2026/peng26d_interspeech.html) · [Counterfactual Matters](https://aclanthology.org/2021.eancs-1.1/)

## 方法

新读出从两层孢子冻结的词元表示识别询问、选择、拒绝、暂缓的开始和续段。词元附近的一段可见上下文用于分类。依据原话的字符偏移生成多个范围，每个范围再用其中的候选全名绑定来源。独立的同类动作可用两个开始标签。句子里同一个范围若出现两个候选，结果保留动作和位置，对象留空。实验输出不进入记忆档案。

训练含 64 条换名配对语句和 45 条 DuRecDial 原始动作句。配对每两条保留句式和动作，将候选名称互换。留出为不同候选、不同措辞共 48 条。训练的两组使用同样的例子、更新步数和三个随机种子，一组仅用词元标签监督，另一组额外对齐每对语句中对应动作范围的平均概率。对齐以范围为单位，允许不同名称包含不同词元数。

留出按动作相同、预测区间与标注至少一半交并比判断恢复，另计完全对齐的字符范围、绑定对象和整个回合。四个原始 CrossWOZ 回合的 11 个复核范围中，有 9 个能映射到本轮四类标签，路线请求和不适合评价两类单列。自然对照没有完整候选清单，单独评价动作和区间；其标签为本机复核而非独立多人标注。 [自然复核范围](/D:/SPORA/runs/research/crosswoz-natural-multi-action-spans-v1.json)

## 实测

| 训练方式 | 预测范围数（标注 96） | 动作及范围恢复 /96 | 对象也绑定正确 /96 | 48 回合完整通过 | 原始动作范围恢复 /9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 词元监督 | 271 | 47 | 32 | 0 | 6 |
| 加换名一致性 | 269 | 46 | 32 | 1 | 6 |

两组在 24 对换名留出中均没有一对的两个版本完整通过。预测范围大约是标注的三倍；换名一致性组有 83 个范围只有一两个字符，215 个范围无法绑定候选。基于输出做事后诊断，只保留能绑定唯一候选的范围，两组各剩 54 个范围，各 7/48 回合完整通过。这样可以压掉多数碎片，仍会漏掉应读动作，且不适用于代词或没有候选的真实句。自然对照每组预测 30 个范围，只恢复 6 个已标动作，其中一个精确匹配边界。部分额外预测可能涉及没有标注的其他动作。 [逐条范围及权重](/D:/SPORA/runs/research/spora-multi-action-spans-v1/result.json)

本机约 151 秒，CUDA 峰值约 2.91 GiB。六份权重重载后逐项复现得分。额外检查了连续标签在背景词元处分段、填充位置不影响有效输出，以及原个体和源摘要。45 项相关回归通过。当前保留显式确认入口。后续优先采用完整候选跨度打分并显式比较空项，再测换名配对约束，避免逐词元独立出标签产生过多碎片。

```powershell
.\.venv\Scripts\python.exe -u -m scripts.audit_spora_multi_action_spans `
  runs/spora-composition-late-gates-20-23-24-v1/candidate.pt `
  runs/research/crosswoz-natural-older-same-type-v1.json `
  runs/research/durecdial-source-20261127-v1/data.zip `
  runs/research/crosswoz-natural-multi-action-spans-v1.json `
  runs/research/spora-clause-name-invariance-v1/result.json runs/research/spora-multi-action-spans-new `
  runs/spora-gelu24-recurrent-layer19-v2 runs/spora-gelu24-recurrent-layer22-v1
```
