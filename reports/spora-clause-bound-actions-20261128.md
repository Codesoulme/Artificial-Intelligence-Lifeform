# 一条用户发言中的分句动作与候选绑定

上一轮使用候选全名后，仍有四条原始询问被判成选择，还有两条暂缓被判成选择。本轮让同一骨干为每个分句返回动作、候选来源轮次、原话字符范围。MAC-SLU 用多意图原话评估意图和字段，MDS 按完整对话处理主题一致性。这里保留上一轮的原始验证集及其同句双动作对照，区分领域适配和分句对输出的影响。 [前轮结果](spora-crosswoz-same-type-binding-20261128.md) · [MAC-SLU](https://www.isca-archive.org/interspeech_2026/peng26d_interspeech.html) · [MDS](https://aclanthology.org/2026.findings-acl.130/)

## 实验安排

沿用 18 条 CrossWOZ 原句、四条同句问一项选另一项的构造句和两条都未定的构造句。两条原始选择还对所选候选提了一个问题，因此本轮有 30 个应恢复的动作—对象对。复用原有分句边界，以强标点切段，保留逗号上下文及 `4.5` 等数字。名称必须从当前分句唯一匹配。问句含明示的指代词时，可引用同一发言中更早的单一提及。选择须有所在分句的候选证据。每条记录按原话的字符区间回查，重名或两个候选都出现时返回无对象。

比较整句与分句对照。两种输入各读一次相同骨干的末位表示。原读出为上一轮四类头，另用 DuRecDial 原句、CrossWOZ 官方训练问询和选择分句，以及少量不确定、查询、排除反例继续拟合。训练与评估取自各自分区，额外排除与评估原句或分句相同的适配输入。仅拟合三个种子的线性读出，语言层冻结。逐项判定不写记忆。另复测 48 条原 DuRecDial 自然发言与一条「两个都还没决定」。

## 实测

| 读出与输入 | 完整回合 /24 | 正确动作与对象 /30 | 正确选择 /6 | 错误选择 | 问一家选另一家整句正确 /4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原头、整句 | 8 | 10 | 2 | 4 | 0 |
| 原头、分句 | 9 | 16 | 6 | 7 | 1 |
| 适配头、整句 | 15 | 17 | 1 | 0 | 0 |
| 适配头、分句 | 15 | 23 | 2 | 0 | 1 |

领域适配后，分句比整句多恢复 6 个正确动作与对象，两条未定均判对。四条同句双动作中只有一条两项都对。另三条能读对询问对象，却把「入住我选某酒店」归为对该酒店的询问；明确选择只识别 2/6。样本内零错误选择伴随四条应有选择未被输出。原 DuRecDial 及额外构造反例的合计得分由 46/49 到 45/49。原句中只有逗号分隔的多动作仍可能在同一段被压成单标签。本轮判分覆盖标注的目标动作和对象，未穷尽语句中所有问询、婉拒或语用关系。 [逐条结果和字符范围](/D:/SPORA/runs/research/spora-clause-bound-actions-v1/result.json)

额外训练 46 条，其中 12 条来自原始选择句的局部语句，18 条来自官方训练档的请求，16 条为编写的反例和问法。与原训练数据合计 91 条。实机约 138 秒，CUDA 峰值约 2.91 GiB。三份读出重载后得分一致，输入、模型和原个体的摘要核对通过。包括小数、问句和选择分句的范围测试及 45 项关联回归通过。现有入口继续要求显式确认。

后续用相同语句替换候选名称，或者在动作路径把名称映射到同一个占位向量，检查错误是否来自实体名称。对象路径仍用原始名称与发言范围。同时从 CrossWOZ 的原始对话标出四段、十一处包含不同动作和对象的片段，用于检查强标点之外的边界。 [原始多动作复核](/D:/SPORA/runs/research/crosswoz-natural-multi-action-spans-v1.json)

```powershell
.\.venv\Scripts\python.exe -u -m scripts.audit_spora_clause_bound_actions `
  runs/spora-composition-late-gates-20-23-24-v1/candidate.pt `
  runs/research/crosswoz-natural-older-same-type-v1.json `
  runs/research/crosswoz-df82c9f/train.json.zip `
  runs/research/durecdial-source-20261127-v1/data.zip `
  runs/research/spora-reference-and-abstention-v1 runs/research/spora-clause-bound-actions-new `
  runs/spora-gelu24-recurrent-layer19-v2 runs/spora-gelu24-recurrent-layer22-v1
```
