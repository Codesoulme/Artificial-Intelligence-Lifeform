# 独立分句编码与中文写入授权

2026-11-28。平衡训练样本后，主体头仍在「先保持、后更正」的未见问法中漏写。沿用 MAC-SLU 的多意图区分和 AgentMemGate 的写入时判断，改用独立分句给每个主体找证据，并另用整句判断发言是不是可以执行。 [上轮结果](spora-paired-authorization-20261128.md) · [MAC-SLU](https://www.isca-archive.org/interspeech_2026/peng26d_interspeech.html) · [AgentMemGate](https://arxiv.org/abs/2610.07707)

## 设置

- 保留孢子父版、第 22 层循环注意力、关系类型判定和候选配对。对现有候选主体，按强标点切分，必要时用逗号分开近邻主体。包含候选值的前置短语仍作为证据；如果主体之间没有可分开的标点，保留整句。每个片段通过同一个冻结孢子骨干独立编码。对照的上一版主体头仍读整句隐藏状态。
- 片段头只从允许执行的训练句学习主体操作，区分当前片段里应该更新的主体和应保持的主体。整句头另学是否授权执行，覆盖引用、未确认、问询及转述。对比只凭片段和同时要求整句放行两个方案，阈值由既有校准分区选出。逐轮写入两份内部关系张量，并读回所有记录。
- 在最关键的四组合对照中，关心交换两个分句后，是否给两个主体分别得到相同的证据文本。完整原话仍用于关系类型判断和整轮放行。两种历史方案的逐轮日志作为复现检查。

另从 TimlMemBench 中文开发分区挑选 3 个样本、4 项跨轮事件、24 条原话。按本项目的持久写入条件手工标注 10 条可授权的持久或明确时限变化，以及 14 条问询、临时安排或未确定状态。原始事件只用于定位和校核，模型输入只含本轮原话，或同一会话的前两条原话与当前原话。阈值沿用片段实验校准。该探针只评估整句授权判断，人工标注集不代表整个基准。 [TimlMemBench 论文](https://aclanthology.org/2026.findings-emnlp.507/) · [数据固定版本](https://github.com/lyirs/TimlMemBench/tree/447b195344a2feaf995176446379e60632831f94)

## 关系张量回放

| 留出指标 | 原配对 | 上轮主体头 | 独立分句 | 分句和整句判断 |
| --- | ---: | ---: | ---: | ---: |
| 顺序留出，编号先说更正 | 0/8 | 7/8 | 0/8 | 1/8 |
| 顺序留出，编号先说保持 | 0/8 | 0/8 | 0/8 | 1/8 |
| 顺序留出，物品先说更正 | 0/8 | 7/8 | 0/8 | 0/8 |
| 顺序留出，物品先说保持 | 0/8 | 2/8 | 0/8 | 0/8 |
| 顺序留出，首次登记 | 20/32 | 16/32 | 12/32 | 4/32 |
| 顺序留出，引用时保持 | 16/16 | 16/16 | 16/16 | 16/16 |
| 上轮双主体题，只改指定对象 | 0/16 | 16/16 | 7/16 | 8/16 |
| 另一批留出，完整张量按轮正确 | 58/64 | 57/64 | 60/64 | 60/64 |
| 竞争候选留出，完整张量按轮正确 | 59/72 | 28/72 | 56/72 | 55/72 |
| 104 轮新问法留出，应保持时保持 | 4/16 | 16/16 | 4/16 | 8/16 |

16 对顺序交换在分句后都得到字面相同的主体证据。只用片段头时，32 条配对更正全部多写了应保持的另一主体。这种对顺序的不敏感来自片段输入一致，但模型仍误认了片段里的动作。取消整句输入无法修复「沿用」和「授权改写」的区分。整句判断在部分较早的题组补回了拒写，但只在顺序留出写对 2 次编号更正，并进一步漏掉首次登记。

单独使用片段的阈值是 0.65。两级判断的片段阈值是 0.85、整句阈值 0.75。片段训练共 736 个候选，其中保持 176、首次登记 160、替换 400。整句训练覆盖 705 种输入。本轮约 462 秒，CUDA 张量峰值 2.96 GiB，六批旧方案逐轮复现，基础权重、个体和新权重摘要核验通过。11 项相关回归加分片的边界和顺序对照通过。两种新方案仍在实验入口。 [逐轮日志](/D:/SPORA/runs/research/spora-clause-authorization-v1/result.json)

## 外部中文开发集探针

| 输入 | 正确放行 | 错误放行 | ROC AUC |
| --- | ---: | ---: | ---: |
| 只看当前原话 | 0/10 | 0/14 | 0.62 |
| 前两条对话加当前原话 | 0/10 | 0/14 | 0.56 |

沿用 0.75 阈值时两种输入都没有授权。24 条原话的最高授权分约 0.00068，正负样本的评分也大量重叠。没有在这批样本上选新阈值。外部探针用时 119 秒，来源文件、个体和授权权重摘要核对通过。该探针没有运行事实提取或实际写入。 [外部逐条判定](/D:/SPORA/runs/research/spora-timl-frame-transfer-v1/result.json)

## 下一步

位置隔离已经验证，主要误差集中到动作语义和训练分布迁移。下一轮以经过来源查验的跨轮事件为单位记录「提议、确认、维持、作废」及受影响的具体记忆。让模型先预测可读的当前状态和候选变化，再判断当前发言是否足以推进状态。用未见过的情节逐轮检查正式记忆，重点核对提议阶段是否误写、确认后是否写入、同轮明确保留的记录是否被触碰。TimlMemBench 的外部 24 条仅作为本轮诊断，独立评测选用其他未参与开发的样本。现有用户入口仍可使用明确的登记。 [TimlMemBench 论文](https://aclanthology.org/2026.findings-emnlp.507/) · [AgentMemGate](https://arxiv.org/abs/2610.07707)

## 复现

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -u -m scripts.train_spora_clause_authorization runs/spora-composition-late-gates-20-23-24-v1/candidate.pt runs/spora-gelu24-recurrent-layer22-v1 runs/research/spora-relation-updates-v3 runs/research/spora-paired-authorization-v1 runs/research/spora-clause-authorization-new
.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_timl_frame_transfer runs/spora-composition-late-gates-20-23-24-v1/candidate.pt runs/spora-gelu24-recurrent-layer22-v1 runs/research/spora-clause-authorization-v1 runs/research/timlmembench-447b195 runs/research/spora-timl-frame-transfer-new
~~~
