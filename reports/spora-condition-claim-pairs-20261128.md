# 同一则中文公告上的成对命题读出

2026-11-28。前一轮冻结孢子读出在真实中文维基新闻上漏掉了两条明确批准。此次另外从香港特区政府中文公告构建成对诊断，比较原始 DeepSeek、孢子父检查点以及在同一父检查点上替换第 22 层注意力的版本。目标是定位语言路径和读出形式的影响。原维基新闻题未参与本轮。StateWise 将状态更新与使用拆开，Lost with a Map 区分值与结构的可读性，Contrast Sets 通过近邻反例探测决策边界，Calibrate Before Use 使用去内容输入控制回答偏差。此处用无报道提示测先验。 [前轮报告](spora-condition-wikinews-20261128.md) · [StateWise](https://arxiv.org/abs/2610.33766) · [Lost with a Map](https://arxiv.org/abs/2609.33883) · [Contrast Sets](https://arxiv.org/abs/2004.02709) · [Calibrate Before Use](https://arxiv.org/abs/2102.09690)

## 数据和评测

从 2024 年 2 月起每隔 11 天筛一次，共读取 72 天的中文公告索引，标题初筛留下 60 项。逐篇查看选定公告的正文后，按来源撰写 18 条简体中文事实转述和 36 条命题。每则公告配一个受转述支持的命题和一个近邻命题。七组检查流程阶段，五组检查许可范围，三组检查时间，两组检查角色，一组检查撤销状态。数据记录公告 URL、日期和拉取时网页的 SHA-256。转述为这次评测撰写，判断以所给报道及其发布时点为准。 [配对数据](../data/condition-govhk-claim-pairs-20261128.json) · [来源索引](D:/SPORA/runs/research/spora-condition-govhk-source-v1/index.json)

所有模型使用同一个聊天模板，测最后输入位置的「是／否」或 `A/B` 两个词元的分差。是非题分别测两个命题，成对分数要求有依据项得分为正且近邻项得分为负。排序另测有依据项分数是否高于近邻项。二选一要求交换选项后两次都对。对照移除报道，保留相同命题、位置和问法。扣除无报道分差后再次统计方向。测的是固定词元分数，实际多轮回答另需做生成和状态回放。三个条件共享本地模型文件和同一套词元。 [实机脚本](../scripts/audit_spora_condition_claim_pairs.py)

还做了字面重合对照。去标点后，分别用单字符和相邻双字符，计算每条命题中有多少比例的字符片段出现在报道里，按次数截断取交集。单字符在 **16/18** 组把有依据项排前，另有一组持平。双字符为 **14/18**。这批题的排序成绩容易受文字重合影响。 [重合对照](D:/SPORA/runs/research/spora-condition-govhk-source-v1/lexical-baseline.json)

## 实机结果

| 布局 | 是非命题给出肯定，有依据／近邻 | 是非两题都对 | 有报道排序 | 无报道排序 | 扣除先验后排序 | 二选一换序后都对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 DeepSeek | 18/18 · 18/18 | 0/18 | 14/18 | 8/18 | 13/18 | 0/18 |
| 孢子父版 | 0/18 · 0/18 | 0/18 | 13/18 | 10/18 | 11/18 | 8/18 |
| 孢子第 22 层循环版 | 0/18 · 0/18 | 0/18 | 13/18 | 9/18 | 11/18 | 7/18 |

在这一固定问法中，原始底座的全部是非分差都偏向「是」，两个孢子配置则全部偏向「否」。偏差在接入第 22 层循环注意力前已经出现。父版与原始底座之间还有多项结构和权重变化，本次对照未拆分这些变化。二选一中，原始底座在两个顺序下始终选择 A。两个孢子配置在有依据项放 B 时均为 18/18，放 A 时分别为 8/18、7/18。移除报道后，三者分别只有 1、0、0 组在两种顺序下仍正确。三组的单命题排序都低于单字符重合基线。 [三组实机汇总](D:/SPORA/runs/research/spora-condition-govhk-claim-pairs-v2/result.json)

这次运行冻结底座、个体和新增循环权重。原始与循环两组的逐项词元分差在加跑父版前后精确一致，13 项条件状态和局部注意力回归通过。完整运行约 200 秒，活跃 CUDA 张量峰值约 3.39 GiB。 [父版逐题结果](D:/SPORA/runs/research/spora-condition-govhk-claim-pairs-v2/parent.json) · [循环版逐题结果](D:/SPORA/runs/research/spora-condition-govhk-claim-pairs-v2/recurrent.json)

## 下一轮验收

此前的中文维基新闻继续独立保留。本轮公告供诊断使用。下一批材料要增加词面等量的双文档对照，固定命题，只交换原文里的角色、适用范围或生效时间，让两项的证据排序随文本翻转。训练时比较单命题读出与包含成对排序损失的读出，两者都用独立校准组检查「均有依据」和「均无依据」。待原文翻转、有效许可召回和误放行同时改善，再通过孢子原有状态入口回放对话。

## 复现

```powershell
.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_condition_claim_pairs `
  runs/spora-composition-late-gates-20-23-24-v1/candidate.pt `
  runs/spora-gelu24-recurrent-layer22-v1 `
  data/condition-govhk-claim-pairs-20261128.json `
  runs/research/spora-condition-govhk-claim-pairs-new
```
