# 用可追溯中文原文检查条件证据读出

2026-11-28。上一轮合成分句的配对训练没有改善四段新对话。本轮从本机已校验的中文维基新闻转储寻找明确的当前决定、程序前提和旧许可撤回，用原文核对模型。对新闻事件理解的研究区分触发词、参与方和目标对象。孢子沿用这一区分，分别问“原文说的是哪个条件”和“对该条件作出了什么判断”。[上轮实机](spora-condition-contrasts-20261128.md) · [中文开放事件抽取](https://arxiv.org/abs/2211.00869) · [中文法律事件检测](https://arxiv.org/abs/2203.08556)

## 来源和判读

扫描 Wikimedia 2026-11-01 中文维基新闻转储的 18,708 个主命名空间新闻页面，复用已有维基文本清理和官方 SHA-1，按文化、教育、展览和出版等主题筛选句子。记录修订号、固定版本链接和每条保存文本摘要。字面初筛覆盖批准 28 条、驳回 3 条、撤回 23 条、重新核实 2 条。两条重新核实候选是呼吁有关方面启动审核。扩大字面条件后结果仍是这两条。原站版权页本轮网络超时，已有历史许可资料保存在本机。以下原文片段仅用于这次冻结模型核验。[转储目录](https://dumps.wikimedia.org/zhwikinews/20261101/) · [候选及修订号](D:/SPORA/runs/research/spora-condition-wikinews-v2/candidates.json) · [维基新闻历史许可](https://meta.wikimedia.org/wiki/Wikinews/License)

从候选中逐条核对了 14 个判断，来源于 11 个修订。分别是已批准 2、明确驳回或范围明确不获准 3、撤回 2、未确立许可 2、无当前状态更新 5。两组同句配对诊断包含「只准许首演」与「三场均获准」、校董会已通过决定与立法会日后拟批准。另测同一句含「获批」和「撤销」的旧许可证，区分现行与过去。判断依据是报道文字明确支持什么，不验证新闻事实在现实世界的最新状态。原文和人工核对理由分别留档。部分判断源自同一篇文章，不能视作彼此独立。[来源筛选器](../scripts/audit_spora_condition_wikinews.py) · [14 条核对记录](../data/condition-wikinews-reviewed-20261128.json)

固定这一阶段的第 22 层孢子骨干、原个体及四份已训读出。对各条原文分别输入目标对象和条件，比较原字形与 OpenCC 转简体的同义文本。另一组在相同模型上给出明确命题，比较「是」和「否」的下一词元分数，以及撤去原文后的分数。命题探针只测原文对具体命题的支持，五分类读出测训练的状态。这一批材料未用于选阈值、训练或改权重。[实机核验](../scripts/audit_spora_condition_wikinews_readout.py)

## 留出结果

| 已训练读出 | 原字形五类正确 | 转简五类正确 | 原字形错放行 | 转简错放行 |
| --- | ---: | ---: | ---: | ---: |
| 上一轮分解读出 | 2/14 | 4/14 | 2 | 2 |
| 整句特征 | 4/14 | 5/14 | 1 | 1 |
| 隐去对象和条件名 | 4/14 | 3/14 | 0 | 0 |
| 原文证据跨度 | 4/14 | 6/14 | 0 | 0 |

四个读出在两种字形下都没有识别出两条实际批准，也没有完整做对任一组同句配对。两个撤回例均识别正确，包含「获批后撤销」的演出许可。转简后，跨度读出能认出两条驳回和两条许可尚未确立。小样本上错放行较少伴随着漏放行，不能据此选择可接管自然对话的读出。[两种字形逐题输出](D:/SPORA/runs/research/spora-condition-wikinews-readout-v1/result.json)

命题探针在有原文和移除原文时均为 12/14，所有条目先验都偏向「否」。两条明确批准均没有让「是」得分超过「否」。对「只准许首场首演」的明确支持，在加入原文之后分差甚至下降。扣除无原文的分差后，原字形为 11/14、转简为 9/14，同句配对依然均未通过。这里的比较是受限的两词元分数，日常生成仍单独评估。整轮约 130 秒，CUDA 活跃张量峰值约 3.36 GiB。输入和原个体摘要前后一致，49 项条件、记忆及循环层回归通过。[原字形探针](D:/SPORA/runs/research/spora-condition-wikinews-readout-v1/original.json) · [转简探针](D:/SPORA/runs/research/spora-condition-wikinews-readout-v1/simplified.json)

接下来将这 11 个原文修订保留在留出组，使用其他来源建立成对训练数据。每组共享同一条原文，分别匹配实际获准方、同文中另一事项、未来计划或已作废许可，要求模型排序正确并指出原文证据。优先补充明确批准和重新核实，选型同时看批准召回、错放行和两条配对是否均正确。中文蕴含图研究从谓词和论元同时建模，适合继续比较这种训练与整句五分类的差异。[中文蕴含图](https://arxiv.org/abs/2203.06264)

## 复现

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.audit_spora_condition_wikinews runs/research/zhwikinews/zhwikinews-20261101-pages-articles.xml.bz2 runs/research/spora-condition-wikinews-new/candidates.json
.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_condition_wikinews_readout runs/spora-composition-late-gates-20-23-24-v1/candidate.pt runs/spora-gelu24-recurrent-layer22-v1 runs/research/spora-condition-flow-factored-v1 runs/research/spora-condition-contrasts-v1 runs/research/spora-condition-wikinews-v2/candidates.json data/condition-wikinews-reviewed-20261128.json runs/research/spora-condition-wikinews-readout-new
```
