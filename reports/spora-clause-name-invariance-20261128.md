# 把候选名称与动作判断分开

上一轮分句后，仍把三条「入住我选某酒店」归为询问。本轮固定动作措辞和句内位置，只交换两个候选名字或换上一对新名字，检验读出是否依赖实体措辞。*Counterfactual Matters* 用候选值反事实测试对话状态追踪，XQA-DST 从上下文中抽取实体证据。本轮动作读出和对象绑定可分别使用不同的文本视图。 [上一轮实验](spora-clause-bound-actions-20261128.md) · [Counterfactual Matters](https://aclanthology.org/2021.eancs-1.1/) · [XQA-DST](https://aclanthology.org/2023.findings-eacl.73/)

## 对照

四条问一家、选另一家的末句均有三个版本，分别原名、交换原名和两项换成新的名称。每个分句的动作、候选出现位置和其对应的来源轮次保持固定。模型动作路径分别接收原句和把当前候选全名置换为「某处」的副本。对象绑定继续使用各版本未经遮换的分句及其字符范围。名称同时替换，重叠词按最长匹配处理。对照只公开统计与索引，原始语料置于本机。

四个读取条件分别比较已有适配权重与在原句和去名副本上继续训练的权重，每个权重比较原文和统一占位词输入。增强数据只从原训练侧识别名称，训练阶段排除与评估完全相同的原句或去名文本。使用同一冻结两层骨干与三种子平均，主评分保留前轮 24 条，改名组独立衡量各版本是否给出同一动作序列。遮换后同文必然同判，若判断全错也能获得满分稳定性，因此和正确动作计数一起读。另从四段原始对话的人工定位范围复核强标点的边界覆盖。

## 结果

| 条件 | 动作不随改名变化 /4 组 | 改名各版本两项均正确 /12 | 正确动作与对象 /30 | 明确选择 /6 | DuRecDial 回归 /49 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 已有权重，原话 | 1 | 4 | 23 | 2 | 45 |
| 已有权重，遮换名称 | 4 | 0 | 23 | 0 | 45 |
| 增强权重，原话 | 2 | 6 | 24 | 3 | 46 |
| 增强权重，遮换名称 | 4 | 0 | 23 | 0 | 46 |

已有权重在四组里有三组随着名称改变动作，即使动作措辞逐字相同。统一成「某处」后，12 个版本全部被判为连续两次询问。增强训练后，原文读出改善，但仍只有两组动作在改名下稳定，其中一组稳定给出错误动作。四个读取条件均未提出错误选择；遮换条件把全部正例也停住。保留增强权重作为研究对照，继续使用原文证据和显式确认。

训练使用原训练池 91 条的原文与识别到名称的副本，去重和过滤后实际为 101 条。实机约 147 秒，CUDA 峰值约 2.91 GiB。三个权重重载复现得分，12 个改名版本的对象轮次及原话区间用给定正确动作验证一致，45 项关联回归通过。原个体和输入检查点摘要一致。 [逐项结果](/D:/SPORA/runs/research/spora-clause-name-invariance-v1/result.json)

四段真实对话中 11 个复核范围均落在某个强标点分句内，仍有 3 个分句各包含多项动作。下一轮优先在强标点以内读出多个动作跨度，并用不同名称但相同动作的训练配对约束读出，保留实体原文给对象路径。样本四段只用于边界诊断。 [原句位置复核](/D:/SPORA/runs/research/crosswoz-natural-multi-action-spans-v1.json)

```powershell
.\.venv\Scripts\python.exe -u -m scripts.audit_spora_clause_name_invariance `
  runs/spora-composition-late-gates-20-23-24-v1/candidate.pt `
  runs/research/crosswoz-natural-older-same-type-v1.json `
  runs/research/crosswoz-df82c9f/train.json.zip `
  runs/research/durecdial-source-20261127-v1/data.zip `
  runs/research/crosswoz-natural-multi-action-spans-v1.json `
  runs/research/spora-clause-bound-actions-v1 runs/research/spora-clause-name-invariance-new `
  runs/spora-gelu24-recurrent-layer19-v2 runs/spora-gelu24-recurrent-layer22-v1
```
