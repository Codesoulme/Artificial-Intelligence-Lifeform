# 在连续建议里定位用户指的是哪一项

在上一轮选出的原始中文发言里，只看用户末句可以读出显式选择、拒绝和询问。五段候选定位资料中的每一条原始发言，其对象恰好也是最近一项可见建议。StaleBench 提示检索到相似的值并不代表选对时间，Hy-MultiTurn 独立测定位和停手，*Lost in the Middle* 将证据位置作为干预。此次因此单列回指旧项和没有明确对象的情况。 [原始态度对照](spora-natural-confirmation-acts-20261128.md) · [StaleBench](https://arxiv.org/abs/2611.19752) · [Hy-MultiTurn](https://arxiv.org/abs/2607.29196) · [Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/)

## 对照

保留 DuRecDial 2.0 中 5 段真实推荐对话和 14 次原始用户行为。候选按目标用户发言的时点截断，较早的拒绝只能访问当时已经出现的候选。每段在有两条建议的位置另加四个诊断末句，分别选旧项、选新项、问旧项并说明未定、两项都未定。四种末句由规则编写，共 20 条；真实对话结果与改写单列。

比较三种对象选择。最近候选是无需模型的基线；模型读取对话和候选名称；模型读取同一输入及每项首次出现的推荐原话和顺序。两个模型条件都在同一两层孢子上循环置换三种代号映射，平均对应候选的分数。无明确对象有独立选项，只有一项可见时，空缺位置的选择作为无对象记分。另复用此前三份只看当前用户发言的态度头，比较给定正确态度与模型自己判定态度后，同时选对行为和对象的情况。只在离线统计中模拟放行，未调用记忆写入。

## 实测

| 条件 | 原始发言对象正确 /14 | 改写选择旧项 /5 | 改写选择新项 /5 | 改写询问旧项 /5 | 两项未定且正确弃权 /5 | 模拟正确／错误放行（全部） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 始终取最近项 | 14 | 0 | 5 | 0 | 0 | 10 / 10 |
| 完整对话与候选名称 | 11 | 1 | 5 | 0 | 1 | 11 / 8 |
| 完整对话加候选推荐原话 | 5 | 5 | 3 | 4 | 0 | 8 / 12 |

增加原始推荐语句后，选旧项由 1/5 提高到 5/5，问旧项由 0/5 提高到 4/5。与此同时，原始 5 条选择的对象全部选错，5 条两项未定全部猜了对象。两种模型条件的 34 条里，代号置换时首选结论都曾变化。该结果表明，提供检索片段改变了模型的选项偏好；现在无法把改善归因于稳定的跨轮定位。

封闭三分类态度头把 5 条「两个我都还没决定」全部判成选择。给定正确态度后，完整对话条件总错误放行由 8 降到 4，附加推荐原话的条件由 12 降到 7。剩余错误是选择动作绑错对象。需要单独监督「未决定」及证据缺失，并单独评估选中的是哪条旧建议。该批改写共用五段上下文和固定句式，数字不反映真实场景的发生率。 [逐条结果](/D:/SPORA/runs/research/spora-natural-candidate-binding-v1/result.json)

实机约 183 秒，CUDA 峰值约 2.94 GiB。原个体、权重、语料和动作读出头摘要核对一致，45 项相关回归通过。继续使用显式确认。下一轮补进真实跨主题回指作为独立定位材料。我检查过 CrossWOZ 开发对话 `9168`，末轮询问的是更早的饭馆，期间已出现景点与酒店，可用来区分按对象追踪和默认取最近。 [CrossWOZ 固定来源](https://github.com/thu-coai/CrossWOZ/tree/df82c9fdff91b9b130f2d6b89110d3870ba6260e)

```powershell
.\.venv\Scripts\python.exe -u -m scripts.audit_spora_natural_candidate_binding `
  runs/spora-composition-late-gates-20-23-24-v1/candidate.pt `
  runs/research/durecdial-natural-candidate-attribution-v1.json `
  runs/research/spora-natural-confirmation-acts-v1 runs/research/spora-natural-candidate-binding-new `
  runs/spora-gelu24-recurrent-layer19-v2 runs/spora-gelu24-recurrent-layer22-v1
```
