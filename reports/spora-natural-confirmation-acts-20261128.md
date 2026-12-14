# 用原始中文推荐对话检验选择、拒绝和询问

上一轮对改写过的末句，三个训练种子都没认出正确的排除目标。本轮先拿掉候选定位问题，只看冻结的两层孢子版能否从未经改写的用户发言判出选择、拒绝或询问。Hy-MultiTurn 将对象定位与条件不足时的行动抑制单独计分，便于分别定位语言理解和指向绑定的问题。 [上轮局部读出](spora-confirmation-evidence-20261128.md) · [Hy-MultiTurn](https://arxiv.org/abs/2607.29196)

## 来源与标注

核查原始数据后，CrossWOZ 的 `Select` 表示跨领域关联，例如找某景点周边的酒店，不能用作明确接受某个候选的标签。RiSAWOZ 有逐轮 `Request`、`Inform` 等标签，官方训练和开发文件也没有独立的用户推荐接受／拒绝类。DuRecDial 2.0 的中文推荐对话包含明确的原始选择、拒绝和追问，使用固定压缩包、只读中文分区。对话由众包人员扮演推荐双方，数据声明 CC BY-NC-SA 4.0。 [CrossWOZ](https://aclanthology.org/2020.tacl-1.19/) · [RiSAWOZ](https://aclanthology.org/2020.emnlp-main.67/) · [DuRecDial 2.0](https://aclanthology.org/2021.emnlp-main.356/) · [固定数据来源](https://github.com/liuzeming01/DuRecDial/tree/1309cc072afd0b832e899e49c62906e700ff6acf)

按候选上下文逐段审阅，在官方训练侧各选 11 条选择／拒绝／询问，开发侧各 12 条，共 69 个对话，每段仅取一条目标发言。标签由本轮根据可见原话标注，抽样搜索使用动作关键词。保留原话内容，只去掉分词空格和行首任务段标记。交叉检查发现两处跨分区逐字重合的目标发言，拟合前换成不同表述的原始对话。排除了去空白、去标点的完全重合，近似句式仍可能相似。源数据没有逐句的明确说话人字段，选中片段按局部上下文审阅角色，未把通用奇偶规则当作标签。

固定同一模型和三个随机种子，比较只看用户此句、加前三次发言。两个条件均取最后位置的同维表示并拟合三分类线性头。另给只凭原句常见短语的词面基线，优先识别拒绝词，其次匹配选择词，其余归为询问。该对照只测封闭三类用户态度；表达打算试听或观看可作为选择意向，无法据此推断用户同意长期写入。

## 实测

| 输入 | 留出正确 /36 | 询问误判为选择 /12 |
| --- | --- | --- |
| 只看当前用户发言，三种子 | 36 / 36 / 36 | 0 / 0 / 0 |
| 加前三次发言，三种子 | 35 / 34 / 34 | 1 / 2 / 2 |
| 关键词基线 | 36 | 0 |

错在两条询问歌曲好不好听的原句。加入历史后，两者都曾被判成已经选择，尽管末句只是在问。抽样曾用动作关键词，同时该小组的全部样本可由词面基线判对。这一结果只验证显式态度在当前用户句中容易读出，不能证明模型学到了更一般的确认或跨轮指向。后续应主动选含否定词的提问、不含典型否定词的拒绝和先拒绝旧项再接受新项的原话，按整段对话进行分组。 [逐条结果](/D:/SPORA/runs/research/spora-natural-confirmation-acts-v1/result.json)

本机约 135 秒，CUDA 峰值约 2.92 GiB。六份读出头经重载后复现输出，原个体和源权重摘要一致，45 项相关回归通过。研究只拟合读出头，冻结语言骨干。正式记忆入口继续要求显式确认。

## 后续候选定位材料

另从开发侧审阅了 5 段真实的连续推荐，记录 14 次用户行为及其所指推荐的出现位置。四段含对早先候选的明确拒绝，一段转向另一位演员；随后用户对新建议有真实的询问或选择。复用本轮部分对话，因此该队列用于定位错误和配对比较，后续训练、独立评测应按完整对话隔离。资料只记录索引和候选，原文按固定摘要从压缩包读取。 [本机候选定位队列](/D:/SPORA/runs/research/durecdial-natural-candidate-attribution-v1.json)

```powershell
.\.venv\Scripts\python.exe -u -m scripts.audit_spora_natural_confirmation_acts `
  runs/spora-composition-late-gates-20-23-24-v1/candidate.pt `
  runs/research/durecdial-source-20261127-v1/data.zip `
  runs/research/spora-confirmation-evidence-v1/result.json runs/research/spora-natural-confirmation-acts-new `
  runs/spora-gelu24-recurrent-layer19-v2 runs/spora-gelu24-recurrent-layer22-v1
```
