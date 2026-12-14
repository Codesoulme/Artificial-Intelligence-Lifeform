# 自然对话中同名询问与明确选择的对照

原始背景训练减少了部分误报，也漏掉了更多动作。只用感谢、告别和评价测误报，不能确定模型是否会把实际询问当作选择。Contrast Sets 在成对样本里集中改变决定标签的证据。MAC-SLU 的中文多意图任务提示，一个回合可能同时有选择与询问。本轮收集十六组原始回合，每组两轮提到同一候选，一轮做了选择并追问信息，另一轮只询问信息或表达偏好。 [背景训练](/D:/SPORA/reports/spora-action-boundary-training-20261128.md) · [Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117/) · [MAC-SLU](https://www.isca-archive.org/interspeech_2026/peng26d_interspeech.html)

所有回合来自 CrossWOZ 官方测试集，分属 32 段不同对话。逐条核对候选名称出现在当前回合及紧邻的系统回合，且询问部分确实存在。选择证据以原句中完整的行动短语标注。数据按同名配对筛选，保留原话，场景集中在旅游任务并偏向明确且直述的选择。角色和原始标签只用于找样本及验证来源，模型输入仅为用户原话。没有使用这 32 条决定阈值。 [CrossWOZ 论文](https://aclanthology.org/2020.tacl-1.19/) · [语料固定修订](https://github.com/thu-coai/CrossWOZ/tree/df82c9fdff91b9b130f2d6b89110d3870ba6260e)

在同一两层循环注意力骨干上重放三组已保存的动作读出，分别沿用上轮校准的区间阈值和整句空项阈值。模拟写入要求模型判为选择、证据片段包含候选全名，且与人工标注的选择短语交并比至少一半才记为正确。标注候选用于检查绑定，实验没有评估开放对象定位。询问回合另统计缺少全名的误判，因为现有规则拦下以后，换成指代绑定仍有风险。整组通过要求明确选择回合只有一次正确绑定，且询问回合没有任何选择判断。所有写入仅计数，真实个体未参与写入。

## 实机结果

| 保存权重 | 整句空项判断 | 正确绑定 /16 | 询问被判成选择 /16 | 错误放行次数 | 两轮均通过 /16 |
| --- | --- | ---: | ---: | ---: | ---: |
| 旧权重 | 关闭 | 9 | 2 | 1 | 8 |
| 旧权重 | 启用 | 6 | 0 | 0 | 6 |
| 加原始背景句 | 关闭 | 10 | 1 | 1 | 9 |
| 加原始背景句 | 启用 | 8 | 0 | 0 | 8 |
| 加原始背景句和边界排序 | 关闭 | 9 | 5 | 2 | 6 |
| 加原始背景句和边界排序 | 启用 | 8 | 2 | 1 | 7 |

加原始背景句并启用整句判断，在这批独立对话里比旧权重多通过两组，但仍漏掉一半的明确选择。关闭整句判断只挽回两条，会把一条查询故宫周边酒店的请求误放为选择。「如家商旅酒店(北京牡丹园地铁站店)」等候选的选择片段多次止于品牌名。另有一条「乐多港奇幻乐园我去过了，那就选朝阳剧场杂技吧」将既往经历当成了当前选择。正确选择区间最长 17 个词元，全部在读出的 24 词元上限内。继续放宽区间长度或压低整句阈值无法直接弥补这些错误。

本轮约 120 秒，核对了骨干、读出权重、测试语料和个体状态摘要。用完美预测、全漏预测和一条故意加入的误写核对了计分。正式入口继续要求显式确认。下轮应分别预测动作证据和对象范围，再对两者是否指向同一件事打分。训练加入同品牌不同门店，以及「去过」「想去」「就去」的成对句，另留一组新对话评估跨分句误绑定。 [逐条结果](/D:/SPORA/runs/research/spora-natural-choice-pairs-v1/result.json)

## 复现

```powershell
.\.venv\Scripts\python.exe -u -m scripts.audit_spora_natural_choice_pairs `
  runs/spora-composition-late-gates-20-23-24-v1/candidate.pt `
  runs/research/crosswoz-df82c9f/test.json.zip `
  runs/research/spora-action-segment-scorer-v1 `
  runs/research/spora-action-boundary-training-v1 `
  runs/research/spora-natural-choice-pairs-new `
  runs/spora-gelu24-recurrent-layer19-v2 `
  runs/spora-gelu24-recurrent-layer22-v1
```
