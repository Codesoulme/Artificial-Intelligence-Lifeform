# 两步远距取码的对应关系诊断

2026-11-28。上轮三种循环布局能直接读远距编号，但在把小组、文件夹和封签码连起来时都读到另一项。RULER 和 RECON 将多跳证据与直接取值分开，Least-to-Most Prompting 用模型自己的中间回答完成下一步。这里逐步验证两条关系，再比较同一个模型直接回答和接续自己读出的中间对象。 [上轮取码实验](spora-layer24-recent-20261128.md) · [RULER](https://arxiv.org/abs/2404.06654) · [RECON](https://arxiv.org/abs/2607.16716) · [Least-to-Most Prompting](https://arxiv.org/abs/2205.10625)

## 设置

- 原有文件夹主题用新表述重写，增加物料盒主题。每个主题分别保留原配对、交换小组与物品的配对、交换物品与编号的配对。只改第一或第二步时，正确路径都必须跟着改变。同一主题的实体名、数字集合和最终问题保持一致。
- 分别将两条证据放在无关对话后、放在无关对话前，以及在前面的证据倒序。三种排列都用同一段无关对话。文件夹提示均为 537 词元，物料盒提示均为 534 词元。共 18 个用例，每组的三个关系版本均须通过才计作完整对照。
- 第 22 层版本直接取码，另分别询问小组使用的物品和给定正确物品时的编号。分步方案从第一次回答中提取唯一出现的候选物品名，以该名称发出第二问。若第一问未给出唯一已登记名称，分步方案停止。候选名称来自题内记录，期间不提供正确编号。分步控制在评测脚本中执行。第 22、24 层版只做相同直接取码对照，两种布局共享同一个父检查点。

## 分步结果

| 18 个相同用例 | 正确 |
| --- | ---: |
| 第 22 层版直接完成两步 | 16/18 |
| 第 22、24 层版直接完成两步 | 17/18 |
| 第 22 层版单独回答使用哪个物品 | 9/18 |
| 已给正确物品，第 22 层版找到编号 | 18/18 |
| 第 22 层版使用自己给出的物品再查编号 | 9/18 |

单独问物品时，六次给出另一件物品，三次直接报了编号。两个单步都能做对但直接生成失败的用例为零。直接答对的两种布局，都在接近末问的物料盒交换配对题中使用了另一件物料盒的编号。第 22 层版在远处倒序的另一个物料盒用例也失分。三个干预版本均答对的场景，第 22 层为 4/6，第 22、24 层为 5/6。两次提问直接相接的分步形式在本组明显更弱。

两个布局均直接答对全部九条新表述文件夹用例，与上轮另一种表述的全部失败差异很大。因此另做受控措辞交换。两组共 78 次实际生成，约 218 秒，CUDA 张量峰值约 3.42 GiB，权重和重建个体摘要一致。25 项注意力、查阅和生成评分回归通过。 [逐项结果](/D:/SPORA/runs/research/spora-two-hop-binding-v2/result.json)

## 措辞交换

复用旧题的两组编号、同一组转题和相同第 22 层权重。独立交叉替换两句原始登记以及最后问法。首批八种组合维持旧题的助手回复。再把三句和两个助手回复一起换成新题写法，作为对照。每个组合都使用两组相互交换的编号。测试改变措辞，不能将其解释为固定每处词元位置的对照。语义一致、表达不同的做法来自 Contrast Sets，字段描述的参考来自 Schema-Guided Dialogue。 [Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117/) · [Schema-Guided Dialogue](https://arxiv.org/abs/1909.05855)

| 改动 | 两个相互交换的编号都随前文答对 |
| --- | ---: |
| 旧登记、旧问法 | 0/2 |
| 只改末问 | 0/2 |
| 只改第一句登记 | 0/2 |
| 只改第二句登记 | 0/2 |
| 第一或第二句登记之一，加改末问 | 各 1/2 |
| 两句登记都改写，末问沿用旧题 | 2/2 |
| 两句登记和末问都改写 | 2/2 |

第二句的新表达把「青袋册是 429713」明确为「青袋册的封签码为 429713」。第一句也把两组和文件夹的关系放在一条明确登记里。只改任何一处都无法修复本组。两个登记一起改写可以保留原问法并让两个编号都正确切换，说明瓶颈与两条关系在自然语言中的绑定方式有关。提示为 530–540 词元，该控制仍同时改变了措辞和部分位置。18 次生成约 137 秒，CUDA 张量峰值约 3.42 GiB。基础个体和来源摘要前后相同。 [措辞交换逐项结果](/D:/SPORA/runs/research/spora-two-hop-wording-v1/result.json)

下一轮把不同表达映射到同一种关系表示，再用孢子已有内部读出验证两次连续查询。独立留出旧、新表达以及没见过的实体。第一次要选对物品，第二次应随物品对应的张量值变化。当前证据仍来自两个主题和约五百词元，提示改写的局部收益仍需在开放多轮对话中验证。

## 复现

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_two_hop_binding runs/spora-composition-late-gates-20-23-24-v1/candidate.pt runs/spora-gelu24-recurrent-layer22-v1 runs/research/spora-third-recurrent-schedule-v1/direct/layer-24 runs/research/spora-two-hop-binding-new

.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_two_hop_wording runs/spora-composition-late-gates-20-23-24-v1/candidate.pt runs/spora-gelu24-recurrent-layer22-v1 runs/research/spora-layer24-recent-v1/long-cases.json runs/research/spora-two-hop-binding-v2/cases.json runs/research/spora-two-hop-wording-new
~~~

