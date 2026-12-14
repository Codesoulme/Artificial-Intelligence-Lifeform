# 第 24 层答案开头的精确读取与历史保留

2026-11-28。第 22、24 层循环版在三条已定位的错误中，只恢复答案开头的四次精确注意力查询即可改回正确评分。本轮先重放全部餐馆、酒店及景点排列，再限制第 24 层额外保存的精确键值，观察哪部分历史足以保住更正后的值和另一字段。[上轮定位](spora-layer24-decode-phases-20261128.md) · [数据与结构对照](spora-layers22-24-local-20261128.md)

## 完整历史上的开头窗口

冻结原个体、父检查点和两个循环层权重。从题目之后的第一个已生成词元开始，接下来四次查询使用第 24 层的精确注意力。其他位置仍使用循环输出。每次都实际生成至结束，使用同一套评分规则。

| 数据 | 只换第 22 层 | 循环第 22、24 层 | 双循环加开头精确窗口 |
| --- | ---: | ---: | ---: |
| 餐馆，8 个场景的 32 种安排 | 27/32 | 28/32 | 28/32 |
| 酒店和景点，4 个场景的 24 种安排 | 24/24 | 21/24 | 24/24 |
| 全部安排通过的场景 | 9/12 | 8/12 | 10/12 |

相对纯双循环，精确窗口修复三条评分错误，各自保住了电话号码。餐馆组的全部通过标记逐题一致，其中 29/32 条逐词元相同。窗口复验包含用来定位窗口的旧失败样本，结论限于这 12 个场景及其重复排列。全部实验约 351 秒，CUDA 活跃张量峰值约 3.52 GiB。[逐题餐馆复验](D:/SPORA/runs/research/spora-layer24-opening-window-v1/restaurant.json) · [逐题酒店与景点复验](D:/SPORA/runs/research/spora-layer24-opening-window-v1/hotel_attraction.json)

## 限制第 24 层的精确历史

小组包含三条旧失败、同场景的两条近距正确对照，以及交换新旧评分的三条反事实。限制历史时均使用相同的四次精确查询。已知证据条件额外保留两个标注句及左右各两个词元，位置来自题目构造，只用于诊断。

| 第 24 层精确历史 | 旧失败场景 | 近距对照 | 交换评分后 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 全部历史 | 3/3 | 2/2 | 3/3 | 8/8 |
| 提示末尾 128 个词元 | 2/3 | 2/2 | 3/3 | 7/8 |
| 末尾 128 个词元加两个证据句 | 1/3 | 2/2 | 3/3 | 6/8 |

两套限制历史的条件都保住了每条电话。额外保留证据句后，酒店的两条排列都生成了错误的 4.9 分。单保留末尾时，其中一条答对。精确键值上限分别为 132 和 183 个位置，含四次恢复查询各自写入的位置。这里测量的是第 24 层试验分支的保留量，整模型速度和显存收益仍待独立测量。[汇总及冻结摘要](D:/SPORA/runs/research/spora-layer24-opening-window-v1/result.json)

## 相邻层选词与均匀取样

HySparse 用完整注意力层为相邻稀疏层提供选择结果和键值。HySparse2 将固定保留的近期窗口与逐词元选择合并。两项工作依赖共同训练的结构。孢子试验先只借相邻层的位置信号，仍在第 24 层用自己的键值，以便和完整精确窗口做同权重对照。[HySparse](https://arxiv.org/abs/2602.03560) · [HySparse2](https://arxiv.org/abs/2609.26368)

GateSight 使用循环层写入和衰减信号估计未来价值，适合有更新门且面向未来未知查询的场景。OVAL 区分「省去读取」与「释放被跳过的键值」，本轮因此单独记录第 24 层实际保留的张量字节。[GateSight](https://arxiv.org/abs/2610.14754) · [OVAL](https://arxiv.org/abs/2610.06686)

固定最近 128 个位置及额外 48 个较早位置。用第 23 层在提示末尾 12 次查询的真实注意力概率选取较早位置，与等量均匀取样对照。采用贪心生成，逐题检查两个字段、旧值和正常结束。同时记录选中位置覆盖了多少标注证据。选择过程只访问当前输入和模型的注意力状态。

| 旧位置选择方式 | 旧失败场景 | 全组完整通过 | 纳入的标注旧位置 |
| --- | ---: | ---: | ---: |
| 均匀取样 | 3/3 | 8/8 | 14/244 |
| 第 23 层注意力 | 3/3 | 8/8 | 38/244 |

两组八条回答逐词元相同。各自最多保留 180 个精确位置，含最多四个生成位置。试验约 169 秒，CUDA 活跃张量峰值约 3.52 GiB，38 项既有回归通过。均匀取样也达到满分，当前只证明这批短答案能用少量历史生成。证据覆盖统计重复计入同场景排列与反事实，未观察到第 23 层选择带来的回答收益。[配对输出与摘要](D:/SPORA/runs/research/spora-layer24-neighbor-keys-v1/result.json)

《Monte Carlo Estimation for KV Cache Eviction》将生成时的查询和读完输入时的查询分开，也报告了额外试生成的耗时。《The Gating Mechanism of KV Cache Eviction》指出移除位置会重新分配 softmax 的注意力，并把稳定的精确输出作为压缩目标。当前小组里，额外加入有用位置仍可能改变生成。继续用同一份权重和严格等量的两组选择，先到新的中文场景上测实际生成和另一个字段，再决定是否值得用生成查询训练选择器。[生成查询与删除代价](https://arxiv.org/abs/2610.07643) · [精确输出与注意力归一化](https://arxiv.org/abs/2611.07605)

## 新场景上的对照

从 CrossWOZ 官方测试分区取六段真实中文对话，餐馆、酒店和景点各两段。排除官方训练和验证编号、两组既有位置对照及最早的八条更正诊断。六段中有一段同时更正评分和人均消费，其余各更正一个字段并保留另一个字段。分别测试两条证据都近、更新放远、两条证据都远且顺序互换。同一场景的三种安排提示等长，为 556 至 839 词元。更正和插入的离题对话沿用既有构造方式。

| 结构或保留方式 | 两个字段均正确且正常结束 | 复述作废值 | 另一个字段正确 | 三种安排全过 |
| --- | ---: | ---: | ---: | ---: |
| 只换第 22 层 | 14/18 | 1 | 15/18 | 4/6 |
| 纯循环第 22、24 层 | 11/18 | 3 | 14/18 | 2/6 |
| 开头四次精确查询，全部历史 | 13/18 | 1 | 14/18 | 3/6 |
| 开头四次精确查询，近期及均匀取样 | 13/18 | 1 | 14/18 | 3/6 |
| 开头四次精确查询，近期及第 23 层选词 | 13/18 | 1 | 14/18 | 3/6 |

三组精确窗口的逐题通过标记一致。第 23 层选词与全部历史的回答 18/18 条逐词元相同，均匀取样为 17/18。等量保留 180 个位置时，第 23 层选词覆盖 76/464 个标注旧位置，均匀取样覆盖 43/464 个。两批对照都观察到证据覆盖增加，但没有对应的回答增益。本轮 90 次生成约 347 秒，CUDA 活跃张量峰值约 3.50 GiB，原权重与个体摘要一致。[留出场景及提示长度](D:/SPORA/runs/research/spora-layer24-history-holdout-v1/cases.json) · [逐项对照汇总](D:/SPORA/runs/research/spora-layer24-history-holdout-v1/result.json)

纯循环版在两条酒店排列上从第二个输出词元分岔并复述旧评分，三组精确窗口都修正了这两条。一道新的酒店题在首词元就分岔，只保留第 22 层会生成「评分3.9分，电话010-51086688。」，双循环及三组精确窗口均生成「3.9/762」。现行窗口从首词元已经生成后才开始，因此这里优先测预测首词元的助手起始位置。其余布局共享的主要问题是一个双更正场景复述旧评分，以及一个景点的地址缩写。

第 22 层作为下一轮保留的对照。第 24 层先在等长输入上把助手起始位置、后续四次查询及两者组合分开，用同一生成前缀核对首处词元分差，并检查电话是否完整保留。GenDistill 的评估将词元指标和实际生成分开，本地判定继续以能够生成两个有效字段为准。场景只有六段，当前结果为定位生成问题提供证据。[GenDistill](https://arxiv.org/abs/2603.26556)

## 复现

在项目根目录运行，使用新的输出目录。

```powershell
.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_layer24_opening_window runs/spora-composition-late-gates-20-23-24-v1/candidate.pt runs/spora-gelu24-recurrent-layer22-v1 runs/research/spora-third-recurrent-schedule-v1/direct/layer-24 runs/research/spora-field-evidence-distance-v1 runs/research/spora-field-evidence-cross-domain-v1 runs/research/spora-layer24-decode-phases-v1 runs/research/spora-layer24-opening-window-new

.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_layer24_neighbor_keys runs/spora-composition-late-gates-20-23-24-v1/candidate.pt runs/spora-gelu24-recurrent-layer22-v1 runs/research/spora-third-recurrent-schedule-v1/direct/layer-24 runs/research/spora-field-evidence-cross-domain-v1 runs/research/spora-layer24-decode-phases-v1 runs/research/spora-layer24-opening-window-v1 runs/research/spora-layer24-neighbor-keys-new

.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_layer24_history_holdout runs/spora-composition-late-gates-20-23-24-v1/candidate.pt runs/spora-gelu24-recurrent-layer22-v1 runs/research/spora-third-recurrent-schedule-v1/direct/layer-24 runs/research/crosswoz-df82c9f/test.json.zip runs/research/crosswoz-df82c9f/train.json.zip runs/research/crosswoz-df82c9f/val.json.zip runs/research/spora-layer24-neighbor-keys-v1/result.json runs/research/spora-layer24-history-holdout-new --previous-cases runs/research/spora-field-evidence-distance-v1/cases.json runs/research/spora-field-evidence-cross-domain-v1/cases.json
```
