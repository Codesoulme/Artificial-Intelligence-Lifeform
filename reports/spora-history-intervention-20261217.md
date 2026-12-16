# 旧记录对当前读出的影响

2026-12-17，队列第 3 项。**真实 SPORA 读者的 CPU 对照完成，冻结语言骨干的自由生成尚未完成。** 未训练、未改默认聊天、没有向模型写入正式经历。

## 问题与对照

[历史地址检查](spora-history-layer-address-20261217.md)解决了选错向量的问题；[跨进程校准](spora-structural-cross-process-alignment-20261214.md)用了有限词渲染，[实体与时间实验](spora-entity-time-evidence-fidelity-20261214.md)给了文字证据。它们都不能证明语言层只凭内部读入就能使用过去的事实。

参考 [ConMem](https://arxiv.org/abs/2610.33432) 的反事实比较和 [The Query Knows What to Forget](https://arxiv.org/abs/2608.13668) 对读出干扰的分析。本实验不移植擦除算法，不假定论文的模型与这里的读写方式等价。

脚本固定两组有限实体。依次写入甲的旧饮品、乙的饮品、甲的新饮品。分别问甲以前和现在喜欢喝什么。每题四个独立分支：基准、只交换甲的旧值（豆浆与酸奶）、只改乙的值（果汁改可乐）、完全关闭记忆。新值始终固定。检查 3 次写入决定、事件时间、神经读值和两处实际矩阵与地址。题目是合成机制探针，不是开放域留出集。

## 固定输入实测

核验集成检查点 v2 的 SHA-256 和绑定的基底文件，加载其个体及原生读者。使用替代语言层，初始输入为零，每层加 0.1；第 17 层可接收到第 5 层的影响。当前地址使用准确的正交基向量，历史使用事件绑定向量。未用真实语言隐状态或学习到的实体选择器。12 个有记忆分支均读对索引，4 个关闭分支均未调用读者。

下表是与同题基准相比的向量差 L2 范数，范围覆盖两人和两处读点。读向量按实际矩阵与归一化地址重算；残差取真实读者输出减去输入，包含半精度舍入。

| 查询 | 唯一改动 | 读向量差 | 注入残差之差 |
|---|---|---:|---:|
| 过去 | 本人旧值 | 13.16 至 14.01 | 19.71 至 32.02 |
| 过去 | 他人值 | 0.0117 至 0.136 | 0.0472 至 0.286 |
| 现在 | 本人旧值 | 1.193 至 1.271 | 1.797 至 2.903 |
| 现在 | 他人值 | 小于 0.000001 | 0 |

### 为什么当前值没改，信号却变了

在 [TemporalSite.write_temporal](../spora/temporal.py) 的当前分支，单位地址上的直接写入是 `r' = (1-η)r + ηv`。两处的 `η = sigmoid(log_lr)` 分别是 0.900522 和 0.900302。两次写同一人，夹在中间的另一人使用正交地址；只换第一次的目标时，最终读向量差应为 `η(1-η)(v替换 - v原始)`。两人各两处的逐分量检验通过（绝对容差 5e-6，相对容差 1e-5）。旧目标系数约 0.09，不是答错概率，也不代表需要删除历史。历史页另走递归最小二乘更新，不适用该公式。

这说明即使没有地址选择误差，当前矩阵仍会保留旧值的部分影响。尚不知道这是否损害回答，不据此更改写入率。无关替换在历史读出也产生小幅变化，不能宣称数值完全隔离。

## 验证与接续

CPU 回归 29 项通过。首次整模加载在主机内存分配处失败，无生成结果。增加资源检查后，依赖加载完时可用提交额度 4340 MiB，未到 4584 MiB，提前退出；物理内存和系统盘各至少 2 GiB，显存需至少 3816 MiB，张量分配上限 3560 MiB。不要绕过检查或关闭其他程序。

```powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
$env:TMP=$env:TEMP="$PWD/runs/research"
$env:OMP_NUM_THREADS="2"
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_spora_history_intervention tests.test_runtime_memory_read_selection tests.test_integrated_open_base tests.test_deepseek_memory_page_selection
.venv/Scripts/python.exe -B -X utf8 -m scripts.probe_spora_history_intervention runs/research/history-intervention-20261217-a.json
.venv/Scripts/python.exe -B -X utf8 -m scripts.probe_spora_history_intervention runs/research/history-intervention-20261217-b.json --reverse
```

最后两条仅在资源允许时串行运行。使用固定 DeepSeek-R1-Distill-Qwen-1.5B、集成 v2、选择器 v3，真实层 5、17（从零计数）。原聊天模板只有用户问题，保留开放思考起始标记，不传证据文本、答案词、输出适配分数或额外生成处理器。每次贪心最多 96 词元。仅在本地保存原始序列。

对齐两次的权重摘要、层、预算及全部规范顺序的 rows，分别核对峰值。比较首步全词表总变差距离、完整序列是否相同和最终答案类别；思考段不计分，未结束单列截断，多义或未匹配的自由措辞单列未决。过去问要求基准和相关替换两侧均正确且答案切换；当前问两侧均须答对相同的新值。无关改动也须双侧正确，不能将两次相同错误记为通过。无记忆分支单列。若无法验证生成，保留断点，不改题、不调提示、不启动新训练。
