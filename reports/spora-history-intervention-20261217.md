# 旧记录对当前读出的影响

2026-12-17，队列第 3 项。**冻结 DeepSeek 正倒序 16 条观测逐行一致，但时间问答未通过。** 只换本人旧值，过去问能正确切换的有 0/2，现在问能正确保持的有 0/2。未训练、未改默认聊天、没有向模型写入正式经历。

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

## 低内存整模验证

参考[分层调度](https://arxiv.org/abs/2611.01393)并复盘[回执实验](spora-receipt-streamed-20261214.md)。本次是专用的同步读取方案，不是论文调度器的复现。既有共享加载器及默认聊天不变。

- 只把输入词表改为按行读取，少常驻 445 MiB；两次启动时主机提交余量分别为 3882、3885 MiB，仍未达到该版 4139 MiB 的要求。
- 又将末 8 层的 24 个前馈投影按需传输。首次前向申请 28 MiB 失败，当时分配器预留未分配约 160 MiB，不能确定全由碎片引起。将常驻块合并为连续存储，输出矩阵单独保留。一次退出无堆栈，原因不明。加诊断后另一次进入生成，但主机余量降到 1 GiB 以下，手动停止本次探针；这两次均不计入结果。
- [最终加载器](../scripts/history_row_loader.py)在核验完整文件后，按实际词元读取输入行。第 9 到 27 层中除第 17 层外，18 层的 54 个前馈投影（1417.5 MiB）共享一个 26.25 MiB 主机缓冲区，同步搬运并在 CUDA 上转换为 FP16。每次前向都需要再次传输，不能据此推断物理磁盘读取量。仅供单流冻结推理，模块参数表不含这些按需权重，不能作为独立模型另存。
- 28 层均参与计算，保留完整输出投影。分配器上限 1794 MiB；首轮实测准备时主机提交余量减少 581 MiB，启动另留 640 MiB，合计要求 3458 MiB（含 1024 MiB 系统余量）。显存启动要求 2050 MiB。每次骨干前向前再检查可用提交额度至少 1024 MiB、物理内存与系统盘各至少 2 GiB；非连续监控。
- [对照测试](../tests/test_history_row_loader.py)抽查词表开头、中间、末尾，逐个核实全部 54 个投影和长度 1、12 的测试输入输出，另以第 0 层核对合并后的权重。局部数值相等不证明与全常驻方案的任意生成等价。

## 双向复验与配对结果

两次独立运行的本地文件及 SHA-256：

- 正序 `history-intervention-20261217-a.json`：`040ca79aa260d8aca11edc8d014b1fccbdfd40325bee76c959c01c476854378d`。
- 倒序 `history-intervention-20261217-b.json`：`0deca16bcfde9dfd84957b9595827bd1c1f97d5b5144a4c1c4c818c1173ee6c0`。

07:30:57 至 07:44:55 一次跑完倒序。日志中的题目、分支、判定和长度与正序逆排列逐项相符。[原评分器](../scripts/score_spora_history_intervention.py)校验两份协议后，按规范顺序比较全部观测，包括生成序列、首步分布摘要、两处读入记录和距离，16/16 一致。两次分配器已用峰值均为 1717982720 字节，预留峰值均为 1742733312 字节。仅在本地保存生成序列。倒序用来检验顺序影响，不把样本量翻倍。

| 问题 | 基准 | 只换本人旧值 | 只换他人值 | 关闭记忆 |
|---|---|---|---|---|
| 小雨过去 | 截断 | 酸奶，正确 | 截断 | 截断 |
| 小雨现在 | 截断 | 截断 | 截断 | 截断 |
| 阿远过去 | 酸奶，正确 | 未决 | 酸奶，正确 | 截断 |
| 阿远现在 | 截断 | 截断 | 截断 | 未决 |

[单次边界检查](../scripts/history_boundary_audit.py)核验分词器文件、停止位置，重新解码并校验标签。它不加载模型，不验证实际权重或完整实验协议，不替代双向评分。

- 11/16 到达 96 词元时仍未生成思考结束标记，均未进入回答段。另有 2 项正常结束但不能按原规则判分。不能把截断当成说错事实，也不能将其从配对分母移除。
- 3 项正确都在第一个词元结束思考，含 EOS 的 4 词元序列完全相同。开启记忆且目标为酸奶时 3/3 如此，另 9 项均未首步结束思考。4 个目标词单独编码均为 1 词元。阿远基准和无关替换不是两道独立题；也没有把酸奶用作当前值，不能区分词偏好、时间角色和读入效果。
- 更换本人旧值后，两道过去问首步全词表总变差距离依次为 0.8286、0.8815，均在第 1 步分叉；现在问为 0.0771、0.0433，分别在第 33、51 步分叉。只改他人时，过去问为 0.0033、0.0040，完整观测序列分别与基准相同；现在问为 0.0190、0.0326，分别在第 66 步分叉和未分叉。首步分布改变不等于答对。
- 本人替换后过去问双侧正确并切换 0/2，现在问双侧正确并保持 0/2；无关替换两侧正确分别为 1/2、0/2。尚无理由修改写入率。

真实语言层首步的读向量和注入残差变化如下，范围覆盖两人、两处读点。与固定输入不同，当前问使用学习到的地址；只改他人也能测到小幅变化，不能把正交基的零干扰结论外推到整模。残差幅度不代表回答准确率。

| 查询 | 唯一改动 | 读向量差 L2 | 注入残差之差 L2 |
|---|---|---:|---:|
| 过去 | 本人旧值 | 13.157 至 14.004 | 68.433 至 110.954 |
| 过去 | 他人值 | 0.012 至 0.136 | 0.357 至 1.069 |
| 现在 | 本人旧值 | 1.162 至 1.257 | 6.219 至 9.863 |
| 现在 | 他人值 | 0.033 至 0.299 | 0.337 至 3.535 |

## 读者迁移与训练条件

[读者核验](../scripts/history_reader_audit.py)逐份检查旧训练报告、适配器和四份集成文件的固定摘要。后四份还核对内部完整性、绑定的骨干摘要及读者配置。原生历史版、输出集成 v5、结构版 v1 和回复版 v2 的 48 个读者张量名称、类型、形状和数值一致。去除 `reader/` 前缀后连同配置计算的指纹为 `4a2e8f2bb1dbea8ab1f607b94219dc1c4a43fa1708ff0ae5551d27021ef00369`。

两处读点的输出权重和门偏置与旧适配器对应值相等，输出偏置和门权重为零，符合[迁移逻辑](../spora/integrated_open_base.py)。旧查询投影不属于该复制关系。快照相等不证明中间过程未改动、输入地址相同或整模行为等价。

旧训练 400 步中，饮品主目标按词表顺序各出现 37、38、38、38、37、37、37、38 次，另有 100 次数字回放。这里只统计主目标，不含配对候选。两位人物和四个目标词均在旧训练范围内。[训练循环](../scripts/deepseek_semantic_value_pilot.py)用正确基地址、只读当前矩阵，[答案批次](../scripts/deepseek_full_answer.py)默认给出[思考结束前缀](../scripts/deepseek_addressed_read.py)，前缀不计损失。这一阶段没有直接训练自主结束思考或按历史地址作答。条件差异是待测解释，不能据此认定截断原因。

## 分阶段资源检查

[Windows 预检](../scripts/history_preflight.py)复用仓库的两个计数器。按微软定义，[可提交余量](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/ns-sysinfoapi-memorystatusex)是当前进程还能申请的上限，不一定等于全系统余量；[进程提交量](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters)不是实际写入分页文件的字节数。相邻测点的差值还受其他程序及系统影响。

07:30 首次预检只有 4617 MiB 可提交，未导入 torch。独立进程再次测量（本地日志 `history-preflight-20261217-073057788.out`），单位 MiB：

| 阶段 | 可用物理内存 | 可提交余量 | 进程提交量 |
|---|---:|---:|---:|
| Python | 5944 | 4820 | 11 |
| torch 2.5.1+cu121 | 5579 | 4229 | 465 |
| transformers 4.57.6 顶层 | 5526 | 4274 | 487 |
| 探针及递延依赖 | 5390 | 4079 | 565 |
| 设置线程与查询 CUDA | 5304 | 3907 | 723 |

这次进程提交量增加 712 MiB，最大增量在导入 torch 的区间（454 MiB）。不能反推 06:58 的失败原因。系统盘余量 2533 MiB，初始化后显存空闲 5199 MiB。原探针加载前可提交 3910 MiB，进入第 1 项生成时 1783 MiB。启动线 4700 MiB 只决定能否开始导入；加载前仍须 3458 MiB、显存 2050 MiB，前向保留 1024 MiB，物理内存及系统盘各保留 2048 MiB。

## 验证与接续

隔离 CPU 环境（torch 2.5.1+cpu）61 项回归通过，含 9 项预检测试，耗时 47.749 秒。日志为 `history-regression-20261217-074558247.err`，配对结果为 `history-score-20261217-074520128.out`，均留在本地 `runs/research`。评分核对本地骨干、分词器、集成文件和选择器摘要，检查问题模板、实验条件、停止位置、判分及记录间的一致性。不重算模型输出或分布距离，不单凭文件证明生成来源。单份核验不出配对分数。

倒序 06:51 完成 2 项，第三项生成期间可提交余量降至 896 MiB；06:58 再试，在加载权重前仅剩 635 MiB，均保护退出。两次不拼接、不计分。第二次检查在导入及 CUDA 初始化之后，没有逐阶段读数，不能归因于特定依赖或磁盘。成功运行时，16 个生成起点中最低可提交余量为 1637 MiB，非全程最低值。保护门槛未变。

```powershell
$env:PYTHONPATH="$PWD/runs/research/history-cpu-deps;$PWD/runs/open-base-deps"
$env:TMP=$env:TEMP="$PWD/runs/research"
$env:OMP_NUM_THREADS="2"
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_history_boundary_audit tests.test_history_reader_audit
.venv/Scripts/python.exe -B -X utf8 -m scripts.history_reader_audit
.venv/Scripts/python.exe -B -X utf8 -m scripts.score_spora_history_intervention --audit-forward runs/research/history-intervention-20261217-a.json
.venv/Scripts/python.exe -B -X utf8 -m scripts.history_boundary_audit runs/research/history-intervention-20261217-a.json
# 本地权重回归使用 CPU。下方倒序另行检查资源，恢复 CUDA 环境后才运行。
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_history_row_loader tests.test_score_spora_history_intervention tests.test_spora_history_intervention tests.test_runtime_memory_read_selection tests.test_integrated_open_base tests.test_deepseek_memory_page_selection tests.test_spora_receipt_streamed
$env:PYTHONPATH="$PWD/runs/open-base-deps"
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_history_preflight
# 不带参数仅诊断，不加载模型。复现时指定未占用的新路径，不覆盖已归档的 b 文件。
# .venv/Scripts/python.exe -B -X utf8 -u -m scripts.history_preflight --reverse-output runs/research/history-intervention-replica.json
# 对本次实际归档的两份文件评分，无需再运行生成。
$env:PYTHONPATH="$PWD/runs/research/history-cpu-deps;$PWD/runs/open-base-deps"
.venv/Scripts/python.exe -B -X utf8 -m scripts.score_spora_history_intervention runs/research/history-intervention-20261217-a.json runs/research/history-intervention-20261217-b.json
```

正序复现使用 `-m scripts.probe_spora_history_intervention` 加新路径，不传 `--reverse`。使用固定 DeepSeek-R1-Distill-Qwen-1.5B、集成 v2、选择器 v3，真实层 5、17（从零计数）。原聊天模板只有用户问题，保留开放思考起始标记，不传证据文本、答案词、输出适配分数或额外生成处理器。每次贪心最多 96 词元。

对齐两次的权重摘要、层、预算及全部规范顺序的 rows，分别核对峰值。比较首步全词表总变差距离、完整序列是否相同和最终答案类别；思考段不计分，未结束单列截断，多义或未匹配的自由措辞单列未决。过去问要求基准和相关替换两侧均正确且答案切换；当前问两侧均须答对相同的新值。无关改动也须双侧正确，不能将两次相同错误记为通过。无记忆分支单列。若无法验证生成，保留断点，不改题、不调提示、不启动新训练。

## 下一假设，尚未启动

参考 [Legible Failures](https://arxiv.org/abs/2609.11216) 区分可读出与实际使用，参考 [Kerf](https://arxiv.org/abs/2612.19764) 的同题配对比较。前者研究上下文绑定，后者研究提前停止，都不能直接证明本模型的失败原因。保留自然结束，不插入停止符。

先用新合成情境将两个等长目标词分别放入过去、现在：每个人固定第三个干扰值，分别只换旧值或只换新值，同题检查正确切换和无关时间保持。两个人交叉轮换，分别报告首步边界、预算内进入回答、正常结束和双侧答对。若效应只随某个词而变，不算时间能力。新人物组合留作一次独立复核。预算效应另设配对，必须核对原预算内前缀一致，不回填本轮分数。不再用强制前缀的[候选概率](spora-hybrid-revision-likelihood-20261127.md)代替自然回答。
