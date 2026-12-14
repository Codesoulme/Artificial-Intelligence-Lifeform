# 第 24 层首词元修复与有界历史

2026-11-28。上一轮在酒店的远距更正题上漏掉电话，首个输出词元从「评分」变成「3」。原有四次精确查询从已经输入第一个输出词元的位置开始。新实验改变提示末行的第 24 层注意力输出，并把这一步与后四次查询分开。模型、档案、提示、贪心生成和评分规则固定。[上一轮留出对照](spora-layer24-opening-window-20261128.md)

## 起始位置的作用

沿用上一轮的六段中文对话、每段三种等长位置排列。对仍有退化的酒店题逐词重放第 22 层、两个循环层及旧窗口三组输出。再用同一个空回复前缀测第一个词元的词表分数。按 KVDiagnosis 的逐例对照方法，分开记录修复、退化和原来已通过的题。结构晋级依据实际生成的两个字段与正常结束，分差只用于定位。[KVDiagnosis](https://arxiv.org/abs/2608.09412) · [GenDistill](https://arxiv.org/abs/2603.26556)

| 第 24 层配置 | 两个字段正确且正常结束 | 复述作废值 | 第二字段正确 | 三种排列全过 |
| --- | ---: | ---: | ---: | ---: |
| 保留原注意力，只循环第 22 层 | 14/18 | 1 | 15/18 | 4/6 |
| 全程循环，第 22、24 层 | 11/18 | 3 | 14/18 | 2/6 |
| 从已经生成首词元开始，恢复四次精确查询 | 13/18 | 1 | 14/18 | 3/6 |
| 只恢复预测首词元的提示末位置 | 12/18 | 3 | 15/18 | 3/6 |
| 恢复提示末位置及后四次查询 | 14/18 | 1 | 15/18 | 4/6 |

酒店远距题的纯循环输出为「3.9/762」。恢复提示末位置后输出「评分3.9/5，电话010-51086688。」。再加后四次精确查询后输出「评分3.9分，电话010-51086688。」，与只改第 22 层逐词元一致。「评分」相对「3」的首词元分差从 −0.1328 上升到 +0.1172。两处合用与只改第 22 层的逐题通过标记相同，18 条中有 15 条的词元序列完全相同。两处配合分别处理了起始措辞和后续评分更正。约 218 秒，CUDA 活跃张量峰值 3.50 GiB，38 项现有回归通过。此次从该组数据发现问题并调整位置，证据范围限于该组诊断。[逐项分差及生成统计](D:/SPORA/runs/research/spora-layer24-first-token-v1/result.json)

## 层内有界实验

Turnout 在从完整注意力切换到循环状态后释放大部分旧键值。本地试验采用固定切换点，在第 24 层的生成状态内同时维护循环路径和小型精确历史。提示末位置与后四次查询临时使用精确结果，循环状态照常推进。保留最近 128 个提示位置与均匀选取的最多 48 个更早位置，最多追加四个新位置，第四个新位置完成查询后释放额外张量。先用均匀选择，因为前两批等量选择对照的回答通过标记一致。FBQ 用首个输出预测后续查询，适合后续研究开头结束后的读取；本次对首个输出的修复在它生成前完成。[Turnout](https://arxiv.org/abs/2611.27500) · [FBQ](https://arxiv.org/abs/2611.33679)

在同一批提示上实际把该机制装入第 24 层。完整答对 14/18，全部 18 条答复与完整历史窗口逐词元一致。逐次读取模型内部的生成状态核实，单次精确查询最多读取 180 个键值位置；在第四次生成查询结束后，18/18 条的额外驻留张量降为 0 字节。读取过程中观察到的最高调用后驻留量为 183,296 字节。底层 CPU 对照检查了因果查询、循环状态值、释放、重置和短提示。实机约 156 秒，CUDA 活跃张量峰值约 3.50 GiB，输入权重与原个体摘要一致。整体显存及延迟变化需要与单层基准在相同长度、生成次数和交错测量顺序下复测。[层内实现](../spora/research_opening_exact_attention.py) · [实机输出和逐步存储统计](D:/SPORA/runs/research/spora-layer24-opening-cache-v1/result.json)

当前试验支持一次完整的提示处理及后续单词元增量生成。下一轮固定该配置，先进行未用于定位窗口的开放多轮评测。用 Multi-IF 的中文约束题补足格式和跨轮指令覆盖，并按 MT-Eval 和 Hy-MultiTurn 的思路分别看自由生成承接、变更保留、指代和未授权时的抑制。同一批题比较只换第 22 层、纯双循环及有界开头分支。现有回放集中于短事实答复。[Multi-IF](https://arxiv.org/abs/2410.15553) · [MT-Eval](https://arxiv.org/abs/2401.16745) · [Hy-MultiTurn](https://arxiv.org/abs/2607.29196)

## 复现

在项目根目录执行，选用新的输出目录。

```powershell
.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_layer24_first_token runs/spora-composition-late-gates-20-23-24-v1/candidate.pt runs/spora-gelu24-recurrent-layer22-v1 runs/research/spora-third-recurrent-schedule-v1/direct/layer-24 runs/research/spora-layer24-history-holdout-v1 runs/research/spora-layer24-first-token-new

.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_layer24_opening_cache runs/spora-composition-late-gates-20-23-24-v1/candidate.pt runs/spora-gelu24-recurrent-layer22-v1 runs/research/spora-third-recurrent-schedule-v1/direct/layer-24 runs/research/spora-layer24-history-holdout-v1 runs/research/spora-layer24-first-token-v1 runs/research/spora-layer24-opening-cache-new
```
