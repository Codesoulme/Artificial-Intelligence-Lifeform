# 面向具体候选的自然写入判断

上轮混合训练改善了真对话里的原词提取。已有授权头依据人物和事项打分，判断时不读取它正要写入的具体值。旧的待确认事务已经能保护提案编号、会话和修订，但实验中常由测试回放提供正确地址。这一轮把判断绑定到一条完整候选，检验用户是否确认了这一人物、事项和值。 [取值实测](spora-clause-aware-write-20261128.md) · [既有事务](spora-pending-transactions-20261125.md)

联网复核 TransMem、Lost with a Map、Contrast Sets 和 Selective Classification。它们分别提供明确表达更新、区分读取与实际行动、成对地改变关键语义、测量放行与错放的实验方法。本轮保留既有增量日志，用成对样本交换最后一句、待定项或候选值，单独测真正会触发写入的动作。 [TransMem](https://arxiv.org/abs/2611.10683) · [Lost with a Map](https://arxiv.org/abs/2609.33883) · [Contrast Sets](https://arxiv.org/abs/2004.02709) · [Selective Classification](https://arxiv.org/abs/1705.08500)

冻结语言路径和混合版原词指针，训练独立的候选判断头。对照两组共享初始化和采样，分别看最后一个用户回合或截至当前的完整前缀。训练、校准和留出用不同人物、原词与措辞。给定候选条件隔离授权错误，自动条件由孢子从正以该事项为目标的原话抽取值，再为每个已登记事项提供一个候选。校准选择在校准题中无错误提案时覆盖率最大的阈值，同时报告固定 0.50 的成绩。只有唯一放行的候选尝试落盘。三份独立日志分别回放给定候选、自动候选和人工标签，逐次核对修订、现值和前版，并从文件重新加载。15 条真实任务负例另行验证，不参与训练或选阈值。明确要求长期写入的对照题由本轮编写。

## 实测结果

训练 168 条，校准 54 条，留出 144 条。其中留出包括 108 条应写、24 条应保持和 12 条应追问。固定阈值 0.50、给定候选时，只看末句得到 10 条正确与 35 条错误提案，完整前缀得到 20 条正确与 15 条错误提案。校准阈值下得到以下结果。

| 方式 | 正确提案 | 错误提案 | 正确修订 | 错误修订 |
|---|---:|---:|---:|---:|
| 末句判断，给定候选 | 8 | 18 | 未回放 | 未回放 |
| 完整前缀，给定候选 | 6 | 9 | 4 | 6 |
| 完整前缀，自动候选 | 8 | 19 | 3 | 17 |
| 人工动作 | 108 | 0 | 34 | 0 |

人工对照其余 74 次提交是重复值，均原样保留。自动候选中有 42/108 条包含正确的人物、事项和原词。它的 19 条误提案中，10 条选了同一事项的错误值，9 条出现在询问或应该保持原记录的对话里。另有 1 条长文本因超过记忆槽的词元容量被拒绝。完整前缀判断还误放行了 8/15 条人工审阅的真实任务负例。这些数字评估的是当前样本和路径。三份实验库用新对象从文件重载，修订号、事件索引与矩阵摘要一致。两份授权权重通过保存和重新加载检查。运行约 660 秒。 [逐项结果](/D:/SPORA/runs/research/spora-bound-write-v1/result.json)

在已经看到答案的留出题上遍历所有可选阈值，自动条件在零误提案时最多放行 1 条正确更新。校准阈值之外缺的是可辨认的授权证据和正确值候选。该遍历作为诊断，未用于选择运行阈值。下一轮先区分用于询问的值与用户认可写入的提案，给现有候选判断头增加最近的用户证据位置监督，再度量多原词候选的覆盖率。

补查了 SQuAD 2.0 的相似负例、Event-DST 的事件绑定，以及 Hy-MultiTurn 的中文长程修订与条件检查。从 RiSAWOZ 官方训练分区单独审阅了 25 条候选，覆盖查询、比价或替代项、条件试问和纠正查询。它们都有对应任务槽值，但目标回合没有授权该值长期写入，后续用作授权负例，与原 15 条留出负例按对话分开。 [SQuAD 2.0](https://arxiv.org/abs/1806.03822) · [Event-DST](https://aclanthology.org/2026.conll-main.30/) · [Hy-MultiTurn](https://arxiv.org/abs/2607.29196) · [25 条本地标注](/D:/SPORA/runs/research/spora-risawoz-span-training-v1/no-durable-write-review-v1.json)

```powershell
$risa = 'runs/research/risawoz-1e2d3be'
.\.venv\Scripts\python.exe -u scripts/audit_spora_bound_write.py --pointer runs/research/spora-task-span-transfer-v1/mixed.pt --review "$risa/natural-write-review-v1.jsonl" --negatives "$risa/natural-write-negative-review-v1.json" --output runs/research/spora-bound-write-v2
```
