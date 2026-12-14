# 活跃提案中的自然确认与写入

前轮让模型从原话重新找提案，72 条新措辞题中给定了正确候选后也只选对 8/63 个双位置。待定状态与记忆事务已经在真实 DeepSeek 入口中验证。本轮直接测试从会话中仍有效的提案做选择，同时让同一事项的多个备选共用一个待定事务。 [前轮语义与事务结果](spora-cross-turn-event-link-20261128.md)

联网核对 Event-DST、Hy-MultiTurn 和 StateMemBench。前者使用会话事件约束多个字段，后两者分别检查指代、条件未满足以及旧状态是否已经失效。本轮把两个决策分开监督：用户当前是否明确要提交，以及在已给出有效选项时应提交哪个。第二项在同一选项列表内归一化，让同一确认可以与所有并列项对照。以共用语义特征的候选独立分类为对照。 [Event-DST](https://aclanthology.org/2026.conll-main.30/) · [Hy-MultiTurn](https://arxiv.org/abs/2607.29196) · [StateMemBench](https://arxiv.org/abs/2608.19652)

已展示的提案、替换、关闭和到期由回放样本给定，真正选择与授权由模型完成。用语义训练未见的人名、值和句式评估自然确认、问价式附和、旧方案被撤回、无有效提案和两个同事项备选。两组使用相同冻结 DeepSeek 特征。用校准组选择最少误提案的放行门槛，另报两个固定门槛下的表现。完整回放包含活动提案的模型选择、事务提交、历史读回和隔离库重开。这个阶段测量模型如何确认一项已提出的变更，候选提案是否由模型正确提出仍需另行实测。

## 实测结果

| 条件 | 候选独立分类 | 先判确认、再选候选 |
|---|---:|---:|
| 留出，固定阈值正确／错误提案 | 5／4 | 27／30 |
| 新措辞，固定阈值正确／错误提案 | 8／19 | 18／39 |
| 新措辞，多选时正确项排第一 | 15/36 | 11/36 |
| 校准后两个留出集的写入提案 | 0 | 0 |

两个待定备选可以同时存在于同一事项下，确认一个选项只提交那个值。23 项回归通过，覆盖过期、没有选定、错误类型和正确第二项。实际隔离回放的两组复开摘要一致。在校准阈值下，选项判断没有引入正式修订。第一次启动时测试把中文事项名直接传给内部地址层，登记失败。修正为复用现有字段映射后，用 126 条训练场景做了小日志预检，再完成 DeepSeek 实机运行。实机约 259 秒。 [完整结果](/D:/SPORA/runs/research/spora-active-offer-model-v2/result.json)

## 原生语言选择对照

冻结表示上的两种判断头在固定阈值下仍多错，校准后又完全失去写入覆盖。后续应先区分多轮中文理解和新增判断头的限制，避免继续在同一批自编结果上调阈值。查阅多选项顺序敏感性、提示校准与 Hy-MultiTurn 后，改用 DeepSeek 原生下一词元输出在给定有效备选中选择。把同一对话的选项反序重编码，比较首轮强制选择、两种顺序一致时的选择和自然下一词元确实为标签的选择。该条件直接评估语义选择，暂不进入记忆写入。 [选项顺序敏感性](https://arxiv.org/abs/2308.11483) · [提示校准](https://arxiv.org/abs/2102.09690) · [Hy-MultiTurn](https://arxiv.org/abs/2607.29196)

原生探针完成了 276 个提示视图。90 条新措辞中，反转选项后有 79 条改变决定。正序条件在限定字母后正确／错误写入提案为 0／0，反序为 18／14。要求两种顺序的语义决定一致后，正确／错误写入提案为 0／0。词表完全开放时，90 条中只有正序的 1 条在首词元给出了合法字母。这个结果限于当前提示及单词元输出形式。校准集的 18 条应写也没有一条在两个顺序下共同给出正确写入，无法据此晋级。实机约 566 秒。 [原生探针结果](/D:/SPORA/runs/research/spora-native-offer-choice-v1/result.json)

下一轮优先评估原生决策输出的监督训练。借鉴 LoRA 的冻结权重与局部更新，对同一对话改变选项顺序和编号，同时监督保留、追问和提交三个动作。训练、校准和测试按对话族划分，继续用独立的人名、措辞和顺序变化验收。要同时检查原生输出是否合法、语义决定是否跨排序稳定、普通中文和已写记忆有无回退。先测同一底座上的小规模低秩候选及无训练对照，再根据跨分布表现决定是否增加样本和接入实验日志。 [LoRA](https://arxiv.org/abs/2106.09685) · [GKD 与分布偏移](https://arxiv.org/abs/2306.13649)

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_pending_offers tests.test_research_open_vocab_store
.\.venv\Scripts\python.exe -u scripts/audit_spora_active_offer_model.py --output runs/research/spora-active-offer-model-v3
.\.venv\Scripts\python.exe -u scripts/audit_spora_native_offer_choice.py --active runs/research/spora-active-offer-model-v2/result.json --output runs/research/spora-native-offer-choice-v2
```
