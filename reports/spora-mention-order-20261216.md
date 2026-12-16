# 提到两场活动，能否分清问的是哪一场？

2026-12-16。接续[动作定位](spora-action-address-20261216.md)中口语改口恰好选择长名称的问题，以及[取消与语序](spora-ui-scope-20261215.md)的旧失败。两次实验均为合成文本，使用冻结的 DeepSeek-R1-Distill-Qwen-1.5B。读取实验和自然回答使用不同活动与问题，无法直接归因。

通过 arXiv 接口核对 [Polarity Composition Hypothesis](https://arxiv.org/abs/2611.23185)、[跨语言否定表示](https://arxiv.org/abs/2610.32281)、[Coverage Under Contradiction](https://arxiv.org/abs/2610.37162) 与 [NestKGQA](https://arxiv.org/abs/2604.14749) 原始摘要。借鉴控制前文、独立改变问题极性、分开检查检索与回答的思路。上述研究涉及自然语言推断、翻译、检索和知识图谱问答。本次没有复现其干预方法。

## 提问末尾的读出

[实验](../scripts/probe_spora_mention_order.py)使用原生输入尾部的第 21 层表征，岭回归系数固定 0.1。按名称首次出现顺序判第一项或第二项。前四组的两种直接问法共 32 条参与拟合，其余两种形式的前四组只采集，后四组全部留出。每组交换名字、肯否归属和最后问题。留出有两组中文名称字数相等，另两组不同。

| 问法 | 读出正确 /16 | 改前文两侧正确 /8 | 换顺序保持对象 /8 | 等长名称正确 /8 |
|---|---:|---:|---:|---:|
| 问的是甲，排除乙 | 16 | 8 | 8 | 8 |
| 想查甲，不想查乙 | 16 | 8 | 8 | 8 |
| 问要去的那场 | 8 | 0 | 0 | 4 |
| 问不去的那场 | 8 | 0 | 0 | 4 |

拟合 32/32。每种问法都只选第一或第二项可得 8/16，字符近邻为 4/16。新句式中读出 32 次全选第二项，分数范围 0.211 至 2.084。只改变末句时双侧正确 0/16，所有对照同样为零。未过事前门槛。直接句式可以靠否定词位置判断，换活动仍然全对的结果无法证明学会组合语义。没有改阈值或另选层。

计划 `412bdc5c551701e4129b50d1f59ebd48ca0b2dd6f7edb171d3dc3d86b6bd16e8`。耗时 38.10 秒，峰值分配 3,101,260,288 字节。独立进程从保存的表征复算通过，未重新采集向量。

```powershell
.venv/Scripts/python.exe -m scripts.probe_spora_mention_order runs/research/spora-mention-order-v1-20261216 --verify f1127bdc489e11256a6a39fed861f93db75998e73fca8dadd5f06bf15a511f30
```

## 自然回答

[生成实验](../scripts/audit_spora_mention_answers.py)换为两组新活动，直接问活动名，不再问未提供的时间。每组分别交换顺序、去向与末句极性。事前规定正文只出现一个不同候选才按名称计分，另计唯一框内完整名称。不规定模型答案格式。人工复查只判完整正文的最终指向，不根据推理文字补答案。项目内复查知道题面，非盲评。

512 词元时，八条历史参照逐词元一致。16 题有 12 题在正文前截断，另 1 题在正文中截断。3 条完成，按唯一名称计 2 条正确，均无合格框选。另一条复述两项后明确回答航模展，人工复核也对。三种对照均没有两侧都写完的题对。计划 `12734b83392128e80dd580467b234bc7904547bca2c00680b7fafb1aeb4f7b30`。耗时 194.00 秒，峰值分配 3,323,084,288 字节。

参照[旧预算复核](spora-ui-receipt-budget-20261216.md)在 1024 词元时超出分配上限的教训，并复查 [The Coupling Tax](https://arxiv.org/abs/2605.07686) 和 [Budget Boundary Effects](https://arxiv.org/abs/2609.38699)。只做一次 [768 词元复核](../scripts/probe_spora_mention_budget.py)。保留 3560 MiB 上限、同一批次和原来的生成方式，不强制结束推理。先校验历史参照，再逐词元核对旧完整答案和未完成前缀。新增词元只计算新题有效输出之差，运行耗时包含重跑参照与原前缀。

| 上限 | 正文前截断 | 正文中截断 | 完成 | 唯一名称正确 | 复核结论正确 | 编造名称 |
|---|---:|---:|---:|---:|---:|---:|
| 512 | 12 | 1 | 3 | 2 | 3 | 0 |
| 768 | 11 | 1 | 4 | 2 | 3 | 1 |

两批新增 1536 和 1606 个词元，只多完成了第二批的一条。它把声乐汇演和木偶剧专场合成了未登记的“声乐木偶汇演”。正文出现了两个原名，所以唯一名称规则不能揭示这个错误。仅一对调换前文去向的问题两边完整，其中一边就是这条错误。末句反转或保留目标换序仍无完整题对。没有足够依据判断自由回答是否像末尾读出一样偏向第二项。到此结束这组实验，既不扩大预算，也不把旧题用于训练。

计划 `9517fccb90bea412b1331a2247273e9780ecb04c34c7177549faa74868fe8390`。耗时 278.07 秒，峰值分配 3,419,010,048 字节。两次生成均另进程重放核对；[独立检查](../scripts/score_spora_mention_budget.py)从题面重算标签，核验[复核记录](spora-mention-review-20261216.json)、前缀和增量。七个模块共 37 项通过。原始序列、向量与权重留在本机。

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF='garbage_collection_threshold:0.91'
$root='runs/research/spora-mention-budget-v1-20261216'
.venv/Scripts/python.exe -m scripts.audit_spora_mention_answers runs/research/spora-mention-answers-v1-20261216 --verify fe73e21ff35973f7139dc018602f213e45f24c5e7e361729ad9746eb21366a84
.venv/Scripts/python.exe -X utf8 -m scripts.probe_spora_mention_budget $root --verify a7b426c13156c83907804e5e21cff79af5ced3275dbcc8137909d779c6b6c047
.venv/Scripts/python.exe -m scripts.score_spora_mention_budget $root reports/spora-mention-review-20261216.json
.venv/Scripts/python.exe -m unittest tests.test_spora_mention_answers tests.test_spora_mention_order tests.test_spora_terminal_binding tests.test_spora_terminal_grid tests.test_spora_action_address tests.test_generative_ui_action_memory tests.test_spora_ui_receipt_budget
```
