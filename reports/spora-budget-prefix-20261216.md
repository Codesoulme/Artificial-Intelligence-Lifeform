# 续写前的重复能解释多少截断？

2026-12-16。只读复查[指代](spora-mention-order-20261216.md)和[回执](spora-ui-receipt-budget-20261216.md)中同一题的两次自然生成。通过 arXiv 原始摘要核对 [How Compression Breaks Long Chain-of-Thought](https://arxiv.org/abs/2612.11997) 和 [Beyond Loop Escape](https://arxiv.org/abs/2612.19633)。借鉴区分尾部周期与一般重复、分开验收结束与正确的做法。这里没有压缩、权重编辑、强制结束或重跑生成，不能套用论文的机制与收益。

## 结果

第 512 词元处已结束的指代 3 条、回执 1 条排除。回执第二批缺失 8 条，不参加比较。正文指原生分界后有非空内容，完成还要求末尾有结束标记。两组上限分别为 768、1024，情境和预算不同，不合并推断。

| 场景与阶段变化 | 条数 | 前缀四元组重复率，最小/中位/最大 % | 长周期尾条数，前/后 | 新四元组/新增词元 |
|---|---:|---:|---:|---:|
| 指代，始终未入正文 | 11 | 14.73/45.58/78.00 | 4/7 | 174/2816 |
| 指代，正文前至完成 | 1 | 30.65 | 0/0 | 36/69 |
| 指代，正文中仍截断 | 1 | 19.45 | 0/0 | 112/256 |
| 回执，始终未入正文 | 3 | 43.22/51.87/52.06 | 0/3 | 0/1536 |
| 回执，正文前至完成 | 3 | 19.45/36.74/42.63 | 0/0 | 384/855 |
| 回执，正文中至完成 | 1 | 20.04 | 0/0 | 44/60 |

重复率按 509 个连续四词元窗口中非首次出现的比例计算。周期尾要求精确重复至少三轮，允许末轮后有同周期残段，长尾统计至少 32 词元。最长尾从指代 396、回执 0 分别到 652、687。新增按相对原前缀第一次出现的不同四元组统计，包括跨边界窗口，剔除末尾结束标记，因此新增词元总数比两份原报告各少 1 和 4。

回执组的三条长尾在前缀末端都还不满足三轮条件。指代组唯一新增完成的重复率落在未完成范围内，而且编造了名称。回执组新增四条中两条状态判断正确，严格通过为零。片段新颖不能证明语义进展，后验观察也不是在线预警。样本少且同题变体相关，不据此选择停止阈值。结束此诊断。

## 复算

按两份父报告的命令重新核验评码、前缀和批次。回执须设置原分配器环境，缺失时协议校验拒绝，恢复后通过。[统计](../scripts/audit_spora_budget_prefix.py)校验本机摘要；[独立计数](../tests/test_spora_budget_prefix.py)复用输入，改用反序前缀函数与顺序计数逐条核对。七个模块 38 项通过，未提交原始序列。

```powershell
.venv/Scripts/python.exe -B -m scripts.audit_spora_budget_prefix
.venv/Scripts/python.exe -B -m unittest tests.test_spora_budget_prefix tests.test_spora_mention_answers tests.test_spora_mention_order tests.test_spora_ui_receipt_budget tests.test_spora_generation_trace tests.test_spora_ui_receipt_owner tests.test_spora_action_address
```
