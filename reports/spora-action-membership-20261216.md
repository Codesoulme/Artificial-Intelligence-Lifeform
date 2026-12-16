# 现在同组，是否一直同组？

2026-12-16。接续[目录增长](spora-action-growth-20261216.md)。旧读取只有最终分组，两条终态相同的历史无法区分。通过 arXiv 原始摘要核对 [MGTM](https://arxiv.org/abs/2612.14626)、[MemPath 与 BiDE-Mem](https://arxiv.org/abs/2611.32088)、[STEM](https://arxiv.org/abs/2612.03803)。借鉴保留相邻事件、区分相关与充分、避免从稀疏观测推断完整轨迹的思路。STEM 研究的是影像，本文不复现其算法。

## 约定

[转组记录](../scripts/spora_action_membership.py)复用现有界面账本、写锁和读取回执。登记或转组时核对动作、原组和预期账本位置。新[别称纠正](../scripts/spora_action_address.py)将起始位置、分组、原动作集合和范围声明纳入审阅内容。起点必须是所有已出现动作均有归属的一次登记或转组。查询时另外要求宿主持有当前回执，重放结果必须与完整目录一致。任何一个原动作曾转出即不再满足连续条件；起点之后的新增项不属于原集合。既有两种纠正仍按当时约定使用当前名单。

## 对照

编曲课和合唱课先登记在甲。两份独立签署的模拟纠正分别把音乐时间、排练时间指向编曲课。新增排球课后从同一文件分出三条历史，各把一门课从甲转到乙再转回甲。最终名单、动作标识和事件数量一致。

| 转出又返回 | 音乐时间：只要求当前同组 | 排练时间：原两门须持续同组 |
|---|---|---|
| 排球课 | 编曲课 | 编曲课 |
| 编曲课 | 编曲课 | 不采用 |
| 合唱课 | 编曲课 | 不采用 |

撤回连续许可后，即使没有转组，排练时间也不再指向编曲课。另测过期读写回执、缺少现时证据、起点信息不全、名单不一致和旧引用复用。独立算法枚举三项各自可在两组间转移的五步历史，共 243 条。对每条历史的六个起点用后续完整名单求交集，与事件扫描的 1,458 次判断一致，包括初始空组。这是对算法的组合检查，不是独立语言样本或签名端到端测试。

旧八个快照共 384 条结果重放不变。11 个模块 78 项测试通过。仅验证临时目录与模拟事件。缺失且从未写入的转组、账本和宿主回执同时回退，均不能据此发现。未证明模型能读懂连续性，未修改生成策略与权重。正式经历清点仍仅一条，缺生成见证，许可为零。

```powershell
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_spora_action_address tests.test_generative_ui_action_memory tests.test_generative_ui_delivery tests.test_research_revision_ledger tests.test_spora_read_receipts tests.test_spora_ui_delivery_review tests.test_spora_feedback_review tests.test_spora_reschedule tests.test_spora_reviewed_reminders tests.test_spora_feedback_permission tests.test_spora_explicit_feedback
.venv/Scripts/python.exe -B -m scripts.probe_spora_action_address runs/research/spora-action-address-v1-20261216 --verify 2e3883de4eb64a3cf6b33eaaed8dfe7aea3a0b949a42d37524172df6205496f4
```
