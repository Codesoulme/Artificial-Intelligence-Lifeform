# 同一个时间可以对应两条不同的动作

2026-12-16。在合成会话里，东区的蓝晒工坊由 09:00 成功改到 10:15，草木染工坊从 10:15 改到 11:40 被拒绝。把“玩颜色那场”从前者改指后者，时间仍是 10:15。只判时间会放过这次归属错误。[读取实验](../scripts/spora_action_address.py)分别核验动作、回执、时刻和别称的许可来源。没有训练、生成答复或改动默认入口。

## 方法

[上一轮](spora-terminal-binding-20261216.md)的表征读出换问法后失效。[别称](spora-scoped-alias-20261214.md)和[短语检索](spora-ui-action-memory-20261215.md)也未证明跨说法迁移。通过 arXiv 接口复核 [DISCERN](https://arxiv.org/abs/2611.15729)、[StaleBench](https://arxiv.org/abs/2611.19752)、[DUNE](https://arxiv.org/abs/2612.03740) 和[来源撤回研究](https://arxiv.org/abs/2612.12564)的原始摘要。分别借鉴相近实体保留、独立核验实际读出、依赖重算及撤回后的结果复查。

宿主提供完整分组目录，按界面账本核验全部登记项和每次申请。东、西有同名活动，南有两条重名记录，北无登记。每条问题先用两种固定句式抽取引号内短语，其他问法保留整句。精确和字符近邻只读原名，第三组按当前已审阅纠正增加精确别称。签名绑定分组、动作集合和短语。旧结果复用还要核对原问题、读取方法、动作状态和来源。分组本身由实验提供，未从语言推断，也未独立见证。

[实验脚本](../scripts/probe_spora_action_address.py)使用本地分词器、临时密钥与两次模拟未解析记录。每种方法 16 题反复测八个阶段，依次为待审、允许、回执到达、改口待审、替换、另一来源冲突、撤回冲突、撤回替换。一个别称只有四个阶段有唯一依据。128 次查询共享相同事件和题目，不能当成独立样本。

| 方法 | 有依据选对 /56 | 漏选 | 无依据误选 /72 | 选中后与该动作状态和时间一致 |
|---|---:|---:|---:|---:|
| 原名精确 | 32 | 24 | 0 | 32/32 |
| 字符近邻 | 48 | 8 | 32 | 80/80 |
| 已审阅精确 | 40 | 16 | 0 | 40/40 |

近邻每轮把外区的拼布工坊、未登记的蓝晒讲座、泛称“工坊”和两项并列的问题强行归给其中之一。即便读取的回执完全准确，也会答错对象。已审阅组增加的八次都是同一别称复问，仍漏掉不带引号的直接询问和句内改口。后者仅一个方向，近邻恰好选中较长的名称，不足以断定理解否定。暂不接入线上。

## 复核

另进程核对八份本机快照及所有 384 条结果，使用相同的读取实现和手列状态。新测试另查原许可失效、旧句柄拒绝、恢复、漏登记、目录重排及撤回不撤销执行结果。相关回归共 67 项通过。历史快照保留旧信息，撤回仅取消当前资格。指定正式目录仍有一条缺失生成见证的经历，零许可。没有独立保管方。

```powershell
.venv/Scripts/python.exe -m scripts.probe_spora_action_address runs/research/spora-action-address-v1-20261216 --verify 2e3883de4eb64a3cf6b33eaaed8dfe7aea3a0b949a42d37524172df6205496f4
.venv/Scripts/python.exe -m unittest tests.test_spora_action_address tests.test_generative_ui_action_memory tests.test_spora_terminal_binding tests.test_spora_terminal_grid tests.test_spora_feedback_review tests.test_spora_reschedule tests.test_spora_reviewed_reminders tests.test_spora_reviewed_roles tests.test_spora_feedback_permission tests.test_spora_explicit_feedback
```
