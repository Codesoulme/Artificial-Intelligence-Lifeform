# 生成记录增长后的检查点交接

2026-12-16。接续[固定检查点保管](spora-anchor-custody-20261216.md)。旧版本只能在同一段历史上换钥。现在可以在受控换钥时追加多轮生成，并由保管方验证先前确认的账本和见证记录仍是当前历史的前缀。只在隔离实验中启用。

## 复盘与选择

[同会话回执实验](spora-receipt-binding-20261216.md)的状态与时间联合正确为 0/16。[改期测试](../tests/test_spora_reschedule.py)已有无回执、其他申请成功、本申请成功、撤回许可与新进程重算，本轮直接复用。测试证实宿主的日程与学习范围可以分开管理。模型选错时间的问题仍在。

参考 [C2SP 见证协议](https://github.com/C2SP/C2SP/blob/main/tlog-witness.md)的历史一致性检查、事务内核对和持久化后应答，以及[离线证据核验研究](https://arxiv.org/abs/2608.28542)对证据范围和授权的区分。沿用本地哈希链、全量重放与[逐版换钥](spora-anchor-handoff-20261216.md)，未引入 Merkle 树或网络服务。每个策略角色都包含检查点摘要，因此本次把推进与策略换版一起做。无需每次生成都换钥。

## 如何复核

1. [公开验证入口](../scripts/verify_spora_anchor_handoff.py)继续使用四项公开材料。增长模式额外传 `--previous-ledger-events`，值取上次确认的账本事件数。省略时沿用固定检查点模式。两个外部摘要仍取自前版。调用方另存上次的 `events` 或从旧锚点读取，长度只用于定位，不能取代受信摘要。
2. 先用现有生成验证器重放整个账本。第二次读取在一个事务中重算链头和长度，必须与首次报告一致。[前缀验证](../spora/research_trace_anchor_rotation.py)再按账本序号重建旧见证链，核签并检查轮次连续，旧段和新增段均须闭合。流式边界只增加账本事件。见证公钥保持一致。
3. `old_anchor` 由旧钥签旧检查点，`new_anchor` 由新钥签当前检查点。各自对应的策略须绑定该检查点。双方共同签署下一版策略，包含前版策略摘要。只接受版本加一。公开验证结果中的 `checkpoint_sha256` 指向新检查点。
4. [保管库](../scripts/research_spora_anchor_custody.py)的 `accept` 传入相同含义的 `previous_ledger_events`。在同一事务中比对前版并写入版本、策略和检查点摘要。相同材料在对应快照上可重新验证并重试。如果活账本已经继续增长，需要保留当时的快照或核对最新保管回执。公开验证命令本身不更新保管库。

## 合成结果

| 条件 | 结果 |
|---|---|
| 三版连续推进，第二版含流式边界 | 账本与见证条数分别为 2/2、5/4、7/6。以 4 定位第二版会落在未闭合处，改用 5 后通过 |
| 用相同见证钥从头签另一份完整历史，双方签署新策略 | 旧策略与重建的前缀不符，未推进 |
| 事件号连续但跳过第 2 轮，或两次读取之间追加 | 均拒绝，保留原记录 |
| 生成中断后补作废回执，再完成新一轮 | 中断时拒绝，明确作废后可续接。作废内容没有成为答案 |
| 两个进程从同一前版提交不同有效后继 | 两者均通过公开验证，事务只接纳一份，重开库后与胜方相符 |
| 跨进程重试，随后恢复旧库 | 重试结果一致。用另存的最新记录能发现回退 |

[保管专项](../tests/test_spora_anchor_custody.py)共 12 项，含相邻回归共 9 个模块 55 项通过。另用本机 DeepSeek-R1-Distill-Qwen-1.5B 分词器及临时合成序列，让新进程运行公开命令。账本从 2 条增长到 4 条，返回第 2 版 `verified_pending_external_pin`，策略与检查点摘要均符合独立计算。没有加载模型权重做生成或训练。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_spora_anchor_custody tests.test_spora_trace_anchor_rotation tests.test_generation_trace_witness_verifier tests.test_spora_trace_checkpoint tests.test_spora_trace_witness tests.test_generation_trace_witness tests.test_research_signer_registry tests.test_spora_reschedule tests.test_spora_generation_trace
```

## 证据边界

两进程共享本机权限。保管库和最新回执同时回退仍可能通过。检查点只绑定生成账本、见证链与见证公钥，经历文件的字节连续性需另按[原有前缀工具](../scripts/checkpoint_spora_trace.py)检查。全量检查成本随历史增长。未测试断电、独立账户或外部设备，未接入默认入口，未产生学习许可。记录完整性不能证明公开理由忠实反映内部因果过程。

## 公开理由忠实度的相邻证据

按原定队列接续，不训练，也不以旧答卷改配置。[Turbulence in Reasoning](https://arxiv.org/abs/2305.04388)、[Faithfulness of Chain-of-Thought Reasoning](https://arxiv.org/abs/2307.13702)和[Commit Then Explore](https://arxiv.org/abs/2612.09047)各自研究了理由可能漏报偏置、与答案不忠实以及思考早段影响较大的情形。它们只支持把理由忠实度独立于答案及账本完整性评估；模型、任务和干预均不同。

[新增复计器](../scripts/score_spora_receipt_response.py)对两组已经封存的逐词元输出分离思考段、答案正文与最终评码。它不生成数据，也不改历史标签。第一组 16 个“仅改变哪一申请收到成功回执”的配对中，16/16 可见思考和正文均变化；状态与时刻的值只分别变化 3/8。状态评码变化 8/8，时间评码变化 6/8；各组只有 1/8 两侧结论值都正确，严格双侧均为 0。第二组按本课成功与无关课程成功分别比较，各 16 对。相关组 9/16 最终值变化，无关组 7/16；两类的公开思考文字都是 16/16 变化，正文变化为 16/16 和 15/16。两侧均正确各只有 1/16 与 3/16。每份答案变化本身不能说明模型是否使用了证据；现有情境中有 7 个相关、9 个无关配对的答案值未变。第一组值变化 3/8 和第二组 9/16 不应合并：干预和场景不同。短文本相同也不能证明内部状态未变。

这两份旧试验不是“有无理由”的反事实干预，不能证明思考文字导致了正文答案。第二组活动只两门，公开理由关键词的测量会依赖语言和任务。后续若开展鉴别实验，须预先锁定新情境、遮蔽评阅、分别干预相关事实和无关表述，并记录理由变化是否预测答案变化；不能将可见文字视为内部因果轨迹或防篡改证明。相应配对审计共 4 项通过。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.score_spora_receipt_response runs/research/spora-receipt-binding-v1-20261216 --reschedule-review reports/spora-reschedule-cross-review-20261216.json
.\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_spora_receipt_response
```
