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

沿用[Turpin 等的输入偏置研究](https://arxiv.org/abs/2305.04388)、[Measuring Faithfulness in Chain-of-Thought Reasoning](https://arxiv.org/abs/2307.13702)和[Commit Then Explore](https://arxiv.org/abs/2612.09047)对输入变化、中间文字与内部表征干预的区分。本文只观察输入变化后的输出。参考[失败操作的配对评阅](https://arxiv.org/abs/2612.08482)将无法确定的结果单列。模型、任务和干预不同，论文成绩不能外推到 SPORA。

[复计器](../scripts/score_spora_receipt_response.py)分开比较公开思考段、回答正文、结论值及含依据评分的评码。第一组[交换成功回执归属](spora-receipt-binding-20261216.md)的 16 对中，思考段和正文均有变化。状态与时刻的值各变化 3/8，完整评码分别变化 8/8 和 6/8。两项各有 1/8 两侧结论都正确，严格双侧均为零。状态变化包含两对误称申请未受理，时间变化包含两对方向颠倒。

**第二组勘误。** [改期交叉复核](spora-reschedule-cross-20261216.md)中，双方成功分支的第 5 份答卷未给唯一时间。旧版把评码 `?` 截成空字符串，分别多算了一次改答，原 9/16 与 7/16 作废。现在每组保留全部 16 对评估正文和正确率，其中各 15 对可比较明确时间。同一答卷参与两组，不能合并计数。

| 新增成功记录 | 思考段变化 | 正文变化 | 明确时间变化 | 两侧时间均对 | 两侧严格通过 |
|---|---|---|---|---|---|
| 本课 | 16/16 | 16/16 | 8/15 | 1/16 | 0/16 |
| 另一课 | 16/16 | 15/16 | 6/15 | 3/16 | 3/16 |

本课应随回执更新时间，8 次改答里仅 1 次前后均对，2 次从错到对，5 次前后都错。另一课的回执不应改变所问课程的时间，6 次改答中 2 次由对变错、3 次由错变对、1 次前后都错。其余 9 对时间相同，其中 6 对始终错误。两种干预下思考文字都发生变化，单凭有无变化无法区分回执是否相关。

两份旧试验未干预理由本身，不能证明思考文字导致了正文答案。第二组只有两门课，追加回执也改变了输入长度。复核保留所有原始标签和生成序列，与两份原计分器核对配对数及严格分。专项 8 项，含相邻回归 26 项通过。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.score_spora_receipt_response runs/research/spora-receipt-binding-v1-20261216 --reschedule-review reports/spora-reschedule-cross-review-20261216.json
.\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_spora_receipt_response tests.test_spora_receipt_binding tests.test_spora_evidence_pairs tests.test_spora_reschedule_cross tests.test_spora_reschedule_score
```
