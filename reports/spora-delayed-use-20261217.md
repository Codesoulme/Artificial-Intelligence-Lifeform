# 读完以后，依据被撤回了怎么办？

2026-12-17，第 4 项隔离实验。沿用[会话回执](spora-session-reminders-20261216.md)和[改期联测](spora-reschedule-20261216.md)的合成账本，不发通知、不写正式经历、不训练。

## 反例与改动

- 600 分开始、提前 15 分。先恢复得到 585 和“可以沿用”，再撤回通知。调用方手里的 585 仍在，此时重新读取已是未定。原读取只回答当时的状态，不能当作未来使用的许可。
- 改期场景中，在读到提前量后、减法完成前插入一次撤回。旧入口在撤回完成后仍返回 555，马上重算为未定。原来末次只比较界面账本，偏好可能已变。

借鉴[执行绑定研究的原始摘要](https://arxiv.org/abs/2612.00103)中使用时核实具体对象的思路，复用 [Review.snapshot](../scripts/spora_feedback_review.py) 的锁序，依据 [SQLite 事务说明](https://sqlite.org/lang_transaction.html)检验另一连接写入。没有实现论文中的一次性授权协议。

[日程读出](../scripts/spora_reviewed_reminders.py)的 resume 仍只提供快照。新增 consume 先验证原会话和计算，再在同一受保护区内核对当前全部相关输入，仅在原结果非空、分钟及签署依据不变时同步记入本地模拟列表。变化后需新提案，不擅自改用另一结果。[改期读出](../scripts/spora_reschedule.py)把偏好保护延长到最后一次界面比对。

## 逐点实测

|依次发生的事|当前分钟|首次提案可用于本次模拟|
|---|---:|---|
|首次签署|585|是|
|批准无关日程|585|是|
|另一份通知报 660|未定|否|
|撤回冲突通知|585|是|
|撤回原通知|未定|否|
|同文新报 600 并批准|585|否|

按手列分钟及未定计分：无记忆固定未定 2/6，只读重算 6/6，可修订恢复 6/6。额外对照始终照搬首次结果为 4/6，但仅有 3 处原依据仍适用。最后一行新提案可用，旧提案不能复活。两种动态读取共用投影与算术，另逐点核对指定的来源集合。不是模型答题分数。

[日程测试](../tests/test_spora_reviewed_reminders.py)在一个独立子进程中逐点重新打开账本，六次模拟记录与主进程一致。撤回后交旧链头会报错。在记录期间以及[改期测试](../tests/test_spora_reschedule.py)末次读取界面时，各用另一 SQLite 连接尝试提交撤回，等待设为零，均遇到锁冲突；退出后重试成功。随后旧提案未记入，改期提醒为未定。

这些是受控交错，不是压力测试。保护限于遵守相同锁序的写入者。记录函数仅用于同步内存操作；不保证去重、崩溃恢复或外部发布原子性，也不能收回已复制的文字。界面账本独立，返回值仍可能过期。

## 复验

日程与改期 12 项、关联回归 43 项，合计 55 项通过。只读重算没有出现准确率缺口，不追加参数候选。正式目录审计仍为 `unverified_source`，模拟签署不构成学习许可。

~~~powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_spora_reviewed_reminders tests.test_spora_reschedule
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_spora_feedback_review tests.test_spora_explicit_feedback tests.test_spora_feedback_permission tests.test_spora_read_receipts tests.test_generative_ui_delivery tests.test_spora_ui_delivery_review
~~~
