# 另一会话收到回执，当前界面要重做吗？

2026-12-17，队列第 5 项。基于 `05944bd` 的合成实验，仅测试研究宿主。未调用模型、训练或改动默认聊天入口。

## 复现与依据

[同号操作](spora-ui-session-delivery-20261216.md)验证了动作可以独立登记，[改意实验](spora-ui-pending-intent-20261216.md)验证了新选择不等于旧操作的结果。两者都没有回答：甲取完依据、准备提交新版时，乙的迟到回执会怎样？

两边共用账本。甲选择两次并收到原操作的终态，取出快照，构造只保留最后所选时段和详情的界面。乙随后收到拒绝。甲的新旧快照仅 `ledger_head` 不同，原提交报 `Stale UI evidence`，文件未变。拒绝是正确的；缺少的是判断这份局部草稿是否仍可使用的步骤。

- [Tracking State Footprints](https://arxiv.org/abs/2610.03140) 讨论局部、编排器和外部系统的读写依赖。这里仅考虑完全由交付视图决定的草稿，不能据会话不同推断共享日程等外部依赖无关。
- [Safe Continuation](https://arxiv.org/abs/2612.02524) 将过期读取、执行结果不明和事后核验分开研究。这里分别检查旧稿提交、只读恢复和模拟端效果，不从超时推断失败。
- [RIFL](https://web.eecs.umich.edu/~manosk/assets/papers/rifl.pdf) 讨论请求身份与持久化完成记录。这里只沿用已有动作引用和回执核对，没有实现跨系统的恰好一次执行。

## 处理方式

[交付读取](../spora/research_ui_delivery.py)新增可选的 `retry_from`。传入宿主留存的旧快照后，在原有写锁内读取含归档的完整事件链。甲须有明确意向和终态，除链头外全部上下文按账本规范 JSON 比较。用户选回原值也不恢复旧意向引用。普通字典比较会把布尔真与数字 1 视为相等，规范比较能分开。

初版仅排除了甲自己的引用，一条声称来自系统但指向不存在动作的回执也能通过。现在从末尾回溯到旧头，仅允许其他实例的系统终态，核对字段、布尔类型、状态码、去重键和唯一性。再检查旧头及以前的用户操作是否已登记、需要回执、生成及实例引用一致、尚无终态或后继版本。

返回值只是重新核对的快照。调用方显式将最新意向和新链头交给原 `revise`；提交时仍在锁内检查。没有自动循环、派发或重发。不能用它替换签名、续期外部证据，或证明传入草稿确实只依赖这份快照。账本一致也不证明外部来源真实。

## 合成结果

|甲原结果 / 乙迟到结果|原头提交|核对后修订|SQLite 提交 / 生效|
|---|---|---|---|
|成功 / 拒绝|拒绝，无写入|一版，保留 14:00 和详情|各一次 / 仅甲|
|拒绝 / 成功|拒绝，无写入|一版，保留 14:00 和详情|各一次 / 仅乙|

两组中原操作均为 09:00，改选顺序为 11:00、14:00。新版引用甲原回执和最后一次意向。子进程重新打开后控件及意向引用一致，甲没有待发操作，乙再次核对未变。保留 14:00 不表示该时段已执行。

两个独立结果跨归档可一起核对。重复终态、错绑、缺失操作、来源或键错误、额外字段、非布尔结果、空状态码、混入超时、未知链头和文件消失均被拒绝。甲未决或刚收到自身结果不能复用旧稿。刷新后再改选，最终写入仍失败且文件不变。

这是受控交错，不是并发压力测试。旧模型在[改意实验](spora-ui-pending-intent-20261216.md)中两项事实同对 2/8、合法界面 0/8。本轮草稿由测试构造，不计为模型进步。正式经历审计仍为 `unverified_source`，未获训练许可。

## 复验

分阶段通过：初版关联回归 49 项，补强归属后意向与交付 18 项，最后收紧类型和字段后完整意向模块 11 项。范围重叠，不相加。以下从仓库根目录运行：

```powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_generative_ui_pending_intent
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_generative_ui_delivery tests.test_generative_ui_continuation tests.test_generative_ui_recovery tests.test_generative_ui_effects tests.test_generative_ui_protocol tests.test_spora_ui_delivery_review tests.test_spora_reschedule
```
