# 一次学习实验的许可与结果复核

2026-12-16，队列第 2、4 项。仅使用临时合成经历、临时密钥和模拟产物摘要。未调用训练器、加载候选或修改默认入口。**登记成功仅表示一次实验许可已用，不代表启动过训练、完成过学习或通过发布评估。**

## 复盘与依据

[资格审计](spora-learning-eligibility-20261216.md)分开统计经历、反馈和签署决定。重新只读检查正式目录，仍为 `unverified_source`。另查隔离自由生成目录，1 条经历有生成引用，存在生成库，无明确反馈库和决定库；未提供独立依据时返回 `missing_independent_pins`。两处 `active_permissions` 均为 `null`，`training_authorized` 均为 `false`。不从日志补造授权。

一项更正即使通过复核，也未指定哪份父版和哪套候选配置可以使用它。参考 [Execution-Bound Authorization](https://arxiv.org/abs/2612.00103) 将单次许可绑定精确请求；参考 [RFC 9943](https://www.rfc-editor.org/rfc/rfc9943.html) 区分签署、登记与核验。现有 [同机保管实验](spora-anchor-custody-20261216.md) 已表明仅靠同一设备上的回执无法排除整体回退。这里只复用设计思路，未实现外部透明服务，也不声称符合这些协议。

## 隔离流程

1. [研究模块](../spora/learning_execution_permit.py) 的 `reviewed_binding` 通过 `Review.snapshot` 核验生成见证、明确反馈和签署决定。只接受当前有效且不重复的 `(许可指纹, 反馈引用, 用途)`，排序后计算集合摘要。顺序改变不构成新集合，删去一项则不同。该摘要指授权来源集合，不是训练样本字节或抽样顺序的摘要。
2. `build_permit` 绑定上述集合、生成链头、反馈链头、决定指纹、使用账本头、父检查点、候选配置、用途、策略版本、生效区间及随机一次性编号。`sign_permit` 用独立于反馈复核的签署接口。调用者须核实用途与内容是否相符，模块不能判断审批本身是否合理。
3. `PermitUseLedger.initialize` 显式建库并产生随机首记录。登记时不自动重建缺失库。`consume` 用已有跨进程锁串行化合作写入者，在来源快照内重新验证当前依赖、保留的使用链头和签名有效期。先前版本的并发建表和 Windows 未释放连接问题通过复用已有账本、显式区分初始化和登记解决。一次性编号充当去重键，不以重新签发后变化的回执字节判重。每次成功都使同一旧账本头上的其他许可失效，需重新复核。
4. `verify_outcome` 将签署结果与调用者保留的使用记录和独立观测逐项比较。完成状态要求实际来源、候选、参数差异、回归结果的摘要；失败或中止时，未产生的后三项允许为空。结果记录不自动发布候选，不保证回归成绩合格。演练用不同临时密钥模拟签发和结果复核，不能证明权限域独立。

## 验证与边界

[新增 15 项测试](../tests/test_learning_execution_permit.py)覆盖用途与摘要替换、时间边界、重签、其他账本、撤回、更正、运行信号变化、抢占、重启、退回旧库、缺库和结果错绑等。连同原有相关模块共 87 项通过。额外重复双线程竞争 10 次，均只成功一次。并发测试针对合作写入者；跨进程锁由原有独立测试覆盖，不等于跨主机达成一致。

```powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_learning_execution_permit tests.test_spora_feedback_permission tests.test_spora_learning_eligibility tests.test_spora_feedback_review tests.test_spora_explicit_feedback tests.test_spora_generation_trace tests.test_spora_trace_checkpoint tests.test_spora_trace_anchor_rotation tests.test_spora_trace_witness tests.test_spora_trace_witness_process tests.test_working_checkpoint_lock
```

**仍缺的证据：** 调用方须可信地保留公钥、策略、时钟和最新链头。新建另一库不能复用许可，但复制相同历史并同时回退保管记录仍可能重复登记。登记后崩溃不应重发；尚无跨域登记确认或可信执行器。当前仅比较调用者传入的产物摘要，未证明真实加载了哪些字节，也未处理签署方给同一次执行出具相互矛盾结果的情形。

下一步只做一次合成演练：从固定父版、配置、拆分清单及实际样本重算输入摘要，在使用登记后模拟中断和恢复，检查重启不能重发，且结果必须对应实际输入和唯一登记。优先复用已有回执与恢复接口。正式学习继续等待独立保管与真实许可。
