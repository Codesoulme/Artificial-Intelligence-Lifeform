# 已登记的学习实验中断后，哪些结果可以确认？

2026-12-16，第 2、4 项合成演练。**一次登记不是一次完成。** 登记后尚未执行的分支保持未决；已有产物但未登记回执的分支，只有在收到匹配的签名结果并重算通过后才确认；已经登记结果的分支只读恢复。三支均未重发。没有训练、发布或写入正式经历。

## 为什么复核实际输入

[上一轮](spora-learning-execution-permit-20261216.md)能验证调用者提交的摘要，却无法据此确认实际读取的样本。参照 [SLSA Build Provenance](https://slsa.dev/spec/v1.2/build-provenance) 对外部参数与实际依赖的区分，以及 [in-toto Statement](https://github.com/in-toto/attestation/blob/main/spec/v1/statement.md) 对具体产物的摘要绑定，不宣称实现其协议。[故障注入研究](https://arxiv.org/abs/2611.23353)将重复效果和恢复成功分开；[证据引导的恢复](https://arxiv.org/abs/2610.41453)区分底层事实与可确认的终态。结合[界面中断实验](spora-ui-interruption-20261216.md)，保留查不到结果就不重发的行为。界面会话针对真实动作归属，不能直接充当学习回执；这里沿用原使用账本和签名验证器。

[隔离回放](../spora/research_learning_replay.py)只接受固定格式的合成材料。父版是带一项无关记录的查找表，不是 DeepSeek 权重。一个合成问题和一条更正通过临时生成见证、明确反馈和复核决定建立联系。读取父表、配置、拆分和样本后保留不可变字节。父表单独计算摘要，后三份文件按各自角色和实际字节摘要绑定到候选配置。来源集合和样本顺序分开核对。登记时在[许可模块](../spora/learning_execution_permit.py)持有的同一快照中核对问题和更正原文，不能只交摘要。实验用途使用专属的一次性账本；其他用途保留原有连续登记行为。

实验输出是精确更正表、空参数差异和一致性检查。核验时用同一算法重算并比较实际产物字节，另验签名、使用事件、来源集合和保留的链头。只验证重放一致，不代表独立模型评估或泛化成绩。账本没有存入原始问题、反馈或表内文字。

## 进程中断结果

每支均使用新的临时目录。父进程先收到使用链头与临时结果公钥；第三支还保留最新终态链头。子进程通过 `os._exit` 退出。恢复入口不接收退出码或分支名称。

|退出位置|退出码|重开后首次查询|后续证据与结果|最终事件数（含初始记录）|
|---|---:|---|---|---:|
|登记后，生成产物前|41|未决|无产物，仍未决|2|
|写入产物和签名文件后，登记结果前|42|未决|读回三份文件并核验迟到回执后完成|3|
|结果与最新链头均已保存|43|完成|两次复核都未追加事件|3|

每支只有一条使用事件。第一支没有完成，不能以无重复为由计为成功。两份独立签发的结果争用同一位置，只能登记一份；同一份重查返回原链头。替换文件、给错配原文重新签名、仅传摘要、改变回执或产物、使用旧链头均未获确认。另核对已登记后改写父表不会改变留存的输入，重读变更后的文件不能复核旧实验。

[新增 8 项测试](../tests/test_learning_replay.py)，连同上轮回归共 12 个模块、95 项通过。

```powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_learning_replay tests.test_learning_execution_permit tests.test_spora_feedback_permission tests.test_spora_learning_eligibility tests.test_spora_feedback_review tests.test_spora_explicit_feedback tests.test_spora_generation_trace tests.test_spora_trace_checkpoint tests.test_spora_trace_anchor_rotation tests.test_spora_trace_witness tests.test_spora_trace_witness_process tests.test_working_checkpoint_lock
```

## 边界与接续

同机临时密钥和进程间传递不等于独立保管；未模拟断电、提交后最新链头丢失、整库与凭据同时回退或恶意执行器。恢复只核对历史事实，不授予再次执行的权利。没有可信完成证据时保留未决。正式目录复查仍为 `unverified_source`，`training_authorized=false`。停止扩展这组模拟，不重复制造授权记录。

下一步回到[撤回预告](spora-withdrawal-forecast-20261216.md)的能力缺口：判断稳定不等于正确。先查已有单元的输出覆盖，分开统计“选错了可用单元”和“所有可选输出都不对”。上界只作诊断，不能把正确标签交给运行时选择器。
