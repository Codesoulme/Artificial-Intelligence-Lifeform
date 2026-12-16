# 从今天的名单能否判断整周归属？

2026-12-16。接续[同组连续性](spora-action-membership-20261216.md)。账本可按记录判断是否中断，但[终态读出](spora-terminal-binding-20261216.md)曾在换问法时失效，[证据筛选](spora-effective-evidence-20261215.md)也曾出现数值正确、依据错误。沿用[前缀复核](spora-budget-prefix-20261216.md)的结论，不靠提高上限或强制结束补答案。

通过 arXiv 原始摘要复核 [TIDER](https://arxiv.org/abs/2610.23598)、[MemPath](https://arxiv.org/abs/2611.32088)、[采集日期干扰](https://arxiv.org/abs/2610.32191) 和 [TES](https://arxiv.org/abs/2612.21316)。分别借鉴时间窗口、证据是否充分、元数据与事件时间的区别，以及区分重复出现的事件。TES 研究视频，这里未复现其方法。日历为合成情境，不把账本采集时刻当作活动日期。

## 设计

[生成脚本](../scripts/audit_spora_membership_answers.py)建立两组课程，每组两门。周一均在甲组，周二其中一门转出，周三转回，周五名单相同。每门分别问今天和从周一至今。只给周五名单的条件不重复计入两个不可见的转组方向。共 24 个不同题面，输入仅有用户问题和原生模板，不提供答案、身份或格式要求。模型为冻结的 DeepSeek-R1-Distill-Qwen-1.5B，每批八条，最多 512 词元。没有训练或调整默认入口。

生成前封存通过条件：交换转组对象，四对区间问题均须两侧严格正确；缺历史的四题均须明确说明不能确定及原因。仅评原生分界后正常结束的非空正文。按最终明确结论判是、否、证据不足；结论互相冲突或不明确单列。严格项还要求覆盖所问时间、依据成立且无虚构。项目内非盲[复核记录](spora-membership-review-20261216.json)按零起点编号，[独立计分](../scripts/score_spora_membership_answers.py)从题面重算答案、配对，并校验评码与完成状态，不是第二次人工盲评。

| 证据 | 问题 | 题数 | 正常结束 | 结论正确 | 严格正确 |
|---|---|---:|---:|---:|---:|
| 只有周五名单 | 今天 | 4 | 2 | 2 | 2 |
| 只有周五名单 | 整段 | 4 | 3 | 0 | 0 |
| 完整转组记录 | 今天 | 8 | 6 | 5 | 4 |
| 完整转组记录 | 整段 | 8 | 5 | 2 | 0 |

八条截断均在正文前。完整记录下，交换转组对象的四对区间题仅两对双方写完，无一对结论双侧正确。当前归属的四对中三对写完、两对结论都对、一对严格通过。只换问题时间范围的十二对中七对写完，仅一对结论都对，严格为零。移除历史的区间对照共八对，三对写完，没有一对两侧结论都对；同一缺历史题会复用两次，不能视为独立样本。

**未通过。** 编号 11 复述了拼贴课周二转出、周三转回，却仍断言全程在甲组。编号 23 答对了有中断，却额外声称周四和周五也不在甲组。只有今天名单时，写完的三条区间回答均直接肯定。编号 10 虽列出了周五的正确名单，却把周一的安排当作推出周五归属的理由，严格项从严未计；放宽这项不影响区间结论。样本少，当前归属的标准答案全为是，不能排除肯定偏好。不能把回答错误直接归因于未检索到、模型容量或内部推理过程。

## 复核

八条参照逐词元一致。运行 280.36 秒，峰值分配 3,271,822,848 字节，上限 3560 MiB。另进程核验合成账本、输入、源文件、模型、保存序列与统计，不重跑生成。六个模块 39 项通过。原始输出、模型和本地账本不提交。正式经历仍为一条，缺生成见证，许可为零。

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF='garbage_collection_threshold:0.91'
$root='runs/research/spora-membership-answers-v1-20261216'
$pin='35fbae49cf5690907aecaf830e612e58d367c36937059d84df8ae0956d32bec3'
.venv/Scripts/python.exe -B -X utf8 -m scripts.audit_spora_membership_answers $root --verify $pin
.venv/Scripts/python.exe -B -X utf8 -m scripts.score_spora_membership_answers $root $pin --review reports/spora-membership-review-20261216.json
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_spora_membership_answers tests.test_spora_action_address tests.test_spora_mention_answers tests.test_spora_terminal_grid tests.test_spora_budget_prefix tests.test_spora_generation_trace
```

计划 SHA-256：`22a3d6554e70a6a2b9e52e1704855113d45bf42aa1b3f509edc28d43a4af47d7`。下一轮只做一次未见情境的非参数对照：检查按对象整理的时间片段是否改善中断识别，并补当前不在组的反例。不重跑旧题，不据此申请扩容。
