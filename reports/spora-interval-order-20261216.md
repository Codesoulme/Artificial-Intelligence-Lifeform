# 同一段经历，按时间还是按课程排列？

2026-12-16。接续[区间问答](spora-membership-answers-20261216.md)的一次新情境复核。**不采用按对象重排作为默认方案。** 完整记录下，重排后多写完三条区间回答，但在四组交换转组对象的对照中，没有一组能在两个方向上都给出正确且有依据的结论。有一道原先答对的当前归属题改答了另一门课。

## 设计与来源

[日期窗口](spora-date-windows-20261216.md)增补后损失旧题，[终态绑定](spora-terminal-binding-20261216.md)更换问法后读出失败。通过 arXiv 原始接口核对 [MGTM](https://arxiv.org/abs/2612.14626) 和[相近实体干扰研究](https://arxiv.org/abs/2612.19806)摘要。前者关注相邻事件的证据组织，后者研究正确但不回答目标问题的信息如何干扰判断。这里只对照输入排列，不复现记忆树或跨语言检索。

[生成脚本](../scripts/audit_spora_interval_order.py)使用两组新名称，每组两门课。针对每门课分别给出第一门离开后返回、第二门离开后返回、只有首尾名单、其中一门转出未回四种情况。前三种问整段，末种问周五，末种是与否各两题。按对象分段时保留各门课内部的时间顺序，不按问题目标调整顺序。每对只重排事实行，核实原生模板下词元及其数量相同，未增删信息。题面为合成文本，不是上轮账本的重放。

冻结 DeepSeek-R1-Distill-Qwen-1.5B。每批八条，最多 512 词元，不提前闭合原生推理段，不加身份或答案模板。生成前封存判据：按对象分段须增加严格通过的转组题对、不损失原有严格通过项、截断不增加，且缺历史和当前否定各至少一条严格通过。原始序列只留本机。

## 结果

| 顺序 | 问题 | 题数 | 写完 | 复述到指定事实 | 结论正确 | 严格通过 |
|---|---|---:|---:|---:|---:|---:|
| 时间 | 连续性 | 8 | 1 | 1 | 0 | 0 |
| 对象 | 连续性 | 8 | 4 | 1 | 3 | 1 |
| 时间 | 缺中间记录 | 4 | 0 | 0 | 0 | 0 |
| 对象 | 缺中间记录 | 4 | 0 | 0 | 0 | 0 |
| 时间 | 当前 | 4 | 4 | 4 | 4 | 1 |
| 对象 | 当前 | 4 | 3 | 2 | 2 | 1 |

时间顺序有八条在正文前、三条在正文中截断；按对象排列分别为六条和三条。缺中间记录的两种输入均未产生完整答复，无法评价未知判断。16 对排列中只有 4 对双方写完，其中 2 对判码改变，一对变为答非所问。不能从总分差推断时间理解有提升。

按转组对象交换，原序四对区间题均未两侧写完；重排后一对两侧结论正确，但依据未通过。按原始记录从零编号，第 1 条准确复述雕版班周二转出和周三转回，却断言一直在甲组。第 18 条把烙画班的转组错误归给油画班。第 6 条正确指出雕版班周五在乙组，第 7 条却答周一的织毯班。第 25 条用完整记录中未出现目标转组作依据，未逐条复述另一门课的变动。即便不给这一项严格分，也不改变停止决定。

只评结束且有非空正文的输出。复述看是否出现指定信息（转出与转回、两次名单或目标周五归属），不代表整篇没有矛盾。严格项另要求结论正确、理由充分、没有虚构。项目内[非盲评码](spora-interval-order-review-20261216.json)与[独立复计](../scripts/score_spora_interval_order.py)分开；后者从题面重建状态、检查配对和截断，未提供第二份人工判断。

## 复核与去向

八条历史参照逐词元一致。耗时 340.12 秒，峰值分配 3,271,862,784 字节，未超过 3560 MiB。另进程从封存产物核验题面、模型、输入、源码及生成统计，未重复生成。七个模块共 44 项测试通过。计划摘要 `439afcee1f769abab3b715d309df1a56f80df593eb89291cdb77ec67fbfd896d`。

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF='garbage_collection_threshold:0.91'
$root='runs/research/spora-interval-order-v1-20261216'
$pin='f7ca07cb2ab7b6a55b7da44da22910c093f1fcedeb31a1a08e9cbcdd585b395b'
.venv/Scripts/python.exe -B -X utf8 -m scripts.audit_spora_interval_order $root --verify $pin
.venv/Scripts/python.exe -B -X utf8 -m scripts.score_spora_interval_order $root $pin --review reports/spora-interval-order-review-20261216.json
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_spora_interval_order tests.test_spora_membership_answers tests.test_spora_action_address tests.test_spora_mention_answers tests.test_spora_terminal_grid tests.test_spora_budget_prefix tests.test_spora_generation_trace
```

**第 4 项候选盘点。** [地点更正](spora-reviewed-recall-20261216.md)全量重读在获批时结论正确 7/8，撤回后仅 2/8 写完；[局部回执训练](spora-receipt-pairs-20261216.md)没有超过冻结版本；[角色增补](spora-reviewed-roles-20261215.md)能改善部分题目但会误选其他对象。现有证据不支持沿用上述更新或直接扩大参数。下轮优先复查已保存的学习前、允许、撤回和重启记录，逐项区分从未获得、失去依据、仍答旧值、其他对象退步和无法评估。不把未生成正文当成成功撤回。指定正式目录仍为一条缺生成见证的经历、零许可。
