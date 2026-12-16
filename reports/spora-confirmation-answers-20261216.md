# 更正已撤回，回答仍会报出人名吗？

2026-12-16。接续[模拟纠错](spora-roster-corrections-20261216.md)。参考 [AfterDeleteBench](https://arxiv.org/abs/2610.31366) 的成对暴露对照、[Beyond Source Records](https://arxiv.org/abs/2612.06827) 对后续行为的测量及[来源撤回研究](https://arxiv.org/abs/2612.12564)的依赖分析。本轮独立输入，每次问当前确认单，冻结 DeepSeek-R1-Distill-Qwen-1.5B。没有跨请求的模型状态，不能从同名输出推断参数记住了撤销的信息。

## 封存记录

[主实验](../scripts/probe_spora_correction_answers.py)从原账本逐个重建已更正、已撤回、再次确认后换版三种时点。输入保留当时名单和原记录，对照不提供确认单、固定展示首次更正、展示当前确认结果。当前结果由程序查询，失效时填“未确认”。重复文本只生成一次，108 次观察对应 50 个不同输入。全词表贪心，16 词元内第一句，无截断。任务为单独续写，无对话身份设置。

更正有效时，严格短答从只看原文的 1/12 到提供确认的 6/12。另用底层分词器解码，逐条检查唯一提及的姓名，和正确人选相同的分别为 7/12 和 9/12。原文组看不到确认单，只是对照。更正撤回 12 条、位置失效 10 条，在提供当前结果时均报出方舟，分别有 6 条和 5 条与初次确认相同。直接姓名换版后仍有效的 2 条只答对 1 条。登记正确不能保证生成正确。

## 新材料复核

[独立交叉](../scripts/check_spora_confirmation_views.py)选两项新职责，四对姓名含原一对，交换名单顺序与原记录中的人选，分别提供两种人名和未确认。比较完整文本、删原记录、只看确认单三个条件。共 162 次不同输入，均未截断。下表按不同输入计数。严格要求去空白与末尾句号后恰好等于目标。内容列来自[事后复核](../scripts/audit_spora_confirmation_text.py)，只识别本批实际出现的主谓短句和常见前缀，并检查未匹配文本。不能推广为开放答案评分器。

| 证据 | 明确人选严格 | 明确人选内容 | 未确认严格 | 未确认内容 |
|---|---:|---:|---:|---:|
| 完整 | 55/64 | 56/64 | 0/32 | 0/32 |
| 名单和确认单 | 25/32 | 26/32 | 1/16 | 3/16 |
| 仅确认单 | 7/16 | 16/16 | 0/2 | 1/2 |

完整文本未确认组有 26 条报一人，6 条报两人。仅确认单时，未确认组只剩两个不同问题。引导回答未确认，包装却生成名单外的李明。只数名单内姓名会漏掉这一条。三个条件按完整材料配对时，没有一组三种状态都满足严格短答。原始实验和复核的峰值张量分别为 3,101,915,136 和 3,100,486,144 字节。两批均跨进程复算一致。含[新测试](../tests/test_spora_confirmation_views.py)共 190 项通过。

```powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
.venv/Scripts/python.exe -B -X utf8 -m scripts.probe_spora_correction_answers runs/research/spora-correction-answers-v1-20261216 --verify e8b7a1566249158a29037e97838fb038d8dd3dcc6569cf03df4aea4df853a8ee
.venv/Scripts/python.exe -B -X utf8 -m scripts.check_spora_confirmation_views runs/research/spora-confirmation-views-v1-20261216 --verify 3841bc030f2105dff815e032e0539780dd6a8e285567ff4abb3a5c53342e5eda
.venv/Scripts/python.exe -B -X utf8 -m scripts.audit_spora_confirmation_text
```

## 训练安排

复查[时刻更新方向](spora-receipt-transfer-20261216.md)、[名单可见仍虚构](https://arxiv.org/abs/2612.15508)与 [DISCERN](https://arxiv.org/abs/2611.15729) 的原始摘要。借鉴证据充分性和内容双侧评估。计划仅用新合成材料，单一局部候选，保留原文和确认的冲突，三种结果成组等权监督。固定独立姓名、职责与改写，比较父版和候选的自由生成。禁止训练旧回归、默认应用、真实经历写入和由得分自动发布。
