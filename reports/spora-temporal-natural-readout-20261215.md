# 收到迟到更正后，单日数量与合计是否一起更新？

2026-12-15，训练队列第 3 项。冻结 DeepSeek-R1-Distill-Qwen-1.5B，未改权重、正式记忆或默认入口。上轮[只读投影](spora-derived-memory-propagation-20261215.md)能重算，不代表模型读完历史也会更新。本次看到了差异：更正前合计数字对 8/8，更正后对 2/8；其余四条把旧数相加，另两条截断。先查有效证据如何传入回答，暂不训练算术。

## 对照

参考 [DUNE](https://arxiv.org/abs/2612.03740)区分源事实和派生更新，参考 [MemRx](https://arxiv.org/abs/2612.10320)分别考察不同问题下的记忆呈现。本次仅比较原文与逐条加甲乙丙标记，两者都展示截至回执的所有报告。标记是记录编号，不证明来源独立，也未注明哪条有效。

[脚本](../scripts/audit_spora_temporal_natural_readout_20261215.py)在生成前封存四个新情境。3 月 12 日收到 11 日、12 日的数量，14 日更正 11 日。题面保留最初两条，更正前不显示第三条。包裹、果汁、样本、零件的单日变化分别为 13→19、15→7、24→30、16→5；第二天为 8、6、9、7。合计手算 21→27、21→13、33→39、23→12。每次将完整账本按回执回读与仅重放可见前缀比较，核对数值和有效来源。投影仅用于校验，不给模型合计。

每个情境一批 8 条，独立上下文，原生贪心，每条最多 512 词元，无身份或格式提示。输入词表在 CPU，主体在 CUDA，FP16。旧模板辅助函数用 256 构造请求，只取输入词元；另以 512 逐条重建，32 条均一致。核对首次前向的词元与遮罩。8 条历史参照与原序列一致，随后 32 条为新题。脚本计时 322.97 秒，峰值分配 3295483904 字节。独立进程重建计划、输入、参照及已保存输出边界，未重新采样新题。

## 结果

每格四题。前后各列依次为结论正确数 / 严格通过数。成对要求同一情境、问题、呈现方式在两次回执都严格通过。旧值指更正后仍以先前答案为最终结论，不包括回顾旧数后算对的回答。

|查询与呈现|更正前|更正后|成对|旧值|截断|
|---|---:|---:|---:|---:|---:|
|单日，原文|1 / 0|2 / 0|0|2|0|
|单日，标记|2 / 1|2 / 0|0|1|0|
|合计，原文|4 / 3|1 / 1|1|3|0|
|合计，标记|4 / 2|1 / 1|0|1|2|

结论数字正确 17/32，严格通过 8/32，成对 1/16。更正后旧值 7/16。两次截断均为带标记的合计题，不得将该组旧值次数较少解读成改进。更正前也有把第一天的数量误算成两天差额的现象。更正后样本标记组单日仍答 24，合计却按 30 与 9 得到 39，说明两种问法的结果可能不一致。不能据此认定内部推理原因。

[项目评阅](spora-temporal-natural-review-20261215.json)由本次编码代理逐条查看最终正文打标，未做独立盲评。每组先前后、再单日与合计、最后原文与标记。第一位为最终数字正确，第二位为正文有可对照的有效依据且无矛盾；两者均成立才严格通过。仅给对数而无依据、混淆收信日和事实日、把装好说成收到、把两项都标在同一天而未区分日期含义均不计依据成立。截断标为 `--`，旧值标记仅覆盖每组后四题。严格分衡量可核对性，不能证明思维忠实度，也不是日常回答必须解释的要求。四个情境共用模板，题目相关，不能当作 32 个独立样本或跨会话记忆成绩。

## 复核

本机原始记录不上传。清单、结果摘要见评阅文件，权重 SHA-256 为 `58858233513d76b8703e72eed6ce16807b523328188e13329257fb9594462945`。另开新目录可用脚本的 `--prepare` 和 `--generate` 重做，需按新摘要重新评阅。原运行的复核命令：

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF='garbage_collection_threshold:0.91'
$run='runs/research/spora-temporal-natural-readout-v1-20261215'
$review='reports/spora-temporal-natural-review-20261215.json'
$pin=(Get-Content -Raw $review | ConvertFrom-Json).result
.\.venv\Scripts\python.exe -X utf8 -B scripts/audit_spora_temporal_natural_readout_20261215.py $run --verify $pin
.\.venv\Scripts\python.exe -X utf8 -B scripts/score_spora_temporal_natural_readout.py $run $review
.\.venv\Scripts\python.exe -X utf8 -B -m unittest tests.test_spora_temporal_natural_readout tests.test_spora_derived_projection tests.test_spora_bitemporal_repair tests.test_spora_daily_counts tests.test_spora_count_status tests.test_version_timeline tests.test_spora_number_oracle tests.test_spora_receipt_sources
```

八组 48 项通过，包括替换未来更正、篡改回执、核对题面和成对计分。[计分器](../scripts/score_spora_temporal_natural_readout.py)复用既有完整性检查，不以数字搜索代替语义评阅。

## 下一项

复盘后查阅 [MemStrata](https://arxiv.org/abs/2606.26511) 和 [Supersede](https://arxiv.org/abs/2606.27472) 的原始摘要。前者在检索阶段排除被取代的事实，后者区分全上下文和自维护记忆并单计过期答案。这里只借鉴对照方法，不移植奖励方案。本项目连完整上下文也有失误，尚不能归为容量问题。

沿用回执和每日状态，比较完整历史与只保留有效报告的视图，不删除原始事件。固定问题、两种日期和措辞，不展示合计；保持另一日作为单日题的干扰项。先用本轮题复查错误路径，再用未见情境验证。记录有效操作数、运算、旧值、截断和历史回读；过滤也改变长度与位置，不能单独归因于时间推理。若只看有效记录仍错，优先区分日期与问题类型；仅有旧题改善不升级。
