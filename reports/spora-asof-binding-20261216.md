# 从同一本登记簿查两个人更正前后的数量

2026-12-16。冻结 DeepSeek-R1-Distill-Qwen-1.5B 的新题答对 8/16。能在两个时点都答对的只有 2/8 人。5 题的答案等于所问人另一个版本的值。即使去掉合计，版本选择仍然容易出错。

## 方法

接续[上轮反例](spora-revision-views-20261216.md)，参考[时间泄漏审计](https://arxiv.org/abs/2611.30289)区分事实日与证据可用日，参考 [MGTM](https://arxiv.org/abs/2612.14626)保留相邻记录。每份合成登记簿包含两个人 4 月 5 日的数量，4 月 6 日首次登记，4 月 8 日分别更正。四个数量互异。四本登记簿覆盖初次和更正时两人先后顺序的四种组合，每种只出现一次，与题材、姓名、数量混杂，不能估计独立的顺序效应。

每本四问，共用同一份完整记录，交叉更换姓名和截止日。模型在两种查询下都能看到更正，测的是回顾时选择对应版本的能力。真实的事前预测应另行屏蔽未来记录。`RepairBook` 在相同账本头上按截止日取值，另用当时的事件前缀核对来源。问题和账本均由实验生成。未使用真实经历。

## 首答结果

|截止日|正确|同一人另一版|另一人任一版|其他数字|截断|
|---|---:|---:|---:|---:|---:|
|4 月 6 日|4|2|0|0|2|
|4 月 8 日|4|3|0|1|0|

完整答案中只认唯一框选整数，未要求模型按格式输出。每个问题独立生成，上限 512 词元。按同一时点两个人都答对计 2/8，按同一个人两个时点都对计 2/8。四问全部答对的登记簿为 0/4。若知道人物却始终取最初或最新一版，也能得到 8/16，但跨时间答对 0/8。没有按另一人的数字单独作答，仍有一次混合了两个人的值。

事后核对最终正文，以下位置从 0 开始，批次由结果文件锁定。小岩在 `b[1]` 和 `b[3]` 的原值和更正值正好答反。`b[7]` 将两人不同版本的数量相加，得到 64。`b[5]` 虽然答对原值，却把 8 日的更正说成了 6 日的事。数字分数不含理由忠实度。这是项目内复查，未做独立盲评。

事后只给[现有查询解析器](../spora/research_version_timeline.py)最后一行问题，16 次均未得到查询。它支持部分含收到资料等措辞的问法，本组只有一种截止日句式，不能推断通用覆盖率。此次生成没有调用它。下一步参考 [TIDER](https://arxiv.org/abs/2610.23598)把时间定位单独评估，再按 [MemRx](https://arxiv.org/abs/2612.10320)将证据与答案分开计分。使用新句式、跨日更正、显式无答案和旧例回归，先测定位，再决定是否接入生成。

## 复核

首次准备时实验记录漏写三个可空字段，在封存前被校验拒绝。补齐后按下列计划运行一次。8 条旧参照逐词元复现，独立进程核对问题、提示、批次、完成状态和数字评分。含[专项](../tests/test_spora_asof_binding.py)的 41 项测试通过。用时 215.61 秒，峰值分配 3,378,257,920 字节。未改变权重或默认路径，原始序列只存本机。

计划 `1a825c504d9dd85b88f93b28db2a338176ae10569a0c648226f6863594d231bc`。结果校验命令如下。

```powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
$env:PYTORCH_CUDA_ALLOC_CONF='garbage_collection_threshold:0.91'
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.audit_spora_asof_binding runs/research/spora-asof-binding-v1-20261216 --verify 48c9c921ac9451209e2bb56fb1f31adf63bb477ee0fd29ad7d4eaddde86da2be
.\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_spora_asof_binding tests.test_spora_revision_views tests.test_spora_date_roles tests.test_spora_bitemporal_repair tests.test_spora_derived_projection tests.test_spora_receipt_sources
```
