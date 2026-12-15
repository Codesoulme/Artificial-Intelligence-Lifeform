# 横排和竖排能否随请求一起改变

2026-12-15。冻结 DeepSeek-R1-Distill-Qwen-1.5B。仅拟合独立方向参数，保留初始读出的文字选择及按钮分数。候选保持隔离。

## 起点和设计

[上一轮分项纠正](spora-ui-pointer-feedback-20261215.md)让排序筛选组的第 110、114、118 题从横排变为竖排，按钮顺序依然正确。相应的第 112、116、120 题刚好得到修复。两组抵消，6/16 的总分掩盖了变化。

借鉴 [ReGenUI-Bench](https://arxiv.org/abs/2612.18589) 的成对反转设计与[工具位置实验](https://arxiv.org/abs/2612.17348)，保持按钮不变只换方向，再交换两个按钮的次序。候选目录另做四种循环置换。以[对比激活](https://arxiv.org/abs/2312.06681)的均值差作对照，并参考 [SGPT](https://arxiv.org/abs/2202.08904) 比较请求内各位置的加权表示。这里没有修改骨干激活。

以初始读出为对照。48 条新增练习使用旧控件，64 条开发请求来自播放和字体两个目录，另有 8 条带方向词的文字题。每对都选对横竖才算方向通过，两次的按钮和顺序也正确才算整对通过。以下均为合成决策题，未验证点击执行或多轮交互。

## 对照结果

第一次只用新增练习，在第 21 层提示末位训练。均值差、成对差值回归和普通岭回归各通过 5/32 个方向对，原训练题分别降到 73、74、80 题正确。第二次加入原有 64 条双按钮练习，统一用 112 条拟合，对比不同位置的表示。

| 方向读出 | 方向通过 | 整对通过 | 明确请求 | 口语请求 |
|---|---|---|---|---|
| 初始 | 0/32 | 0/32 | 16/32 | 5/32 |
| 提示末位 | 0/32 | 0/32 | 16/32 | 5/32 |
| 原请求末位 | 5/32 | 2/32 | 17/32 | 6/32 |
| 原请求均值 | 11/32 | 8/32 | 24/32 | 7/32 |
| 按位置加权 | 12/32 | 7/32 | 22/32 | 8/32 |

原请求仅编码用户问题，权重由首词到末词线性递增，跳过补齐位置。第二轮各方案在原训练组均为 96/96。按位置加权在排序筛选题从 6/16 到 7/16，但丢失第 110、115、118、122、123 题。文字请求仍为 4/8。旧六道文字题均保持。

## 新目录复验

按方向通过数选择加权方案，冻结参数后再测旋转和翻转。40 条请求使用新措辞。控件名和完整问题均未出现在训练中，方向词有复用。

| 指标 | 初始 | 加权 |
|---|---|---|
| 方向通过 | 0/16 | 7/16 |
| 整对通过 | 0/16 | 4/16 |
| 明确请求 | 8/16 | 12/16 |
| 口语请求 | 2/16 | 2/16 |
| 仅文字 | 4/8 | 4/8 |

四个原本正确的交互请求变错。口语组有 11/16 选对方向，仅 2/16 同时选对动作及次序。下一轮优先分离动作含义与排列位置，对照只要求解释的请求，单独测文字加控件。以上题目已经看过，留作回归。

## 重现和限制

运行前备好[上轮的特征](spora-ui-pointer-feedback-20261215.md)。第二次采集时合并进程在第三组退出，未留下完整结果，单独运行成功。两次采集的三组统计和预测摘要全部一致。跨进程复核重新拟合参数并比较保存的结果，仍共享实现和本机特征。

```powershell
$base = 'runs/research/spora-ui-pointers-20261215'
$out = 'runs/research/spora-ui-layout-replay'
.venv/Scripts/python.exe -m scripts.capture_spora_ui_layout_pairs $out
.venv/Scripts/python.exe -m scripts.audit_spora_ui_layout_pairs $base $out "$out/pilot"
.venv/Scripts/python.exe -m scripts.audit_spora_ui_layout_pooling $base $out "$out/pooling"
.venv/Scripts/python.exe -m scripts.audit_spora_ui_layout_transfer $base $out "$out/transfer"
.venv/Scripts/python.exe -m scripts.audit_spora_ui_layout_pairs $base $out "$out/pilot" --verify
.venv/Scripts/python.exe -m scripts.audit_spora_ui_layout_transfer $base $out "$out/transfer" --verify
```
