# 满页分段的自然回答对照

承接[首步正倒序](spora-history-split-pairs-20261218.md)。复查[干预指标](https://arxiv.org/abs/2309.16042)、[行为反事实](https://arxiv.org/abs/2610.30630)和 [SamePath](https://arxiv.org/abs/2612.11575)原始摘要。开头的选择可能与答案脱节，按设备单独验证。第 2 项只读复查仍为 `unverified_source`，只用合成记录。

复用相同的四组、四个条件、两处读点、原读与校正。CPU 重建已绑定页面，GPU 用全驻留冻结模型解码，每一步核对地址和读点，只替换读入向量。固定原问题、原模板、贪心上限 96 词元。不给候选、结束标记或答案前缀。另起进程反转组、条件与模式，逐项一致再评分。终止后按结束思考标记后的独立饮品名或“第41条记录中提到的饮品是…”完整句判定，允许尾部句末标点。未自然结束算截断，无法严格解析算未决。分别报告基准与目标双侧正确、无关变化和失败数。题目位置外部指定，四组沿用茶与豆浆这同一对，成绩与人物问题分列。原权重不变。

## 配对复验

按 `ca4a1521` 预登记。[采集器](../scripts/history_split_answers.py)正倒序各 32 条，逐项一致。峰值分配均为 3617536000 字节，峰值预留 3825205248 字节。[独立评分](../scripts/score_history_split_answers.py)对照 CPU 档核对问题、矩阵、地址、校正后的两个读点输入，按终止情况与答案正文重新评分。只记录预填充和第一个单词元步骤的读值摘要，后续各步在运行时逐步检查。CPU 和 GPU 的原始矩阵乘法结果不要求跨设备逐位相同。

| 路径 | 正确 | 截断 | 未决 | 目标改动后序列变化 | 无关改动后序列变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始 | 0/16 | 16 | 0 | 4/4 | 6/8 |
| 分段 | 0/16 | 4 | 12 | 4/4 | 0/8 |

两种路径均为 0/4 对双侧答对。分段减少了无关变化，但所有该答茶的样本都在 67 词元自然结束，答案均为“根据提供的信息，第41条记录提到的饮品是咖啡。”这 12 条严格解析未决，人工对照正文全部错误。另 4 条豆浆均截断。分段组只有两条不同序列，原读有 13 条。不能把稳定输出或提前结束当作有效记忆。保留人物组原成绩。

## 复现

```powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
$env:TMP=$env:TEMP="$PWD/runs/research"
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$a='runs/research/history-split-answers-20261218-a.json'
$b='runs/research/history-split-answers-20261218-b.json'
.venv/Scripts/python.exe -B -X utf8 -u -m scripts.history_split_answers $a
.venv/Scripts/python.exe -B -X utf8 -u -m scripts.history_split_answers $b --reverse
.venv/Scripts/python.exe -B -X utf8 -m scripts.score_history_split_answers $a $b
```

保留本机档案，复跑换新输出名，若只有对应断点可追加 `--resume`。运行需 CUDA 和上轮封存的 CPU 档。采集与摘要只用于同机复核，不提供独立签名。

## 后续诊断约定

第 2 项只读复核仍缺生成见证。重查[固定回答干预](https://arxiv.org/abs/2610.30630)、[答案形成位置](https://arxiv.org/abs/2612.08932)和[早期表征](https://arxiv.org/abs/2612.09047)摘要。用已归档的第一组分段基准，验证 12 个自然结束序列相同。保留该次记录在“咖啡”前自然产生的 64 个词元，单次前向比较不读记忆、原读、分段的下一词排名及茶相对豆浆、咖啡的分差。四组各测基准和替换目标，重放前缀不含这三种饮品词元，若包含则报告并停。核对基准是否仍首选咖啡，正倒序复验。仅用于定位同一文字下的内容偏差，单次计算可能不同于逐词元生成，不能将条件概率作答题成绩。
