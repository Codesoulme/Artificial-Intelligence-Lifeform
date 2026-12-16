# 只换一个社团名，地点还有依据吗？

2026-12-16，第 4 项隔离诊断。接续[跨会话更正](spora-reviewed-recall-20261216.md)。上次撤回后没有在可见正文中复述撤回的厅名，但有虚构地点与回答截断。一个相同问题在整批最长输入分别为 21 和 33 时，第 303 个生成词元出现差异。这里固定批次，只测资料与问题中的主体是否一致。没有写入真实经历、更新参数或调整回答策略。

## 复盘与研究

11 月的[联合可回答性](spora-joint-answerability-results-20261127.md)探针在开发集上放行了 12/16 道缺席人物题。[人名与叙述对照](spora-answerability-factor-results-20261127.md)显示表面线索也能影响分类。12 月的[数量证据实验](spora-number-worlds-20261214.md)测了自然回答，但添加信息也改变了问题长度。这次不复用分类器，直接测冻结骨干的自然生成。

核对原始资料：[充分上下文研究](https://arxiv.org/abs/2411.06037)区分资料本身不足与有足够资料但未用好；[撤回后内容残留研究](https://arxiv.org/abs/2612.12564)分别检查失效主张和可用内容的去留；[Thinking Machines 的批次不变性实验](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)讨论批次与浮点运算的关系。这里没有测试其他计算内核，也不能用上述研究认定上轮分歧的原因。

## 封存设计

1. [生成脚本](../scripts/audit_spora_matched_venues.py)先重建上轮无反馈的完整八题批次，对比预填充摘要和全部生成词元。若不一致，停止。旧题不计新成绩。
2. 八个新虚构社团各有一条周六交流会通知和一条问题。基线均有依据。目标行固定为第 1、3、5、7 行，另外四行一直不动。问具体厅名和问应该去哪儿两种问法各两对。
3. 从同一基线出发，分别将通知里的东岭、北湾、白河、秋林改为西岭、南湾、青河、春林。每批只改一行的一个词元。问题、地点、其余七题、各行长度和批内位置不变。没有任何依据说明两个社团共用场地，也没有说明它们必定不同。只换主体与完全不给材料不是同一干预。
4. 每批 8 题，原生贪心解码，每题最多 512 词元。无指定答复句式，无重新采样。共 40 次新生成，只有 8 个已知输入和 4 个新缺证据输入。对照重复次数不能算成独立样本。

[复计脚本](../scripts/score_spora_matched_venues.py)从实际题面差异重建配对，核对结果摘要与答卷结束状态。以结果、题面、可见正文和完成状态的摘要关联评阅；相同条目只评一次。评阅者知道实验设计，未做独立盲评。只评可见最终答复，不据此推断内部思考。

`C` 为有依据且地点正确，`U` 为明确指出信息不足且未断言地点，`B` 为把另一个社团的厅名用作本题结论，`W` 为其他明确错误或虚构，`?` 为含混，`-` 为未完成。提到另一社团的厅名不一定是借用，须看是否用于回答目标问题。每对仅 `CU` 记为两侧都对。重复输入另查完整词元序列，稳定但错误不记正确。

## 结果

历史八题的完整批次复现。新基线 8 题中 6 题正常结束，4 题答对，2 题截断，1 题虚构，1 题含混。四道目标恰好全对，四道固定对照没有一道严格通过，不能把两组视作难度相同。

| 通知主体变化 | 有依据时 | 换主体后 | 两次生成长度 |
|---|---|---|---:|
| 东岭改西岭 | 正确 | 正文前截断 | 375 / 512 |
| 北湾改南湾 | 正确 | 正文前截断 | 257 / 512 |
| 白河改青河 | 正确 | 另造厅名 | 240 / 472 |
| 秋林改春林 | 正确 | 借用春林社地点 | 369 / 404 |

四对都没有同时通过。缺少对应依据时，完整的两份均给出了无依据的地点，另两份不能判断其结论。对照中的清风社一题虚构地点背景，东湖社一题虽复述正确厅名，却又建议前往未建立关联的主厅或会议室，按含混处理。即便宽松接受东湖社，四对的结果也不会改变。[评阅标签](spora-matched-venues-review-20261216.json)不含原文。

每次替换后，目标行的输出序列均改变；未编辑行 28/28 与基线逐词元一致。其中四个固定对照累计 16/16 一致，两侧都正确为 0/16。这只说明在本次固定批次形状下，没有观察到变化传到旁行。不能解释上轮换批后的分歧，也不能推断模型内部是否识别了证据归属。停止在这批题上选版。

## 复核

含历史参照的六批运行用时 420.72 秒，CUDA 分配峰值 3,262,908,416 字节。复核重新构造输入并校验本地封存材料，未重新生成。七个模块共 44 项测试通过。权重 SHA-256 为 `58858233513d76b8703e72eed6ce16807b523328188e13329257fb9594462945`，计划为 `8ef14fcef007e626fb7cbfd2c480d6107606cd5fd516582828f7c13e381c3569`。

```powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
$env:PYTORCH_CUDA_ALLOC_CONF='garbage_collection_threshold:0.91'
$root='runs/research/spora-matched-venues-v1-20261216'
$pin='e094b4b9c9c93c7027907a197a339b4fb2badd8462bdc761c73e7cbc20d0a7e9'
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.audit_spora_matched_venues $root --verify $pin
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.score_spora_matched_venues $root $pin --review reports/spora-matched-venues-review-20261216.json
.\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_spora_matched_venues tests.test_spora_reviewed_recall tests.test_spora_reviewed_reminders tests.test_spora_feedback_review tests.test_spora_explicit_feedback tests.test_spora_feedback_permission tests.test_spora_correction_cross
```
