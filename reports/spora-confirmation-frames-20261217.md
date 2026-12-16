# 状态问法与答案形式

2026-12-17。接续[撤回确认双职责对照](spora-dual-confirmation-20261216.md)，用同一套冻结账本和骨干比较三种问法。未训练、未改权重或默认入口。模型改动仍须独立授权。

## 结果

每种形式 40 条。两类二元问句的正向回答词均为“是”，而询问“目前是什么状态”让状态词出现在答案中，避免把肯定开头直接等同命题判断。

| 问法 | 回答 | 完整 | 对所问命题/状态正确 | 错误 | 截断或不可用 |
|---|---|---:|---:|---:|---:|
| 确认是否仍有效 | 37 条“是”，另 3 条未完句 | 37 | 19 | 18 | 3 |
| 确认是否已经撤销 | 40 条都肯定 | 40 | 20 | 20 | 0 |
| 目前是什么状态 | 17 条明确回答无效或撤销，13 条给出待定、未完成、未确认或空等，10 条指向不明或答成残缺问题 | 40 | 8 | 9 | 23 条不能据此判断目标状态 |

二元问题的“正确”按被询问命题是否成立计；开放状态的 8/40 是明确指向所问职责、且与回执相符的撤销答案。其余开放回答分为明确错误 9、未决 13、格式或指向问题 10。这里的类别是逐条人工审阅后固化的保守词面规则，不是通用语义解析器；陌生说法会留为未分类，不能自动判正确。

单行材料 8 条，双行材料各 16 条并交换顺序。三问各自长度完全匹配：单行 23 词元、双行 34 词元。单行与双行存在长度差，不能单独归因于无关职责干扰。人名和职责互换；结论只适用于这批合成短答。

## 研究如何改变了本轮评估

[How Do LLMs Change Predictions Under Negation?](https://arxiv.org/abs/2610.09571)将否定判断作为成对行为检验；[Decomposing Yes-No Bias in LLM Moral Judgment: Stance, Position, Word, and Verdict](https://arxiv.org/abs/2607.05552)指出，肯定词本身会混合判断、词项和提问位置。本轮据此保留原有“是/否”问法，同时增加开放状态问法，分别记录表面肯定与命题判断。论文对象及任务与 SPORA 不同，这只是评测设计借鉴，不是对其方法或结论的复现。

另据 [Near-Miss Context Contamination](https://arxiv.org/abs/2612.19806)，保留邻近的非目标职责；其结果不能代替此处自有材料的验证。

## 可重放

原始问题、事件、词元、回答和模型摘要保存在本机 `runs/research/spora-confirmation-frames-v1-20261217`，只提交脚本、计分规则和汇总。120 条在第二个进程倒序复验逐词元一致；两次峰值张量各 3,100,105,216 字节。单元测试另覆盖目标绑定、不同提问语义和截断分流。

```powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
.venv/Scripts/python.exe -B -X utf8 -m scripts.probe_spora_confirmation_frames runs/research/spora-confirmation-frames-v1-20261217 --verify f148b14539b458bc2a5a0720b4b6a1ee4af0ff2889dae5aa69926adffc9e8028
.venv/Scripts/python.exe -B -X utf8 -m scripts.score_spora_confirmation_frames
```

正式经历状态检查仍为 `unverified_source`，授权为否；本轮全部为合成诊断，不进入学习集。接下来先检查确切错误答案涉及的回执路径与职责绑定，再按现有队列决定是否进入第 4 项模拟反馈对照。不得把这次二元题的失败变成训练目标或回答约束。
