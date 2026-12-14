# SPORA 候选包身份校验修补

日期：2026-12-14。

## 发现

v18 的 profile 与父检查点路径不同，但 SHA-256 相同：

```text
profile: 0efc4a94d9aebf198fcb0098c7b9bbaca2f968feab452d1b75f4133303487d83
parent:  0efc4a94d9aebf198fcb0098c7b9bbaca2f968feab452d1b75f4133303487d83
```

记忆变化实际保存在 profile 旁边的追加式 journal；selector 也是回答链路的一部分。旧评估只要求父、候选路径不同，因此会把重命名的同一检查点误认为两个版本，而且没有把 journal 和 selector 纳入候选身份。

## 研究判断

- [EmbodiEvo](https://arxiv.org/abs/2612.03276)（2026-12-02）用执行反馈驱动经验及经验关系共同演化，并在留出任务上报告结果。它针对具身任务，不能直接移植到当前对话模型；可借鉴的是把经验关系也作为状态，并在未见任务上验证。
- [EvoDisco](https://arxiv.org/abs/2611.22102)（2026-11-17）研究何时以及如何变换经验记忆，并使用在线与冻结迁移评估。其基准和任务算子仍与 SPORA 不同，当前不引入新算子。
- [MemRL](https://arxiv.org/abs/2601.03192)（2026-01-06，2026-02-12 修订）把稳定推理与可更新情景记忆分开，并以环境反馈更新记忆效用。它支持先验证账本和反馈状态，再比较参数更新路线。
- [Memory-Centric Continual Learning](https://arxiv.org/abs/2610.29357)（2026-10-21）强调评测未来行为而非单纯回忆，并提出记忆保留、干扰下稳定性、变化适应和跨任务迁移等检查。它直接支持当前先补状态身份和配对重置对照。
- [Are Self-Evolving Agents Continual Learners?](https://arxiv.org/abs/2610.25858)（2026-10-19）在漂移任务流中观察到可塑性提升可能伴随稳定性下降，且相似度检索仍会出现误召回和冲突。故不采用全局原地改写，也不以一次增益替代旧能力保持与回滚。
- [LongMemEval](https://arxiv.org/abs/2410.10813)（ICLR 2025）把长期记忆拆为多会话、时间推理、知识更新和未知作答等能力。v18 的小型受控矩阵只覆盖其中一部分，不能独立支撑发布。

据此，本轮只修复状态身份和证据绑定，不改模型权重、不扩大记忆结构，也不把具身研究结果当成对话效果证明。

## 实施与验证

- `spora/growth_evaluation.py` 现以主文件 SHA-256 和命名组件摘要计算 bundle SHA-256；父子版本区分基于 bundle 内容，而非路径。
- 每个组件在评估时重新计算摘要。缺失、重复命名、格式错误或摘要变化会使候选不通过。
- v18 观察转换器把共享 selector 同时绑定到父包和候选包，并把结构 journal 绑定到候选包。
- 新增测试覆盖：重命名同一文件不能形成候选、同权重加 journal 可形成不同状态、组件篡改会拒绝、转换器确实绑定 journal。

真实 v18 复核：

- 主检查点摘要仍与父版相同；selector 与 journal 两个组件均重新校验通过。
- 父包与候选包摘要不同，`candidate_parent_distinct=true`。
- 状态仍为 `candidate_not_ready`；独立分区、新旧能力对照、独立自然审查、恢复、成本和回滚证据仍未齐全。
- 没有训练或修改正式权重，默认聊天路径不变。

观察文件：`runs/research/spora-growth-evaluation-v1-v18-observation-binding-v3-20261214.json`。

评估文件：`runs/research/spora-growth-evaluation-v1-v18-binding-v3-20261214.json`。

定向回归：`52/52` 项通过；语法检查与 `git diff --check` 通过。

## 下一步

1. 为 v18 的新能力、旧能力和恢复分别制作互不重叠的冻结清单，并由实际生成结果计算分数。
2. 父版与候选版使用相同问题、运行时、selector 和预算；候选额外加载 journal，另设无 journal 的重启对照。
3. 先完成跨进程恢复、成本、精确回滚与独立自然评审，再判断是否进入更开放的实体、关系和多段历史测试。

数据分区与维度证据仍缺失之前，不晋级、不设为默认。
