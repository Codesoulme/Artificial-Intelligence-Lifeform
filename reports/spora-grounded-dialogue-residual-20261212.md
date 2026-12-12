# Grounded Dialogue Residual：训练、评测与失败边界

2026-12-12。本轮针对第五套开放聊天失败构建项目自写合成课程，训练两个全局 grounded residual，并检查旧聊天保持。两者均未晋级，失败结果保留。

## 研究依据

- Synthetic context-summarized multi-turn QA 比较说明小模型可以覆盖部分多轮连续对话，但模型间差异很大，历史状态压缩仍是主要瓶颈。[arXiv:2602.00665](https://arxiv.org/abs/2602.00665)
- Knowledge-Instruct 使用信息密集的小规模合成指令注入知识，报告可减少灾难性遗忘；其证据不直接覆盖本项目的小残差和中文自由聊天。[arXiv:2504.05571](https://arxiv.org/abs/2504.05571)
- PureLoRA+ 和 TILA-CT 支持任务隔离专家、自索引记忆键和独立验证，提示后续应拆条件专家，而不是继续扩大共享全局残差。[arXiv:2612.00077](https://arxiv.org/abs/2612.00077) [arXiv:2611.11684](https://arxiv.org/abs/2611.11684)

因此本轮先用一套可审计的合成课程验证“全局残差是否能同时改善新题和旧题”，没有直接进入多专家扩容。

## 数据

生成器：[generate_spora_grounded_dialogue.py](../scripts/generate_spora_grounded_dialogue.py)

- 训练和开发各 120 个多轮示例；
- 训练 116 个唯一用户问题，开发 92 个；
- 题干精确重叠为 0；
- 类别：物件状态、约束替换、列表编辑、解释、歧义澄清、算术、预算计划、实时未知、礼貌改写、角色改派；
- 训练和开发使用不同姓名、地点、对象、预算和问法；
- 所有语气和标签来自项目自写，不使用外部模型代答。

生成数据：

- `data/spora-grounded-dialogue-train-v1-20261212.json` SHA-256 `2c9a42dc2c8d6d8062e162e70a6a54ba52733065b6b7849381188e02feb4d6d5`
- `data/spora-grounded-dialogue-dev-v1-20261212.json` SHA-256 `2b80e0b0a43230a7c16d14cbc9e2d1d51f84aa723d102e2be8223b4f5ad18eeb`

## 训练前修复

初始训练失败，原因是偏好拒绝样本只保留第一条用户消息：

```text
ValueError: Rejected answer uses a different prompt
```

已将偏好构造改为保留完整多轮前缀，只替换最后一条助手回答；加入多轮拒绝样本回归测试。失败目录保留，不复用。

## 候选

两者都从 `runs/spora-revision-working-state-residual-v3/integrated.pt` 出发，只更新第 22、24、27 层低秩残差。

| 候选 | 步数 | 学习率 | 保持 KL | 回放行 | 训练时间 | 峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v3 | 400 | `5e-5` | `0.25` | 128 | 约 227 秒 | 约 3.57 GiB |
| v4 | 320 | `3e-5` | `0.50` | 256 | 约 191 秒 | 约 3.57 GiB |

工件：

- `runs/research/spora-grounded-dialogue-residual-v3/integrated.pt`
- `runs/research/spora-grounded-dialogue-residual-v3/residual-delta.pt`
- `runs/research/spora-grounded-dialogue-residual-v4/integrated.pt`
- `runs/research/spora-grounded-dialogue-residual-v4/residual-delta.pt`

## 结果

第五套 v5b 评分修正集为 15 场景、24 轮。

| 候选 | 检查通过 | 截断 | 旧聊天回归 | 结论 |
| --- | ---: | ---: | ---: | --- |
| 默认稳定组合 | 9/24 | 0 | 9/9 | 基线 |
| v3 全局残差 | 12/24 | 0 | 8/9 | 新题 +3，但角色改派回退 |
| v4 全局残差 | 11/24 | 0 | 6/9 | 保护更强但旧能力更差 |

v3 修复了部分水果替换、歧义首轮、价值选择和雨天预算第二轮，但仍在彩虹解释、物件转移、约束推荐、列表删除、礼貌改写、四季解释和预算初轮失败。

旧聊天回归中，v3 的 `role_revision` 末轮把“苏瑶签到”误写成“韩州签到”；v4 还额外退化数量修订和借还关系。不能把 v3 的 12/24 作为晋级结果。

## 结论

1. 多轮 grounded 数据能提高部分新题，但共享全局残差仍会破坏旧状态能力。
2. 提高旧行为权重并未自动解决干扰，v4 的旧回归更差。
3. 当前失败不是单题缺少一条规则，而是状态、约束和生成内容共用同一残差容量。
4. 默认入口不切换到任何新候选，失败证据和训练成本保留。

## 条件状态专家对照

后续又训练了一个只包含 `item/role` 类别的 200 步状态专家，并使用高精度结构化路由，只在明确位置转移、位置查询、角色分工和改派语句上启用。

结果：

- 关闭 typed revision 时，v5b 仍为 `8/24`，`umbrella_story` 仍为 `0/2`，状态专家没有修复显式物件转移；
- 开启 typed revision 时，`umbrella_story` 由结构化位置状态修复为 `2/2`，总检查提升到 `10/24`，状态专家路由没有获得实际生成机会；
- 因此状态专家不进入默认路径，也不继续增加同类低秩训练。

这说明当前明确的物件位置任务更适合先由可审计的 typed state 编译和查询完成，再研究如何把“文本→状态”和“状态→自然回答”拆成两个可训练能力。状态专家路由和审计代码保留为对照，不自动启用。

额外状态回归：`37/37` 通过；位置状态仍按运行时能力报告。

## 下一步

1. 把 role/object state、list edit、constraint recommendation 和 explanation 拆成独立条件专家。
2. 为每个专家训练输入路由和拒答边界，近 OOD 误激活必须先过预算。
3. 恢复旧聊天回归和 v5b 联合门槛：旧回归 `9/9` 不得下降，v5b 至少连续两批独立集达到 `18/24`，再考虑候选。
4. 不在结构拆分前继续增加全局步数。
