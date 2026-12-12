# 条件约束专家：typed state、路由与失败边界

日期：2026-12-12。目标是让模型维护可修改约束、撤回旧约束，并避免约束训练污染普通聊天。默认入口仍为 revision-base + 行为残差 v5 + 路由器 v18，不替换。

## 研究依据

本轮的实现直接采用 [StateWise, arXiv:2610.33766](https://arxiv.org/abs/2610.33766) 的核心区分：

- 对话约束编译为 typed state，撤回值保留 tombstone；
- 状态归纳与状态条件回答是两项不同技能；
- 只做 round-trip 过滤的 SFT 可能学会复述状态，却不能稳定服从撤回结果；
- 可执行检查器可以产生精确训练和评测信号。

选择 Top-1 任务专家而不是继续扩大共享 LoRA，与 [PureLoRA+, arXiv:2612.00077](https://arxiv.org/abs/2612.00077) 关于独立专家可减少跨任务更新干扰的证据一致。

最新结构核对还参考：

- [CLIF, arXiv:2612.12404](https://arxiv.org/abs/2612.12404)：约束需要 topic scope，并显式跟踪生命周期；
- [StateIF, arXiv:2611.40691](https://arxiv.org/abs/2611.40691)：把指令建模为具有 ACTIVE、SUPERSEDED、REVOKED 等状态的对象；
- [ComplexIF, arXiv:2611.29775](https://arxiv.org/abs/2611.29775)：多轮、多约束任务仍是强模型显著失败的区域。

## 已实现

- `spora/research_constraint_state.py`：active/revoked typed state，支持 add/amend/revoke，六类可执行约束。
- 约束数据：训练 48 个原轨迹、624 个监督对、48 个偏好对；开发 24 个原轨迹、312 个监督对、24 个偏好对。
- 独立状态数据：训练 240 个“对话前缀→状态 JSON”，开发 120 个。
- 条件响应数据：训练 192 个“显式状态→约束回答”，开发 96 个。
- 条件路由器：只决定是否激活约束专家；未命中时使用默认底座零残差路径。
- 约束 delta：只保存 19 层 rank-16 `down/up` 张量，不包含普通底座或其他行为残差。
- 默认运行边界控制：未知记录不猜位置；明确的饮食约束返回具体主食。
- `research_constraint_parser.py`：从明确的 add/amend/revoke 语句更新 typed state。
- `research_constraint_guard.py`：在显式状态条件下修复编号、长度、禁用词、必含短语、结尾和无标点冲突。
- typed state 已并入 `RevisionState` 的 snapshot、undo、角色/时间/来源同事务 JSON 持久化。
- topic-aware constraint lifecycle 已并入 `RevisionState`：
  - scope；
  - ACTIVE / SUPERSEDED / REVOKED / EXPIRED；
  - supersedes 链；
  - 按 scope 编译当前约束。
- 自动 topic scope：
  - meeting / travel / study / backup / kitchen / workplace；
  - 无明确主题时沿用 current scope；
  - 查询轮也可切换并持久化 current scope。
- lifecycle 结构已增加：
  - SUSPENDED 与 scope 恢复；
  - one-shot local exception；
  - 条件约束 facts 过滤；
  - scope 过期同时清理 active、suspended 和 exception。
- lifecycle 对话命令已接入：
  - “暂停当前主题的约束”
  - “恢复这个主题的约束”
  - “这次算例外……”
  - “这次例外结束”
  - `formal` / `rain` 的条件约束和事实更新。
- facts 证据账本：
  - 每条事实保留来源、轮次、UTC 时间、原文和优先级；
  - 新记录低于当前来源优先级时不覆盖当前值；
  - 用户明确陈述优先于旧文档和模型推断；
  - “事实证据 JSON”可查询完整来源轨迹。
  - 同优先级不同值不会最后写入者覆盖，而是生成 conflict 并要求确认；
  - `resolve_fact_conflicts` 支持明确选择旧值或最新值。

## 结果

### 路由

- 显式约束路由器 v1：校准 `80/81`，测试 `77/77`，测试误激活 `0`。
- 扩大自然状态正例后的 v2：校准 `76/77`，测试 `71/76`，测试误激活 `1`。
- v2 更愿意覆盖“原本/后来/改/撤回/现在在哪”等自然说法，但会把部分普通状态故事导向约束专家，造成回退。

### 约束专家

从默认底座训练的组合约束专家：

| 条件 | 状态 JSON 精确 | 约束回答 | 说明 |
| --- | ---: | ---: | --- |
| 默认底座 + 组合专家 v1 | `0/24` | `21/24` | 回答较稳，状态归纳失败 |
| 继续状态训练后的 v2 | `8/24` | `21/24` | 状态结构化开始出现 |
| 再继续状态训练后的 v3 | `11/24` | `20/24` | 状态与回答之间出现容量竞争 |
| 单独响应专家 | `0/24` | `16/24` | 独立响应专家未稳定泛化 |
| rank-32 响应专家 v1 | `0/24` | `17/24` | 组合约束仍有 7 项失败 |
| rank-32 响应专家再续训 | `0/24` | `15/24` | 同分布续训退化，停止该路线 |
| rank-32 状态归纳专家 | `3/24` | `5/24` | 从默认底座从头训练的高秩归纳专家同样未泛化 |

结论：一个 rank-16 共享专家不足以同时做好状态归纳和状态条件回答。状态和响应需要拆成两个独立专家，或在运行时使用 typed-state 编译器后只训练响应专家。

### 混合 typed-state

- 确定性前缀编译器在全部 `24/24` 开发轨迹上回放出的 active/revoked 状态与编译真值完全一致。
- 对 rank-32 响应专家的原始 `17/24` 回答应用检查器守卫后，达到 `24/24`。
- 对组合专家原始 `20/24` 回答应用同一守卫后，也达到 `24/24`。
- 最终混合审计：独立状态编译 `24/24`，`RevisionState` 持久状态回放 `24/24`，守卫后响应 `24/24`。
- 这不是模型本体学会了组合约束；它是模型内容生成 + typed-state 运行时的混合能力。
- 本地入口 `spora_tensor_state_chat.cmd` 实机通过：
  - 顺序加入两条编号和“请确认”后，模型生成严格符合格式；
  - 退出并重新启动后，状态 JSON 精确恢复；
  - 撤回编号后，active 只保留结尾要求，revoked 保留 `numbered_items=2` tombstone，未回滚其他状态。
  - 自然改写“能改成两条要点吗”“不要出现‘显然’”“结尾加上‘请确认’”均正确进入同一状态；重新加入编号时保留旧 tombstone。
  - 生命周期实机链：三条编号（ACTIVE）→ 两条（旧约束 SUPERSEDED）→ 撤回（新约束 REVOKED）；`current_scope=conversation`，supersedes 链和状态均持久输出。
  - 跨主题实机：会议两条编号、旅行八十字段限制互不串用；查询旅行只返回 `max_chars=80`，回到会议只返回 `numbered_items=2`；lifecycle JSON 同时保留两个 active scope。

实机长链验证：

- 基础两条编号；
- “这次算例外，用四条”得到 4，例外结束后恢复 2；
- “如果是正式场合，不超过八十字”在 formal=false 时不生效，fact 变为 true 后得到两条编号 + 80 字；
- “暂停当前主题的约束”得到空 active；
- “恢复这个主题的约束”恢复两条编号 + 80 字。
  - 一次性例外自动消费：基础两条 → 例外四条 → 生成一次四条回答 → 下一次状态查询恢复两条。
  - 条件事实冲突时负向明确陈述优先，例如“现在正式，但不是正式”最终 formal=false。
  - 实机 facts 审计：formal=true 记录来源 `user_statement`、优先级 4、原文和时间；条件约束随后正确进入 active。
  - 同优先级实机冲突：formal true → formal false 后，查询返回“以之前还是最新值为准”；选择最新值后 formal=false，条件约束失活。

### 神经约束操作分类器

首版使用冻结嵌入均值 + 字符 n-gram 训练 14 类操作分类器，只作为正则失败后的回退候选：

- 训练 `56`，校准 `28`，测试 `28`；
- 校准 `15/28`，测试 `20/28`；
- 测试普通请求误激活 `2` 个；
- 代表性错误包括把“恢复标点”判成“加无标点”、把“记得出现”判成禁用词。

该分类器不进入运行时。当前安全检查仍以确定性 parser 为主；没有足够自然编辑数据和更细的 token/span 表征前，不继续增加同类训练步数。

随后改为分解式槽位路由：

- `action`: general / add / amend / revoke；
- `family`: general / numbered / max_chars / forbidden / contains / ends / no_punctuation；
- 路由器输出再经过方向先验和安全值抽取，值不可抽取时拒绝写入；
- 测试 action `28/28`，family `28/28`，普通请求误激活 `0`。

本地入口已启用该路由作为正则回退：

- “按五项编号整理”由神经回退写入 `numbered_items=5`；
- “请解释水循环”保持 active/revoked 为空，没有误写约束。

确定性 parser 仍先执行，神经路由只在 parser 没有改变约束状态时启动。

### 第二套未调参自然留出集

第一套 60 条留出集在规则修正后达到完整管线 `60/60`，但该集合已参与规则迭代，不能再作为独立泛化证据。随后新建第二套 40 条完全未参与调参的自然改写：

- 完整管线：`14/40`；
- 仅神经 action/family 路由：`13/40`；
- 普通请求误激活：`0`；
- 主要失败集中在“六个小点”“分点形式不用了”“务必出现”“最后落在”“以……结束”等未覆盖表达。

因此：

- 默认入口不启用神经槽位路由；
- 自然约束理解仍处于受控语法阶段，不能宣称普遍语义解析；
- 现有 typed-state 24/24 是受控开发集结果，不外推到任意自然语言。

### Token/span 约束族标注

新增 token-level family tagger：

- 标签为 `O` 与 numbered / max_chars / forbidden / contains / ends / no_punctuation 的 B/I span；
- 训练集来自显式操作句和第一套已参与规则迭代的改写；
- 第二套 40 条未调参数据只作测试；
- 开发集 family `31/38`；
- 未调参测试 family `28/40`；
- 普通请求误激活 `0`；
- parser-first + family-tagger 完整管线为 `22/40`。

结果说明 token/span 表征明显优于整句路由，但仍未达到自然约束理解门槛。该 tagger 只保留为可选研究审计，不接默认入口。

生成器复查时还发现并修复了 `plain_to_ordered` 的一个真值错误：修改语句要求保留两条编号，旧 expected state 漏掉了该 active 约束。全部约束及派生数据已重新生成，编译器回放通过。

### 聊天回归

- 默认控制组合在 v2 聊天集保持 `33/33`。
- 干净路由器的普通路径未命中时回退默认模型。
- 扩大自然状态路由后，v3 的物件状态题出现 `1` 项回退，因此 v2 路由器不进入默认入口。
- 早期“候选第五套提升”混入了行为残差重复应用；该结果不作为晋级证据。

第五套 v5 原始评分的评分器曾在 `ambiguous_delete` 与 `season_explanation` 上过宽。原题和原结果保留，另建 [v5b 评分修正](../data/spora-open-chat-heldout-v5b-scoring-fix-20261212.json)：

- 默认稳定组合：`9/24`
- 全量混杂候选：`11/24`
- 这些分数仍需在拆分专家后重新测，当前不宣称通用聊天突破。

## 决策

- 默认入口不变。
- 保留 typed-state、检查器、约束数据、路由器与 delta 工件供下一轮使用。
- 不再让同一低秩专家同时承担状态 JSON 与开放回答。
- 默认先在运行时使用 typed-state 编译器与守卫，模型只负责内容生成和自然表达；守卫结果必须标注为运行时能力。
- 下一轮优先实现两个独立专家：
  1. `state-summary expert`：对话前缀→规范状态；
  2. `state-response expert`：显式状态→满足约束的回答。
- 路由器只在明确约束维护或存在 typed state 块时启用；自然物件转移继续由现有 `RevisionState` 和控制层处理。
- 晋级前要求：状态精确匹配至少 `20/24`，约束回答至少 `23/24`，v2/v3/v4/v5b 无新增回退，持久读取 `32/32` 不变。

## 工件

- 约束数据：[train.json](../data/spora-constraint-state-v1-20261212/train.json)
- 约束开发：[development.json](../data/spora-constraint-state-v1-20261212/development.json)
- 显式路由器：[result.json](../runs/research/spora-constraint-router-v1-20261212/result.json)
- 扩展路由器：[result.json](../runs/research/spora-constraint-router-v2-20261212/result.json)
- 组合专家 v3 专项：[result.json](../runs/research/spora-constraint-state-dev-audit-defaultbase-v3/result.json)
- 响应专家专项：[result.json](../runs/research/spora-constraint-response-dev-audit-defaultbase-v1/result.json)
- rank-32 响应专家：[result.json](../runs/research/spora-constraint-response-dev-audit-r32-v1/result.json)
- rank-32 状态归纳专家：[result.json](../runs/research/spora-constraint-summary-dev-audit-r32-v1/result.json)
- 响应守卫重评分：[result-guarded.json](../runs/research/spora-constraint-response-dev-audit-r32-v1/result-guarded.json)
- 混合编译与守卫审计：[result.json](../runs/research/spora-constraint-hybrid-v1/result.json)
- 约束操作分类器失败结果：[result.json](../runs/research/spora-constraint-operation-router-v1-20261212/result.json)
- 分解式槽位路由器：[result.json](../runs/research/spora-constraint-slot-router-v3-20261212/result.json)
- 第二套未调参完整管线：[result.json](../runs/research/spora-constraint-pipeline-holdout-v2-20261212/result.json)
- 第二套未调参路由器：[result.json](../runs/research/spora-constraint-slot-holdout-v2-20261212/result-router.json)
- Token/span family tagger：[result.json](../runs/research/spora-constraint-family-tagger-v1-20261212/result.json)
- parser + token tagger 完整管线：[result-family-tagger2.json](../runs/research/spora-constraint-pipeline-holdout-v2-20261212/result-family-tagger2.json)
- 第五套修正评分：[v5b](../data/spora-open-chat-heldout-v5b-scoring-fix-20261212.json)
