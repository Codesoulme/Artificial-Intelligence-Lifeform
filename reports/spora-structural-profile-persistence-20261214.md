# SPORA 结构 Profile 与多地址持久化

日期：2026-12-14

## 本轮结论

结构聊天不再把写入发往旧的 `WORKING_CHECKPOINT`。现在可以：

1. 从已验证结构检查点创建独立 profile。
2. 在同一进程里连续写入多个地址并纠正已有值。
3. 每次写入使用目标 profile 的文件锁和修订 SHA。
4. 快照保存全部结构组件，而不只保留 replacements 和 output adapter。
5. 退出后用新进程重新加载 profile，恢复值、历史页、游标和别名地址。
6. 有限事实写入改为追加式 journal，不再每次重写完整 46 MB 检查点。
7. 使用原子 manifest 发布 journal 快照，避免检查点与 journal 更换之间的崩溃窗口。
8. journal 达到阈值后自动快照，并按保留窗口清理旧 generation。
9. 有限事实、deferred provenance、结构化文本和历史裁决使用同一事件链重放。
10. 事件 schema 显式版本化，并提供只读审计和原子迁移工具。
11. 结构化文本具备 `/structured`、`/structured-read` 和自然问题召回入口。
12. 召回结合显式关系类别与去通用词后的词面证据，支持受控同义问法。
13. `/memory-chat` 将命中的结构事实作为证据注入自由回答，不限制模型表达方式。
14. 同一实体支持多个 relation slot，并保留可显式读取的旧 revision。
15. 多实体 `/memory-chat` 能按实体隔离结构证据，避免跨对象串用。
16. relation 召回识别 current/past/later；过去无历史 revision 时拒绝当前事实。

## 发现的问题

`SporaChat.observe_sourced()` 原先把结构聊天事实写到旧工作检查点：

```text
runs/spora-runtime-individual/individual.pt
```

加载结构 profile 后，`_working_sha256` 没有指向当前 profile。若旧工作检查点存在，写入会触发修订冲突；若不存在，则可能把结构状态写到错误文件。

这类问题属于状态转移错误，不是生成质量错误。只看一次回答是否正确无法发现。

## 外部研究

- [LongMemOS, 2026-12-03](https://arxiv.org/abs/2612.04831)：使用离线持久化、单调序号、SHA-256 校验和显式 supersedes 链，避免写入时依赖生成模型。
- [MGMem, 2026-10-21](https://arxiv.org/abs/2611.33174)：强调确定性、来源保留和多会话提及组织。
- [State-Transfer Auditing, 2026-11-17](https://arxiv.org/abs/2611.23346)：指出长时程代理的故障常发生在工作上下文、会话历史、持久记忆和环境之间的状态转移。
- [The Memory Trust Gap, 2026-09-01](https://arxiv.org/abs/2609.01852)：持久记忆可能继续依赖过期证据，因此新旧来源、时间和修订关系必须可检查。
- [AdaMem, 2026-03-17](https://arxiv.org/abs/2603.16496)：只依赖语义相似度会漏掉用户关键信息，需要多粒度结构记忆。
- [PPRO, 2026-05-28](https://arxiv.org/abs/2607.00017)：长期记忆检索需要用户条件和结构化排序，而不是固定 query similarity。
- [Route to Remember, 2026-11-03](https://arxiv.org/abs/2611.05636)：文本记忆与权重记忆需要自适应选择。

对应实现：

- 每次写入锁定当前 profile。
- 写入前比较磁盘 SHA 与进程持有的 SHA。
- 保存成功后先发布状态，再更新进程 SHA。
- profile 初始复制使用临时文件和原子替换。
- CLI `/profile` 显式显示路径、SHA、游标、页数和实体数量。

## 实现

修改：

- `scripts/deepseek_spora_runtime_chat.py`
  - 新增 `prepare_structural_profile()`。
  - 新增 `/observe KEY VALUE [SOURCE]`。
  - 新增 `/profile`。
  - 新增 `/structured KEY IDENTITY FACT [QUERY]`。
  - 新增 `/structured-read KEY`。
  - 新增 `/memory-chat QUESTION`。
  - 新增 `/structured-relation ENTITY RELATION IDENTITY FACT [QUERY] [--replace]`。
  - 新增 `/structured-relation-read ENTITY RELATION [REVISION]`。
  - 自然结构查询先尝试已存结构化事实，再回退到有限值记忆。
  - 结构加载记录 `working_checkpoint_path`、`_working_sha256`。
  - 结构保存委托给 `IntegratedSPORARuntime.save()`，保留全部结构组件。
  - 有限值事实、结构化文本和历史裁决都使用当前 journal。

新增：

- `scripts/evaluate_deepseek_structural_multi_profile.py`
- `scripts/evaluate_deepseek_structural_journal_conflict.py`
- `scripts/evaluate_deepseek_structural_snapshot_profile.py`
- `scripts/evaluate_deepseek_structural_auto_snapshot.py`
- `scripts/evaluate_deepseek_structural_extended_journal.py`
- `scripts/audit_structural_journal.py`
- `scripts/evaluate_deepseek_structural_structured_recall.py`
- `scripts/generate_structured_recall_blind.py`
- `scripts/evaluate_deepseek_structural_memory_chat.py`
- `spora/structural_journal.py`
- `spora/structural_snapshot.py`
- `spora/structured_recall.py`
- `tests/test_structural_journal.py`
- `tests/test_structural_snapshot.py`
- `tests/test_structural_profile.py`
- `tests/test_structured_recall.py`
- `tests/test_structured_recall_benchmark.py`
- `tests/test_structured_recall_blind.py`

journal 属性：

- 每行包含格式、序号、基础检查点 SHA、父事件 SHA、事件体和自身 SHA。
- 加载时逐行验证链和基础检查点摘要，再确定性重放。
- 写入前比较当前 journal 文件摘要和进程持有的摘要。
- 事件写入使用文件锁、追加、flush 和 fsync。
- 事件类型包括 `finite_observation`、`structured_text`、`structured_relation` 和 `historical_resolution`。
- 旧 journal 中没有 `kind` 的有限事件继续按兼容格式读取。
- defer 即使 `current_write=false`，只要游标或页面发生变化也会写入 journal。
- 新事件写入 `schema_version=2`；无版本的旧事件按 v1 读取。
- 审计结果按 schema version、event kind 和 legacy 数量汇总。
- 迁移在锁内校验当前 journal SHA，重建链后使用临时文件和原子替换。

安全快照：

- 新快照写入独立 generation 文件。
- 新 journal 以新快照 SHA 创建并 fsync。
- 两者完成后才原子替换 `.state.json` manifest。
- manifest 记录 generation、快照路径、快照 SHA、journal 路径和父 manifest SHA。
- 加载时验证 manifest 自身 SHA、路径边界、快照 SHA，再加载 journal。
- 崩溃前仍读取旧 manifest；崩溃后只读取完整的新 generation。
- 达到 `--structural-snapshot-every` 后自动发布快照；0 可禁用。
- `--structural-snapshot-keep` 控制保留的最新 generation 数。
- 自动快照失败不会回滚已经提交的 journal 事件，而是在结果中报告快照错误。

## 实测

多地址与纠正：

- 写入小林：咖啡。
- 写入阿宁：水。
- 写入小雨：酸奶。
- 纠正小林：牛奶。
- 动作序列：`correct / new / new / correct`。
- 游标从 `2` 推进到 `6`。
- 源检查点 SHA：`0efc4a94...3487d83`
- profile SHA：`a693862f...ecc8151`

新进程恢复：

- 小林当前：牛奶。
- 小林过去：咖啡。
- 小林更新后：牛奶。
- 阿宁：水。
- 小雨：酸奶。
- `Xiaolin`：牛奶。
- 未写入对象：unknown。
- 未知名称：unknown。
- 结果：`8/8`。

实际 CLI：

- `/profile` 初始 SHA 等于源检查点。
- 四次 `/observe` 每次生成新 SHA。
- `/memory` 查询与内部评估一致。
- 第二个 CLI 进程恢复相同 SHA、游标 `6`、页数 `1`。

别名 held-out：

- 8 个规范名。
- 24 个注册别名。
- 5 个相似名或关系短语拒答。
- 结果：`37/37`。

journal 增量写入：

- 4 次有限事实写入生成 4 条 journal 事件。
- 基础 `profile.pt` SHA 保持 `0efc4a94...3487d83`。
- journal 大小约 `2286` 字节。
- 新进程通过重放恢复游标 `6` 和全部实体值。
- 结果：`8/8`。

跨进程 stale-writer：

- 父进程持有 journal SHA。
- 子进程独立追加第 1 条事件。
- 父进程下一次写入被 `RevisionConflict` 拒绝。
- 结果：通过。

安全快照与后续事件：

- 快照前写入小林、阿宁、小雨三个地址。
- 发布 generation 1 后，新 journal 事件数回到 `0`。
- 继续纠正小林并写入阿哲，新 journal 增加 `2` 条事件。
- 新进程通过 manifest 恢复 generation 1、游标 `7`、后续事件 `2` 和全部 `6/6` 查询。
- 实际 CLI `/snapshot` 后继续写入，再由第二进程恢复 generation 1、游标 `5` 和 1 条后续事件。
- 结果：通过。

自动快照与清理：

- 阈值设为 2，连续触发 generation `1/2/3`。
- generation 3 发布会删除 generation 1，仅保留最新两代。
- 第三个快照后继续写入 1 条事件。
- 新进程恢复 generation 3、后续事件 `1`，查询 `7/7`。
- 实际 CLI 参数路径也触发 generation 1，并在新进程重载出牛奶。
- 结果：通过。

扩展状态重放：

- 结构化文本首次写入 revision `1`，显式纠正后 revision `2`。
- 低质量直接观察生成真实 `defer` 事件，并保留直接来源和有效时间。
- 对该事件写入显式 `confirm` 历史裁决。
- 新进程按 journal 顺序重放出 final fact、deferred provenance 和裁决记录。
- 结构化文本、历史裁决和 journal 状态结果：`4/4` 检查通过。

schema 审计与迁移：

- 真实 journal 迁移前为 4 条 schema v1 事件。
- 类型为 structured text `2`、finite observation `1`、historical resolution `1`。
- 迁移后 4 条事件全部为 schema v2，legacy 数量为 0。
- 迁移触及 journal SHA 从 `74d787ba...b5c5c19` 变为 `50a6a7fb...5e5abc5`。
- 使用迁移后的 journal 重新加载，结构化文本和历史裁决仍全部正确。

结构化文本用户入口与召回：

- CLI `/structured` 写入“小梅 / 喜欢喝咖啡”并形成 journal 事件。
- `/structured-read 16` 直接返回 identity、fact、token ids 和 revision。
- `/memory 小梅喜欢喝什么？` 返回原文事实“喜欢喝咖啡”。
- 别名“梅梅”命中同一记录。
- 无关问题和“小梅的朋友”不命中结构化记录。
- 新进程重放 journal 后重新运行上述召回，结果保持一致。

关系感知与同义问法：

- “平时爱喝什么”“最常喝什么”“喜欢喝哪类饮品”命中饮品偏好关系。
- “喜欢什么颜色”不会因为共享“喜欢”而误中“喜欢喝咖啡”。
- “小梅的朋友”继续被身份关系门控拒绝。
- CLI 使用同一 profile 得到上述结果；错误关系回退到有限值路径并返回 unknown。

同义召回独立基准：

- 数据集包含 5 条结构化事实和 25 个问题。
- 正例 18 个，覆盖规范名、注册别名、饮品偏好、居住、职业和年龄改写。
- 负例 7 个，覆盖跨关系、无关问题、关系短语和未知身份。
- 新进程重放 journal 后评估：真正例 `18/18`，真负例 `7/7`。
- 误报 `0`，漏报 `0`。

不同模型盲测：

- 使用本地 Qwen2.5-0.5B 作为独立问题作者。
- raw 输出和清洗后候选均保留。
- 生成器只修正句首主体，不改变问题里的关系或事实。
- 按关系内容过滤跑题年龄问题，得到 10 个盲测正例。
- 在 journal 重放后的新进程中：真正例 `10/10`，真负例 `7/7`。
- 误报 `0`，漏报 `0`。
- 使用本地 Qwen2.5-1.5B-Instruct 生成第二轮盲测。
- 1.5B 候选同样得到 10 个正例、7 个负例，真正例 `10/10`、真负例 `7/7`。
- 两轮不同规模模型均未出现规则失败，因此暂不训练新的关系召回器。

结构化证据自由聊天：

- 只有召回命中的事实才进入当前用户轮证据块。
- 证据块明确标记为事实，不是角色、身份或行为规则。
- 真实模型回答：“小梅喜欢喝咖啡”，自然包含事实。
- 无关问题不注入结构证据。
- CLI `/memory-chat` 与实际评估结果一致。

同实体多关系与旧 revision：

- 实体 key 16 同时保存 `drink_preference` 和 `residence`。
- 饮品初始为咖啡，居住为杭州。
- 饮品显式替换为茶，并保留旧 slot。
- 当前 relation 读取 revision 3 的茶；`as_of_revision=1` 读取咖啡。
- 普通召回只使用当前 relation slots，不会把历史 slot 当成另一个 key。
- 新进程重放 journal 后，当前茶、旧咖啡和杭州全部恢复。
- CLI relation 写入、替换、当前读取、旧 revision 读取和自然召回均通过。

多实体同名关系隔离：

- 小梅和阿宁都使用 `drink_preference` relation。
- 小梅纠正后为茶，阿宁保持水。
- 小梅旧 revision 仍为咖啡。
- 规范名和“梅梅/小宁”别名都命中各自实体。
- 未知实体“阿松”不命中。
- “小梅住在哪里”没有对应 relation 时拒绝，不会借用饮品事实。
- 新进程重放 journal 后，茶、水、旧咖啡和 journal 事件数 3 全部一致。

多实体自由聊天证据隔离：

- 小梅证据为茶，自由回答包含茶。
- 阿宁证据为水，自由回答包含水。
- 两轮回答分别绑定 key 16 和 key 22，没有交叉。
- 紧接着问小梅颜色，不注入任何饮品证据。
- 结果：证据 key、答案关键词和无证据分支全部通过。

同实体多关系自由聊天：

- 小梅同时有饮品偏好和居住关系。
- 当前饮品证据为茶，自由回答包含茶。
- 居住证据为杭州，自由回答包含杭州。
- “之前喜欢喝什么”读取保留的旧 revision 咖啡，自由回答包含咖啡。
- 再次询问当前饮品，仍回到茶。
- “之前住在哪里”没有旧 revision，不注入当前杭州事实。
- 证据 relation label、temporal 标记、key 和自由回答关键词全部通过。

多轮证据与纠正：

- 第一轮结构化事实为“喜欢喝咖啡”，回答自然提到咖啡。
- 紧接着问颜色问题，未注入结构证据。
- 将同一记录纠正为“喜欢喝茶”，revision 从 `1` 变为 `2`。
- 下一轮注入新 revision 的事实，自由回答变为“喜欢喝茶”，未被旧咖啡历史拖回。
- 结果：多轮证据、无关轮次和纠正覆盖检查全部通过。

最终回归：

- 聚焦单测：`148/148`。
- manifest v54：通过。

## 产物

- `runs/research/deepseek-spora-structural-multi-profile-v1/profile.pt`
- `runs/research/deepseek-spora-structural-multi-profile-v1/result.json`
- `runs/research/deepseek-spora-structural-multi-profile-v2/profile.pt`
- `runs/research/deepseek-spora-structural-multi-profile-v2/profile.pt.journal.jsonl`
- `runs/research/deepseek-spora-structural-multi-profile-v2/result.json`
- `runs/research/deepseek-spora-structural-journal-conflict-v1.json`
- `runs/research/deepseek-spora-structural-snapshot-profile-v1/result.json`
- `runs/research/deepseek-spora-structural-snapshot-profile-v1/profile.pt.state.json`
- `runs/research/deepseek-spora-structural-snapshot-profile-v1/profile.pt.generation-00000001.pt`
- `runs/research/deepseek-spora-structural-cli-snapshot-v1/profile.pt.state.json`
- `runs/research/deepseek-spora-structural-auto-snapshot-v1/result.json`
- `runs/research/deepseek-spora-structural-auto-snapshot-v1/profile.pt.state.json`
- `runs/research/deepseek-spora-structural-cli-auto-v1/profile.pt.state.json`
- `runs/research/deepseek-spora-structural-extended-journal-v3/result.json`
- `runs/research/deepseek-spora-structural-extended-journal-v3/profile.pt.journal.jsonl`
- `runs/research/deepseek-spora-structural-extended-journal-v3/child-report-migrated.json`
- `runs/research/deepseek-spora-structural-structured-recall-v1/result.json`
- `runs/research/deepseek-spora-structural-structured-recall-v2/result.json`
- `runs/research/deepseek-spora-structural-recall-benchmark-v1/result.json`
- `data/spora-structured-recall-paraphrase-v1.json`
- `runs/research/spora-structured-recall-blind-raw-v1.json`
- `runs/research/spora-structured-recall-blind-candidate-v1.json`
- `runs/research/deepseek-spora-structural-recall-blind-benchmark-v1/result.json`
- `runs/research/spora-structured-recall-blind-raw-v2.json`
- `runs/research/spora-structured-recall-blind-candidate-v2.json`
- `runs/research/deepseek-spora-structural-recall-blind-benchmark-v2/result.json`
- `runs/research/deepseek-spora-structural-memory-chat-v2/result.json`
- `runs/research/deepseek-spora-structural-memory-chat-multiturn-v1/result.json`
- `runs/research/deepseek-spora-structural-relational-memory-v2/result.json`
- `runs/research/deepseek-spora-structural-relational-memory-v3/result.json`
- `runs/research/deepseek-spora-structural-cli-relational-v1/profile.pt.journal.jsonl`
- `runs/research/deepseek-spora-structural-multi-entity-relations-v1/result.json`
- `runs/research/deepseek-spora-structural-memory-chat-multi-entity-v1/result.json`
- `runs/research/deepseek-spora-structural-memory-chat-multi-relation-v1/result.json`
- `runs/research/deepseek-spora-structural-cli-structured-v1/profile.pt.journal.jsonl`
- `runs/research/deepseek-spora-structural-cli-profile-v1/profile.pt`
- `runs/research/deepseek-spora-structural-cli-profile-v2/profile.pt`
- `runs/research/deepseek-spora-structural-cli-profile-v2/profile.pt.journal.jsonl`
- `runs/research/deepseek-spora-structural-cli-profile-v1/value-experience.jsonl`
- `runs/research/deepseek-spora-structural-cli-profile-v1/value-experience-reload.jsonl`
- `runs/research/deepseek-spora-structural-alias-names-v2.json`

## 边界

- 三种事件类型已经共用 schema v2 journal；未来 schema 变化仍需要为每个版本补迁移测试。
- 快照阈值和保留清理已经存在，但还没有后台压缩进程或跨目录 generation 垃圾回收。
- stale-writer 使用独立子进程追加事件验证；尚未做两个完整模型进程同时写的高负载压力测试。
- 历史查询仍依赖显式当前/过去/后来问法。
- 别名是有限注册表，不会自动发现开放世界新别名。
- 结构化文本召回是有限关系规则加词面证据，不是开放语义检索或训练后的通用召回器。
- 当前同义基准规模较小且由作者编写，不能替代独立用户问法评测。
- Qwen0.5B 盲测仍经过自动主体规范化和关系内容清洗，不等于人工独立评测。
- Qwen1.5B 盲测同样经过确定性清洗，且每题关系类别仍是有限集合。
- 普通自由聊天仍不进入有限值约束路径。
- `/memory-chat` 只注入命中事实，不保证模型一定采用它；它仍保留自由表达。
- relation label 仍是显式有限字符串，不会自动归纳开放世界关系。

## 下一步

1. 评估自动快照对延迟和显存峰值的影响，调整默认阈值。
2. 增加独立作者的同义题集，再决定是否训练关系召回器。
3. 做两个完整模型进程并发写同一 profile 的高负载压力测试。
4. 增加多轮纠正、撤销和来源优先级题集。
