# 修订记忆统一哈希链事件账本

2026-12-12。本轮把事实、候选、实际记忆变更、确认、拒绝、时间和约束变化接入同一份随个体状态保存的事件账本，为睡眠回放提供稳定输入。

## 事件包络

每个事件包含：

- `event_id` 和 `parent_event_id`；
- 父事件哈希；
- 事件类型、来源、置信度和逻辑 `state_version`；
- `monotonic_ns`、`wall_ns` 与 UTC 时间；
- `idempotency_key`；
- `payload_sha256` 和 `event_hash`。

账本随 `learned-revision-state.json` 同事务保存。加载和保存都会验证完整哈希链；载荷、父哈希、状态版本或链头不一致时拒绝使用该状态。

## 接入事件

- `fact.recorded`
- `fact.conflict_resolved`
- `candidate.queued`
- `candidate.accepted`
- `candidate.rejected`
- `candidate.stale`
- `memory.changed`
- `time.changed`
- `constraint.changed`
- `constraint.lifecycle_changed`
- `constraint.scope_changed`
- `constraint.exceptions_consumed`

候选、决策和事实记录保留对应账本事件的 ID 与哈希。确认候选时，候选事件、实际记忆变更事件和确认事件可以通过 ID 连接。

## 原子外部导入

新增 `LearnedRevisionState.observe_external_bundle`：

1. 在写锁外提取正文跨度；
2. 在锁内排队所有候选；
3. 在同一状态版本写入显式事实；
4. 只执行一次 JSON 原子保存；
5. 任一步失败时恢复快照与业务事件视图。

文档、网页和工具回执都使用该路径。工具回执仍必须先通过签名验证。

## 旧状态迁移

没有账本的旧状态会在加载时从已有修订事件、事实记录、候选和决策重建链。迁移事件带 `legacy_migrated: true`，缺失的单调时间按稳定顺序补齐，缺失墙钟标记为 Unix epoch，不冒充原始观测时间。

## MCP

当前记忆资源新增：

- `ledger_event_count`
- `ledger_head_hash`
- 最近 64 条 `ledger_events`
- 候选的 `candidate_event_id`

本地还支持查询“事件账本 JSON”。

## 验证

- 新事件账本测试 `6/6` 通过。
- 修订、外部来源、工具回执、MCP、约束、生命周期和条件组合 `98/98` 通过。
- 加入行为路由、聊天持久化、身份读取和现有 SQLite 清醒事件账本后，完整组合 `175/175` 通过。
- 覆盖哈希链、父事件连接、幂等键、一次保存、重启恢复、篡改拒绝和旧状态迁移。
- 默认旧档案 `runs/spora-local-profile/learned-revision-state.json` 的临时副本在 revision 40 上重建出 2 条带 `legacy_migrated` 的事实事件，链验证通过；原档案未改写。

## 边界

- 当前统一的是修订记忆、事实、时间、约束和候选，不包括任意聊天输入、桌面动作、工具执行全部回执或睡眠发布。
- 本报告时点账本仍随 JSON 完整保存；后续已由[账本分段](spora-ledger-segmentation-20261212.md)补上不可变分段和活跃窗口。
- 哈希链证明本地历史未被静默改写，不证明事件内容真实。

## 下一步

1. 用真实档案回放旧状态迁移，并记录事件数量和文件增长。
2. 已增加事件保留窗口与不可变分段，防止 JSON 无限变大。
3. 在已通过的链上启动睡眠巩固 v1，只回放真实 `memory.changed` 和 `fact.recorded` 事件。
