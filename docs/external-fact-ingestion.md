# 外部事实接入

2026-12-12。文档、网页和工具回执可以生成普通记忆候选，但只有显式声明的事实才进入来源证据账本。普通正文不会被猜测成事实。

## 严格格式

事实载荷使用 `spora-explicit-facts-v1`：

```json
{
  "format": "spora-explicit-facts-v1",
  "facts": [
    {
      "fact": "formal",
      "value": true,
      "evidence": "会议要求正式着装。"
    }
  ]
}
```

约束：

- 每批最多 64 条事实，同一批不能重复事实名。
- 每条事实只允许 `fact`、`value`、`evidence` 三个字段。
- `value` 只能是布尔、有限数字、字符串或 `null`。
- `evidence` 必须出现在对应文档、网页或工具输出中，不能只写标签或摘要。
- 载荷不能从普通叙述自动推断事实；没有显式载荷时只排队普通候选。

## 文档和网页

独立元数据文件可使用 `--facts`：

```powershell
.\.venv\Scripts\python.exe -m scripts.import_spora_external_memory `
  --profile runs/spora-local-profile `
  --checkpoint checkpoints/individual.pt `
  --head runs/research/head.pt `
  --result runs/research/result.json `
  --document D:\资料\会议通知.md `
  --facts D:\资料\会议通知.facts.json
```

Markdown、文本或网页可见文本也可嵌入一个显式块：

````text
```spora-facts
{"format":"spora-explicit-facts-v1","facts":[{"fact":"formal","value":true,"evidence":"会议要求正式着装。"}]}
```

会议要求正式着装。
````

或使用 HTML 注释和 JSON front matter：

```text
<!-- spora-facts: {"format":"spora-explicit-facts-v1","facts":[...]} -->
```

```text
---
spora-facts:
{"format":"spora-explicit-facts-v1","facts":[...]}
---
```

一个来源只能包含一个事实块。块会从普通正文候选中移除，避免把控制元数据当成经历文本。

## 工具回执

工具 stdout 可以是上述 JSON，也可以把该 JSON 放在 `output` 字段中。`ToolMemoryProxy` 的行为顺序固定为：

1. 解析显式事实并检查证据原文；
2. 对完整工具文本创建 Ed25519 回执；
3. 验证 signer registry；
4. 验证失败则不写入任何普通候选或事实；
5. 验证成功后才排队跨度候选并更新事实账本。

## 来源优先级

| 来源 | 优先级 |
| --- | ---: |
| `model_inference` | 0 |
| `web` | 1 |
| `document` | 2 |
| `tool_receipt` | 3 |
| `user_statement` | 4 |
| `user_confirmation` | 5 |

低优先级来源不能覆盖更高优先级事实。相同优先级给出不同值时不静默采用最后写入者，而是生成冲突并要求确认。事实记录保留值、来源类型、来源引用、轮次、UTC 时间、证据原文和优先级，并随个体状态事务保存。

## 事件账本

记忆相关写入进入同一份哈希链事件账本，事件包含：

- `event_id`、`parent_event_id` 和父事件哈希；
- 事件类型、来源、置信度与逻辑状态版本；
- 单调时钟纳秒、墙钟纳秒和 UTC 可读时间；
- `idempotency_key`；
- 载荷哈希与完整 `event_hash`。

当前事件类型包括 `fact.recorded`、`candidate.queued`、`candidate.accepted`、`candidate.rejected`、`memory.changed`、`time.changed`、`constraint.changed` 和冲突解决事件。外部正文候选与显式事实通过 `observe_external_bundle` 在同一个写锁和一次 JSON 状态保存内提交。

旧状态文件没有事件链时，加载会从已有修订事件、事实记录、候选和决策重建带 `legacy_migrated` 标记的链。链头或载荷被篡改时拒绝加载。

旧事件超过活跃窗口后会进入 `ledger-segments/`。备份档案时必须同时复制状态文件和段目录，详见[账本分段](ledger-segmentation.md)。

## 当前边界

- 这是结构化事实接入，不是从开放文本自动抽取事实。
- `tool_receipt` 证明文本来自已登记工具回执，不证明工具对现实世界的判断必然为真。
- 文档和网页事实仍按较低优先级处理，来源引用目前不能替代内容真实性验证。
- MCP 当前视图暴露 facts、fact_records、fact_conflicts、近期事件和链头；普通跨度候选仍单独等待确认。
- 当前统一的是记忆、时间、约束和候选事件；任意聊天输入、桌面动作和外部工具结果仍待在清醒工作台中接入同一协议。
