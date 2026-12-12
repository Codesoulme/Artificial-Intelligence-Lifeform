# 睡眠回放 v1

2026-12-12。本层从已验证的修订事件账本中选择有限事件，生成带证据引用的记忆候选，并阻止冲突或证据缺失候选晋级。

## 流程

1. 验证完整事件哈希链。
2. 按来源置信度、事件类型和状态版本选择有限事件。
3. 将事实、关系、时间和约束事件组织成候选。
4. 为每个候选记录证据事件 ID、来源、显著性、不确定性和复用预测。
5. 回查当前状态与原始事件，拒绝过期、冲突、重复或证据缺失的候选。
6. 可选写入一条 `sleep.replay_completed` 审计事件；该事件本身不修改记忆事实。

## 候选字段

- `candidate_id`
- `kind`
- `claim`
- `evidence_ids`
- `status`: `confirmed`、`hypothesis` 或 `conflict`
- `salience`
- `uncertainty`
- `reuse_prediction`
- `valid_time`
- `observed_time`
- `source`
- `supersedes`
- `validation`
- `promotable`

`salience` 和 `reuse_prediction` 当前是显式启发式，不是模型学到的价值判断。

## 晋级门槛

候选只有在以下条件同时满足时才是 `promotable`：

- 没有未解决冲突；
- 所有证据 ID 都能在账本中定位；
- 证据内容支持当前 claim；
- claim 与当前状态一致；
- 同一回放中没有重复 claim。

通过验证只表示候选可以进入后续巩固阶段，不代表已写入神经参数或完成完整做梦。

## 本机命令

只生成报告，不写睡眠审计事件：

```powershell
.\.venv\Scripts\python.exe -m scripts.spora_sleep_replay `
  --profile runs/spora-local-profile `
  --checkpoint checkpoints/individual.pt `
  --head runs/research/head.pt `
  --result runs/research/result.json `
  --budget 64 `
  --no-commit
```

去掉 `--no-commit` 后，会写入一条幂等的 `sleep.replay_completed` 事件，并随状态原子保存。

增加 `--tensor-candidate <path>` 可把通过证据验证的关系候选构建为独立低秩张量文件，见[睡眠张量候选](sleep-neural-candidate.md)。

## 当前边界

- 不生成新的虚构经历。
- 不把候选直接写入中文骨干或正式事实层。
- 尚未实现语义摘要、跨文档高层图、想象轨迹和神经低秩重放。
- 事件账本已使用不可变分段和活跃窗口，跨段回放见[账本分段](ledger-segmentation.md)。
