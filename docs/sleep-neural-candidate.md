# 睡眠张量候选 v1

2026-12-12。本层把睡眠回放中可晋级的角色和物品关系候选转换成独立低秩张量投影，并用全量关系回读决定候选是否可用。

## 流程

1. 读取睡眠回放计划中 `promotable=true` 的 relation 候选。
2. 将 role/item claim 组织成新的角色、持有人映射。
3. 要求候选覆盖当前全部角色和物品关系。
4. 使用当前语言嵌入和分词器构建低秩键值投影。
5. 对每个当前关系执行张量回读，要求标签正确且置信度至少 `0.9`。
6. 原子保存独立候选文件，再从文件重新加载并重复回读。
7. 只有初次回读和重载回读都通过，才能标记候选可用。
8. 与当前投影比较文件大小、标量数、读取延迟和全部关系输出。
9. 没有独立中文多轮报告时，候选只能通过结构门槛，不能进入发布态。

## 本机运行

在睡眠回放命令后增加候选路径：

```powershell
.\.venv\Scripts\python.exe -m scripts.spora_sleep_replay `
  --profile runs/spora-local-profile `
  --checkpoint checkpoints/individual.pt `
  --head runs/research/head.pt `
  --result runs/research/result.json `
  --budget 64 `
  --tensor-candidate runs/spora-local-profile/sleep-tensor-candidate.pt `
  --compare-current-tensor runs/spora-local-profile/learned-revision-associations.pt `
  --language-gate runs/research/chinese-chat-gate.json
```

退出码 `0` 表示候选和发布门槛通过，`2` 表示候选自身回读未通过，`3` 表示结构或中文外部门槛未通过。候选文件不会自动替换当前在线张量档案。

## 门槛

- 睡眠计划必须包含关系候选。
- 候选角色映射必须精确覆盖当前 `roles`。
- 候选持有人映射必须精确覆盖当前 `holders`。
- 当前借出人映射作为需要保留的旧张量关系一起构建。
- 每个映射回读标签必须正确。
- 张量回读相似度必须达到 `0.9`。
- 保存后重新加载必须得到相同门槛结果。
- 当前投影与候选对全部关系的输出必须一致。
- 候选文件不得比当前投影增长超过 `5%`。
- 候选读取延迟不得比当前投影慢超过 `50%`。
- 发布态还要求中文多轮报告至少 `60` 个场景、`300` 个用户轮次且总体通过。

## 当前边界

- 这仍是关系张量，不是完整中文骨干或全部事实记忆。
- 候选没有执行中文聊天、行为路由和语言质量门槛。
- 没有自动发布、父版本比较或多候选合并。
- 通过门槛只说明当前有限关系能被候选张量稳定读出。
- 下一步需要把候选与当前投影做差分、记录文件大小和延迟，再接入候选发布事务。
