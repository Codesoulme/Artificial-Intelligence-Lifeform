# 睡眠候选档案批准流程

2026-12-12。睡眠张量候选不能直接替换在线档案。批准流程使用隔离档案完成中文多轮、记忆查询和旧行为回归。

## 步骤

### 1. 生成候选

使用 `scripts.spora_sleep_replay` 生成并验证睡眠张量候选：

```powershell
--tensor-candidate <candidate.pt>
--compare-current-tensor <current-associations.pt>
```

当前阶段还不需要提供 `--language-gate`，因为中文回归尚未运行。

### 2. 创建隔离档案

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_spora_sleep_profile `
  --source-profile runs/spora-local-profile `
  --tensor-candidate <candidate.pt> `
  --output-profile runs/research/<isolated-profile>
```

隔离档案复制：

- 修订状态 JSON；
- 来源张量；
- `ledger-segments/`；
- 睡眠候选张量，作为新的关联张量；
- 文件摘要清单。

源代码中的在线档案不会被修改。

### 冻结自动回归集

60 场景、300 轮自动回归由固定生成器产生：

```powershell
.\.venv\Scripts\python.exe -m scripts.build_spora_sleep_acceptance `
  runs/research/spora-sleep-publish-dataset-v2-20261212.json
```

v2 数据集 SHA-256：

```text
D9B3510D0D0FC6C18293494FDC81866109A5EB10B143CFFF8FB1F05334733BC4
```

该集合只用于自动发布回归，不是开放聊天质量证明，也不能进入训练。

### 3. 每个场景使用独立副本

聊天回归器新增 `--learned-profile-template`。每个场景会复制一份隔离档案，避免场景之间共享新写入。

```powershell
.\.venv\Scripts\python.exe -m scripts.audit_spora_chat_regression `
  <checkpoint> <layer22> <frozen-data> <output> `
  --no-recurrent `
  --parent-only `
  --learned-revision-head <spans.pt> `
  --learned-revision-result <result.json> `
  --learned-tensor-primary `
  --learned-profile-template <isolated-profile>
```

### 4. 构建语言门槛

```powershell
.\.venv\Scripts\python.exe -m scripts.build_spora_language_gate `
  <output>/result.json `
  <frozen-data> `
  <language-gate.json> `
  --manual-review <manual-review.json>
```

门槛要求：

- 至少 60 个场景；
- 至少 300 个用户轮次；
- 每一轮都有机器检查；
- 机器检查通过率至少 90%；
- 截断率不超过 1%；
- 人工复核 300 轮；
- 人工有效轮次至少 90%；
- 严重机械重复率不超过 5%。

没有人工复核时，门槛必须保持未通过。

### 人工复核工作台

导出待审队列：

```powershell
.\.venv\Scripts\python.exe -m scripts.spora_review_language_outputs export `
  <output>/parent.json `
  <output>/manual-review-queue.jsonl
```

每条记录必须补上布尔字段 `passed`，可选补 `severe_repetition`。然后生成人工门槛：

```powershell
.\.venv\Scripts\python.exe -m scripts.spora_review_language_outputs apply `
  <output>/parent.json `
  <completed-review.jsonl> `
  <manual-review.json>
```

缺少任意一轮、重复 ID 或类型不正确都会拒绝生成。

可先生成辅助标记报告：

```powershell
.\.venv\Scripts\python.exe -m scripts.spora_review_assistant `
  <output>/manual-review-queue.jsonl `
  <output>/review-assistant.json
```

辅助器只标记空回答、明显重复、机器检查失败、缺少 required、命中 forbidden 和超长回答。`needs_closer_review=false` 仍不是人工批准。

### 5. 最终比较

把通过的语言门槛 JSON 交给 `--language-gate`。只有候选回读、结构差分和语言门槛全部通过，`publish_ready` 才能为真。

## 烟测结果

当前用“与现有关联张量完全相同”的等价候选跑通了审计链路：

- 10 个场景；
- 21 个用户轮次；
- 9 个机器检查全部通过；
- 21 轮正常结束；
- 0 轮截断；
- 语言门槛正确判定未通过，因为规模不足 60 场景、300 轮。

该烟测只证明隔离和审计链路，不证明睡眠候选带来能力提升。

## 300 轮基线

v1 曾把“回归编号”直接拼入用户问题，模型复述编号污染了未知问题结果，因此 v1 仅保留为失败记录。

v2 把编号移到独立 `id` 字段后重跑：

- 60 场景；
- 300 个用户轮次；
- 300/300 轮都有机器检查；
- 通过 144 轮；
- 截断 1 轮；
- 自动通过率 48%；
- 发布门槛未通过。
