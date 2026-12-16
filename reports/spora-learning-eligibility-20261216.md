# 学习资格审计：反馈、见证与许可分别核对

2026-12-16，第 2、4 项接续。此次增加只读审计。验证器在本机临时副本中读取核验所需的记录，输出不包含问题、回答、反馈正文、签名正文或模型权重。不创建正式反馈、不代签、不训练。

## 为什么需要单独审计

正式目录 `runs/deepseek-free-profile/value-experience.jsonl` 有 1 条 `value_experience`，但没有 `generation.sqlite3`。因此它的原始记录不能与一次经过生成见证的模型输出绑定，也没有配套的明确反馈账本或决定账本。旧[运行时盘点](../scripts/audit_spora_feedback_permission.py)显示 `feedback=0`，只能说明这份文件里没有运行时反馈事件，不能推出用户从未留下反馈。

已有[明确反馈接口](spora-explicit-feedback-20261215.md)把反馈记录、生成见证、用途和决定分开。[反馈复核](spora-feedback-review-20261215.md)要求独立来源链头、公钥和签署回执后才重建有效用途。原始研究也支持分开处理： [MemCtrl](https://arxiv.org/abs/2612.16892)把不保存、删除和暂时不使用区分开；[LLM Memory After Source Revocation](https://arxiv.org/abs/2612.12564)显示撤回来源后派生记忆仍可能残留；[Execution-Bound Authorization](https://arxiv.org/abs/2612.00103)将许可绑定到规范化执行对象。这里只吸收边界设计，不把论文结果当成 SPORA 的成绩。

## 新的审计入口

[审计脚本](../scripts/audit_spora_learning_eligibility.py)在临时目录复制日志、SQLite 数据库及其 WAL 文件，只在副本上核验。原路径在读取前后比较文件摘要，不将摘要或链头写入输出。调用者提供独立保留的链头和可信复核公钥时，工具重新验证生成、明确反馈与签署决定，并计算有效许可。有签名生成链时还需提供可信见证公钥。工具不能证明凭据确实存于独立权限域；旧合成资料可按预留链头复算，但会明确标成无签名生成链。

状态含义如下。

| 状态 | 含义 | 可训练 |
|---|---|---:|
| `missing_source` | 没有经历日志 | 否 |
| `unverified_source` | 有日志，但没有可验证的生成见证 | 否 |
| `missing_independent_pins` | 有来源，但调用者没有提供外部保留的链头或可信公钥 | 否 |
| `no_explicit_feedback` | 来源和见证可核验，但没有明确反馈 | 否 |
| `feedback_unapproved` | 有当前明确反馈，但没有签署学习决定 | 否 |
| `approval_invalidated` | 曾有许可，但新反馈使旧许可失效 | 否 |
| `approval_withdrawn` | 许可链存在，但当前用途已撤回 | 否 |
| `active_review` | 当前仍有有效许可，可进入单独的离线候选评估 | 仍为否 |
| `inconsistent_evidence` | 来源、数据库、链头或公钥不一致 | 否 |

`active_review` 也不会自动打开训练开关。它只说明输入满足继续人工审查的最低条件。训练仍需独立数据拆分、候选登记、回归门槛和回滚点。

## 当前目录结果

运行结果只返回以下元数据。

```json
{
  "active_permissions": null,
  "format": "spora-learning-eligibility-v1",
  "present": {
    "journal": true,
    "generation": false,
    "feedback": false,
    "decisions": false
  },
  "runtime": {
    "experiences": 1,
    "feedback": 0,
    "outcomes": 0,
    "choices": 0,
    "missing_generation": 1
  },
  "status": "unverified_source",
  "training_authorized": false
}
```

因此本轮没有可纳入模型学习的真实经历。这个结论限于当前正式目录和它的文件状态，不能扩展为用户从未提供过反馈。

## 合成闭环复核

在临时签名见证账本上测试了无反馈、未批准反馈、允许、更正、撤回、运行时新信号、错误见证公钥、损坏数据库、分用途撤回和读取期间并发写入。另用旧合成封存目录交叉复核：明确反馈事件 6 条，签署决定 4 条，撤回后仍有更正、结果两项用途有效。该目录的运行时反馈计数为 0，与明确反馈并存，验证了两个计数不能合并。公钥、来源链头、决定链头或数据库不匹配时不报告有效许可数。

含本轮测试的 13 个相关模块共 83 项通过。旧合成封存目录 11 个文件摘要保持不变，正式经历文件前后摘要保持不变。没有把合成资料放进正式经历，也没有提交原始正文、私密账本或权重。

```powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
.venv/Scripts/python.exe -B -X utf8 scripts/audit_spora_learning_eligibility.py runs/deepseek-free-profile/value-experience.jsonl

$r='runs/research/spora-feedback-review-v1-20261215'
$o=Get-Content "$r/result.json" -Raw | ConvertFrom-Json
.venv/Scripts/python.exe -B -X utf8 -m scripts.audit_spora_learning_eligibility `
  "$r/isolated.jsonl" `
  --trace-head $o.trace `
  --feedback-head $o.feedback `
  --decision-head $o.heads[-1] `
  --public-key $o.public
```

第二条命令只复核隔离合成资料，不将其变成正式学习资格。下一步仍需真实、可见证的经历和明确反馈，才能建立无记忆、只读检索和可修订记忆的实际比较。
