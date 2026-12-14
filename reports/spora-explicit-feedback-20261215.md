# 给指定的一次回答留下反馈

2026-12-15。接续[学习许可实验](spora-feedback-permission-20261215.md)。新增[本地入口](../scripts/spora_feedback.py)，没有修改自由聊天、排序、回忆或模型参数。**能定位某一轮，并不代表模型已经学会反馈中的内容。**

## 为什么分开记录

运行时的自动观察依赖上一轮和正负词。比如“日期为周三”没有情绪词，而且可能纠正的是数轮之前的回答。新工具在模型输出之外记录这类反馈，不假装理解用户没有明确指定的目标。

[MemCtrl](https://arxiv.org/abs/2612.16892)区分不保存、遗忘和暂不使用。[StateGraph](https://arxiv.org/abs/2611.02912)强调只在实际依赖失效时修订相关状态。[来源撤回研究](https://arxiv.org/abs/2612.12564)指出，派生内容可能在原始来源撤回后继续影响结果。本轮明确指向原经历和用途，检查具体依赖，不靠文本相似度猜测。撤回只终止本工具中的使用资格，不物理删除数据，也不证明模型遗忘。

## 使用方法

仅限已有生成账本和逐条写入见证的经历。当前指定正式目录仅一条无回执的旧经历，无法选取，工具不会补证。以下 PowerShell 示例适用于已有见证的本地日志。`list` 默认只展示引用、时间及各用途最近记录的状态。`show` 才会展示该轮问题、最终回答和最近的反馈原文，不展示推理段。先核对目标，不要把终端输出上传。

```powershell
$py = '.\.venv\Scripts\python.exe'
$tool = 'scripts/spora_feedback.py'
$log = 'runs/deepseek-free-profile/value-experience.jsonl'
$state = & $py -X utf8 -B $tool $log list | ConvertFrom-Json
$state.turns | Format-Table observed_at,generation
$turn = Read-Host '输入要核对的完整 generation'
& $py -X utf8 -B $tool $log show $turn
```

仅在确认要留下记录时使用 `note`。文字从标准输入接收，不作为命令行参数。Windows 管道请使用 UTF-8。初次指定 `new`，以后替换或撤回必须传该轮、该用途的最新 `note` 值，不能跨轮引用。撤回后重新提交也要引用这次撤回的记录。原始对话新增事件后先重新读取并核对。

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$note = Read-Host '输入事实更正'
$receipt = $note | & $py -X utf8 -B $tool $log note $turn correction --previous new --trace-head $state.trace_head | ConvertFrom-Json
```

用途为 `correction`、`preference`、`outcome`。结果须同时指定 `--outcome success|failure|mixed|unknown`，未知结果保留记录但不可送审。撤回示例：

```powershell
& $py -X utf8 -B $tool $log withdraw $turn correction --previous $receipt.note --trace-head $state.trace_head
```

反馈写入与日志同名的 `.explicit.sqlite3`，在本机以明文保存。`review` 只导出未签名的证据描述；`verify` 只复核已有外部签名的决定数组，须另行提供可信公钥、生成账本、反馈账本和决定链的最新指纹。`list` 返回的本机指纹可用于并发核对，不能替代独立信任来源。没有自动签发或自动训练。

## 验证结果

[实现](../spora/research_explicit_feedback.py)复用事件账本、生成与经历校验、上一轮的签名投影。只有经验证且有逐条见证的经历可以成为目标。每次明确选择的用途独立更新；签名绑定原始生成、经历摘要、经历见证、反馈事件、运行时观察和用途。普通聊天若出现同一经历的新自动信号，在下一次重新加载时暂缓对应旧许可。自动好恶未标明具体意图，因此保守地同时影响更正和偏好，结果单独处理。

同一目标、用途和前一版本只能产生一个后继。相同请求可重试；过时请求不能使旧版本恢复。旧回执重试返回当时的引用及是否仍是该栏最后一条记录。重启后重新验证完整链，原文改动会使校验失败。当前按快照运行，不是跨三个账本的原子发布协议；发布前仍需统一核对最新状态。旧版自动反馈审计不读取这份独立日志，不能替代此处的复核。

[隔离演练](../scripts/probe_spora_explicit_feedback.py)先核对原签封，复制两轮已有 DeepSeek 样本。先向第二轮、再向第一轮提交相同的无情绪词更正，重复提交一次，再给第一轮单独记录表达偏好和结果，更正日期、撤回偏好。共 6 条事件，重复提交没有新增记录。用一次性模拟签名回放五个决定，只有第二轮更正、第一轮新更正及第一轮结果三项仍有效。这里是对历史许可的模拟，不是本人反馈或真实后果。

另起进程重验结果一致。正式经历、原隔离数据库和原经历文件摘要不变。13 个模块 92 项测试通过，含[专项测试](../tests/test_spora_explicit_feedback.py)：SQLite 已提交但回执遗失后重开、同文异轮、独立会话错配、交错修改、范围替换、未知结果、过期链头与篡改。以下复核依赖本机原始样本及隔离产物：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/probe_spora_explicit_feedback.py runs/research/spora-explicit-feedback-v1-20261215 --verify ca2349df501c4d810375f56acdfe72195e613721edd176c6fe47903fc2f07102
```

下一步：把外部复核的目标内容和决定绑定到同一份可验证快照，验证签发前后来源前进、未完成签发、旧决定链回退及恢复。正式授权机制尚未接入，不从现有对话推断许可。
