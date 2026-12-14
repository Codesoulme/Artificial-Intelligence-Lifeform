# 本机聊天中的候选确认、例外和选择

本轮把评分约定和一次性例外接进已有的 Windows 版次聊天入口。Adaptive Personalization Under Preference Epistemic Uncertainty 强调随证据改变回应，StateMemBench 区分旧状态与当前状态，Hy-MultiTurn 将对象归属和行动抑制分别检查。这里将「这家评分低一点也行」解析成待确认提议，用明确全名的确认和选择命令执行后续状态变更。 [偏好不确定性研究](https://arxiv.org/abs/2610.40930) · [StateMemBench](https://arxiv.org/abs/2608.19652) · [Hy-MultiTurn](https://arxiv.org/abs/2607.29196) · [例外研究](/D:/SPORA/reports/spora-numeric-exceptions-20261128.md)

评分工作区只在启用命令行开关时创建独立 SQLite 档案。候选名称提供固定的数值张量地址，评分、要求、证据版本和例外继续使用研究状态的张量。SQLite 将一次例外的消费和选择记录写在同一个事务中。选择复报识别同一证据与要求版本，返回上次的记录。两次并行评估形成的旧确认无法恢复已消费的例外。未确认提议与指代范围仅在当前会话保留。回放使用独立档案，所有选择都是本机内部登记。

## 实机回放

首次经现有 Windows 启动脚本加载两层循环注意力模型，通过 16/16 项。第二个独立进程打开同一档案，通过 17/17 项。原评分规则为至少 4.5 分。白榆 4.2 分，青杏 4.3 分，南湖 4.8 分。确认白榆的例外后，青杏仍被拒绝。选择白榆时消费一次例外，重发选择命令返回同一个登记时刻。已确认并使用的选择在重启后读回。只提出而尚未确认的青杏例外无法跨进程确认。评分改为未知、门槛从必须改为最好，均使各自的旧提议失效。

同一启动入口仍成功登记并重读原版次记忆中的饮品「果茶」。其档案保留一条版次记录。评分档案完整性检查为 ok。首启和重启分别约 106 秒与 111 秒，包含本机模型加载。回放语句由本轮编写，测试的是实际命令、版本和事务，口语归属仍以明确候选与有限问法为范围。 [首启和重启结果](/D:/SPORA/runs/research/spora-rating-choice-chat-v1/result.json)

追加的第三个独立进程通过 9/9 项。先查果茶，再转到评分候选。旧查阅的「上一版」因此要求重新说明对象，随后「这家评分低一点也行」也要求重新确定焦点。重新评估白榆后，例外确认与选择流程正常。这一轮验证了评分和版次对话的临时范围互相独立。最后补充的错误路径在单元测试中检查，包括评估未登记的候选后清掉旧焦点。 [转题回放](/D:/SPORA/runs/research/spora-rating-choice-chat-v1/topic-isolation.json)

8 项评分事务和范围测试、13 项既有版次聊天测试通过。注入 SQLite 更新失败后，选择记录没有写入，一次例外保留可用。重试成功时，两项变化一起提交。同一档案通过独立连接重开后能读取已确认而未消费的例外。当前范围仍是评分、一个局部例外及明确选择，下一步是扩大自然候选定位和多条件选择的核对范围。

## 复现

```powershell
.\.venv\Scripts\python.exe -u -m scripts.audit_spora_rating_choice_chat `
  runs/research/spora-rating-choice-chat-new `
  runs/spora-composition-late-gates-20-23-24-v1/candidate.pt `
  runs/spora-gelu24-recurrent-layer19-v2 `
  runs/spora-gelu24-recurrent-layer22-v1
```

[本机启用方法](/D:/SPORA/docs/version-chat-local-use.md)
