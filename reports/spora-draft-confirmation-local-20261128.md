# 孢子地点草案的提交前复核

2026-11-28。此前一次性操作模型将 128 条已定位的批准中的 74 条识别成撤回。本轮在本机第 22 层试用入口实现显式复核。ConFormBench 核对整份状态是否只包含用户已确认的承诺，Hy-MultiTurn 区分条件满足后的执行与应等待的情况。由语言输入提出操作，实际提交使用当前草案的具体动作、地点及版本。 [上轮结果](spora-draft-scope-20261128.md) · [ConFormBench](https://aclanthology.org/2026.emnlp-main.2137/) · [Hy-MultiTurn](https://arxiv.org/abs/2607.29196)

## 本机试用

在第 22 层地点草案入口上增加 --draft-confirmation。命令或支持的中文句式可以提出提交、部分提交或撤回。预览使用已有读出器从草案张量解码地点，并保存将执行的操作和草案修订版本。收到对应的「确认提交」或「确认撤回」后，现有草案事务执行预览的动作。收到「取消这次地点操作」时，结束复核并保留草案。

补写导致旧预览过期。确认另一种操作时会明确显示当前待核对的动作，保留该次待办。待核对状态随清空或重启结束，长期版次档案按原路径保存。本轮处理一份活动地点草案，确认回复使用明确短句。可试用的中文范围和对话模式见 [本机使用说明](../docs/version-chat-local-use.md)。

## 实机结果

通过真实 Windows 启动器完成首启 **40/40**、重启 **4/4**。覆盖填齐前拒绝提交、引用确认句、询问是否可以提交、确认动作不符、取消、重复确认、指定单项、预览后改值、已确认值保持、清空和重启。

- 整份预览从张量显示「装订在柳台、交稿在石桥」。正式确认后，同一入口从已确认张量重新生成两项地点。
- 在单项预览显示谷楼后把地点改成云楼，旧确认回复收到版本过期提示，已确认地点仍然为柳台、石桥。重新预览并确认，只替换装订地点。随后撤回交稿草案，神经读出保持云楼、石桥。
- 重启后的旧确认无待办。长期档案仍读回红茶，SQLite 完整性检查为 ok，数据库主文件摘要一致。

17 项相关单元测试通过。额外检查可选开关关闭时仍走原有撤回路径。本轮没有更新语言权重。先前操作模型的开放用语误判仍需在证据分类与真实会话分流上处理。 [逐轮结果](/D:/SPORA/runs/research/spora-draft-confirmation-local-v1/result.json)

## 复现

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_draft_confirmation_local runs/spora-composition-late-gates-20-23-24-v1/candidate.pt runs/spora-gelu24-recurrent-layer22-v1 runs/research/spora-role-working-state-binding-v1 runs/research/spora-draft-confirmation-local-new
~~~
