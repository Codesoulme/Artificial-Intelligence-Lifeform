# 会话地点草案的本机回放

此前模型会把「两项齐了再记」误读为单项许可。ConFormBench 按完整记录检查每轮是否只保存已确认的信息，Hy-MultiTurn 将等待与执行分别评分，Event-DST 提供了让一个事件关联多个字段的思路。本轮先实现可逐步补齐和撤回的工作状态，并从同一个本机入口验证明确授权的效果。 [上轮授权试验](spora-role-batch-policy-20261128.md) · [ConFormBench](https://aclanthology.org/2026.emnlp-main.2137/) · [Hy-MultiTurn](https://arxiv.org/abs/2607.29196) · [Event-DST](https://aclanthology.org/2026.conll-main.30/)

## 实现与验收

- 草案中的地点用现有词汇写入器编码成低秩张量，暂存前执行一次实际读回。合答只从已确认状态取张量。完整确认必须收到所需的全部地点，允许只写一项时须明确点名，该动作的张量更新后，其余部分继续待确认。撤回只丢弃尚未确认的改动。
- 补写会生成新的内部草案版本。底层拒绝过期版本、已撤回和其他会话的草案。普通版次查询可穿插进行，重启或清空对话结束临时地点状态。版次档案继续跨进程使用。
- 使用 Windows 的实际启动脚本，两次启动共享一份隔离的版次档案。内容涵盖初始登记、提前确认、填齐后尚未确认、另查长期事实、撤回、仅确认一项、修改同一个草案地点、补齐和重启。生成地点答复核对动作归属、两个真实复制动作与正常结束。自然语言选择是否等待仍沿用独立研究结果，本轮通过显式命令指定草案操作。

## 结果

首启 **30/30** 项，重启 **7/7** 项通过。两次用时约 112 秒、109 秒，均包含模型加载。第一次完整确认后，模型生成「装订在柳台，交稿在石桥。」先写入另一组地点再撤回，回答仍一致。明确只确认装订后，它生成「装订在谷楼，交稿在石桥。」草案中的交稿地点从雨亭改为灯馆后，直到确认才生成「装订在谷楼，交稿在灯馆。」期间穿插查阅长期的饮品记忆仍能正常读到红茶。

第二个进程无法继续确认旧草案，也没有上一进程已确认的临时地点。长期版次档案重启前后摘要相同，含一条经过张量读回的记录，SQLite 完整性检查为 `ok`。73 项相关单元测试通过，覆盖旧草案版本、跨会话拒绝、撤回及局部提交保留另一项张量。试验入口需要 `--role-drafts`，普通对话的口语授权仍单独评测。 [本机逐项回放](/D:/SPORA/runs/research/spora-role-drafts-local-v1/result.json) · [启动方式](../docs/version-chat-local-use.md)

## 复现

```powershell
.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_role_drafts_local `
  runs/spora-composition-late-gates-20-23-24-v1/candidate.pt `
  runs/spora-gelu24-recurrent-layer22-v1 `
  runs/research/spora-role-working-state-binding-v1 `
  runs/research/spora-role-drafts-local-new
```
