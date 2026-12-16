# 两个会话使用同一请求号时，回执归谁？

2026-12-16，第 5 项。接续[迟到回执](spora-ui-delivery-20261216.md)和[模型读出诊断](spora-ui-receipt-choices-20261216.md)。本轮只改研究宿主，未训练、未调用真实执行端，也未变更默认入口。

## 复现与修复

两个会话共用一本账，依次渲染相同的控件，均用 `tap` 登记操作。旧实现以请求号在全库去重。第一边登记成功，第二边报 `UI action request id was reused for another action`，账本停在 5 条。故障发生在提交前，并未观察到回执串到另一边。

[动作登记](../spora/research_learned_revision_state.py)沿用每版界面只接收一个动作的约定。在写锁内按生成事件找已登记的动作，首次登记使用 `ui-action-v2:{generated_event_id}`。同版同号同参数的重试返回原事件，不同请求或参数冲突则拒绝。旧记录重用原键，不重写归档。请求号可以跨版本复用，重试必须携带原版本，不能改投最新界面。结果仍按动作事件定位。

## 合成复验

[测试](../tests/test_generative_ui_delivery.py)分别统计请求提交、实际效果和可查询回执。模拟端收到两次相同提交也会记录两次；跳过重试发送的是测试宿主。两个会话交错操作，非并发压力测试。

| 检查 | 观察 |
|---|---|
| 互换两个动作的受理、超时、成功、拒绝消息 | 8 次均被拒绝，链头未变 |
| 两边各登记后重试一次 | 各返回自己的动作事件，SQLite 记录 2 次提交，只有第一边生效 |
| 第一边只见受理，第二边只见超时；先公开第二边的拒绝 | 子进程恢复第二边为拒绝，第一边查空仍未决 |
| 再公开第一边的成功，重新加载并分别修订 | 两版分别引用对应的最终回执，账本共 12 条 |
| 手工构造旧键 `ui-action:tap`，归档后另开同号操作 | 新操作独立登记，旧操作在归档前后均可重试，改变回执要求被拒绝 |

在仓库根目录复验，20 个模块 128 项通过，耗时 83.059 秒：

```powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
$modules = Get-ChildItem tests -Filter 'test_generative_ui*.py' | ForEach-Object { 'tests.' + $_.BaseName }
.\.venv\Scripts\python.exe -B -X utf8 -m unittest @modules
```

## 研究依据与边界

- [AWS 重试设计](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/)及 [EC2 幂等范围](https://docs.aws.amazon.com/ec2/latest/devguide/ec2-api-idempotency.html)区分请求号适用范围及重试参数冲突。以生成事件划分范围是本项目基于单动作约定的选择。
- 复核 [故障注入研究 v2](https://arxiv.org/abs/2611.23353v2)与[不确定结果恢复研究 v1](https://arxiv.org/abs/2610.41453v1)的摘要。前者单独检查目标端，后者区分实际完成和证据足以确认。这里借用测量方法，未复现实验规模及故障集。

拒绝错投不等于鉴别回执真伪。尚未验证真实授权、网络中断或执行端崩溃，不能承诺恰好执行一次。也没有新证据推翻冻结模型误报成功的记录。下一步只做一次合成中断对照：登记后未发送与已生效未回传，在可见记录相同时都应保持未决，恢复只读查询，不自动补发。另记独立目标端观察到的提交和效果。没有事前预测或容量缺口的证据，不启动第 6、7 项。
