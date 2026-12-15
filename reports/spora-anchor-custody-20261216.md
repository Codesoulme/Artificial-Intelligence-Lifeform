# 同一检查点下的密钥交接与回退检测

2026-12-16。接续[交接验签](spora-anchor-handoff-20261216.md)。两个进程各自提交同一前版的不同有效后继，数据库只接受其中一个。独立保存的最新回执可以揭示本机库回退。连同回执一起回退时，检查仍然通过。

## 研究依据

参考 [C2SP 见证协议](https://github.com/C2SP/C2SP/blob/main/tlog-witness.md)对原子核对和应答前持久化的要求，以及 [TUF 根更新](https://theupdateframework.github.io/specification/latest/)的逐版验证。[跨组织离线证据核验研究](https://arxiv.org/abs/2608.28542)将检查点、追加连续性和授权分开核验。这里只实验固定检查点上的策略交接，未实现跨检查点的一致性证明、C2SP 服务或完整 TUF 客户端。

## 实现与验证

[研究入口](../scripts/research_spora_anchor_custody.py)只存一行，包含版本、策略摘要和检查点摘要。`provision` 由保管方从可信起点一次建库，拒绝覆盖。`accept` 先重验合成生成账本、见证和双签，再由 SQLite 在 `BEGIN IMMEDIATE` 事务内读取前版并决定是否推进。只有提交成功才返回新记录。相同有效交接可重试，仍需通过时间和签名检查。`confirm` 用另存的最新记录核对库中三项内容。返回值本身没有独立签名，保管方须确保传递和留存可信。

|合成检查|实测|
|---|---|
|进程提交后丢弃响应，另一进程重试|得到同一第 2 版，推进到第 3 版后第 1 到 2 版的请求被拒|
|两个进程都完成验证后同步释放|仅一个提交成功，另一份冲突，胜方重试结果一致|
|恢复先前库副本|与最新记录不符，使用同样陈旧的副本核对则通过|
|重复初始化或缺库|拒绝覆盖和隐式建库|
|版本不符或重试时删掉签名|拒绝且保留原记录|

[专项](../tests/test_spora_anchor_custody.py) 5 项，含相邻回归共 32 项通过。只使用临时密钥与合成记录，未进行断电、跨设备或独立账户实验。账本在核验后可能继续追加，回执只代表当次检查点。该实验尚未接入默认入口，不验证解释忠实度，也未产生真实学习许可。

```powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
.\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_spora_anchor_custody tests.test_spora_trace_anchor_rotation tests.test_research_signer_registry tests.test_generation_trace_witness_verifier tests.test_spora_trace_checkpoint tests.test_spora_trace_witness tests.test_generation_trace_witness
```
