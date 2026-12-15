# 生成账本锚定公钥交接

2026-12-16。第 2 项在隔离环境完成公钥交接复核。旧版[签名锚点](spora-trace-anchor-20261215.md)可以检查账本头，验证方还需要知道该信任哪一个公钥。本轮只轮换锚定密钥，运行见证公钥保持不变。

## 方法

参考 [TUF 1.0.37 根元数据更新](https://theupdateframework.github.io/specification/latest/)，沿用仓库的 research_root_trust 和 trace_anchor。每版只有一个锚定公钥。交接必须同时满足下列条件。

1. 核对单独保存的旧策略指纹和当前检查点指纹。旧策略和新策略都在有效期内，版本只增一，前版摘要相符。
2. 旧钥与新钥不同。双方签署同一份新策略，其签名角色包含版本和检查点摘要。每方还须签署该检查点，锚定钥与运行见证钥分开。
3. 重新验证生成账本和见证链。核对事件数、两个链头与见证公钥指纹。交接只覆盖被核实的那一刻。

这是对更新步骤的局部借用，未实现完整 TUF。过期恢复、多人门限与紧急撤销不在本次范围内。

## 验证

六项新测试和既有相关回归共 27 项通过。覆盖连续两次交接、旧指纹重放、缺一方签名、跳版、换父版、换见证、同长度分叉、过期和错配锚点。合成 SQLite 账本从 2 个事件增至 4 个后，原材料不再适用。测试首次续写误用初始见证状态，验证器发现序号不连续。改用上一轮返回的见证状态后通过，保留错误续接作为回归用例。

新进程只收到公开材料路径和单独传入的指纹、测试时刻，重新读取合成账本。返回值与预期新策略摘要相同。另用本机 DeepSeek 分词器实测模块命令，版本 2，账本 2 个事件，退出码 0。合成内容未经过模型推理。

~~~powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
.\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_spora_trace_anchor_rotation tests.test_research_signer_registry tests.test_generation_trace_witness_verifier tests.test_spora_trace_checkpoint tests.test_spora_trace_witness tests.test_generation_trace_witness
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.verify_spora_anchor_handoff --help
~~~

复核入口接收账本和只含 previous、successor、old_anchor、new_anchor 四项的公开 JSON。另传 --witness-public-key、--trusted-policy-sha256 和 --trusted-checkpoint-sha256。后两项分别使用 root_policy_digest(previous) 与 SHA-256(canonical(anchor_payload) 的 UTF-8 字节)。需要经历日志或运行绑定的场合同时传对应文件。

## 尚缺的证据

输出 verified_pending_external_pin 只给出待保管的新指纹。验证器不自动修改信任状态。单独进程仍共享本机权限。独立一端还需要保存最新接受版本，串行处理竞争交接，防止旧快照、旧指纹和旧材料整体回退。测试只使用临时生成的密钥，未接触真实私钥，没有部署到默认生成路径。

生成解释的因果忠实度仍为 untested。下一项鉴别实验应在保持问题不变时分别替换关键证据与无关文字，独立记录答案和公开理由是否响应变化。
