# 写入时的地址和重启后的读值是否对应

2026-12-18，第 3 项，继[历史页稳定性](spora-page-stability-20261218.md)。上次单独交换第 5 层两列时，第 17 层来源检查没有变化。这次从新写入开始核对两层各自的地址、矩阵和版本，专门检验此前漏掉的错绑。只用合成事件和本机 CPU。正式经历只复查资格，仍为 `unverified_source`，没有训练授权。

## 设计

复查 [SamePath](https://arxiv.org/abs/2612.11575)、[Certunda](https://arxiv.org/abs/2612.12468) 和 [BitExact LLM](https://arxiv.org/abs/2612.14014) 的原始摘要。不同执行路径的舍入差异不能直接解释为内容变更。本实验不复现其内核或跨硬件证明，只在本机固定单线程、CPU 版 PyTorch 和相同检查点上比较。[CacheReforge](https://arxiv.org/abs/2609.30884) 与[回滚一致性研究](https://arxiv.org/abs/2608.15939)讨论 KV 状态；这里只借鉴分层版本和实际参与计算的输入检查。

[隔离脚本](../scripts/history_page_binding.py)沿用[结构日志](../spora/structural_journal.py)、[矩阵摘要](../spora/research_bound_feature_memory.py)和实际的 `SporaChat.replay_structural_journal_event` 有限事件分支。检查点 SHA-256 `0efc4a94d9aebf198fcb0098c7b9bbaca2f968feab452d1b75f4133303487d83`。全新键 7、8、9、11，按正向或反向循环排列，值沿用上轮四键公式。两次各写入 64 条，分别在第 8、32、64 条保留依据。三个前缀相互重叠，不是六个独立场景。

1. 采集时直接观察每个 `write_temporal` 历史分支的实际输入，要求单位写入门，核对新增、更正、游标与事件键。不开当前矩阵的记录。每个前缀将检查点、日志链头、编码版、游标、事件键序列、正则项、层位、初值、已写矩阵及有序地址列绑定到一个摘要。两份合成日志各 34,562 字节，凭据清单 654 字节，不落盘地址向量。
2. 另起进程，先比对另外传入的清单摘要、日志文件及事件内容，再重放。对比重放时的真实写入、每次一个事件的地址重建和整页批量重建。严格核对采用逐条路径，不给批量路径放宽阈值。读入副本经摘要验证后才交给原双层求解器。只在选择读值后用写入目标算误差。
3. 绑定失败不返回读值。只有绑定成功但地址数值不稳时，才沿用原双层同时回退。检查只覆盖本次求解用到的输入，不代表对所有模型状态的签署。观察器仅在单进程实验作用域内临时使用，退出时还原。

## 结果

重放时六个前缀都复现采集凭据。逐条重建的两层共 12 组均与写入地址逐位一致；同一输入整页计算时，12 组均未逐位相等。下表地址差是两层最大元素绝对差，重建误差是各层最大列欧氏距离，不能直接比较这两个量。

| 序列 | 批量地址差 | 第 5 层重建误差 | 第 17 层重建误差 |
| --- | ---: | ---: | ---: |
| 正 8 | 1.30e-7 | 2.52e-6 | 2.81e-6 |
| 反 8 | 1.64e-7 | 2.64e-6 | 2.64e-6 |
| 正 32 | 1.49e-7 | 4.88e-6 | 3.91e-6 |
| 反 32 | 1.64e-7 | 7.05e-6 | 4.04e-6 |
| 正 64 | 1.38e-7 | 2.56e-5 | 1.52e-5 |
| 反 64 | 1.64e-7 | 2.54e-5 | 1.46e-5 |

六个前缀均未触发数值回退。这组使用了不同的键，不能据此声称解决了上轮 64 条时的条件数问题。

**异常对照全部在读前被拒绝，共 64 个组合。** 矩阵半精度往返、地址微扰、两层一起换列、仅第 5 或仅第 17 层换列、改变编码版、替换链头、缺少凭据，各六次；当前凭据下退回较短旧页四次。追加同长度对照：另写一组只把首事件目标从 0 换成 7 的历史，确认控制器动作和两层地址不变而矩阵有变化，单独替换其中一处矩阵，各六次。样例共享输入和事件，不能作为普遍检出率。

**不能检测整套回退。** [单元测试](../tests/test_history_page_binding.py)也保留了相反例子：调用方连同旧凭据一起回退，旧状态仍然自洽。外部最新链头和独立来源见证仍然缺失。本机重放不是来源真实性证明，不对旧页补签，也不能把同一进程的检查当作防止任意代码修改的保障。未加载语言权重，未进入真实生成。

## 复验

在仓库根目录用不存在的实验目录，两个命令分进程执行。复核时传入已核对的清单摘要，不从待检查文件现场取值。

```powershell
$env:PYTHONPATH="$PWD/runs/research/history-cpu-deps;$PWD/runs/open-base-deps"
$env:TMP=$env:TEMP="$PWD/runs/research"
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$r='runs/research/history-page-binding-20261218-c'
.venv/Scripts/python.exe -B -X utf8 -m scripts.history_page_binding $r
.venv/Scripts/python.exe -B -X utf8 -m scripts.history_page_binding $r --verify f5c60719f3b156b1eb2cc0c9c8fe48216982bd60464d4ee1a6e68fbe3e7108c4
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_history_page_binding tests.test_history_page_stability tests.test_history_page_read_audit tests.test_spora_history_intervention tests.test_history_site_ablation tests.test_history_sites_cpu tests.test_structural_journal
```

本机 `-a`、`-b` 两次从空状态采集得到上述同一清单摘要。两次复验的单行 JSON 去掉末尾换行后，UTF-8 SHA-256 均为 `3bb380789546b846c3c6260b9aed2f0c24cffb368081e7e1823880edebd2d2d7`。七组 40 项测试通过。

下一轮先查已有解码读点和原始研究，在新合成页上只测冻结读取器、固定隐藏输入，不做语言生成。比较同一个历史事件在后来值变化时，原读与核验后校正读的两层残差变化；同时检查真换目标的敏感性、当前路径不变和无依据拒绝。不要把数值修复直接算成回答收益。
