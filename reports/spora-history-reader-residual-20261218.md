# 后来写入对历史读取器输出的影响

2026-12-18，第 3 项。承接[写入与读取核对](spora-history-binding-20261218.md)。**在本次新四键的 8、32 事件页上，校正后两层对无关更改的响应都减小，所问事件真正改变时响应仍然很强。64 条时三组均回退，没有改善。** 本轮只测固定输入的读取器，不测语言模型答题。正式经历的资格检查仍为 `unverified_source`，未训练或改变默认入口。

## 对照设计

复查 [IA-DeltaNet](https://arxiv.org/abs/2611.34985) 对后来写入干扰的分析、[激活干预方法比较](https://arxiv.org/abs/2309.16042) 的测量问题和 [PatchBench](https://arxiv.org/abs/2610.10276) 的局部对照。补查 [A Circuit for In-Context Learning](https://arxiv.org/abs/2611.05344) 的标签映射研究。后两者任务不同，不能证明本模型的读出已经有效。这里只采用同一问题位置单改一项、分开考察干扰与相关响应的设计，不改变写入递推。

[脚本](../scripts/history_reader_residual.py)使用[原生读取器](../spora/integrated_open_base.py)和核验过的集成快照，层索引 5、17，隐藏宽 1536、记忆宽 90、强度 0.5。真实语言骨干文件只核对摘要，不载入运行。只查询首事件，不使用标签向量或文本答案。没有更换原矩阵、门控、专家或投影。两层分别接收相同固定输入，不模拟层间传播。

- 新键 12、13、14、15 正向、反向循环，目标按上轮公式。另复跑旧双键 0、1 序列作回退对照。每组分别从空状态建四页：原样、只换所问的第一条、只换本人下一次写入、只换另一人下一次写入。替换值为原值加 4 模 8，全部保持动作和地址次序。每页 64 次，取 8、32、64 三个前缀。总计 768 次写入；各组共享输入，不当作独立样本。
- 新进程复核两层写入凭据、日志及事件计划。用实际冻结读取器先算原读，再仅在 `read_retrieved` 入口换入核验后的首事件读向量。检查未替换分支与干预撤销后原读逐项相同。无凭据与第 5 层换列在每个前缀均被拒绝，合计 72 个异常对照。数值回退时不替换向量，两个读点分别重新执行原读并逐项比较。
- 三种输入：全零 FP16、固定非零 FP16、相同非零数值转 FP32。非零输入由单线程 CPU 固定种子 181226 生成。每次干预前后分别读取当前矩阵和同一实体的正交基地址，216 次比较逐项相同。这里检查没有污染当前路径，不证明旧值对当前读取的干扰已经消除。

## 结果

每个条件先计算读取器输出减原隐藏输入的残差，再比较更改前后两个残差向量的欧氏距离。下表为新四键在 8、32 条时的非零 FP16 输入，正反两序共四次对照的范围。不是词元概率或答对数。

| 改动 | 层索引 | 原读距离 | 校正后距离 |
| --- | ---: | ---: | ---: |
| 本人后来值 | 5 | 0.09391 至 0.26971 | 0 |
| 他人后来值 | 5 | 0.00925 至 0.22957 | 0 |
| 所问首事件 | 5 | 23.48929 至 24.06489 | 约 24.55574 |
| 本人后来值 | 17 | 0.05965 至 0.22525 | 0 至 0.001954 |
| 他人后来值 | 17 | 0.01639 至 0.04080 | 0 至 0.002184 |
| 所问首事件 | 17 | 45.19025 至 45.52520 | 46.00429 至 46.00443 |

三种输入下，两类无关变化各 8/8 个层次比较减小；所问事件变化的响应均增大，校正前后变化向量余弦均大于 0.99999。全零 FP16 的两类无关变化校正后至多 0.000123。非零 FP32 下仍有 1.50e-6 至 5.18e-6 的变化，因此 FP16 的零不能解释为数学上无干扰。旧双键在 8、32 条时同样呈现这三种方向，未计入新组。

64 条时第 5 层地址 Gram 条件数正向约 10192.43、反向约 14281.03、旧双键约 14999.64，均超过原上限 10000，第 17 层未拒绝。每组的四个条件拒绝谱相同。两层同时回退，所有距离维持原值。上轮另四个键在 64 条通过，不能据此设定通用长度上限，也不能通过放宽阈值宣称修好。

## 复验

首次采集 `-a` 旧双键误用了四键下标，未生成完整凭据，不参与统计。按实际键数取模后在 `-b` 完整重跑。复验请用不存在的目录，两个命令分进程运行。

```powershell
$env:PYTHONPATH="$PWD/runs/research/history-cpu-deps;$PWD/runs/open-base-deps"
$env:TMP=$env:TEMP="$PWD/runs/research"
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$r='runs/research/history-reader-residual-20261218-c'
.venv/Scripts/python.exe -B -X utf8 -m scripts.history_reader_residual $r
.venv/Scripts/python.exe -B -X utf8 -m scripts.history_reader_residual $r --verify 4bfe057c213389dd56be0da85745b896b71c902699ab7b6d6dfed82587104f8b
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_history_reader_residual tests.test_history_page_binding tests.test_history_page_stability tests.test_history_page_read_audit tests.test_history_reader_audit tests.test_spora_history_intervention tests.test_history_site_ablation tests.test_history_sites_cpu tests.test_structural_journal
```

九组 48 项测试通过。补充回退复算、异常检查和拒绝谱后，两个进程的完整单行 JSON 去掉末尾换行后 UTF-8 SHA-256 同为 `ee32286f78f58fe5a4ae60f368d6f049640cb012b996c6534f81fd9cae93631e`。移除新增的 `rejected` 字段、保留原层号次序后，与首次输出摘要 `93d6291340b01040e8a262c7c14ef5efa1ca673f139613945fe52905710f8f6e` 一致。JSON 重读后按字符串排序会把层 17 放在 5 前，不能用该重排字节做此比较。上轮 `history_page_binding` 的已有日志重放摘要不变。

下一步仍在第 3 项。先审查现有前缀版本与重放成本，查新后比较历史事件写完当时和继续写到 64 条时的可验证读值。前缀必须在当时保留并绑定，不能把事后截短的事件索引配给最终矩阵。单列重算、存储、后续更正对可见性的影响和缺失凭据。无独立见证时只做合成研究，不切换默认路径。
