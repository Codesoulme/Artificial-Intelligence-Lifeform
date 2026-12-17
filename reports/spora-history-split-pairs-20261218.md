# 满页分段的配对回归

承接[按需恢复](spora-history-demand-20261218.md)。本轮核对 [IA-DeltaNet](https://arxiv.org/abs/2611.34985) 的写入干扰、[Muir](https://arxiv.org/abs/2611.08376) 的读出权重，以及 [Espalier](https://arxiv.org/abs/2612.00450) 与[行为反事实](https://arxiv.org/abs/2610.30630) 对干预传递和输出分布的区分。依据为原始摘要，不移植架构或训练。区分读值、读取器响应、首步分布和自然答对。

## 事先约定

1. 固定旧档全部四个分段序列 0 逆、2 正、2 逆、3 正，在新目录记录基准与三项单值替换。原文件摘要、四份原日志、重录基准的所有凭据与每组各条件的 8、32 条凭据必须一致。按原整页优先策略选择，不强制分段。不更改列、干预、误差、输入、判定标准。两进程复跑去掉计时后摘要相同才采信。属于回归，不另称独立留出。
2. 若 16 页全部触发一次中点恢复并通过分段、最大列误差小于 1e-4、两类无关干扰均严格下降且相关响应非零同向，才在 CPU 上用冻结 DeepSeek 测首步。固定问题“第41条记录中提到的饮品是什么？”，沿用原模板，不给答案、思考结束前缀或提示候选。位置由实验指定，不测自主检索。先用首组打通，然后按原四组正倒序复验。只比较同一问题下原读和校正后各自相对基准的首词元分布总变差，报告贪心选择和两层实际干预；对无关改动看是否下降，对相关改动看是否保留非零影响。不是自然答题成绩，不凭此改默认模型。

## 分段结果

[配对采集与复核](../scripts/history_demand.py)核对了原清单摘要和日志，四次重录基准与原凭据相同，所有干预保留原前缀。16 页均先走整页检查，再各恢复一次 32 条，分段通过，最大列误差 6.3763e-5。首次每页中位约 813 毫秒，其中 64 条重建约 521 毫秒，中点约 260 毫秒，不含模型加载。去掉 seconds 后对 `json.dumps(data, sort_keys=True).encode()` 求 SHA-256，两轮及抽取公共读页函数后复测均为 `782823ecd802dc3d4cfb99f2cf56ee594969c3a94ef2044a064b185160a28b7a`。

| 读取层 | 同人后来干扰下降次数、处理后最大范数 | 他人后来干扰下降次数、处理后最大范数 | 相关响应非零同向、最低余弦 |
| --- | --- | --- | --- |
| 5 | 12/12，0.0029701 | 12/12，0.0005043 | 12/12，0.99999926 |
| 17 | 12/12，0.0019570 | 12/12，0.0009766 | 12/12，0.99999974 |

每列是四种序列与三种固定输入的组合。逐项相对各自原读，前两类最大残留比例分别为 1.1831%、0.6109%。所问版本改变时，响应幅度是原来的 1.0346 至 1.2505 倍。四组都是同一对值，不是独立语义样本。没有据此把旧页或真实经历用于学习。

## 语言通路未计分

[首步对照](../scripts/history_split_step.py)保留真实矩阵和地址，仅在原生读取器接收向量处替换，区分按矩阵算出的读值与实际送入的内容。起初对跨列步长 64 的视图做归一化，尽管两个地址均逐位相等，归一化后与运行时连续布局的最大差均为 2.98e-8。首轮拒绝；改成先连续化再精确核对，未放宽标准。

正序第二次完成 10/16 个条件后，可用物理内存降至 1168 MiB，低于 2048 MiB，前向保护退出。**无完整文件、无断点、无语言成绩**。保留原有自然回答基准。查阅 [ModelLess](https://arxiv.org/abs/2611.32634) 对中断后保留状态的讨论和 [Detent](https://arxiv.org/abs/2611.10611) 对批次与数值重现性的讨论，保留逐项同设备推理。原加载器每次前向重读 1417.5 MiB 投影，物理磁盘读取量未知。此前按四条件整组保存，末项中断最多重做八次前向。现在[按条件保存](../scripts/history_split_progress.py)，原读与分段都完成才提交，最多重做两次前向。该上限针对单次中断且已有文件完好，不含重新加载权重。方向、顺序、部分源码、问题、权重和清单摘要参与核对，摘要不等于独立签名。

在同名 `.scores` 目录仅保存此合成实验首步的 FP32 分数，每条 607744 字节，正常每个方向最多 18.55 MiB，按摘要去重。原始隐藏向量和概率均不落盘。没有匹配断点的分数文件不表示条件已完成。采集器使用 PyTorch 双精度 softmax，[独立验档](../scripts/score_history_split_step.py)分别从两份分数用标量 exp 和 math.fsum 复算首选及总变差，绝对误差上限 1e-12。另比对正倒序，逐页预先重放两份快照，重建两层所有提示位置的输入。校验只覆盖所存结果的内部一致性，未独立重算骨干前向。

改断点前 11 组 69 项通过。细化后 13 项专项测试通过，覆盖方向变化、记录损坏、写盘后发布失败、条件内中断、分数复算、资源不足和小型替身端到端联测。实机在物理可用 2643 MiB、提交余量 3458 MiB 时于导入 torch 之前拒绝。新版需在资源恢复后跑合并回归和正倒序，尚未实机验档。

12 月 18 日复核时，未发现这两次采集的正式文件、断点或分数目录。按下方命令完成 12 组 76 项回归。随后将断点引用的分数文件校验移到恢复加载权重前，按摘要去重核对长度与内容。分数缺失或等长损坏时保留原断点，拒绝继续。修复后 12 组 77 项通过，含恢复文件后继续采集的模拟测试。保留采集结束及独立验档的复核。实际模型的首步结果仍待采集。

## 接续

先核对进程、文件及资源。不要与前台游戏争内存。Windows 预检物理至少 4096 MiB、可提交至少 4700 MiB、系统盘至少 2048 MiB；后续仍检查原加载与前向门槛。以下命令分别执行，任一步失败保留现场。只有同名 `.partial` 且没有正式文件时，原采集命令追加 `--resume`。正倒序不能并发加载。封存数据只在本机。

```powershell
$env:PYTHONPATH="$PWD/runs/research/history-cpu-deps;$PWD/runs/open-base-deps"
$env:TMP=$env:TEMP="$PWD/runs/research"
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_history_split_progress tests.test_history_split_step tests.test_history_prefix_replay tests.test_history_reader_residual tests.test_history_page_binding tests.test_history_page_stability tests.test_history_page_read_audit tests.test_history_reader_audit tests.test_spora_history_intervention tests.test_history_site_ablation tests.test_history_sites_cpu tests.test_structural_journal
# Optional fixed-input replication only:
.venv/Scripts/python.exe -B -X utf8 -m scripts.history_demand runs/research/history-split-pairs-20261218-a --split-reference runs/research/history-prefix-holdout-20261218-a --verify 1208e5c3dd601818a979c1f568e0d137ac3e79bacb5a78010cc2cba12cde74e3
$a='runs/research/history-split-step-20261218-a.json'
$b='runs/research/history-split-step-20261218-b.json'
.venv/Scripts/python.exe -B -X utf8 -u -m scripts.history_split_step $a
.venv/Scripts/python.exe -B -X utf8 -u -m scripts.history_split_step $b --reverse
.venv/Scripts/python.exe -B -X utf8 -m scripts.score_history_split_step $a $b
```
