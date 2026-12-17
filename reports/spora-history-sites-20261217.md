# 两处记忆读入的冻结对照

## 运行前约定

复用[开发组](spora-history-crossed-20261217.md)全部 16 行，不使用留出人物。固定同一骨干、选择器、检查点、外部时间路由和开放模板；不改增益，不加证据、回答前缀或强制结束。仅用合成记录，不训练、不写入正式经历。

[旧实验](continuous-reader-site-causal-audit-20261112.md)有人工前缀，不能直接外推。参考 [Zhang、Nanda 的干预方法比较](https://arxiv.org/abs/2309.16042)，这里干预的是读点整条残差支路，不是注意力头。补查的 [Buzato 等的法律问答实验](https://aclanthology.org/2026.emnlp-main.1562/)报告证据的影响随模型和语言结构而变，不能用其高层整合结果预判本模型。预登记中的 Huang 引文不作为依据，判据不变。

1. 按层索引 5、17 设四种开关。每行独立准备状态；关闭处直接返回输入，保留读取核查。首步两处的地址、矩阵和计算读值须对上开发档；关闭处增量为零，开启处非零。保留第 5 层时该处增量须原样复现。不要求第 17 层在上游变化后保持原样。
2. 第一阶段只生成一步，先核对全关与原始无记忆、全开与交叉实验的首词元、提示及完整 logits 摘要。正倒序各 64 条，逐字段相同才汇总。四个切换对均要求酸奶相对豆浆的结束标记概率更高、名次更靠前才记为方向复现；另列实际首选、同题分布总变差和固定茶的四对对照。记录双开减两种单开再加双关的概率差，不据此断言机制。
3. 第二阶段单独验证自然回答。只为两个单开条件各生成 16 条，沿用贪心上限 96；首步须匹配第一阶段。全开沿用交叉档，无记忆只参照原来的四个同题样本，不冒充 16 条独立生成。另计进入正文、严格正确、未决、截断阶段与双侧正确。首步不计回答分。延长预算另立实验。

## 固定输入自检

在 CPU 上用真实记忆检查点、固定语言层替身和已知人物地址运行 [test_pinned_reader_with_fixed_hidden_input](../tests/test_spora_history_intervention.py)。开发组 16 行各做四种开关，64 次均通过读点核查。逐行看，四个末层隐藏输出摘要互不相同；全关与不传记忆一致，双开以及撤销干预后的记录均与未干预时一致。相关三组测试共 30 项通过。

替身只返回固定词元，不检验人物选择器、真实首词分布或自然回答。这不是第一阶段的正序或倒序数据。

## 旧档补查：词面与回答

这是事后诊断，不是分层干预的结果。参考 [Kamalloo 等对开放问答的人工复核](https://aclanthology.org/2023.acl-long.307/)和 [CAP 对答案不完整、矛盾等情况的区分](https://aclanthology.org/2026.findings-emnlp.1858/)，只查“严格判定是否漏掉了原词”，不把包含关系当作语义判定，也没有调用外部裁判。

[复核脚本](../scripts/history_literal_audit.py)校验六份归档及分词器摘要，每组正倒序逐行一致后只计一次，重新检查停止条件与原标签。每组 16 行，组间题目有重叠，不能当作 48 个独立样本。

| 组别 | 严格正确 | 未决 | 未决含任一饮品词 | 截断 | 截断含目标词 | 其中还含其他词项 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始干预 | 3 | 2 | 0 | 11 | 4（咖啡） | 2 |
| 开发 | 4 | 5 | 0 | 7 | 4（茶） | 4 |
| 留出 | 4 | 2 | 0 | 10 | 6（茶） | 6 |

9 条未决中，8 条有唯一结束标记且正文非空，其中原始干预、开发各有 1 条正文包含完整问题；开发另有 1 条出现多个标记。整段都找不到八个标准词中的任何一个。仅放宽句式而仍要求出现原词，无法新增正确项；同义或隐含表达未评估。

28 条截断均未出现结束标记。原始干预有 1 条关闭记忆仍提及目标咖啡。按字面子串计数，每词每行至多一次，“水”“茶”等可能只是复合词的一部分。不能据此证明记忆生效或推断最终选择。维持分层对照优先，延长预算仍单独配对，不回填旧分。

在仓库根目录运行（只读本机档案，无需加载权重）：

```powershell
$env:PYTHONPATH="$PWD/runs/research/history-cpu-deps;$PWD/runs/open-base-deps"
.venv/Scripts/python.exe -B -X utf8 -m scripts.history_literal_audit
```

## CPU 独立对照

显存不足时不与本机服务竞争。另立 `cpu-sites-v1`，保留同一权重、28 层骨干、合成记录、首步判据和开放模板。采用 CPU 专用 PyTorch、两线程、FP16，逐行读输入、逐块读 18 层前馈投影。运行前至少有 4 GiB 可用物理内存，保留原提交余量及系统盘检查，每次前向仍执行资源保护。

补查 [SamePath](https://arxiv.org/abs/2612.11575) 和 [BitExact LLM](https://arxiv.org/abs/2612.14014) 两篇 12 月预印本。前者跨 GPU 固定操作与次序，后者另建整数执行路径。这里没有采用这些内核，也不把本机两次重放当作跨平台逐位一致的证明；参见 [PyTorch 数值说明](https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html)。

[采集](../scripts/history_sites_cpu.py)对每对问题重做无记忆参考，每行重新准备状态、采集原始参考、轮换四个开关、撤销后复测。全关与无记忆、全开和恢复与原始参考在本机即时逐项比对。另起进程倒序，反转题对、对内顺序和开关顺序。[独立验档](../scripts/score_history_sites_cpu.py)复算协议及题目指纹，核对两份记录和同题全关结果，再复用原有对比统计。原始参考和完整概率向量未单独保存，验档不能脱离采集器重算总变差或证明记录真实。仅比较首步，不替代下面的 GPU 两阶段验收。

```powershell
$env:PYTHONPATH="$PWD/runs/research/history-cpu-deps;$PWD/runs/open-base-deps"
$env:TMP=$env:TEMP="$PWD/runs/research"
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS="2"
$env:CUDA_VISIBLE_DEVICES="-1"
$a="runs/research/history-sites-cpu-smoke-20261217-a.json"
$b="runs/research/history-sites-cpu-smoke-20261217-b.json"
.venv/Scripts/python.exe -B -X utf8 -u -m scripts.history_sites_cpu $a
.venv/Scripts/python.exe -B -X utf8 -u -m scripts.history_sites_cpu $b --reverse
.venv/Scripts/python.exe -B -X utf8 -m scripts.score_history_sites_cpu $a $b
```

只跑首对时不加参数。完整开发组须换两个新文件名，并给三条命令都追加 `--full`。串行执行，失败即停；仅采集命令支持 `--resume`。不要覆盖旧档或拿首对补齐完整实验。源码摘要按本机文件字节计算，换行符变化也会触发不匹配。CPU 与 CUDA 命令请在不同终端运行，避免沿用禁用显卡的环境变量。

### 接手续跑

完整 CPU 正序八对用时 2366.33 秒，正式文件已落盘。旧的外部等待命令却报 `Incomplete forward experiment`，没启动倒序。原命令把退出码、结果缺失和残留断点合在一个判断里，不能事后确定是哪项触发。已确认采集进程退出、正序存在且无残留断点，单独补跑倒序，不再依赖等待命令推断进度。

接手先查进程和输出路径。下列只读检查在倒序正式结果尚未发布时使用，传入两个**正式文件名**。重新核验正序的协议、题目、四种开关及首步数据；有倒序断点时，还会核对范围、方向、校验和、倒序顺序及对应正序的每条记录。无断点时仅报告匹配零对，不等于进程已停。即使全部匹配也不计分。

```powershell
$a='runs/research/history-sites-cpu-full-20261217-a.json'
$b='runs/research/history-sites-cpu-full-20261217-b.json'
.venv/Scripts/python.exe -B -X utf8 -m scripts.score_history_sites_cpu $a $b --full --check-progress
```

使用上面的 CPU 环境。仅在检查成功且确认采集进程不存在时，才按缺失阶段补跑：倒序从未落盘则用 `$b --full --reverse`，存在匹配断点再加 `--resume`。若已发布，直接去掉 `--check-progress` 复验双向结果；读取期间遇到发布切换则重新检查文件状态。不要根据进度日志跳过配对验档。

### 首对结果（非全组）

小雨过去问，现值固定为茶，旧值在豆浆和酸奶之间替换。两个进程分别用时 346.78、360.18 秒；正倒序各 8 条开关观测，逐字段一致，只计一对。下表是首步生成 `</think>` 的概率与名次，不是答案词的概率。

| 开启层索引 | 豆浆概率（名次） | 酸奶概率（名次） | 两分布总变差 |
| --- | ---: | ---: | ---: |
| 无 | 0.000135（23） | 0.000135（23） | 0 |
| 5 | 0.000623（17） | 0.004555（12） | 0.237674 |
| 17 | 0.031057（4） | 0.083316（6） | 0.504159 |
| 5 和 17 | 0.025799（5） | 0.771116（1） | 0.824320 |

仅开 17 时概率升高但名次变差，不能把这两个指标合并。只有酸奶且双开时首选结束标记；按预定概率尺度计算，交互项分别为 -0.005746 和 +0.683381。概率归一化本身非线性，不足以证明两处有特定协同机制。此处没有其他人物、无关时段对照或自然回答。开发组仍需从头独立双向跑完，不能把本对当成新增样本。

本机首对档 SHA-256：正序 `a423e9ca177bc891303a572849c0ceab1a0da9ff542886920ff0658da5be120c`，倒序 `c4533a417574028b7eca69fd771c299c8956c92bd905c99cbd5f6a3d2dbc827d`。八组相关 CPU 测试 41 项通过，含 CPU 入口的错误设备、干预异常、恢复、顺序和范围检查。

### 逐层定位（附加诊断）

原交叉实验中，只改无关时段仍能改变分布。补查 [PatchBench](https://arxiv.org/abs/2610.10276) 的局部对照设计及 [When Attribution Patching Lies](https://arxiv.org/abs/2606.09899) 对一阶近似误差的分析。前者任务不同，后者不直接评估本实验的整支路开关。这里只借鉴分开测量邻近对照和直接干预，不做梯度归因。

正倒序正式结果通过后，`path_changes` 按提问时段及改变是否相关分组。输入统计两处的地址、矩阵及读向量摘要改变的对数（每行已核对四种开关共享这些输入）；输出逐开关统计两处增量、完整首步分数向量及首选词元改变的对数。摘要不同不代表差异大，结合原总变差读数；首选不变也不代表分布未变。不新增通过条件，不用这些观察改写正确率。

## GPU 运行与恢复

首次正序在日志记录 56 条后，前向检查发现可用物理内存 2006 MiB，低于 2048 MiB。未产出完整档案，不计分。新脚本每完成一对即在 D 盘写入同名 `.partial`，中断后仅在有该文件时向原命令追加 `--resume`。会比对方向、输入、部分代码及环境摘要；摘要防误用，不是独立签名。原始序列只保留在本机。

正式结果先在同一目录写完并同步，再用硬链接创建目标文件，不覆盖已有结果。请使用支持硬链接的本机目录，同一路径只运行一个进程。

- 只有 `.partial`：排除写入故障后用原命令加 `--resume`。仍需通过资源预检、加载权重；若所有题对都已保存，不再调用生成。
- 正式文件已存在：先验档，不再续跑。若恰在发布后、删除断点前退出，两者可能共存；核对来源和配对结果前保留两份，不能仅凭文件存在计分。

CPU 故障注入覆盖断点与正式结果同步失败、重试、同名文件冲突。正倒序模拟都验证了从完整断点恢复时不再采样。这不代表新一轮语言模型推理已完成。

需要本机固定权重及 `runs/research/history-{intervention,crossed}-20261217-{a,b}.json`。在仓库根目录逐条执行，任一步失败即停止。复验用新文件名。

```powershell
$env:TMP=$env:TEMP="$PWD/runs/research"
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS="2"
$env:PYTHONPATH="$PWD/runs/open-base-deps"
$a="runs/research/history-sites-step-20261217-v2-a.json"
$b="runs/research/history-sites-step-20261217-v2-b.json"
$c="runs/research/history-sites-answers-20261217-v2.json"
.venv/Scripts/python.exe -B -X utf8 -u -m scripts.history_site_ablation $a
.venv/Scripts/python.exe -B -X utf8 -u -m scripts.history_site_ablation $b --reverse
.venv/Scripts/python.exe -B -X utf8 -u -m scripts.history_site_ablation $c --steps $a $b
$env:PYTHONPATH="$PWD/runs/research/history-cpu-deps;$PWD/runs/open-base-deps"
.venv/Scripts/python.exe -B -X utf8 -m scripts.score_history_sites $a $b --answers $c
```
