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

## 运行与恢复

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
