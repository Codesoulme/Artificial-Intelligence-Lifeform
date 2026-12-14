# 条件事件的配对语义训练与证据跨度

2026-11-28。上轮分解读出在 12 个该放行的回合中只答对 1 个。本轮固定第 22 层循环模型、原个体、按对象和条件寻址的状态写入、时序处理和内部条件答复。只改变训练语句及读出使用的特征。对照包括上一轮已保存的读出权重。状态跟踪的研究分别定位了候选条件、原文证据和模型实际行动，本轮也分别计分。[原有端到端对照](spora-condition-flow-20261128.md) · [跨领域对话状态跟踪](https://arxiv.org/abs/2603.10367) · [状态证据与行为](https://arxiv.org/abs/2609.33883)

## 数据和输入视图

- 在原有 150 条训练分句上增加 180 条。每组给同一个对象和条件造五个有共同句式或词汇的对照，分别表示待核实、驳回、批准、撤回及无更新。在相同对象中对比「签字生效」和「原签字失效」，也对比正式答复与假设和查阅。
- 保留 30 条校准语句用于既有分组。本轮比较按同样方式直接取概率最大的类。沿用 40 条已观察过的诊断分句，另外预先固定 40 条新分句，来自播出、入库、进场、印刷四段新编对话。训练和新对照的完整句子、对象和条件短语分开。
- 整句视图复用前一轮的表示。隐名视图在编码前把对象和条件名统一成两个中性称呼。证据跨度视图用与该对象和条件共同出现的分句，池化时排除它们的文字位置；证据紧邻且当前分句过短时允许包含下一小句。仍从同一原文的冻结表示读取，使用相同的条件查询。跨度由标点和现有记录地址得到，五种类别共用同一选择方法。
- 各新读出使用相同的初始化、160 步和每类取样量，端到端回放使用同一个条件回答投影。每个对话有九轮输入，覆盖相邻对象、同轮两个条件、重新核实、迟到证据和撤回。观测时刻由回放提供。回答仅收到问题文字，当前状态从试验对象的内部张量读取。

[配对数据与四段新对话](../scripts/spora_condition_contrast_examples.py) · [特征及回放实现](../scripts/audit_spora_condition_contrasts.py) · [StateWise](https://arxiv.org/abs/2610.33766)

## 实机结果

| 读出 | 旧题短答 | 旧题正确放行 | 新题短答 | 新题正确放行 | 新题错放行 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 上一轮已保存分解读出 | 21/36 | 1/12 | 19/36 | 7/12 | 4 |
| 加配对数据，整句 | 20/36 | 3/12 | 15/36 | 0/12 | 0 |
| 加配对数据，隐名 | 26/36 | 4/12 | 17/36 | 0/12 | 0 |
| 加配对数据，证据跨度 | 22/36 | 6/12 | 17/36 | 2/12 | 4 |

旧题分数不能选出可靠的新对话候选。隐名组在新题把 16 条已核实分句全部判错，其中八条判成撤回，六条判成无更新。证据跨度组认出其中两条，仍有四次错误放行。先前权重在新题能够答对七次真正的许可，也在「如果……过了」和「重新送审后没答复」时错误沿用或生成许可。所有组共用同一回答投影和状态逻辑，逐行核对实际状态和输出，扩大肯定答复的匹配规则后错误放行数量一致。29 条不同问题和状态组合由模型实际生成。实机约 175 秒，CUDA 峰值约 3.35 GiB，49 项既有测试通过，原个体、底座和已保存状态摘要一致。[结果和新旧对照](D:/SPORA/runs/research/spora-condition-contrasts-v1/result.json)

## 公开中文语料覆盖

从已保存的 CrossWOZ、OCNLI、DuRecDial 中文版本读取原话，按文件分区去重，使用同一批批准、驳回、撤回、重新核实的字面线索筛选候选，保留来源和抽样例。下表是各语料内分区合计。数字衡量指定写法的候选量，真实语义标签须另行核对。

| 来源 | 批准候选 | 驳回候选 | 撤回候选 | 重新核实候选 |
| --- | ---: | ---: | ---: | ---: |
| CrossWOZ 三分区 | 1 | 1 | 0 | 0 |
| OCNLI 的 3k 训练和开发前提 | 11 | 3 | 0 | 0 |
| DuRecDial 中文三分区 | 63 | 9 | 0 | 0 |

CrossWOZ 唯一一条「同意」是认可对方观点并推荐餐厅。DuRecDial 的复核例子包含认可演技、喜欢作品和反问「谁会拒绝」，可用来核对误识别。OCNLI 抽样中有真实的政府建议被拒新闻，也有缺少明确事项的“表示同意”。这轮筛选未找到能覆盖五类状态的来源，公开原话留作后续人工复核。下一轮先建立跨来源且可追溯的证据组，分开记录当前事实、希望或假设、引用的旧消息和真实撤回。在同类措辞上对比「该证据是否授权这个对象的这项条件」的成对判断。读取确认后，再跑已经固定的新对话评估。[语料筛选记录](D:/SPORA/runs/research/spora-condition-source-coverage-v1/result.json) · [CrossWOZ](https://aclanthology.org/2020.tacl-1.19/) · [OCNLI](https://aclanthology.org/2020.findings-emnlp.314/) · [DuRecDial 2.0](https://aclanthology.org/2021.emnlp-main.356/)

## 复现

```powershell
.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_condition_contrasts runs/spora-composition-late-gates-20-23-24-v1/candidate.pt runs/spora-gelu24-recurrent-layer22-v1 runs/research/spora-condition-reply-position-v1 runs/research/spora-evidence-qualification-v1 runs/research/spora-condition-flow-factored-v1 runs/research/spora-condition-contrasts-new
.\.venv\Scripts\python.exe -X utf8 -m scripts.audit_spora_condition_source_coverage runs/research runs/research/spora-condition-source-coverage-new/result.json
```
