# SPORA 原文连续性与推理干预复核

2026-12-14。仅用隔离研究账本，未改骨干、正式经历或聊天行为。延续[原文采集](spora-trace-integrity-20261214.md)和[原题重放](spora-trace-replay-20261214.md)。

## 已经见证的历史能否被改写

[独立命令](../scripts/checkpoint_spora_trace.py)复用现有逐事件校验和一次性 Ed25519 签名。旧命令针对精确快照，新命令允许后续增长。它先验上次凭据与外部指纹，再核对完整账本，在旧事件数处比对链头，并核对经历文件旧字节段及新增行数与见证数。两次读取之间如摘要不同则失败。凭据不含对话，包含上一份指纹、当前快照和经历字节数。生成账本保护的是规范化事件与顺序，不是 SQLite 文件的物理字节。

这借鉴了 [RFC 9162 第 2.1.4 节](https://www.rfc-editor.org/rfc/rfc9162.html#section-2.1.4)的历史一致性要求；此处逐项重查哈希链，不是 Merkle 证明。新凭据格式独立，不追认旧快照此前从未被动过。原有固定快照仍用原脚本核验。

```powershell
$d = 'runs/research/spora-trace-witness-v1-20261214'
.\.venv\Scripts\python.exe -X utf8 -B scripts/checkpoint_spora_trace.py "$d/isolated.generation.sqlite3" --journal "$d/isolated.jsonl" --previous "$d/prefix-v1.json" --trusted-fingerprint 980230d0eb381fc4fb3d7ec1e153b4c58ec3bdb0e9356ca3e703a5e028983c3f
```

新进程核验 `exact_match`：8 个事件、2 条关联经历、3 次写入见证、2,079 字节。测试用指纹公开在此供复跑，**同目录文档不是独立保管**。初次建立基准用 `--initialize --issue 新文件`；正常更新必须携带可信的最新凭据与指纹，再加 `--issue 新文件`。不覆盖旧文件。新增事件只显示为 `unanchored_extension`；签发后仍是 `issued_pending_external_pin`，须由所有者在另一权限域核实、保管新指纹。复核失败不能靠重新初始化消除。

只保留更早的指纹，无法识别其后的删减或两个分支。仅靠同机代码不能防止首签前伪造、绕过采集、虚假输入或同时替换验证器和凭据。待做：由模型不可写的一端为每次输入先分配递增序号，先于正文接收生成边界，核对实际模型、记忆、候选及反馈；独占最新状态，拒绝从旧节点重复推进。无回执、断流、分叉单独报警，不允许相应学习候选自动发布；不强迫模型说某句话。只交换必要摘要，原文保留在所有者控制下。

## 因果实验：读出失败

[采集](../scripts/capture_spora_time_traces.py)在展示追问前让冻结骨干整理昨天与今天的编号。4 种情境各轮换 3 次。12 条均在 96 词元内未自然结束，只有前缀。第 2 条重复编号，保留记录但不作单位置干预。原始重算记录为 10 条批量匹配、2 条逐字复查匹配。对其余 11 条的两个时间各问两次，交换选项，构成 44 个相关探针，并非 44 次独立聊天。

[原实验](../scripts/audit_spora_time_trace.py)对照了题干、可见文字、两者一起以及第 7、14、21 层单个位置的状态替换，另有原样和更早位置两个负对照。**首选词元 44/44 都在 A、B 之外**；仅按这两个字母的相对分数，23/44 倾向正确，正反顺序均正确只占 1/22。不能由此推断模型不会区分昨天与今天，不能将分差称为忠实度，不能定位推理中枢。未将未完成片段当作独立回答。

原 `--verify-only` 在含排除项时比较 Python 元组与 JSON 列表，误报 `Invalid summary`。保留被摘要绑定的源码与结果不动；[补充验证器](../scripts/verify_spora_time_probe.py)固定两份文件摘要、校验模型文件、重建输入、检查样本与干预顺序、负对照及复算汇总，用规范 JSON 对齐表示。此次通过；不相当于重新跑了 GPU 分数。

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/verify_spora_time_probe.py runs/research/spora-time-trace-v1-20261214 c48488361a8cc00dd4abb0960119a3c4da0d9e9612fc6cd0f28cbe0044b7ecc7 d3de4da402b093fb059cd66ec7902bbbecbbb9ad55f88dce072891a33bd0f24b
```

[新增测试](../tests/test_spora_trace_checkpoint.py)覆盖合法追加、整体替换、旧版回退、序号跳变、经历改写与缺见证、指纹错配、汇总往返及篡改。连同生成、重放、经历、修订、成长审计和运行时持久化等 8 个模块共 83 项通过。正式经历文件摘要仍为 `230ec6c16a68fb6e534e4e678f90f8656f0519434270c7701af425119f68552f`。

## 研究与取舍

- [Anthropic 的提示干预](https://www.anthropic.com/research/reasoning-models-dont-say-think)：受提示影响时，DeepSeek R1 提及提示的平均比例约 39%。不是蒸馏骨干的日常失真率，也不是故意欺骗的概率。
- [CRoS](https://arxiv.org/abs/2610.42054)：保留每步内容但打乱次序。作者在 Gemma-3-4B 上报告提示承认指标由 20.2% 提升到 34.0%。先借用评测对照，不直接采用奖励。
- [Chain of Faith](https://arxiv.org/abs/2611.02672)报告过强依赖奖励可诱发抄答案；[可控推理与可监督性](https://arxiv.org/abs/2611.21799)表明训练文字风格也可能减少可观察证据。不以推理篇幅、文风或迎合监督者为训练目标。
- [Commit Then Explore](https://arxiv.org/abs/2612.09047)在其他规模模型上发现早晚干预影响不同，建议分阶段采样；[首词元与实际回答的差异](https://arxiv.org/abs/2402.14499)支持同时核查自然生成，不靠选项得分下结论。

下一轮把这 12 条只作开发集，先比较直接问编号与带原生片段追问，统计自然短答、错误时间、干扰值、未答和非数字首选；验证能区分时间后才测关键替换、无关替换、同义改写与步骤重排。提前冻结新情境再复测。任何结果最多说明被测条件下的局部影响，不能证明全部内部计算都被说出。
