# SPORA 原生生成式 UI 计划与基线

日期：2026-12-15

## 当前结论

SPORA 已有受限的 `spora-generative-ui-v1` 声明式协议、组件目录、终端渲染器、OpenUI 适配载荷和 UI 事件账本。它们证明宿主可以校验、渲染、记录和拒绝界面提案，不能证明 DeepSeek 骨干已经学会自行选择界面或修改界面。

原生能力的最小闭环是：同一个冻结骨干接收当前情境和组件目录，生成合法界面；宿主渲染并回传一个绑定到该界面版本的结构化动作；模型依据动作和新状态生成下一版界面。宿主只负责目录约束、校验、渲染、权限和事件回传。展示内容不自动成为事实或经历。

## 研究依据

- [A2UI v0.9.1 规范](https://a2ui.org/specification/v0.9.1-a2ui/)将组件、数据和客户端动作分开，适合作为协议边界的外部对照。
- [Macaron-A2UI](https://arxiv.org/abs/2605.24830)研究个人代理中的生成式 UI 模型训练与能力评估，适合作为训练阶段的比较对象。
- [REGENUI-BENCH](https://arxiv.org/abs/2612.18589)把界面修订作为独立评测问题，适合补充首版合法率之外的多轮验证。

这些工作用于确定实验问题和指标，不能替代 SPORA 自己的模型证据，也不要求替换 DeepSeek 长期骨干。

## 2026-12-15 基线

通过 `scripts.spora_version_chat --generative-ui --json` 进入真实 DeepSeek/SPORA 入口后，普通问句可以进入生成路径。8 个词元预算的输出没有形成合法 `spora-ui` 块，因此不能计为 UI 生成成功。进一步复现确认，特定的“继续或暂停界面”失败来自 Windows PowerShell 管道的 GBK 解码，Python 收到带孤 surrogate 的问题文本，才触发 `TextEncodeInput must be Union[TextInputSequence, Tuple[InputSequence, InputSequence]]`。入口现已统一配置 UTF-8，未加 `-X utf8` 的原始命令可以正常接收中文。修复后的 256 词元烟测仍输出 HTML 说明，没有形成合法 `spora-ui` 块，模型原生 UI 能力仍记为未成立。

现有协议单元测试覆盖合法树、危险字段、动作载荷、终端回退、账本引用、重复请求和恢复。本轮新增 UI 版本状态机，要求修订引用上一动作，阻止当前版本重复动作和无动作越级修订。相关回归共 34 项通过。它们属于宿主与存储回归，不能替代模型闭环评测。

冻结骨干对照已扩展为 `runs/research/spora-generative-ui-generation-v2-20261215.json`。普通提示、完整协议提示、压缩协议提示和无关示例提示共 12 次生成均未通过合法 UI 检查。压缩提示下出现过类似协议的 JSON，但使用了不存在的组件名称或错误字段。无关示例下出现过 `spora-ui` 围栏，但 JSON 被截断或被改写成非法属性。普通算术问题在这些条件下也没有形成 UI，说明目前不能把提示加入默认入口当成能力获得。

首个隔离输出头候选 `runs/research/spora-generative-ui-adapter-v2-20261215` 训练 64 步后，训练损失从 `2.1712` 降到 `0.4044`，但训练 UI、留出 UI 和普通文本均没有产生合法 UI。输出出现重复字段和重复短语，例如连续复制 `format`、`root` 或动作字段；9 个 UI 目标的合法率为 `0/9`。适配器重载后 6 个检查样本逐字复现，说明候选包可恢复，不能说明候选有效。该路线暂不发布，也不进入默认运行时。

## 初始实验安排与复盘

1. 已完成零初始化输出适配器的首轮实验。候选生成出现重复，暂停扩大训练。
2. 在冻结骨干上建立三组隔离问题。纯文本任务、首版 UI 任务和动作后修订任务。模型输出、宿主渲染和动作结果分开保存。
3. 以未见任务验收组件合法率、适当的纯文本选择、首次操作完成率、动作后状态修订率、无效动作拒绝率、重复动作幂等、重启恢复和普通回答回归。
4. 只有候选在未见任务和普通回答回归中都达到门槛，才继续研究更大的 UI 数据和持续学习接入。训练候选必须保留父版本、独立留出集、旧能力回归和回滚指针。

当前这组输出头训练产生结构性重复，不宜扩大同一候选。接下来单独比较语法约束和生成能力，并用父版的普通文本作为对照。

## 单按钮语法约束对照

冻结 DeepSeek，使用 [LM Format Enforcer](https://github.com/noamgat/lm-format-enforcer) `0.11.3` 的 JSON Schema 约束。归档和预览各跑一组，组内提示、解码策略和 160 词元预算相同，只切换词元过滤器。实验仅让模型提出按钮，不执行动作。目录和结构由 Schema 固定，标签和动作意图字段未枚举任务答案；用现有 SPORA 验证器独立检查协议，用关键词检查作最低语义门槛，不把关键词等同于意图理解。按 [JSONSchemaBench](https://arxiv.org/abs/2501.10868) 的评测思路，将结构有效性和内容质量分开。

| 条件 | 协议合法 | 标签及动作意图通过最低检查 |
| --- | --- | --- |
| 无约束 | 0/2 | 0/2 |
| Schema 约束 | 1/2 | 0/2 |

归档在 38 个词元处发出了 EOS，但 JSON 字符串未闭合，不能算成功结束；预览在 121 个词元处闭合且通过协议验证，但显示的是“生成”，动作意图也是 `generate`。两个条件都没有可执行的正确按钮，因此没有进入动作回传或修订。该小试验不证明语法约束通常无效，但证实本组合不能仅靠 EOS 或结构通过来放行。默认运行时及权重未改。

脚本：`scripts/audit_spora_generative_ui_constrained.py`；本地记录：`runs/research/spora-generative-ui-constrained-v1-20261215.json`。复跑前可用 `.venv/Scripts/python.exe -m pip install --target runs/research/ui-decoding-deps lm-format-enforcer==0.11.3` 安装隔离依赖，然后用 `.venv/Scripts/python.exe -m scripts.audit_spora_generative_ui_constrained <新输出路径> --max-new-tokens 160`。

## 平衡动作目录

v2 曾用中文标签检查英文动作码，且四题正确答案都在第一项。复核原文后，约束组 4/4 结构合法，3/4 三个字段都正确。反例显示“确认归档”却提交 `cancel`。保留原记录，弃用旧评分。v3 提示明确标签和英文码的映射，每组动作测试两种请求和两种目录顺序，组内约束与自由生成使用同一提示，最多 160 词元。题面直接指定目标标签，只考察明确请求。两个版本的提示不同，分数不能直接比较。

| 条件 | JSON 合法 | 协议合法 | 按钮文字正确 | 动作名称正确 | 载荷正确 | 三项同时正确 | 正常结束信号 |
|---|---|---|---|---|---|---|---|
| 无约束 | 0/16 | 0/16 | 0/16 | 0/16 | 0/16 | 0/16 | 16/16 |
| 目录约束 | 14/16 | 14/16 | 10/16 | 11/16 | 11/16 | 6/16 | 14/16 |

目标排第一时联合正确 5/8，排第二时 1/8。八个目标中只有“继续”在两种顺序下都通过。两条预览输出在 160 词元处截断。其余八个不合格按钮虽能解析，三个字段却相互冲突。协议合法不足以批准执行。

## 操作后的界面

参考 [ReGenUI-Bench](https://arxiv.org/abs/2612.18589) 的成对修订思路，选取“继续 / 暂停”四份首版，分别模拟操作成功和失败。成功时切换动作，失败时保留原动作。宿主用终端渲染器生成显示文本，再在临时内存账本中记录渲染、模拟点击和后续修订。会话要求渲染回执与当前界面实例匹配，旧页同名按钮不能操作新页。首版按目标核验后才回放，修订须通过逐字段核验和结束检查才交付渲染。这里只验证隔离流程，未操作真实应用，也未采集用户经历。

四份首版通过三份，一份的两个分支在点击前阻断。进入第二轮的六次输出都符合协议，实际只通过 1/6。应保留时 1/3，应切换时 0/3。按全部预定分支计为 1/8，两个分支全对为 0/4。六次显示文字均沿用旧标签。不能认定有可靠的状态修订能力。

## 单独检查动作选择

相同骨干每次只在两个标签或两个动作码中选一个。首轮指定按钮时，两项分别为 16/16。后续六次选择中文和英文各 3/6，其中英文在应切换时 0/3。输出长度、格式和提示同时改变，无法归因于单一因素。该对照不生成界面，不记入界面完成率。

额外构造当前状态、旧按钮与目录顺序的配对对照，仅改变旧按钮前缀。只给当前状态时为 6/8，加入旧信息后为 4/8。前一组只有四个不同提示，其中三个正确。该组含全部合成组合，未使用首版失败输出触发操作。此结果提示旧信息可能干扰选择，样本不足以判断普遍性。

## 文字和按钮的自主选择

用麦克风、翻页、亮度三个新场景各出两条信息问题和两条交互请求。每条请求在文字和两个按钮中三选一，轮换选项位置。共 12 个独立请求，36 次生成。信息问题选文字为 3/18，交互请求正确选中相应按钮为 3/18，另有 3 次选错按钮、12 次误选文字。没有一道题能在三种顺序下都选对。固定选择文字即可得 18/36，本轮仅 6/36。所有输出都以 EOS 结束。

此项限定输出选项，没有生成正文或组件树。明确指定按钮时的高分不能外推到自由选择表达形式。后续将形式判断与动作选择分开测试，加入普通文字答案质量、无需界面的任务和未见场景，复核选项用词及解码对结果的影响。原始记录为 `runs/research/spora-ui-choice-routing-v1-20261215.json`。

## 复跑和后续

下列命令在仓库根目录运行，使用前述隔离依赖。输出文件须不存在。原始内容留在本机，示例使用新文件名。

```powershell
.venv/Scripts/python.exe -X utf8 -m scripts.audit_spora_generative_ui_constrained runs/research/ui-buttons-repro.json
.venv/Scripts/python.exe -X utf8 -m scripts.audit_spora_generative_ui_revision runs/research/ui-buttons-repro.json runs/research/ui-flow-repro.json
.venv/Scripts/python.exe -X utf8 -m scripts.audit_spora_ui_choice runs/research/ui-flow-repro.json runs/research/ui-choice-repro.json
.venv/Scripts/python.exe -X utf8 -m scripts.audit_spora_ui_choice runs/research/ui-flow-repro.json runs/research/ui-state-repro.json --state-control
.venv/Scripts/python.exe -X utf8 -m scripts.audit_spora_ui_choice runs/research/ui-flow-repro.json runs/research/ui-routing-repro.json --routing
```

本轮记录位于 `runs/research/`，分别为 `spora-generative-ui-constrained-v3-20261215.json`、`spora-generative-ui-revision-v1-20261215.json`、`spora-ui-choice-v1-20261215.json` 和 `spora-ui-choice-state-v1-20261215.json`。相关协议、评分、回放、聊天入口与约束回归 40 项通过。以上均为开发材料。默认路径和模型权重未改，普通回答质量及记忆保持尚未独立验收。

下一轮用未见情境和非逐字请求，比较单次引用目录动作与重复填写字段。另测没有旧界面、无关历史、错误历史及操作未生效的情形。明确区分模型选择控件、宿主解析引用和固定模板。若状态选择仍弱，再评估中间层适配及其对普通回答的影响。

发布门要求模型实际生成并修订界面。固定页面、宿主补全、文本转卡片和单次可解析 JSON 都不算通过。
