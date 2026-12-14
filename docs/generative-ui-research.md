# 生成式 UI 研究与协议

2026-12-12。目标不是让模型直接输出任意网页代码，而是让同一个 SPORA 个体根据任务选择文本、表格、表单、图表或交互控件，并在没有图形平台时自动退到命令行可表达的形式。

## 研究结论

### OpenUI

[thesysdev/openui](https://github.com/thesysdev/openui) 定义了紧凑、可流式解析的 OpenUI Lang。组件库先生成系统提示，模型只能组合已注册组件；同一输出可由 React、Vue、Svelte、Angular、SwiftUI 和 Jetpack Compose 等宿主渲染。核心 `@openuidev/lang-core` 提供解析、提示生成、运行时求值和增量语句合并。

可用点：

- 用组件目录约束模型，而不是让模型发明布局和协议；
- 支持流式生成与后续增量修改；
- `$variable`、表单状态、宿主动作和工具调用适合后续多轮 UI；
- MIT 许可，适合本地研究和后续桌面、Web 适配。

边界：

- OpenUI Lang 的组件签名由宿主组件库决定，不能把 SPORA 的任意 JSON 当作已兼容 OpenUI；
- 模型错误输出需要宿主校验和回退；
- 第一阶段不引入 Node 运行时，避免把 UI 依赖压进语言训练主链。

### Open Intelligent UI

[CopilotKit/OpenIntelligentUI](https://github.com/CopilotKit/OpenIntelligentUI) 是 CopilotKit + AG-UI 的完整交互应用。智能体可以选纯文本、原生组件或动态交互界面；复杂界面包含表格、图表、地图和可操作工具。它证明了“回答本身可以变成临时工具”的产品方向。

风险：

- 项目的复杂界面路线允许沙箱 iframe 中的 HTML/CSS/JS；
- 任意脚本即使隔离，也需要单独的内容安全策略、网络限制、资源配额和宿主动作白名单；
- 不能把沙箱脚本执行权放进模型核心，也不能让模型绕过账户、文件或系统权限。

### Open Intelligent UI 原语

[thesysdev/open-intelligent-ui](https://github.com/thesysdev/open-intelligent-ui) 基于 OpenUI 重建 Intelligent UI 体验。组件包括布局、标题、文本、列表、表格、图表、地图、输入、选择、滑杆、复选、日期、按钮、表单和内联函数。它适合作为未来组件目录参考，但当前不能直接复制其全部能力。

本项目采用其中三类安全原语：

- 展示：标题、文本、列表、表格、进度、代码、分隔线；
- 输入：文本框、选择、确认；
- 宿主动作：提交、选择、确认、取消。

## SPORA 设计

核心格式为 `spora-generative-ui-v1`：

```text
用户意图
  -> 宿主提供当前可用组件目录
  -> SPORA 生成受限 UI IR
  -> 验证器检查组件、属性、动作、大小和深度
  -> 适配器
       -> 终端 Markdown/ASCII
       -> OpenUI 宿主组件映射
       -> 后续其他平台原生组件
```

UI 树节点包含：

- `id`：树内唯一标识；
- `type`：只允许目录中的组件；
- `props`：组件已声明的属性；
- `children`：仅布局容器可有子节点；
- `actions`：声明式宿主动作，不包含 URL、脚本或 shell；
- `accessibility`：标签和说明；
- `state_bindings`：未来与 `$variable` 或宿主表单状态绑定。

协议不包含 HTML、JavaScript、CSS、iframe、外部 URL 或直接系统命令。验证器限制节点数、深度、文本、表格尺寸、动作载荷和总字节数；重复 ID、循环、未知组件、危险属性、越权动作全部拒绝。

运行时动作只能提交声明载荷允许的值，并必须引用同一条已生成的 UI 事件。生成、渲染和动作事件的幂等键不使用单调计数；相同实例或请求 ID 若对应不同内容会报冲突。

## 当前实现

- `spora/generative_ui_protocol.py`：冻结节点类型、组件目录、严格验证、信任边界复验、模型输出契约和 UI 块提取；
- `spora/generative_ui_session.py`：绑定当前界面版本、已验证动作和下一版界面，拒绝没有动作的越级修订及同一版本的重复动作；
- `spora/generative_ui_terminal.py`：Markdown/ASCII 终端渲染；
- `spora/generative_ui_adapters.py`：终端选择与 OpenUI 宿主桥接载荷；
- `spora/verified_task_protocol.py`：计划、排序等结构化工具结果可携带 `presentation`；
- `spora/research_learned_revision_state.py`：写入 `ui.generated`、`ui.rendered`、`ui.render_failed`、`ui.action` 和 `ui.validation_failed`；事件用 `ui_instance_id` 关联同一次生成；
- `scripts/spora_version_chat.py`：可选 `--generative-ui` 模式，校验后本地渲染。

模型回复可附带一个受控块：

````text
先看下表。
```spora-ui
{"format":"spora-generative-ui-v1","root":{"id":"root","type":"text","props":{"text":"内容"}}}
```
````

验证失败时保留原回答并返回 `ui_error`，不会执行失败载荷。JSON 模式同时返回普通 `answer`、已验证的 `presentation` 和可选 `ui_error`。

## 执行计划与验收

原生能力指同一个 SPORA 能选择表达形式、生成控件和交互流程，并根据真实的用户操作与当前状态修订界面。宿主负责校验、渲染、确认权限和回传结果；不会替模型选页面、填补缺失结构或将展示内容当作事实。只有按来源单独验证过的操作及其后果才可进入经历，试验事件与真实经历隔离。

2026-12-15 研究更新：[A2UI v0.9.1 规范](https://a2ui.org/specification/v0.9.1-a2ui/)把界面组件、数据模型和客户端动作分开；[Macaron-A2UI](https://arxiv.org/abs/2605.24830)提供能力训练与评估对照；[ReGenUI-Bench](https://arxiv.org/abs/2612.18589)以约束变化后应保持或应反转的成对任务检验修订。近期工作用于设计对照，不视为 SPORA 的能力证据，也不要求更换骨干或协议。

### UI-0：当前

完成协议、验证、终端渲染、工具结果展示和事件账本。此阶段不训练语言权重，因此不能声称模型已经学会自动选择 UI。

### UI-1：冻结骨干闭环基线，立即开展

先不训练。用现有协议从小型组件目录开始，让 DeepSeek 首次生成可交互界面，宿主实际渲染一个控件并回传通过验证的结构化动作，再由模型生成符合新状态的界面。首个试验允许以完整界面替换实现修订；动作须绑定已渲染的界面版本，旧界面或重复请求不可重复生效，恢复后须保留同一状态。宿主不得替模型补齐，原生输出、宿主固定呈现和纯文本分开统计。

冻结候选后用未见场景终测，按任务分别报告：该用文字时继续用文字、结构合法率、操作能否完成任务、更正后应变和保持的项目、界面状态恢复、文本回退和首屏时延。验收要求实际操作带来正确的下一界面；无效界面不得被执行，重复动作不得产生第二次状态变更，失败和文本回退不得污染经历。用同一批旧任务验证普通自由生成和记忆能力未退步。首个烟测只验证实现路径，不进入默认模型。

### UI-2：按基线缺口决定是否训练

生成“问题 + 宿主组件目录 -> 文本或 UI IR”训练集，覆盖：

- 普通问题继续纯文本；
- 比较使用表格；
- 步骤使用列表；
- 参数和过滤使用表单；
- 数值趋势使用图表；
- 需要澄清时使用确认或选择；
- 无平台能力时使用终端回退。

验收应同时报告组件合法率、任务完成率、危险动作拒绝率、纯文本回退率、流式首屏时延和多轮修改成功率。不能只检查 JSON 能否解析。

### UI-3：平台接入与发布

用已注册组件映射到 OpenUI Lang 或宿主原生组件；增加流式增量修改、动作回传、状态变量、表单校验和撤销。此阶段才评估地图、图像、复杂图表和沙箱媒体。

## 决策

- 先验证冻结骨干与宿主闭环，再决定是否训练，不扩大默认输出约束；
- 不让模型直接生成或执行 HTML/JS；
- 终端能力先于 Web 平台，因为终端是同一 IR 的最小可实现回退；
- 模型只能提出 UI，宿主决定是否渲染以及是否执行动作；
- OpenUI 是平台适配目标，不是 SPORA 的内部事实来源或记忆层。
