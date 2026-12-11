# 来源权限、会话身份与现实时间

2026-12-12。本轮让外部内容默认只能成为待确认候选，不能直接覆盖用户陈述。每个正式事件同时记录 UTC 时间、进程号、会话号和来源类型。

## 研究依据

- MemLineage 为每条记忆附加来源和派生谱系，并在敏感行动前拒绝来自不可信祖先的依据。[MemLineage](https://arxiv.org/abs/2605.14421)
- provenance-gated memory 研究表明，仅显示来源标签不足，标签必须由运行时强制执行。[Ask, Forget, Repair](https://arxiv.org/abs/2611.36401)
- 提示注入与记忆投毒研究显示，记忆写过滤和来源追踪能把投毒成功率从 94% 降到 11%。[Prompt Injection as a Systemic Vulnerability](https://arxiv.org/abs/2612.04847)
- EPA 的来源门控记忆和回执代理进一步说明，工具输出、网页和模型叙述不能自动获得与可信回执相同的写权限。[Epistemic Guard](https://arxiv.org/abs/2611.27095)
- TUF 规范展示了使用离线根密钥签署元数据、再由客户端按固定信任根验证更新链的方式。[TUF Specification](https://theupdateframework.github.io/specification/latest/)

## 来源等级

当前直接写权限仅限：

- 用户明确陈述
- 用户撤回
- 用户确认候选记忆

以下来源只能进入待确认队列：

- 工具回执
- 导入文档
- 网页内容
- 模型推断

其中工具回执必须附带有效完整性回执；没有回执或校验失败时直接拒绝。

## 候选记忆流程

1. 不可信来源产生角色或物品变更建议。
2. 系统在副本上执行提取，计算变化，但当前记忆不变。
3. 建议保存为带编号、来源、摘要、会话和时间的候选。
4. 查询“有哪些待确认记忆”可列出候选。
5. “确认第 N 条候选记忆”把建议写入当前状态并记录确认事件。
6. “拒绝第 N 条候选记忆”只记录决策，不改变当前记忆。

### 工具回执完整性

来源回执包含：

- 格式版本
- 来源类型
- 内容 SHA-256
- 唯一回执 ID
- UTC 签发时间
- 签名者 ID
- Ed25519 公钥指纹
- Ed25519 签名

系统使用可信公钥验证内容、来源类型、签名者 ID 和签名。内容被修改、来源被伪标、公钥不匹配、签名者不符或缺少回执都会拒绝写入候选队列。旧版 HMAC-SHA256 回执继续兼容。

Ed25519 密钥对支持生成、PEM 持久化和重新加载。`cryptography` 已加入项目依赖。

实现见 [来源回执](../spora/research_source_receipt.py)。

### 可信签名者注册表

本地注册表记录每个签名者的：

- 公钥 PEM 和 SHA-256 指纹
- 允许写入的来源类型
- 状态：active、retired 或 revoked
- 生效和失效 UTC 时间
- 密钥代次
- 轮换或吊销原因

系统不再接受调用方临时提供的任意公钥。工具回执必须由注册表中当前有效且来源作用域匹配的公钥验证。轮换后旧密钥立即失效，吊销后新密钥也立即失效，历史条目仍保留。

实现见 [签名者注册表](../spora/research_signer_registry.py)。

### 注册表签名清单

离线根 Ed25519 密钥对注册表清单签名。清单包含：

- 根签名者 ID
- 根公钥 SHA-256 指纹
- 注册表内容 SHA-256
- 注册表签名者数量
- UTC 签发时间
- Base64 注册表原文
- Ed25519 根签名

安装端只接受满足以下条件的注册表：

- 清单由预先配置的根公钥验证通过。
- 清单中的根公钥指纹匹配。
- 注册表原文哈希与清单一致。
- 注册表格式和签名者数量一致。

这样可以先在小机器上生成和签署注册表，再安全复制到其他机器安装。

### 阈值根策略链

离线根密钥集合本身由版本化根策略管理。策略包含：

- 单调递增版本
- 当前阈值
- 当前根公钥集合
- 上一版策略 SHA-256
- 生效与失效 UTC 时间
- 各根密钥签名

首次信任必须由外部配置的根公钥指纹集合确定。后续版本必须同时满足：

- 旧根策略阈值签名。
- 新根策略阈值签名。
- 版本严格增加。
- 前序策略哈希匹配。
- 当前时间位于有效期内。

注册表清单中的签名根公钥还必须属于当前根策略授权集合。

## 真实外部内容适配器

新增本地文档和网页导入链路：

- 支持 UTF-8 纯文本、Markdown、DOCX 和 PDF。
- DOCX 提取正文段落和表格单元格。
- PDF 逐页提取文本，拒绝加密文件。
- 文字层不足 20 字的 PDF 页面自动使用 RapidOCR 识别中英文。
- 所有文档限制为原始文件 2MB、提取文本最多 5M 字。
- 网页只允许无用户信息的 HTTP/HTTPS URL，响应上限 2MB。
- HTML 使用标准库解析正文，跳过 script、style、noscript 和 SVG。
- 长文本按句子和段落分块，单块默认最多 384 字，可配置 64 到 2048。
- 每块经过学习式跨度提取后只进入待确认候选，不直接修改当前记忆。
- 来源标记固定为 `document` 或 `web`，并保留内容摘要。

实现见 [外部来源适配器](../spora/research_external_sources.py) 与 [导入命令](../scripts/import_spora_external_memory.py)。

真实文档导入烟测：

```text
文本块 1
字符 16
提取跨度 6
新增候选 2
当前角色状态保持为空
候选来源 document
```

真实 DOCX 导入：

```text
文本块 1
字符 19
提取跨度 6
新增候选 2
当前角色状态保持为空
```

真实扫描 PDF OCR 导入：

```text
字符 9
提取跨度 3
新增候选 1
当前角色状态保持为空
来源 document
```

## 本地工具结果代理

新增工具结果代理：

- 以参数数组执行本地命令，不经过 shell 拼接。
- 捕获退出码、stdout、stderr、开始和结束 UTC 时间。
- 支持 1 到 600 秒超时，超时也会形成可审计结果。
- 将工具标识、退出码、超时状态和 stdout 封装为稳定 JSON。
- 使用注册的 Ed25519 工具密钥签署封装文本。
- 注册表验证签名后才调用学习式跨度提取。
- 工具输出只能进入待确认候选队列，不能直接覆盖当前记忆。

实现见 [工具结果代理](../spora/research_tool_memory.py) 与 [命令行入口](../scripts/spora_tool_memory_proxy.py)。

真实工具烟测：

```text
工具退出码 0
标准输出 10 字
提取跨度 6
新增候选 1
签名者 tool-a
当前角色状态保持为空
候选来源 tool_receipt
```

### MCP stdio 服务

工具代理已封装为标准 JSON-RPC 2.0 stdio MCP 服务，支持：

- `initialize`
- `notifications/initialized`
- `ping`
- `tools/list`
- `tools/call`

当前工具名为 `run_command_and_queue_memory`，输入参数包括：

- 非空字符串命令数组
- 可选工作目录
- 1 到 600 秒超时

工具调用返回退出码、超时状态、stdout/stderr 长度、回执 ID、提取跨度和候选编号。协议输出只写 stdout，模型加载日志保持在 stderr。

同时支持只读资源：

- `spora://memory/pending`：待确认候选、来源、签名者和回执 ID
- `spora://memory/current`：当前角色、持有人、冲突、修订号、事件数和候选数

以及 `review_pending_memory` 提示模板。模板明确要求候选不得被视为已确认事实。

真实 MCP 烟测：

```text
初始化协议版本 2025-06-18
工具列表返回 1 个工具
工具调用退出码 0
stdout 10 字
提取跨度 6
新增候选 1
签名者 tool-a
```

真实资源读取烟测：

```text
capabilities.tools/resources/prompts 均返回
resources/list 返回 pending 和 current 两个资源
pending 返回 1 条 tool_receipt 候选
current 返回 revision、roles、holders、conflicts、events 和 pending_count
review_pending_memory 返回只读审查文本
```

### MCP 取消与进度

- `tools/call` 在后台线程执行，输入循环可以继续接收取消通知。
- `notifications/cancelled` 使用请求 ID 找到活动调用并设置取消事件。
- 工具进程轮询取消事件；取消后终止子进程，不生成记忆候选。
- `_meta.progressToken` 会触发 `notifications/progress`。
- 工具开始时发送进度 `0/1`，正常结束发送 `1/1`。

真实并发烟测：

```text
慢命令开始后收到取消通知
慢命令返回 Tool call cancelled
慢命令未生成候选
快命令开始进度 0/1
快命令结束进度 1/1
快命令生成候选 1
```

### MCP 资源订阅

- `initialize` 声明支持资源订阅。
- 支持 `resources/subscribe` 和 `resources/unsubscribe`。
- 可订阅 `spora://memory/pending` 和 `spora://memory/current`。
- 工具调用成功产生记忆变化后，发送 `notifications/resources/updated`。
- 资源更新通知只包含 URI，客户端需重新读取资源获得最新内容。

真实订阅烟测：

```text
subscribe spora://memory/pending 成功
工具调用生成候选 1
收到 notifications/resources/updated
通知 URI 为 spora://memory/pending
```

### 跨进程资源变化通知

- MCP 服务可选监控工作档案的 `learned-revision-state.json`。
- 后台线程按修订号轮询状态文件。
- 其他进程写入新修订号后，服务在记忆锁内刷新当前学习和张量状态。
- 已订阅的 `pending` 和 `current` 资源收到更新通知。
- 本进程工具调用成功后仍即时通知，不等待轮询。

跨进程测试：

```text
服务订阅 spora://memory/current
第二个 LearnedRevisionState 写入“赵晴负责签到”
服务检测到修订号变化
服务刷新到新角色
订阅者收到 notifications/resources/updated
```

实现见 [MCP 核心](../spora/research_mcp_memory_server.py) 与 [stdio 服务入口](../scripts/spora_mcp_memory_server.py)。

### Headless 浏览器渲染导入

- 自动查找 Microsoft Edge、Google Chrome 或 Chromium。
- 使用 `--headless=new --dump-dom` 执行 JavaScript 后读取最终 DOM。
- 每次使用独立临时浏览器配置目录。
- 支持 1 到 300 秒渲染超时和 2MB DOM 上限。
- 渲染后的 DOM 继续经过正文提取、分块和外部候选写入。

真实动态页面烟测：

```text
原始页面正文先写入“加载中”
脚本执行后 DOM 变为“顾宁负责核对名单。”
提取字符 16
提取跨度 3
新增候选 1
当前角色状态保持为空
来源 web
```

实现见 [修订状态](../spora/research_revision_state.py)、[事件结构](../spora/research_revision_events.py) 与 [学习式控制器](../spora/research_learned_revision_state.py)。

## 双时间与身份

每个正式事件保存：

- 逻辑更新时间，例如“第 2 次更新”
- UTC 墙上时间
- 进程 ID
- 会话 ID
- 来源类型和可读来源标签
- 原始输入 SHA-256

用户询问“具体什么时间记录的”时读取 UTC 时间，询问“第几次更新”时读取逻辑序号。

## 来源权限审计

| 检查 | 结果 |
| --- | ---: |
| 网页候选未覆盖用户记忆 | 通过 |
| 重启前候选存在 | 通过 |
| 重启后候选存在 | 通过 |
| 用户确认后写入 | 通过 |
| 拒绝后当前记忆不变 | 通过 |
| 确认事件来源 | 通过 |
| 会话号记录 | 通过 |
| 进程号记录 | 通过 |
| UTC 时间记录 | 通过 |
| 拒绝决策持久化 | 通过 |
| 内容篡改回执拒绝 | 通过 |
| 工具有效回执进入候选 | 通过 |
| 错误签名者拒绝 | 通过 |
| Ed25519 回执进入候选 | 通过 |
| 未注册签名者拒绝 | 通过 |
| 轮换后旧密钥拒绝 | 通过 |
| 轮换后新密钥通过 | 通过 |
| 吊销后密钥拒绝 | 通过 |
| 注册表候选写入 | 通过 |
| 签名注册表清单安装 | 通过 |
| 错误根密钥拒绝 | 通过 |
| 注册表清单篡改拒绝 | 通过 |
| 初始根策略指纹信任 | 通过 |
| 根阈值签名不足拒绝 | 通过 |
| 旧根到新根轮换通过 | 通过 |
| 根策略篡改拒绝 | 通过 |
| 注册表由根策略授权 | 通过 |

结果见 [来源权限结果](D:/SPORA/runs/research/spora-source-permission-v3/result.json)。

注册表专项结果见 [签名者注册表结果](D:/SPORA/runs/research/spora-signer-registry-v2/result.json)。

根策略专项结果见 [根策略结果](D:/SPORA/runs/research/spora-root-policy-v1/result.json)。

## 本地入口烟测

```text
你> 有哪些待确认记忆？
孢子> 第1条：签到由苏瑶负责，来源网页内容。
你> 确认第1条候选记忆
孢子> 已确认候选记忆。
你> 苏瑶现在负责什么？
孢子> 苏瑶签到。
```

## 全量回归

| 项目 | 结果 |
| --- | ---: |
| 状态场景 | 28 |
| 明确检查 | 103/103 |
| 聊天回归 | 21/21 自然结束，9/9 明确约束 |
| 双档案运行中 | 6/6 |
| 双档案重启恢复 | 6/6 |
| 单元测试 | 100/100 |

结果见 [状态合并结果](D:/SPORA/runs/research/spora-learned-state-tensor-suite-v11/result.json)、[聊天结果](D:/SPORA/runs/research/spora-chat-regression-tensor-primary-v8/result.json) 与 [双档案结果](D:/SPORA/runs/research/spora-revision-profile-isolation-v7/result.json)。

## 边界

- 初始根公钥指纹仍需通过外部可信渠道配置；跨组织信任声明尚未实现。
- 工具回执尚未接入真实工具体，目前只有写入 API 和持久化语义。
- 会话号是进程启动时生成的本地标识，不是认证身份。
- 候选确认只覆盖角色负责人和物品持有人。
- OCR 质量依赖字体、清晰度和扫描角度；Headless 网页不处理登录态、Cookie 或交互操作。
- 工具代理能够执行用户提供的本地命令，只应在受控机器和明确指令下使用。
- 工具代理当前只记忆 stdout，不把 stderr 自动写入长期候选。
- 跨进程资源通知使用文件修订号轮询，默认不是毫秒级即时通知。

## 下一步

1. 增加跨组织根信任声明和策略分发签名。
2. 为来源配置更细的最小权限范围，例如只允许候选、只允许只读或允许直接写入。
3. 增加 OCR 版面分析、旋转校正和图像预处理。
4. 将文件轮询升级为文件系统事件监听，并细分字段或主题级锁。
