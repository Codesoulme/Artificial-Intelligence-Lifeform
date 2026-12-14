# SPORA 实体与时间证据保真测试

日期：2026-12-14

## 范围

本轮把同一 relation 的两个维度放进同一条真实自由聊天链路同时测试：

- 小梅当前饮品从咖啡纠正为茶，并保留旧 revision；
- 阿宁当前饮品为水，没有旧 revision；
- 交替询问两人的当前和过去状态；
- 询问省略实体或 relation 的追问，确认不会错误沿用上一轮证据。

新增验证器：

`scripts/evaluate_deepseek_structural_memory_chat_entity_time_matrix.py`

基底与结构输出未变：

- 基底：`runs/open-base-deepseek-r1-1.5b-ad9f0ae`
- 结构检查点：`runs/research/deepseek-spora-structural-reply-output-v2/integrated.pt`
- selector：`runs/research/deepseek-spora-structural-name-address-bridge-v3/selector.pt`

## 结果

### v1：时间选择正确，生成选择错误

`runs/research/deepseek-spora-structural-memory-chat-entity-time-matrix-v1/result.json`

- 小梅当前证据为茶，回答包含茶；
- 阿宁当前证据为水，回答包含水；
- 小梅过去证据正确选为咖啡，revision 为 `1`；
- 但自由回答仍说“小梅现在喜欢喝茶”；
- 阿宁过去无历史证据，省略实体和 relation 的追问也都没有注入旧证据。

结论：确定性问题不在结构化召回，而在证据进入生成后没有压过上下文中的当前 revision。

原始证据句只携带实体和事实，没有携带该事实的时间范围。于是同一上下文里同时存在：

- 结构选择：过去咖啡；
- 前几轮聊天回答：当前茶。

模型最终沿用了当前茶。

### v2：多行时间标签修复过去，但破坏当前措辞

`runs/research/deepseek-spora-structural-memory-chat-entity-time-matrix-v2/result.json`

把时间范围、版本、事实和来源展开为多行证据块后：

- 小梅过去正确回答咖啡；
- 小梅当前和阿宁当前退化为重复问题及空泛服务式回答；
- 所有确定性证据选择与省略门仍然正确。

结论：1.5B 模型对证据块形状敏感。多行结构虽然补齐元数据，但会显著改变生成分布，不能直接采用。

### v3：紧凑时间标签保留过去，暴露实体上下文粘滞

`runs/research/deepseek-spora-structural-memory-chat-entity-time-matrix-v3/result.json`

改成接近原成功格式的单段句后：

- 小梅当前回答茶；
- 小梅过去回答咖啡；
- 阿宁当前证据正确为阿宁、水、key `22`；
- 但阿宁当前回答仍为“小梅现在喜欢喝茶”。

v3 的相对进展：

- 时间维度的当前/过去已同时正确；
- 过去证据不再被当前茶覆盖；
- 所有历史缺失、省略实体和省略 relation 分支继续保持拒绝。

v3 剩余失败：

- 生成层把上一轮的实体“小梅”带到了下一实体“阿宁”；
- 结构证据已指明实体、事实和 key，语言输出仍沿用最近一轮实体答案。

因此当前有两个分离的生成保真问题：

1. 时间 revision 上下文冲突；
2. 相邻实体答案继承。

## 生成保真续测

后续把 history、证据位置和软接地拆开做消融。所有运行都保留原始结果。

### history 过滤

`v4-user-only`：

- 结构轮只保留历史 user 问题，移除历史 assistant 回答；
- 阿宁不再被回答成小梅，但生成退化为“无法直接回答”。

`v5-none`：

- 结构轮完全隔离历史；
- 阿宁不再继承小梅实体，却把“水”编成“果汁”。

结论：历史 assistant 文本会造成实体继承，但去掉历史后，模型仍可能忽略或替换证据事实。

### 全历史软接地

`v7-copy`：

- 使用 `EvidenceCopyLogitsProcessor`，target mass `0.35`、strength `8.0`；
- 小梅当前茶、阿宁当前水、小梅过去咖啡全部正确；
- 但三个回答出现严重复读，4-gram 重复率为 `0.72`、`0.9195`、`0.9024`，全部触发 direct loop，不可接受。

`v8-copy-low`：

- 降为 target mass `0.12`、strength `2.0`；
- 重复消失，但阿宁再次输出“小梅现在喜欢喝茶”；
- 剂量不足以压过历史实体。

### 顺序、位置和别名拆分

`v9-user-only-copy`：

- `user_only` + target mass `0.20` + strength `3.0`；
- 小梅在前的规范名顺序全部通过，且无明显重复。

`v10-v12`：

- 阿宁改为第一问后，官方 DeepSeek 自称或“果汁”重新出现；
- 同时改变别名和顺序时不能定位单一原因，因此补了规范名反向运行；
- 规范名反向仍然失败，确定冷启动和证据位置是独立因素。

`v13-after-question`：

- 证据放到问题之后，阿宁第一问正确为水；
- 小梅过去问题却复读成当前问句，时间锚点丢失。

`v14-system`：

- 把证据放入 system message；
- 三个事实问题均未稳定采用证据，位置候选失败。

### 通过候选

`v15-isolated` 和 `v16-isolated-alias` 使用：

- 结构证据轮不携带旧聊天历史；
- 当前问题在证据之前；
- 单事实软接地 target mass `0.20`、strength `3.0`。

反向冷启动结果：

- 阿宁第一问正确回答水；
- 小梅当前正确回答茶；
- 小梅过去正确回答咖啡；
- 阿宁过去无 revision、省略实体和省略 relation 均不注入证据；
- v16 使用 `梅梅/小宁` 别名，仍命中规范实体；
- 所有回答无明显循环，4-gram 重复率低于 `0.35`。

真实 CLI 复现：

```powershell
.\.venv\Scripts\python.exe -B scripts/deepseek_spora_runtime_chat.py --free `
  --structured-free-question "小宁现在喜欢喝什么？请用你自己的方式简短回答。" `
  --structural-profile runs/research/deepseek-spora-structural-memory-chat-entity-time-matrix-v16-isolated-alias/profile.pt `
  --structural-selector runs/research/deepseek-spora-structural-name-address-bridge-v3/selector.pt `
  --structural-history-mode none `
  --structural-evidence-position after_question `
  --structural-evidence-copy `
  --structural-evidence-copy-target-mass 0.20 `
  --structural-evidence-copy-strength 3.0 `
  --free-provenance-context off --max-free-tokens 64
```

真实输出：

> 阿宁喜欢喝水，这是结构化记忆中的事实证据。

该候选还没有升为默认。它会在结构证据轮放弃旧聊天上下文，因此对依赖“她/那呢”的连续指代可能不够；当前确定性省略门仍然拒绝错误证据注入，但自然语言层是否应恢复上下文还需要下一组测试。

### 负控语言复核

`v17-negative-language-audit` 把负控从“没有注入证据”扩展为“回答也不能断言不存在的 revision”：

- 阿宁没有旧 revision，但回答仍说“小宁喜欢喝水”；
- 省略实体问“她以前喜欢喝什么”，回答仍说“她以前喜欢喝茶”；
- 两轮都没有错误证据注入，问题出在模型不知道“检索结果为空”。

因此 v16 的 `passed=true` 只覆盖正事实和证据门，不能代表负控语言正确。

随后新增 `structured_memory_miss` 检索结果：

- 明确实体、relation 和过去时间存在，但没有历史 revision 时，返回 `no_historical_revision`；
- 问句有过去时间和 relation，却没有可识别实体时，返回 `entity_not_specified`；
- “那阿宁呢”没有明确 relation，不生成 miss，继续让聊天上下文承担指代连接；
- miss 文本明确写为检索结果，不是角色设定或回答规则，不加入固定拒答模板。

`v18-miss-context` 使用与 v17 相同的生成参数，33/33 检查通过：

- 小梅当前茶、阿宁当前水、小梅过去咖啡全部正确；
- 阿宁过去不再冒充当前水，改为表达没有历史记录；
- 省略实体时不再断言茶、咖啡或水；
- “小宁呢”仍能借助聊天上下文回答水；
- 反向顺序、别名、省略门、证据选择和重复门槛全部通过。

负控语言仍偏模板化（“还没有学会回答”“无法访问实时数据”），这是下一轮质量优化点，不应伪造为自然表达突破。

## 最新研究对照

本轮在发现失败点后查询了近期时间记忆与知识冲突工作：

- Engram, `arXiv:2606.09900`：双时态事实图，失效而不删除，按 point-in-time / as-of 过滤，并保留紧凑 provenance；强调完整历史会积累干扰项。
- CogMem, `arXiv:2610.11314`：把 Claim、Fact、Event 分开，并为同一来源的冲突更新生成时间化视图；强调“检索到”不等于“按正确来源和时间使用”。
- GuardMem, `arXiv:2612.12439`：面向 1.5B 到 3.8B 边缘模型的双时态状态表，原始日志、永久替换、临时例外和候选计划分开存储。
- Supersede, `arXiv:2606.27472`：知识更新是独立能力，强模型也会在压缩记忆上使用被替代值，需要针对时间事实币值的训练或决策信号。
- DCRD, `arXiv:2605.12185`：通过上下文保真度识别 context-memory conflict，再选择不同解码路径，而不是把冲突留给同一静态生成策略。
- Grounded Decoding, `arXiv:2606.00432`：针对参数知识压过检索证据，在概率层融合完整 RAG 分布和 retrieval-only 分布；支持本轮采用受控软接地而不是固定回答。

这些工作共同支持本项目已经采用的“不删除旧值、保留 provenance、as-of 读取”方向，同时指出下一瓶颈是读取后的冲突消解。

## 本轮代码

- `scripts/deepseek_spora_runtime_chat.py`：结构证据句增加时间范围和 revision，但没有加入角色、人格或固定回答模板。
- `scripts/deepseek_spora_runtime_chat.py`：新增结构历史范围、证据位置、单事实软接地和检索缺席结果；默认仍为 `full`、`before_question`、关闭软接地。
- `tests/test_deepseek_free_chat.py`：断言过去证据包含时间范围与 revision，并继续保持“不是角色设定”。
- `scripts/evaluate_deepseek_structural_memory_chat_entity_time_matrix.py`：新增实体 × 时间混合验证、顺序/别名切换、重复指标和软接地参数。

聚焦单元测试：

- 聚焦回归：`54/54`；
- 自由聊天运行时清单 v56：8/8 事实、24/24 正路由、12/12 反思路由、0/11 普通误触发；
- 本轮修改范围 `git diff --check` 通过。

## 下一步候选

暂停时保留以下顺序，暂不自动启动：

1. 改善负控自然度，比较检索缺席上下文、用户反馈和来源说明三种表达方式。
2. 把实体 × 时间矩阵扩到 residence、occupation、更多实体和两段旧 revision。
3. 对照 Grounded Decoding 的双分布思路，比较当前 token-set 软接地与 retrieval-only 概率融合。
4. 候选继续稳定后再决定是否设为默认；当前不覆盖默认自由聊天行为。
5. 只有生成保真稳定后，才进入双进程限流和自动快照延迟测试。

本轮确定性选择层、隔离式生成候选和负控语言审计在有限实体、当前/过去、别名和“那阿宁呢”上下文追问上全部通过，真实 CLI 已复现。开放记忆和更广关系仍未打通。
