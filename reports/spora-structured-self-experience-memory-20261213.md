# Self-experience 结构化记忆与注入边界

2026-12-13。本轮把 self-state 反思从一段拼接提示提升为可审计经验包，
并测试哪些内容可以进入默认运行时。

## 最新研究对应

- [ReViM](https://arxiv.org/abs/2611.38744) 把情景记忆、检索修正和
  experience learning 放在同一个连续生命周期里，强调保存适用条件、
  完成检查和结果，而不是只保存最终文本。
- [Distilling Feedback into Memory-as-a-Tool](https://arxiv.org/abs/2601.05960)
  把暂时 critique 转成可检索 guideline，降低每次重新推理的成本。
- [Role-aware Heuristic Episodic Attention](https://arxiv.org/abs/2610.00958)
  区分指令记忆和情景记忆，并按需要选择原文、压缩或省略。

本轮采用最小可行部分：结构化候选选择、理由、反馈、可接受评价和来源事实；
不引入新的固定角色或回答模板。

## 结构化经验包

新增 `spora-value-reflection-packet-v1`，每条记录包含：

- `experience_id`；
- 原始问题和回答；
- 选择状态；
- 用户反馈；
- 候选选择、选中文本和选择理由；
- `acceptable=true/false/unknown`；
- 引用过的来源事实；
- 检索分数、相关度和检索原因。

DeepSeek 和 Qwen 的自由回答结果现在会返回：

- `value_reflection_packet`；
- `value_reflection_experience_ids`。

因此“这轮到底用了哪些记忆”可以直接审计，不再只能查看一整段上下文。

## 检索精度修正

初始 self-state 阈值 0.02 过低。一个问题为“平静还是混乱”时，会同时注入
“什么会让你挫败”和“独处还是交流”这类低相关经历，原因只是它们共享
“你/感到”等高频二字组。

阈值提高到 0.15；“选了什么、记得候选”等显式选择问题有单独的选择查询
通道。修正后同一问题只命中：

```text
self_state_external-0
related_experience
reviewed_as_acceptable
```

## 注入强度对照

同一 DeepSeek 底座、4 个精确 self-state 问题：

### 完整旧回答注入

| 指标 | 无经验 | 完整经验 |
| --- | ---: | ---: |
| 回答改变 | 0 | 4/4 |
| 助手套话 | 1/4 | 3/4 |
| 明显循环 | 0 | 0 |
| 字符中位数 | 69 | 77 |

完整旧回答会让模型模仿旧文本结构，套话反而增加，不采用。

### 只注入选择和评审标准

| 指标 | 无经验 | 标准经验 |
| --- | ---: | ---: |
| 回答改变 | 0 | 4/4 |
| 助手套话 | 1/4 | 1/4 |
| 明显循环 | 0 | 0 |
| 字符中位数 | 69 | 82.5 |

套话没有增加，但逐条检查仍不合格：

- “平静还是混乱”继续输出固定助手介绍；
- “独处还是交流”和“为什么改变立场”退化成“请提供更多上下文”；
- “什么让你继续尝试”退化成泛化建议。

该模式只保留研究，不作为默认注入。

### v2b adapter + 评审标准

使用上一轮弱负自称 adapter 后：

```text
回答改变 = 4/4
助手套话 = 1/4 -> 1/4
明显循环 = 0
字符中位数 = 58.5 -> 59
```

三个问题仍退化为固定“需要更多上下文”，一个继续固定自称。说明语言
adapter 不能替代真实经验质量。

## 默认策略

默认 `value_reflection_policy` 改为 `feedback_only`：

- 用户明确反馈过的相关经验可以进入上下文；
- 只有项目评审标签、没有用户反馈的经验不进入默认聊天；
- 明确询问“之前选了什么/记得候选”时仍可读取选择记录；
- `review` 模式只能由研究脚本显式开启。

“记得候选”通道也只认运行时真实选择。对只含 `project_review_v1` 的账本执行
“你记得之前选了什么吗？”，默认 `feedback_only` 返回 0 条记录，避免把项目
选择的答案冒充成模型或用户的真实经历。

没有反馈账本的 smoke 中，4/4 问题在开启和关闭经验通道时逐字相同，
证明默认安全门实际生效。

## 显式结果事件

新增 `value_outcome` 追加事件：

- `outcome=success/failure/mixed/unknown`；
- 可选自然语言说明；
- 可选来源；
- 可选 `score`，范围 `[-1, 1]`。

结果会参与反思检索、上下文渲染和候选偏好打分。默认可信来源仅限：

```text
user, tool, runtime
```

`project_review`、`simulated`、`review_fixture` 等来源不会进入默认
`feedback_only` 注入，也不参与默认偏好分数。显式结果命令为：

```text
python scripts/record_value_outcome.py
  --journal <events.jsonl>
  --experience-id <id>
  --outcome success
  --text "任务完成"
  --source tool
  --score 1.0
```

这样“用户反馈”“工具结果”“运行时结果”和“项目评审”有明确边界，
不会把离线评审伪装成真实后果。

## 交互命令

DeepSeek 自由模式：

```text
/choose 2 直接回答了我的状态
/outcome success user 0.9 这个回答符合我的意思
/outcome failure tool -0.8 工具执行失败
```

Qwen 自由模式支持同格式 `/outcome`。`/choose` 的自然语言理由会写入
`candidate_choice.rationale`，不再只保存 `/choose 2` 本身。

`/outcome` 默认来源是 `user`，也允许显式标记 `tool` 或 `runtime`。分数可省略；
范围越界会返回错误而不会写入账本。这些命令只记录真实发生的选择和结果，
不修改刚刚生成的回答。

## 结论

1. 结构化记忆包和可追溯经验 ID 已达到运行时要求。
2. 检索精度通过更高阈值和显式选择查询通道得到修正。
3. 旧回答全文不是好提示，会诱发模仿。
4. 只注入评审标准仍会诱发“需要更多上下文”或固定自称。
5. 当前默认只使用真实用户反馈，项目评审数据转为离线实验材料。
6. 下一步需要真实反馈和后果，而不是继续增加自动评审标签。

## 产物

- `runs/research/deepseek-self-state-reflection-packet-smoke-v4.json`
- `runs/research/deepseek-self-experience-reflection-smoke-v1.json`
- `runs/research/deepseek-self-experience-reflection-criteria-smoke-v2.json`
- `runs/research/deepseek-self-experience-reflection-v2b-smoke-v1.json`
- `runs/research/deepseek-self-experience-reflection-feedback-only-smoke-v3.json`

所有候选都不在默认语言 adapter 清单中。
