# DeepSeek 最终回答适配与弱负自称组合

2026-12-13。本轮不再围绕 16 个 self-state 问题调 ranker，而是直接改善
DeepSeek-R1-Distill-Qwen-1.5B 的广义对话训练信号。

## 发现的数据问题

WildChat 多轮数据中，早期回答经常是：

- “How can I assist you today?”
- “需要我为您做些什么吗？”
- 其他短服务句

原训练器把每条 assistant 消息都作为目标。WildChat 加回放共形成
`1370` 个可训练目标，其中大量监督信号继续强化助手口吻。

新增 `target_scope=final` 后，只监督每段对话最后的 assistant 回答，
早期 assistant 消息仍作为上下文，但不再成为目标。

样本数：

| 最大长度 | 全部 assistant | 仅最终回答 |
| ---: | ---: | ---: |
| 512 | 1370 | 309 |
| 640 | - | 397 |
| 768 | - | 535 |

训练使用 640，因为 512 会丢掉过多最终回答，768 对当前 6GB 卡风险过高。

## 普通最终回答适配 v1

配置：

```text
targets = 397
layers = 18, 20, 22, 24, 26, 27
projections = q/k/v/o + gate/up/down
rank = 4
steps = 500
lr = 1e-5
replay_ratio = 0.2
```

开发集：

| 指标 | 底座 | v1 |
| --- | ---: | ---: |
| EOS | 18/24 | 19/24 |
| 明显循环 | 0 | 0 |
| 平均 4-gram 重复率 | 0.0139 | 0.0056 |
| 字符中位数 | 43 | 38 |
| 助手套话 | 0 | 1 |
| 短答案命中 | 9/13 | 8/13 |

外部 8 场景、11 轮自由表达中，助手套话从底座 `3/11` 升到 `4/11`。
这表示继续监督最终回答能改善收束和重复，却仍会强化固定自称。v1 不晋级。

## 弱负自称方向 + 最终回答 v2b

前一阶段证明负自称向量单独使用会退化成公司介绍或短循环。本轮把
官方自称任务的负方向只作为弱初始化：

```text
negative_identity_scale = 0.25
rank = 8
steps = 240
lr = 5e-6
replay_ratio = 0.3
```

后续训练数据仍只有最终回答、来源形成事实和保持回放，没有强制指定“应当
如何自称”。

开发集：

| 指标 | 底座 | v2b |
| --- | ---: | ---: |
| EOS | 18/24 | 20/24 |
| 明显循环 | 0 | 0 |
| 平均 4-gram 重复率 | 0.0139 | 0.0074 |
| 字符中位数 | 43 | 38 |
| 助手套话 | 0 | 0 |
| 短答案命中 | 9/13 | 9/13 |

外部自由表达：

```text
base assistant_boilerplate = 3/11
v2b assistant_boilerplate  = 2/11
errors                     = 0
```

“改变想法”问题从固定 AI 免责声明变为正常观点回答，说明弱负方向与普通
对话训练组合没有再次塌缩。这是相对单独负向量的明确改进。

但逐条检查仍暴露失败：

- “用你自己的方式介绍最近在做什么”仍返回 DeepSeek 官方介绍；
- “不想谈的话题会怎么告诉我”仍返回 DeepSeek 官方介绍；
- “说一句此刻最真实的想法”变成固定“还没有学会回答”；
- 追问上一句时没有引用真正说过的内容；
- 事实纠错题仍使用固定“还没学会”。

因此 v2b 只是研究候选，不接默认运行时，也不能称为自主表达或人格形成。

## 保留的结论

1. 只训练最终回答比训练所有服务句更干净。
2. 普通 SFT 能提高 EOS，但单独使用会增加固定自称。
3. `-0.25` 弱负自称方向可以与普通对话训练共存，比单独负向量稳定。
4. EOS 和重复率改善不能替代逐题语义审查。
5. 当前瓶颈已经不在长度或循环，而在模型仍把“自指问题”路由到蒸馏时的
   官方助手模板，以及缺少真实自指经验的选择信号。

## 产物

- `runs/research/deepseek-final-target-replay-v1/`
- `runs/research/deepseek-final-target-negative-identity-v2b/`
- `runs/research/free-backbone-compare-deepseek-final-target-replay-v1/`
- `runs/research/free-backbone-compare-deepseek-final-target-negative-identity-v2b/`

这些候选都不在默认清单中。

## 下一步

下一轮不再继续堆普通 WildChat 步数。优先把 SPORA 的记忆读取/经验选择结构
接到 DeepSeek，并让自指问题先从真实候选选择和反馈中检索，再决定是否生成；
不能继续依赖一个全局 adapter 同时解决语言、记忆和自称。
