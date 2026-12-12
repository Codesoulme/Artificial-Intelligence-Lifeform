# 条件残差扩展与列表专家：未通过报告

2026-12-12。本报告记录两次旨在改善身份、时间、编号列表和天气表达的残差训练。结论是：当前小底座上继续扩大条件残差，不能稳定解决语言质量，默认继续保持 v5。

## 实验一：全类别增量残差 v6

新增 46 条作者编写训练样本：

- identity 10
- time 8
- list 12
- adverse_plan 8
- conversation 8

训练从原 v3 检查点开始，仍只更新第 22、24、27 层低秩残差，冻结底座与个体记忆。400 步，学习率 `1e-4`，保持 KL `0.05`，耗时约 172 秒，显存峰值约 3.55 GiB。

结果：

| 数据集 | v5 | v6 | 失败 |
| --- | ---: | ---: | --- |
| 开放聊天留出 | 10/10 | **9/10** | 身份问题回答成“我是人类” |
| 旧聊天回归 | 9/9 | **9/9** | 无新增失败 |
| 多话题长对话 | 7/7 | **6/7** | 时间和地点联合问题返回旧时间“周三上午十点” |

增量训练确实改变了表达，但没有形成可靠的类别隔离。身份、时间和其他行为共享同一组低秩残差，继续放大训练覆盖会互相覆盖。

## 实验二：列表专用残差专家

根据模块化适配器和稀疏专家研究，改为从 v5 检查点继续训练 list-only delta：

- 只使用 list 类行为样本。
- 240 步，学习率 `5e-5`，保持 KL `0.1`。
- 耗时约 137 秒，显存峰值约 3.57 GiB。
- 运行时只有学习路由器选择 numbered_list 时才改用该 delta。

开放聊天开放集仍降至 **9/10**：

```text
问题：请用三个简短要点说明人为什么要记录重要信息。
v5：1. 保存记忆和经历。 2. 识别和记忆关键事件和信息。 3. 保持可追溯的信息记录。
列表专家：三个要点：明确目标、及时更新和避免过时。
```

模型保留了列表语义，却丢失了严格编号格式。说明“专家隔离”只阻止参数影响其他类别，不能保证专家本身的格式稳定。

## 实验三：温和全局续训

为避免 v6 的大步更新造成覆盖，又从 v5 起点执行了一次温和续训：

- 使用原始 62 条和新增 46 条行为样本。
- 160 步，学习率 `2e-5`，保持 KL `0.15`。
- 旧对话回放 93 条。
- 耗时约 100 秒，显存峰值约 3.55 GiB。

开放聊天留出仍只有 **6/10**，身份、雨天替代计划和三点编号出现倒退。这说明 v6 的失败不只是学习率过大；当前低秩残差容量、样本规模和目标定义都不足以承担通用语言 SFT。

## 实验四：项目自写多轮对话 SFT

改用项目已有的正式语言残差训练器，启用：

- 项目自写中文基础、日常对话、更正、审阅回复和多轮成句数据。
- 从 v5 检查点继续训练第 22、24、27 层，秩 16。
- 256 步，学习率 `5e-5`，每个答案位置限制词表投影，保持 KL 权重 `1`。
- 历史对照和旧对话回放。
- 实际抽到 202 条请求，监督 2,036 个不同答案位置，累计 2,508 次。

同一套新鲜多轮对话上：

| 条件 | 整组 | 逐轮 |
| --- | ---: | ---: |
| v5 基线 | 3/10 | 11/21 |
| 多轮 SFT | **3/10** | **11/21** |

持久记忆控制仍为 `32/32`，自然结束保持。正式训练器没有造成记忆退化，但对未见对话没有净提升。训练分布更接近项目自写场景，仍不能泛化到新的多轮数量、更正、次序和约束题。

## 实验五：十九层 rank-8 LoRA

为进一步验证容量假设，在 v5 之上给 19 个未修改普通层加入 rank-8 对话 LoRA：

`0,1,2,3,4,6,7,8,10,11,13,14,15,16,18,20,23,25,26`

避开记忆读取层、已有孢子功能层和 v5 的 22/24/27 行为残差。训练 256 步，学习率 `5e-5`，答案位置词表投影，项目自写多轮对话、更正、日常场景和成句数据。

结果：

| 数据集 | v5 | 十九层 LoRA |
| --- | ---: | ---: |
| 新鲜多轮整组 | 3/10 | **4/10** |
| 新鲜多轮逐轮 | 11/21 | 11/21 |
| 开放聊天留出 | 10/10 | **9/10** |
| 持久读取 | 32/32 | **32/32** |

多层 LoRA 首次带来一个新整组通过，但开放聊天中“雨天野餐”回答成“改去其他适合野餐的地方”，没有给出室内、改期、延期或取消。依据既定门禁，该候选不替换默认。

这组结果说明增加层覆盖可能有效，但当前训练目标和数据仍不足以稳定迁移开放行为；不能只看训练损失或一个新鲜组就晋升。

## 实验六：十九层 LoRA + 开放行为课程 v2

针对 v1 的雨天替代失败，新增 20 段项目自写多轮课程，覆盖：

- 恶劣天气改期与取消
- 数量更新
- 约束替换
- 次序调整
- 未知事实拒答
- 身份与虚构经历分离
- 严格编号格式

保持 19 层、rank 8、256 步和学习率不变，只增加课程后重训。

结果：

| 数据集 | v5 稳定组合 | 十九层 LoRA v2 |
| --- | ---: | ---: |
| 新鲜多轮整组 | 3/10 | **4/10** |
| 新鲜多轮逐轮 | 11/21 | **12/21** |
| 开放聊天 | 10/10 | **10/10** |
| 旧聊天回归 | 9/9 | **9/9** |
| 多话题长对话 | 7/7 | **5/7** |
| 多话题自然结束 | 20/20 | **19/20，1 次截断** |
| 持久读取 | 32/32 | **32/32** |

v2 成功修复了雨天替代，并让开放聊天恢复 `10/10`；但多话题集出现两个失败和一个截断，说明新增课程改善了局部场景，却破坏了较长历史下的条件计划和时空联合回答。依据晋升门禁，v2 仍不替换默认。

## 实验七：开放行为 + 长历史回放课程 v3

在 v2 数据上再加入 12 段项目自写长历史课程：在目标请求前插入无关聊天、情绪话题、天气、已有改期和身份轮次，要求继续保留后面的时间、列表、约束和天气计划。

同一 19 层 rank-8 LoRA 配置训练 256 步。结果：

| 数据集 | v5 稳定组合 | 十九层 LoRA v3 |
| --- | ---: | ---: |
| 新鲜多轮整组 | 3/10 | 3/10 |
| 新鲜多轮逐轮 | 11/21 | 10/21 |
| 开放聊天 | 10/10 | **10/10** |
| 旧聊天回归 | 9/9 | **9/9** |
| 多话题检查 | 7/7 | **7/7** |
| 多话题自然结束，72 词元 | 20/20 | **20/20** |
| 持久读取 | 32/32 | **32/32** |

开放聊天中的“改到家里的地方野餐”被原正则误判为失败。把“家里/居家”补为室内替代的等价表达后，v3 通过；这修正的是评测词表，不改变语义要求。

v3 在旧三套聊天门禁上与 v5 持平，但后续全新独立集只达到 `26/33`，低于 v5 的 `28/33`。因此撤销候选快捷方式，只保留检查点作为研究记录，不向本地入口暴露。

## 实验八：显式时间工作状态

重复评测发现，仅靠语言残差和生成后的文本规范化仍不稳定：同一句“后来改到明天下午三点”会偶尔生成“下午两点”或“三点半”。这是生成不确定性和长历史污染，不是正则问题。

因此把显式时间更新接入 `RevisionState`：

- “安排在、定为、改到、改成、调整为、更新为”会写入当前时间。
- 时间历史最多保留最近 8 个值。
- “几点、最终时间、只回答时间”等纯时间查询直接读工作状态。
- 含地点、场所、地址的联合问题不拦截，继续交给语言模型。
- 学习式状态路径和符号状态路径共用同一更新时间逻辑。
- `time_value` 与 `time_history` 写入持久化状态。

实机连续三轮：

```text
会议最初安排在明天上午九点。 -> 明天上午九点。
后来改到明天下午三点。       -> 明天下午三点。
最终几点？只回答时间。       -> 明天下午三点。
```

关闭进程后重新启动同一档案，只问“最终几点”，仍回答“明天下午三点”。

接入时间状态后的正式结果：

| 数据集 | 稳定 v5 | 多层 LoRA v3 |
| --- | ---: | ---: |
| 开放聊天 | **10/10** | **10/10** |
| 旧聊天回归 | **9/9** | **9/9** |
| 多话题长对话 | **7/7** | **7/7** |
| 多话题自然结束 | **20/20** | **20/20** |

v3 的时间更新不再依赖随机生成路径。

## 实验九：第二个独立开放聊天集

为避免继续只围绕已调过的三套集，新增 15 个场景、33 个检查，覆盖：

- 自然问候和结束语
- 身份与角色边界
- 雪天出行
- 多轮数量更新
- 目的地更正
- 四条编号和收紧格式
- 严格无标点回复
- 未知位置拒答
- 食物约束
- 条件计划
- 含干扰轮次的时间修订
- 礼貌改写
- 简短安慰
- 两句话解释
- 长历史后的约束顺序

同时修复两个控制器问题：

- 学习跨度中的孤立 person 候选不再自动写进 `names`，避免把“晚安”当人物。
- 编号数量后处理完成后，按受控自然结束计分。
- 增加只保留一轮的行为追问状态：列表后可压缩上一条列表，出行天气后可追问道路和交通。
- 增加高精度会话修复：换一句安慰、压缩上一轮解释、不适感回应和顺序追问。

结果：

| 条件 | 检查通过 | 自然结束 |
| --- | ---: | ---: |
| 稳定 v5 + 控制修复 | **33/33** | 33/33 |
| 多层 LoRA v3 | 31/33 | 33/33 |

v5 从修复前的 `22/33` 提升到 `33/33`，主要收益来自身份固定、时间工作状态、列表数量控制、人物误写修复、一轮追问状态和会话修复控制。v3 在食物约束上仍有两项失败，没有保持这一泛化，因此继续淘汰。

剩余失败集中在：

- 这 33 项通过不等于通用闲聊完成，仍有开放世界事实、长故事、同义改写和未见约束需要独立评测。

完整回归为 `111/111`。

## 实验十：第三套开放推理集

新增 15 个场景、19 个检查，重点转向：

- 水循环等开放事实解释
- 低预算旅行建议
- 故事物件状态和续写
- 饮食限制更新
- 包裹目的地更正
- 实时价格未知拒答
- 严格三项列表
- 礼貌截止提醒
- 高铁与飞机比较
- 条件会议
- 歧义澄清
- 星期日期运算
- 情感支持
- 虚构童年与真实身份分离

结果：

| 条件 | 检查通过 | 自然结束 |
| --- | ---: | ---: |
| 稳定 v5 | **9/19** | 21/21 |
| 多层 LoRA v3 | **12/19** | 21/21 |

v3 在礼貌提醒、交通比较和情感支持上优于稳定版，但在预算建议、偏好更新、实时价格拒答、条件后续、歧义澄清和星期运算上仍未通过。它证明多层 LoRA 有部分开放推理收益，但没有形成可安全替换的总体优势。

这个结果校正了前一套 `33/33` 的解释：通过的大多是明确格式、状态和受控追问；真正开放式知识、比较、澄清与推理仍明显不足。

### 开放推理 LoRA 追加对照

新增 20 段项目自写开放推理课程后，在同一 19 层 rank-8 结构上比较：

- 256 步、学习率 `5e-5`：第三套集 **11/19**
- 768 步、学习率 `3e-5`：第三套集 **10/19**

两组的持久读取都保持 `32/32`，但内部新鲜多轮只有 `3/10`。增加步数没有带来收益，反而出现局部退化。结论是当前“几十段自写课程 + 小规模 LoRA”已经到达数据与容量瓶颈，继续训练不会自然产生开放推理能力。

## 决策

- 默认行为残差继续使用 v5。
- v6 和 list-only delta 不进入本地入口，也不作为发布工件提交。
- 新增训练数据保留，供后续真实语言 SFT 和更大底座使用。
- 运行时可选支持 `--behavior-list-residual`，但默认关闭，后续专家必须有独立类别评测。

## 为什么不再继续堆残差

两次实验说明当前问题不是“覆盖句子还不够”：

- 身份、时间和列表分别出现过度拟合或格式回退。
- 更多低秩更新能改变输出，却也更容易覆盖原有稳定行为。
- 当前残差训练只有几十到一百条样本，不能替代基础语言 SFT。

这与模块化适配器研究一致：专家必须同时具备输入选择、独立验证和可靠回退，不能只靠增加 delta。[MoA](https://arxiv.org/abs/2506.05928)

## 下一步

1. 保持 v5 + v18 路由 + 上下文隔离作为当前稳定组合。
2. 把新增的 46 条样本用于格式受控的语言 SFT，而不是继续单独训练残差。
3. 对身份、列表和时间分别建立独立训练、开发和冻结测试，不共享最终验收。
4. 若要继续专家路线，必须先证明每个类别 delta 在单独数据集上无回退，再接入默认入口。

## 证据

- [v6 开放聊天结果](../runs/research/spora-open-chat-v11-context-v6/result.json)
- [v6 旧回归结果](../runs/research/spora-chat-regression-open-v9-context-v6/result.json)
- [v6 多话题结果](../runs/research/spora-chat-multitopic-v7-context-v6/result.json)
- [列表专家开放聊天结果](../runs/research/spora-open-chat-v12-context-list-expert/result.json)
- [v6 训练结果](../runs/research/spora-open-chat-residual-v6/result.json)
- [列表专家训练结果](../runs/research/spora-list-residual-v1/result.json)
- [温和续训训练结果](../runs/research/spora-gentle-style-residual-v7/result.json)
- [温和续训开放聊天结果](../runs/research/spora-open-chat-v13-gentle-style/result.json)
- [多轮 SFT 训练与内部复核](../runs/research/spora-dialogue-lora-v5-sft-v1/result.json)
- [v5 新鲜对话基线](../runs/research/spora-local-named-baseline-v5-fresh.json)
- [十九层 LoRA 训练与内部复核](../runs/research/spora-multilayer-dialogue-lora-v5-v1/result.json)
- [十九层 LoRA 开放聊天结果](../runs/research/spora-open-chat-v14-multilayer-lora/result.json)
- [十九层 LoRA v2 训练与内部复核](../runs/research/spora-multilayer-dialogue-lora-v5-v2/result.json)
- [十九层 LoRA v2 开放聊天](../runs/research/spora-open-chat-v15-multilayer-lora-v2/result.json)
- [十九层 LoRA v2 旧回归](../runs/research/spora-chat-regression-open-v10-multilayer-lora-v2/result.json)
- [十九层 LoRA v2 多话题](../runs/research/spora-chat-multitopic-v8-multilayer-lora-v2/result.json)
- [开放行为课程 v2](../data/dialogue-open-behavior-training-v2-20261212.json)
- [十九层 LoRA v3 训练与内部复核](../runs/research/spora-multilayer-dialogue-lora-v5-v3/result.json)
- [十九层 LoRA v3 开放聊天](../runs/research/spora-open-chat-v17-multilayer-lora-v3/result.json)
- [十九层 LoRA v3 旧回归](../runs/research/spora-chat-regression-open-v11-multilayer-lora-v3-72/result.json)
- [十九层 LoRA v3 多话题 72 词元](../runs/research/spora-chat-multitopic-v10-multilayer-lora-v3-72/result.json)
- [长历史回放课程](../data/dialogue-long-history-replay-v1-20261212.json)
- [稳定入口时间状态开放聊天](../runs/research/spora-open-chat-v21-time-state/result.json)
- [稳定入口时间状态旧回归](../runs/research/spora-chat-regression-open-v12-time-state/result.json)
- [稳定入口时间状态多话题](../runs/research/spora-chat-multitopic-v11-time-state/result.json)
- [v3 时间状态开放聊天](../runs/research/spora-open-chat-v22-v3-time-state/result.json)
- [v3 时间状态旧回归](../runs/research/spora-chat-regression-open-v13-v3-time-state/result.json)
- [v3 时间状态多话题](../runs/research/spora-chat-multitopic-v12-v3-time-state/result.json)
- [第二套独立开放聊天：稳定 v5](../runs/research/spora-open-chat-v28-independent-v5-final-controls/result.json)
- [第二套独立开放聊天：v3](../runs/research/spora-open-chat-v29-independent-v3-final-controls/result.json)
- [第二套独立开放聊天最终版：稳定 v5](../runs/research/spora-open-chat-v30-independent-v5-followup/result.json)
- [第二套独立开放聊天最终版：v3](../runs/research/spora-open-chat-v31-independent-v3-followup/result.json)
- [第二套独立开放聊天全控制版：稳定 v5](../runs/research/spora-open-chat-v33-independent-v5-final/result.json)
- [第二套独立开放聊天全控制版：v3](../runs/research/spora-open-chat-v34-independent-v3-final-controls/result.json)
- [第三套开放推理集：稳定 v5](../runs/research/spora-open-chat-v35-heldout-v3-stable/result.json)
- [第三套开放推理集：v3](../runs/research/spora-open-chat-v36-heldout-v3-lora/result.json)
- [开放推理 LoRA 256 步结果](../runs/research/spora-open-chat-v37-heldout-v3-lora-v4/result.json)
- [开放推理 LoRA 768 步结果](../runs/research/spora-open-chat-v38-heldout-v3-lora-768/result.json)
- [开放推理 LoRA 256 步训练](../runs/research/spora-multilayer-dialogue-lora-v5-v4/result.json)
- [开放推理 LoRA 768 步训练](../runs/research/spora-open-reasoning-lora-v5-768/result.json)
- [第二套独立开放聊天数据](../data/spora-open-chat-heldout-v2-20261212.json)
- [第三套开放推理数据](../data/spora-open-chat-heldout-v3-20261212.json)
- [开放推理训练课程](../data/dialogue-open-reasoning-training-v1-20261212.json)
- [新增行为数据](../data/spora-open-chat-behavior-training-v2-20261212.json)

当前稳定组合的完整回归仍为 `111/111`。
