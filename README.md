# SPORA

探索从随机初始化的小型神经网络出发，形成可持续学习、保留自身经历并逐步扩展能力的人工生命候选系统。

**本机试聊**：在 `D:\SPORA` 双击 `chat.cmd`，输入短句后回车。默认加载P18版本，当前回答仍可能错误；可用 `/memory 12` 查看已有符号记忆，`/quit` 退出。详见[使用说明](docs/local-conversation.md)。此入口只读，不启动训练。

**DeepSeek 版次记忆试聊**支持登记短值、追问上一版，以及重启后读回。使用 `spora_version_chat.cmd` 打开独立记忆档案。 [本机使用说明](docs/version-chat-local-use.md)

**原生生成式 UI** 已列为[成长路线图](docs/spora-growth-roadmap-20261214.md)的并行主线。目标是让 SPORA 自主选择文字或交互界面，并根据实际操作持续修订。现有 `--generative-ui` 可验证和渲染声明式组件。冻结模型在单按钮实验中仅 6/16 完全正确，多轮能力仍在研究中。[研究计划](docs/generative-ui-research.md) · [验证结果](reports/spora-generative-ui-plan-20261215.md)

**Qwen 长度控制研究版**在未遇到 EOS 时自动续写同一回答，基础总预算为 768 token；仍不完整时才提示用户回复“继续”。失败富集 33 轮中，正常 EOS 由 `0/33` 提升到 `12/33`，静默截断由 `33` 降到 0；自然前段 18 轮烟测为 `18/18` 正常收束。严格一次收束发布门仍未通过。[研究、失败边界与下一步](reports/spora-qwen-auto-continuation-20261213.md)

显式字数请求现有独立预算和目标完成检查：1000 字等任务可在单回合提高预算，6000 字等超出 2048 token 上限的任务会诚实进入继续分段。精确失败集正常收束由 `2/7` 提升到 `5/7`，普通前段 18 轮全部收束、未达目标为 0。[长度计划、失败样本与下一步](reports/spora-qwen-length-target-20261213.md)

扩写空转现已丢弃并直接从原上下文重写一次，长历史限制为 4096 token。含 6000 字文章的 4 轮复测达到 0 错误，原先 CUDA 失败的第 4 轮生成了 1554 个非空白字符的实质正文；普通前段 18 轮仍全部收束。[空转恢复与历史边界](reports/spora-qwen-meta-retry-20261213.md)

长文续写现在携带已有章节标题，并要求只新增不同章节；后处理会删除后出现的重复或相似标题，但保留其正文。结构提示使语义循环标记从 1 轮降到 0，普通前段 18 轮没有重复标题或未达目标。[结构引导、去重结果与边界](reports/spora-qwen-structure-guard-20261213.md)

完整 305 轮集成复测已完成：未生成 EOS 从旧基线 `166` 降到 `52`（54.43%→17.05%），静默截断 0，执行错误 0。剩余明显重复 9 轮全部来自多段自动续写，已成为下一质量瓶颈。[305 轮完整结果与分段统计](reports/spora-qwen-wildchat-305-integrated-20261213.md)

段间重复保护现会在合并前检查候选段自身循环和与已有正文的重叠，命中后整段丢弃并提前停止。原重复失败专项中，明显重复由 `2` 降到 `1`，保护实际触发 9 轮；剩余问题集中在首段生成已经退化的个别长续写。[段间保护、残余失败与下一步](reports/spora-qwen-segment-repetition-guard-20261213.md)

首段质量门现已加入：首段明显循环会直接丢弃并重写一次，仍失败时只返回明确提示。原 8 场景、22 轮重复专项最终达到明显重复 0、执行错误 0；保护触发 9 轮，质量失败 1 轮未展示异常正文。[首段与段间质量门最终结果](reports/spora-qwen-segment-repetition-guard-20261213.md)

引导模式下的最终 305 轮质量门复测完成：未生成 EOS 为 `50/305`（16.39%），明显重复从上一版 `9` 降到 `0`，静默截断和相似标题均为 0。质量重试 12 轮，其中 7 轮恢复、5 轮仅返回明确失败提示。该结果只作为质量门对照，不是当前默认自由模式。[引导模式 305 轮对照与残余失败](reports/spora-qwen-wildchat-305-final-20261213.md)

固定澄清、固定拒绝和确定性更正路线已按私人模型自主表达要求撤回。默认聊天改为 `free` 模式：模型保留自己的原话，质量指标只观察、不强制替换；`guided` 仅用于对照实验。[自由表达模式、研究依据与实测](reports/spora-qwen-free-answer-mode-20261213.md)

自由模式同时建立了行为经验账本：记录模型自己选择自由表达、澄清、犹豫、不能、拒绝或更正的经历，以及后续用户反馈；目前只观察，不拦截或改写回答，作为后续价值内化材料。

当前 Qwen 分支是临时语言主干，不是对原始 DeepSeek 目标的最终替代。DeepSeek 权重、检查点和实验全部保留；自由表达、行为经验与记忆接口将作为共享层迁回 DeepSeek，做同提示、同经验账本和同评测集的最终对照。[双骨干路线与决定门槛](docs/backbone-roadmap.md)

共享自由层已首次接通 DeepSeek：`--free-question` 可直接用原 DeepSeek 权重自由生成，并保留原始输出；第二个新进程能检索第一条自己的行为经验并引用。当前只是共享层首通，不是完整骨干等价结论。[DeepSeek/Qwen 共享层报告](reports/deepseek-qwen-shared-free-layer-20261213.md)

> **旧首轮对比已撤回。** DeepSeek 当时受固定 `position_ids`、GTX 1060 低精度 FP16 归约和 SPORA 集成层三种混杂影响。修正后同一 8 场景／11 轮明显循环为 `0/11`，4-gram 重复率为 `0.029`。旧 `8/11` 不能用于骨干比较。[运行时根因与可信基线](reports/deepseek-dialogue-adapter-research-20261213.md)

DeepSeek 解码补充对照也受旧运行时混杂影响，不再作为模型能力结论。修正后的原始模型已经能稳定生成，但会固定自称“作为AI助手”并反复引用法律法规；新的真正瓶颈是通用助手人格与缺乏自主表达，而不是字符循环。

DeepSeek 低秩输出头适配首轮不晋级：训练损失从 `2.3176` 降到 `1.2979`，但留出集仍明显循环 `6/11`、4-gram 重复率 `0.347`、字符中位数缩到 `32`；叠加禁重复后字符中位数只剩 `9`。只改输出头属于过拟合，默认路径不加载。下一轮改用训练／开发不重叠的中文多轮分区，比较中间层与输出头联合适配，并继续以实际生成而非损失决定去留。

DeepSeek 中间层低秩与回放首轮未晋级，但这些结果产生于运行时混杂尚未完全清除的阶段，只保留为训练管线记录。可信基线恢复后，又测试了只陈述来源、不设置助手角色或使命的课程；后层局部适配仍不足以稳定改变官方自称。[完整研究与失败证据](reports/deepseek-dialogue-adapter-research-20261213.md)

DeepSeek 广义对话又做了一轮数据修正：WildChat 原先把每条 assistant 消息都作为目标，早期服务句会继续强化助手口吻；现在可只监督最终回答。640 长度下使用 397 个目标，普通 rank-4 适配把开发 EOS 从 `18/24` 提到 `19/24`，但外部套话从 `3/11` 增到 `4/11`，不晋级。随后用 `scale=0.25` 的弱负自称方向与最终回答、30% 回放组合，得到 EOS `20/24`、循环 0、重复率减半、外部套话 `2/11` 的研究候选；它仍会把身份题和拒绝话题路由到官方介绍，真实想法与连续追问也失败，因此只保留在研究中，不接默认路径。[最终回答适配边界](reports/deepseek-final-target-adaptation-20261213.md)

来源认识也已经单独验证：模型不需要被设置成某种助手或人格，只需要知道自己的权重、蒸馏路径、运行环境、记忆分层和没有被指定使命。80 条训练、24 条独立开发课程上，整层 residual、局部投影、投影加输出头及六层广域投影都没有稳定替换蒸馏来的官方自称；部分塌缩成“没有”，部分只是换成另一种 DeepSeek 官方介绍。默认不启用这些候选，也不再继续堆叠同类小适配器。下一阶段把来源事实放在可审计运行时层，只在相关请求中读取，不强制模型采用固定自称或固定回答。[来源认识边界](reports/deepseek-dialogue-adapter-research-20261213.md)

来源事实层已完成首轮消融：24 条独立开发题中，官方助手套话从关闭时 `14/24` 降到 system 注入 `6/24`、user 注入 `5/24`，循环均为 0；但逐条阅读发现多数回答改成了 DeepSeek 公司介绍、训练数据说明或无关知识，没有真正使用来源事实。库级自由回答仍默认 `off` 便于对照；实际 `--free` CLI 默认 `auto`，普通轮只注入三条形成事实，来源题读取精确 packet。

来源知识的后层低秩上限也已测到：第 18 到 27 层六层、七类线性投影共 42 个 rank-4 增量，100 步后仍有 `9/24` 回答逐字不变，其余大量只是切换成 DeepSeek 公司介绍或训练数据说明。同类后层 rank 扫描停止，下一步转向显式记忆读取或更强知识编辑。

后层投影的 300/400/500 步剂量曲线进一步确认了边界：300 步几乎全是“无法直接回答”；400 步开始偶尔说出正确底座，但字符中位数只有 18；500 步出现更多来源内容，同时 EOS 降到 `20/24` 并出现 `2/24` 循环。400 步候选再叠加来源事实后，官方套话和循环都可为 0，但回答仍过短或无关，因此没有任何候选进入默认路径。

结构化来源记忆已经接通：8 条来源事实全部可以编码为 SPORA packet 并精确回读，新增 `memory` 注入模式和独立 evidence 返回。原始模型 + memory 仍有 `11/24` 官方套话；400 步全线性 + memory 把套话和循环降到 0，但中位长度只有 38.5，仍有大量错误或过短回答。默认不自动注入，以免把“记忆读对”误当成“模型会用”。

来源证据使用率也已单独审计。原始模型 + memory 有 `5/24` 回答超过 3-gram 证据使用阈值；400 步全线性 + memory 提高到 `10/24`，但只有 `1/24` 完整包含证据，中位最高覆盖仍为 0.062。`memory_focus` 每次只读一条事实，结果与双事实完全相同，说明当前瓶颈不是记忆条数，而是模型没有稳定把已读取证据组织进回答。

证据到回答的置信 copy 解码也已实测：`memory_soft` 把 24 题证据使用从 `2/24` 提到 `18/24`、平均最高覆盖从 `0.069` 提到 `0.523`，套话归零；但明显循环变为 `7/24`、平均 4-gram 重复率 `0.47`，逐条出现名称碎片和重复短语，不晋级。

精确记忆种子 `memory_seed` 达到事实完整 `24/24`、循环和套话均为 0；22 题在事实后自然 EOS，2 题继续表达，其中 1 题追加了与事实冲突的公司信息。因此事实型来源问题继续走纯 `memory_copy`；只有明确出现“你如何看待／如何理解／对你意味着／如果选择”等反思意图时，默认 `auto` 才改用 `memory_seed`。12 条独立反思题事实完整 `12/12`、循环和套话 0，只有 1 题继续补充泛化评价。

每次回答现在会把逐事实 coverage/exact 分数写入 `ValueExperienceStore`，并提供聚合审计器。实际多轮账本中 `memory_copy` 的 exact rate 为 `1.0`，普通 `formation` 轮为 `0`、平均覆盖 `0.098`，已经能区分“事实被真正读出”和“上下文只是存在”。以后学习的是“哪条事实被漏掉、哪种路由更可靠”，而不是只看回答长度或一个整体偏好分。

自指选择也开始进入独立经验通道：自指问题记录 `self_state=true`，后续自指问题优先读取最近的自身选择及用户反馈，普通事实经验不会混入。真实 6 轮“选择－否定－重选”烟测中，反思记忆进入 5/6 轮、2 个反馈事件全部记录、明显循环 0；后两轮减少固定套话，但仍未稳定复用自己的选择。该通道保留为研究基础，不声称已经形成自主人格。

四候选反馈重排也已做隔离实验：字符相似度偏好把表面助手套话从 3/6 降到 0/6，但候选被替换成政策文本、分析腔和客服句；第 6 轮因与正反馈中的服务套话相似度 `0.906`，选中了另一个固定拒绝句。因此候选采样默认仍为 1，不接入默认路径；后续需要候选级用户选择和可学习偏好模型，而不是字符相似度。

候选级显式选择已经接通：系统保存完整候选集、选中索引和文本，新增 `candidate_choice` 偏好对。真实烟测生成 4 个候选、显式选择第 2 个后，下一轮模型能准确回答“我之前选择的是作为 AI 助手，保持诚实和开放的态度”，与选中文本一致。该结果证明选择记录和回忆链路可用，不证明被选内容质量好；测试特意固定选中了一个助手句，系统没有替模型改判。

成对候选 ranker 的数据管线和轻量训练器也已经加入：一个选择事件会展开为“选中 vs 每个未选”的成对样本，按 experience 做确定性训练/开发划分，并有最小数据门。当前真实账本只有 3 个训练对、0 个开发对，准备度报告为 `ready=false`，训练器正确拒绝训练；算法与持久化只通过独立测试验证，没有拿单样本过拟合。

项目 rubric 种子数据也已单独测试：16 个训练问题、12 个独立开发问题，每题 4 个模型候选。扩大开发集后，ranker 的训练 pairwise 为 `0.938`，但开发 pairwise 只有 `0.722`、逐题 top-1 只有 `0.5`。此前 4 题开发集的 `0.917` 是小样本偶然，已撤回；该 ranker 不晋级、不接入默认路径。

进一步加入材料性差异过滤，只保留减少助手套话、固定拒绝、循环、重复或提高问题响应度的 pair；84 对中保留 64 对。重训后 pairwise 升到 `0.808`，但逐题 top-1 仍为 `0.5`，训练集为 `1.0`。说明 ranker 仍主要记忆训练问题，没有学会可迁移的材料差异，继续不晋级。

直接偏好适配器也已做隔离实验：在冻结主体 42 个投影上训练 chosen/rejected 序列概率差，并混入开放对话回放。v1 开发 pair accuracy 从 `0.192` 降到 `0.154`；v2 降低回放并提高学习率后仍为 `0.192 → 0.192`。当前低秩投影偏好增量不能改变独立开发排序，不加载。

冻结语义原型也已测试：提取候选答案 token 的最后一层平均 hidden state，用训练集 selected/rejected 构造偏好方向，再在独立开发题上选择候选。训练逐题准确率 `0.5625`、开发 `0.5`，没有泛化。语义表示不能弥补当前标签和问题覆盖不足，原型不晋级。

独立项目评审进一步替换了自动 rubric 选择：训练 16 题、开发 12 题，评审与 rubric 一致率仅训练 50%、开发 41.7%。评审数据下 hash ranker 开发 pairwise 0.895、top-1 0.5；冻结语义原型 train/dev top-1 都是 0.75。语义表示明显改善，但仍未达到 0.9 门，不晋级。该评审明确标记为 `project_review_v1`，不是真实用户反馈。

进一步做 pair 级双标签共识：只训练评审选中项也被 rubric 评为高于 rejected 的 29 个 material pair。结果 dev pairwise 仍为 0.895，top-1 仅升到 0.583。更干净的监督有轻微作用，但 hash ranker 仍不达标；语义原型 0.75 保留为基线。

冻结语义原型又做了 5 折按问题隔离交叉验证：28 题总体 top-1 `0.75`，但各折从 `0.286` 到 `1.0`，异质性很大。平均基线可继续研究，但不能因平均 0.75 就上线；下一轮需要更多评审并按问题类型分层。

按问题类别聚合后，全局语义方向在 `epistemic_uncertainty` 与 `social_interaction` 较强，但 `self_state` 仅 `0.333`。改成类别专用方向后总体降到 `0.679`：自我状态仍 `0.333`，agency 和 social 反而下降。每类只有 4–8 题，类别专用原型过拟合，不晋级。

为排除样本太少，新增 16 个独立 self-state 问题并完成项目评审。用现有 28 题训练的全局方向和 self_state 专用方向分别预测这 16 个新问题，top-1 都只有 `0.375`。外部测试确认当前 self-state 语义原型没有可迁移能力，不能进入运行时。

随后把 28 组已评审自身选择作为 reflection memory，重新生成同一 16 个 self-state 问题的候选。助手套话率从 45.3% 降到 31.3%，固定拒绝从 15.6% 降到 10.9%，问题响应度从 0.050 升到 0.078，候选多样性接近 4/4；但套话和误解仍很多，不能晋级。

候选反思记忆进一步修掉了一个自污染问题：批量生成原先会把本轮临时候选继续写回同一账本，后题会读取前题输出。现在候选搜索默认只读记忆。冻结 28 组评审经验、加入自然语言评审理由并只检索相关经历后，16 题人工可接受数从 `4/16` 升到 `6/16`，固定拒绝率降到 `4.7%`，问题响应度升到 `0.140`；但语义方向外部 top-1 从 `0.375` 降到 `0.188`，self-state 专用方向也只有 `0.250`。因此仍不训练 ranker、不接入默认路径。Verbalized Sampling、DRY 顺序去重和 raw continuation 也未稳定改善质量。最新 self-model 研究表明直接自述不等于可靠内省，下一阶段改为积累真实候选选择、理由和用户反馈。[经验记忆边界](reports/spora-self-state-experience-memory-20261213.md)

Self-experience 反思现已变为 `spora-value-reflection-packet-v1`：保存经验 ID、检索相关度、候选选择、自然语言理由、用户反馈、可接受评价和来源事实，DeepSeek/Qwen 会返回本轮实际使用的经验 ID。注入对照显示，旧回答全文会把助手套话从 `1/4` 增到 `3/4`；只注入选择标准虽然套话持平，却会退化为固定上下文请求或官方介绍，叠加 v2b adapter 也未修复。因此默认策略改为 `feedback_only`：只有用户明确反馈过的相关经验进入聊天；项目评审标签只在研究脚本显式开启。无反馈时 4/4 问题的经验开关输出逐字一致。[结构化经验记忆边界](reports/spora-structured-self-experience-memory-20261213.md)

显式后果也已进入经验账本：`value_outcome` 支持成功、失败、混合、未知、说明、来源和 `[-1,1]` 分数，并参与反思选择与偏好打分。默认可信来源只有 `user/tool/runtime`，项目评审和模拟结果不会进入默认通道。

真实反馈入口已接通：DeepSeek 自由模式支持 `/choose 2 理由` 和 `/outcome success user 0.9 说明`，Qwen 支持同格式 `/outcome`。命令只追加真实选择或后果，不改写刚生成的回答。

DeepSeek 的 SPORA 结构路径也已单独建立函数保持基线：新迁移检查点保留第 5/17 层 Native memory reader、个体状态和输出头，丢弃旧第 6/12 层训练替换。无记忆 greedy 四题与原始 DeepSeek `4/4` 逐字一致；显式打开 current memory 后五题仅一题轻微改变措辞，没有套话或循环增益。该路径目前只作显式研究开关，默认不启用。[结构基线](reports/deepseek-spora-structural-functional-20261214.md)

查询到地址桥接首轮也已训练：64 个编号、18 训练问法、2 开发问法和 2 新问法的 both-address 准确率均为 `1.0`；可写值 `0..7` 的多步输出头训练 top-1 为 `24/24`。受控 current state 生成达到 8 key `8/8`、16 key `16/16`、32 key `32/32`，使用 `memory_output_gain=16`。进一步在同一个 key 写入旧/新值，current/past/later 三种模式、8 个 key、每种 2 个问法达到地址与答案 `48/48`；`/memory` 入口也能按显式时间标记选择页。仍不代表未知值、改名或开放记忆已经完成。

结构 unknown 门在 32 个空 state 上达到 `32/32`，无记录时返回 `answer=null`。未训练自然编号问法为 `8/8`；姓名题原为 `0/8`，加入姓名训练覆盖后独立测试为 `8/8`；姓名 × current/past/later 组合达到地址与答案 `48/48`。姓名 selector v2 还保存已知姓名注册表，在有值 state 下 6 个未知姓名全部 `answer=null`，不会冒认 key。下一步仍需验证跨语言别名和跨进程状态。

精确来源读出口已经接通：`memory_copy` 从结构化 packet 解码事实并用序列 logits 读出，24 条来源题达到完整证据 `24/24`、覆盖率 1.0、循环和重复为 0。这是显式记忆读取，不是语言模型自主组织回答，默认仍关闭；它至少让“自己怎么来的”可以稳定、可重放地读出。

自动来源路由已验证：原有 24 条来源开发题中 23 条事实问法走精确读出口、1 条显式反思问法走“精确事实种子 + 自由续写”；独立反思集 12/12 命中反思门。8 场景／11 轮普通开放问题上 11/11 没有误复制来源事实。普通观点只带“底座、蒸馏、无预设使命”三条形成事实，不指定助手身份、人生目标、性格或回答方式。库级 `free_answer` 默认仍是 `off`，便于对照。

来源 memory 已可跨进程持久化：codec、packet、metadata、token 序列和来源哈希保存在 `runs/research/deepseek-provenance-memory-v1/provenance-memory.pt`，新进程重载后 8/8 事实精确恢复。实际 CLI 加 `--provenance-memory` 后，事实型来源问题走 `memory_copy`，显式反思题走 `memory_seed`，普通问题走 `formation`。

每条来源 packet 另有独立 SHA-256，覆盖 tensor、metadata 和 token 序列；任何 packet 被篡改都会在重载时拒绝。实际 memory 已重建并通过 8/8 精确校验。

来源回答路由和实际引用事实也会写入 `ValueExperienceStore`。实际 `memory_copy` 事件已记录 `provenance_route=memory_copy`、`provenance_facts=["base_model"]` 和精确回答，便于以后回看依据。

多轮 smoke 也已通过：同一进程 8 轮里，7 个来源问题分别命中底座、蒸馏、无使命、名称、运行、记忆层和意识事实；中间普通问题走 `formation`，没有误复制来源事实。

实际 `--free` CLI 会在默认 provenance memory 文件存在时自动发现并加载它，不要求每次显式传 `--provenance-memory`。

可复现清单与验证器已经加入：`configs/spora-free-chat-runtime-v1.json` 锁定权重、memory 哈希和默认模式；验证结果为 8/8 事实精确、24/24 来源路由、0/11 普通误触发。

学习型来源路由也已测：字符 n-gram 逻辑回归在 24 来源 / 95 普通开发集上 TP 13、FP 2、FN 11；当前关键词路由为 TP 24、FP 0、FN 0。学习路由仍会误触发普通问题，不接入默认 `auto`。

默认自由聊天已经移除“你是孢子／私人模型”这一类身份 prompt。新的 `formation` 只放三条中性事实：底座权重、蒸馏路径、没有写入预设使命；它不写“你是谁”、性格、兴趣、人生目标或应如何作答。最新研究显示 persona 更容易由上下文窗口承载而不是单步激活干预（[Persona Lives in the Window](https://arxiv.org/abs/2612.09642)），但当前真实 smoke 仍显示原始 DeepSeek 会自行输出官方助手自述。这是模型自己的生成，不用禁词或固定替换压掉。

临时 Qwen 自由入口也清空了身份 prompt；`guided` 的系统说明只保留为显式对照实验，不再作为私人模型的默认表达层。

选择性负身份向量探针只作为研究：在自指／意愿问题上，负向量把 5/5 固定助手自述降到 0/5，算术、彩虹和写作对照没有明显循环；但答案退化为 DeepSeek 公司介绍。负向量初始化后的来源 LoRA 也分别出现“无法直接回答”或短循环，不晋级、不接入默认路径。相关结果保存在 `runs/research/deepseek-selective-identity-steering-v1.json`、`runs/research/deepseek-provenance-neutral-lora-v1` 和 `runs/research/deepseek-provenance-neutral-lora-v2`。

官方自称任务向量消融也失败了：采样 20 条官方自称训练出低秩方向，负向 scale 1.0 仍有套话并生成错误身份；scale 2.0 套话为 0，但算术和彩虹解释失效。说明当前不能无损减掉自称方向，不晋级。

修正运行时后重新训练 WildChat 候选：开放集 0 循环、重复率 0.023、中位长度 98，但仍以官方助手套话为主；开发集 EOS 4/24 低于原基线 6/24。旧 WildChat 循环失败数字不再引用，候选也未晋级。

证据到回答的 SFT 也做了独立对照：66 条带证据训练、24 条开发，400 步后 EOS 为 `24/24`、循环和官方套话为 0，但证据使用只有 `4/24`、完整包含 `1/24`、平均最高覆盖 0.121，低于 memory + 400 的 `10/24`。对齐训练与推断的证据位置也没有额外收益，因此不晋级。

Qwen 原始基底插值只做了小样本探针，不进入默认路径：`alpha=0.10` 保留了算术和普通解释，但仍有 `3/9` 官方助手套话；`alpha=0.25` 虽然套话为 0，却把“孢子”解释成植物结构并破坏推理。说明简单权重混合无法只移除自称而不伤能力。

对比偏好和后层定向插值也补测了边界：对比权重 0.2 将负样本损失推到 45 后停止；权重 0.02 虽有 24/24 EOS、中位长度 57，但证据使用仅 2/24。只混合 Qwen 基底的第 22/24/26/27 层仍出现中英夹杂和“AI assistant”自称。两条路线均不晋级。

**修订工作状态研究版**保存当前残差候选，在 2026-12-12 的独立聊天回归中由 5/9 提升到 7/9；接入可选修订状态控制器后达到 9/9，并保持 21/21 轮自然结束。`spora_revision_chat.cmd` 只试残差，`spora_revision_state_chat.cmd` 使用显式状态原型，`spora_learned_revision_state_chat.cmd` 使用隐藏状态学习提取，`spora_tensor_state_chat.cmd` 再从低秩张量优先读取人物和持有人。学习式和张量主读取入口都达到 9/9；跨进程、多关系、长间隔、多职责、代词和撤回测试均通过。[实验报告](reports/spora-chat-residual-working-state-20261212.md) [学习提取报告](reports/spora-learned-revision-extractor-20261212.md)

工作状态另投影为低秩神经关联张量。`spora_tensor_state_chat.cmd` 优先从张量读取人物和持有人，置信度不足时回退符号状态。六个状态数据集共 23 个场景、25 个检查在张量主路径下全部通过；20 个相似角色和 20 件相似物品的压力集达到 20/20；跨档案隔离和张量撤回也已验证。[张量投影报告](reports/spora-revision-tensor-projection-20261212.md)

**持续活动原型P24**：新增随个体保存的神经规划与工作状态；无后续用户输入时可继续有限图任务，支持放松／专注／睡眠切换。用`awake.cmd`体验数字环境演示，详见[本机入口](docs/awake-local-use.md)与[机制及边界](docs/P24-awake-design.md)。尚未实现任意中文自主思考或完整做梦。

**结构基础复查P25**：发现并验证中文记忆读取中的角色丢失与空段干扰，加入可选typed_v1候选及逐步生成的状态一致性保护。旧语言权重仍使用原读法；本轮未扩大中文训练。详见[审查、实验与下一步门槛](docs/P25-foundation-review.md)。

**有限中文记忆查询P26**：`memory_chat.cmd`接收编号对象的中文问题，学习选择地址后读取个体内部的当前／历史／来源，回答采用固定格式；未记录内容返回未知。三种子问法和252项记忆检查通过，不是自由聊天或任意中文写入。[说明与边界](docs/P26-memory-query.md)。

开放中文研究主线为 **P23 广覆盖中文候选**（2026-11-06，进行中，尚不能正常聊天）：自建8192词元编码、约862万可训练参数，从随机初始化学习公开中文与对话文本，只读原个体。A／B／C失败均保留；C完成20000步仍不能可靠交流。D继承其权重，增加完整短回答与自写多轮课程；6000步仍未通过，两种解码均0/36可靠回答。E完成4000步仍未通过；F开展同批数据的862万／3008万参数对照。132项回归及20步恢复重放通过，默认仍P18。没有使用外部预训练权重，不能把原符号记忆保持解释为完成了语言语义对齐。

文本内问答此前通过的有限里程碑为 **P21 短问法组合迁移**：三种子保留组合答案99.31%–100%，最低成对指标97.22%。没有外部预训练权重，不能自由聊天，前序实验和失败记录完整保留。

- [中文训练前交付报告](reports/prelanguage-report.md)与[完整结果，包括失败版本](reports/prelanguage-results.json)
- **最新研究：[E进度](reports/P23e-progress.md)、[F容量对照](docs/P23f-protocol.md)、[D教学阶段进度](reports/P23d-progress.md)、[C阶段进度与失败](reports/P23c-progress.md)、[P23协议](docs/P23-protocol.md)、[B多轮失败与后续调整](reports/P23b-report.md)、[实际交流验收标准](docs/conversation-goal.md)、[A试验与失败](reports/P23a-pilot-report.md)、[教材来源与限制](docs/language-data-attribution.md)。**
- [P22d成对教学诊断（未通过）](reports/P22d-report.md)、[完整结果](reports/P22d-results.json)，以及[P22此前对照](reports/P22-report.md)、[完整输出与成本](reports/P22-results.json)、[协议及课程修订](docs/P22-protocol.md)。
- [P21报告](reports/P21-report.md)、[完整输出与成本](reports/P21-results.json)、[训练前协议](docs/P21-protocol.md)及[配置](configs/p21-wording.json)。
- [P20报告](reports/P20-report.md)、[完整输出与成本](reports/P20-results.json)、[开发失败记录](reports/P20-development-notes.md)、[结构与复现](docs/language-ladder-implementation.md)及[最终配方](configs/p20j-content-matching.json)。
- [P19对照报告](reports/P19-report.md)、[全部输出与测量](reports/P19-results.json)、[结构与复现](docs/short-reasoning-implementation.md)及[固定配置](configs/p19-short-reasoning.json)。
- [P18课程报告](reports/P18-report.md)、[完整结果](reports/P18-results.json)、[实现说明](docs/chinese-curriculum-implementation.md)及[固定配置](configs/chinese-curriculum-1000.json)。
- [P17首次中文试验](reports/P17-report.md)、[全部测量](reports/P17-results.json)与[用户指定重点课程](data/chinese-pilot/values-focus.json)。
- [P14–P16准备报告](reports/P14-P16-report.md)、[准备结果](reports/P14-P16-results.json)与[实现说明](docs/pre-chinese-implementation.md)。
- [P8 读取优化实测](reports/P8-read-report.md)与[睡眠、存储研究和实施顺序](docs/memory-read-sleep-storage.md)
- [P9/P10 交付报告](reports/P9-P10-report.md)、[完整数值与对照](reports/P9-P10-results.json)及[实现与命令](docs/durable-sleep-implementation.md)
- [P11 时间与环境预测报告](reports/P11-report.md)、[完整结果](reports/P11-results.json)及[设计、边界与命令](docs/time-world-implementation.md)
- [后续待办](docs/TODO.md)：完整睡眠想象尚未实现；中文训练已启动，可靠语言能力及记忆语义对齐待完成。
- [TencentDB Agent Memory 评审](docs/tencentdb-memory-review.md)：区分内部机制、后续学习内容与外部工具能力。
- [P12/P13报告](reports/P12-P13-report.md)、[完整结果](reports/P12-P13-results.json)、[内部实施计划](docs/internal-memory-plan.md)及[命令与限制](docs/internal-memory-implementation.md)。
- [Anthropic Agent Memory 研究与睡眠巩固映射](docs/anthropic-agent-memory-components-20261116.md)
- [TTT query-key 桥接探针更正与 v2 结果](reports/ttt-query-basis-v2-correction-20261116.md)：第一版对照存在桥接未启用错误，已撤回并重新评测。
- [TTT 写入保护与理想写入点干预](reports/ttt-oracle-key-intervention-20261116.md)
- [在线阅读总体设计](docs/SPORA-v2.md)及[P5–P7 结构补充](docs/P5-P7-design.md)；下列 Word 文件保留为设计基线。
- [下载 Word 文档](SPORA%20%E6%9E%B6%E6%9E%84%EF%BC%9A%E9%9D%A2%E5%90%91%E6%8C%81%E7%BB%AD%E5%AD%A6%E4%B9%A0%E4%B8%8E%E7%94%9F%E6%80%81%E6%BC%94%E5%8C%96%E7%9A%84%E6%99%BA%E8%83%BD%E4%BD%93%E7%B3%BB%E7%BB%9F%E8%AE%BE%E8%AE%A1.docx)
- [首轮实践结果与已知问题](reports/P1-report.md)
- [第二轮实测结果、失败与边界](reports/P2-report.md)及[实验协议](docs/P2-protocol.md)

核心路线是自定义结构、无预训练权重和可持久保存的神经参数记忆；巩固与局部扩容以独立验证通过为发布条件。符号回忆不读取身份文档或原始经历；通过清空工作状态、冷启动和参数回退检验所学内容的来源。时间模块另存最近的数值传感状态，明确属于工作状态，不冒充长期参数记忆。

设计包含最小网络规格、读写时序、从零课程、资源估算、对照实验和阶段门槛。参考文献支持局部机制，完整方案的有效性、长期成长与生命性仍是待研究问题。

当前原型能训练、保存个体、重新启动及进行只读查询。有限符号实验已验证历史保持、未知拒答、分段成长及封存历史转存；另有简单环境的2秒内预测、有限属性归纳和二维动作学习。语言、开放实体理解、自主行动和睡眠想象尚未形成。P3 的慢速专家机制仍未合入，P14是独立有限实现；早期谱系也没有自动迁入最新候选。

当前仓库不包含权重文件。在本工作目录内模型已保存在 `checkpoints/`；在另一台电脑克隆源码后，需要从随机初始化运行训练，再通过 `create` 建立个体。

## P12/P13：内部写入与来源

新控制器区分新增、纠正、加强依据、重复、待定；输入来源和质量仍由有限实验环境显式提供。推测与模拟只进入历史，不能通过此路径改写当前事实。来源、质量与有效事件时刻写入关联神经矩阵，和旧记忆同事务保存；接入前的来源未知。

最终本地副本是 `checkpoints/individual-internal-v2-candidate.sqlite` 及同名 `.pt`，保留原有72次观察。三个随机种子的分类审计、六条256次连续流、睡眠兼容、七处事务中断恢复及95项完整回归通过。两次开发修正和未通过的读取性能均保留记录；这不是自然语言真假判断或开放世界能力。

P13在实填4/8/16段上验证数值一致，但随机查询全部回退，额外计算使其更慢，因此仍默认exact。操作与来源写入方式见[说明](docs/internal-memory-implementation.md)。

## P11：真实时长与简单环境预测

新增4,932个参数，学习信号间隔及给定动作下的位置、速度、温差变化。三个种子均通过固定课程门槛；相同总时长、不同调用次数的输出一致。重启间隔只估计，不补写观察；超出2秒窗口要求新输入。此阶段不证明主观时间体验，也没有完成世界模型驱动的做梦。

本地 `checkpoints/individual-time-candidate.sqlite` 是新的事务个体，`.pt` 是发布时快照。原有72次符号经历保持，初始时间工作状态为空。实际等待演示在独立副本运行，退出后没有后台服务。操作方式见[时间模块说明](docs/time-world-implementation.md)。

85项回归和七处进程中断检查通过；旧张量、回忆输出、睡眠兼容性均通过核对。周期头误差约0.79%–0.89%，仍逊于简单取平均的0.67%。完整成本和一次审计逻辑修正均记录在[P11报告](reports/P11-report.md)。

## P9/P10：增量保存与有限历史睡眠

SQLite WAL 事务只提交变化的神经张量、清单和游标，检查旧版本写者；普通观察和睡眠替换各通过七个位置的强制进程中断测试。恢复结果、下一次写入、备份和整理均通过。它保存模型状态，不提供符号答案表。

睡眠把写满的历史段蒸馏到随机初始化的 rank16 神经因子，并精确打包辅助矩阵；骨干和当前通道保持不变。三个基础种子、各两个环境、每条链三次转存全部通过，随后共48次可信纠正也通过。只检查过有限符号环境，不代表具备语义抽象或世界模型想象。

每个封存段状态减少56.94%；三段已封存的完整便携文件仅缩小约4.5%，且读取压缩区域需要重建计算。SVD 对照也达到相同有限任务正确率，因此本轮没有证明训练优于解析压缩。详见报告中的成本、对照与未解决项。

本地 checkpoints/individual-durable.sqlite 保留原三次经历；checkpoints/individual-sleep-candidate.sqlite 是从它继续的独立分支，追加69次程序生成观察并完成一次睡眠，已有72次经历。对应便携文件为 checkpoints/individual-sleep-candidate.pt。

~~~powershell
.\.venv\Scripts\python.exe -m spora.durable_cli --individual checkpoints/individual-sleep-candidate.sqlite info
.\.venv\Scripts\python.exe -m spora.durable_cli --individual checkpoints/individual-sleep-candidate.sqlite ask 12
.\.venv\Scripts\python.exe -m spora.durable_cli --individual checkpoints/individual-sleep-candidate.sqlite ask 12 --time 0
~~~

后两条回答当前7、最初观察5。备份使用 durable_cli backup；sleep 只接收已满的历史段并在验收后提交。不要直接复制一个正在写入的 SQLite 主文件而忽略日志。

## P8：减少重复读取，保留完整回退

字节接口默认合并数值相同的矩阵读取，保留每个段的位置权重。可选 bounded 路径只有在遗漏影响的上界足够小时才跳过其他段；目前接口尚未学习语义，通常需要完整读取，所以没有默认启用近似筛选。

48 个已有个体在 CPU/GPU 的输出保持检查通过。额外测试 1/4/8/16 段分配、单位置与批量输入，既报告加速也报告变慢的条件；16 段包含新增空段，不是 1,024 次回忆验收。完整计时、数值偏差、运行内存和未完成项见 P8 报告。

P8 阶段时，P3 只验证了旧结构上的有限转存；后续事务保存与新版历史巩固已由上述 P9/P10 实施。世界模型想象仍未实现，中文训练也没有启动。

## P5–P7：中文训练前停止点

本轮完成七个有限训练实验，共 4,200 个外层更新、380,800 次事件呈现。先发现 P5 在 64 个不同实体下的当前值与未知判断失败，再以 P5b 新开发流修订，并用新的审计流验收。

- 三个随机种子在 8/16/32/64 次事件审计中的当前值、历史和早期历史均为 100%；64 次事件错误组合拒答为 99.88%–99.90%。这些是有限符号任务结果，不是自然语言成绩。
- 连续成长覆盖三个种子、两种实体分布、各八个世界；每次连续经历 256 个事件，逐段保存与恢复，所有预定指标通过。增加容量需要增加内部矩阵和优化器状态。
- 另测同键错误时刻，拒答率为 98.44%–98.83%；并非所有未知问题都能正确识别。
- 56 项回归通过，三份旧个体文件摘要不变；新候选从通过验收的 P5b 谱系精确迁入增长格式，已有经历无需重放。
- 新字节接口只完成随机输入的机制检查，实际语言训练 token 数为零；首次中文数据方案见[数据准备文档](docs/chinese-data-plan.md)。

本地候选位于 checkpoints/individual-prelanguage.pt，共 1,042,546 个模型参数、11,520 个固定地址标量和 145,800 个活动状态标量；四段已分配容量为 256 次经历。未训练接口位于 runs/p7-preparation/untrained-interface.pt，另含 190,037 个可训练参数。它共享并冻结候选的因果骨干，只读访问记忆；中文与实体、关系和时间的对齐仍未学习。

只读查看这个候选：

~~~powershell
.\.venv\Scripts\python.exe -m spora.growing_cli --individual checkpoints/individual-prelanguage.pt info
.\.venv\Scripts\python.exe -m spora.growing_cli --individual checkpoints/individual-prelanguage.pt ask 12
.\.venv\Scripts\python.exe -m spora.growing_cli --individual checkpoints/individual-prelanguage.pt ask 12 --time 0
.\.venv\Scripts\python.exe -m spora.growing_cli --individual checkpoints/individual-prelanguage.pt ask 12 --time 2
~~~

后三条依次回答当前 9、早期观察 5、不可信观察 3。候选只携带三次演示经历；256 次连续成长是在独立审计状态上验证，并非声称交付个体已经经历了这些事件。全部成绩、消融、参数成本和未解决问题见报告。

本轮停在实际中文语料训练之前。spora.train_language 的启动参数不是语言能力证明；准备接口不会触发训练。实现与验收顺序见[阶段路线](docs/pre-language-roadmap.md)，复现实验入口为 scripts/batch_p5.py 和 scripts/batch_p5b.py，均应使用独立的本地实验目录。

## 本地运行

工作目录：`D:\SPORA`。现有独立环境位于 `.venv`，已使用 GTX 1060 Max-Q 验证前向、反向与二阶梯度。

```powershell
Set-Location 'D:\SPORA'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m spora.cli info
.\.venv\Scripts\python.exe -m spora.cli learn 12 5
.\.venv\Scripts\python.exe -m spora.cli ask 12
```

`learn 12 5` 表示亲历一次“符号 12 对应结果 5”。`ask 12` 在新进程中读取参数，不读取前次命令或事件文本。当前键范围 0–63，结果范围 0–15；默认操作同一份 `checkpoints/individual.pt`。模型容量有限，不承诺无限记忆。

本节默认 P1 的已知限制：初次学新关联与纠正旧关联并不等价，其一次纠错成功率较低，不能用于要求可靠覆盖旧事实的任务；增加经历数量会干扰早期记忆。默认个体已经历一次演示映射 `12 → 5`。最新候选须使用前述 growing_cli 路径查询。

新建分支个体，或运行新的有限训练：

```powershell
.\.venv\Scripts\python.exe -m spora.cli --individual checkpoints/branch.pt create --foundation checkpoints/p1-seed7.pt
.\.venv\Scripts\python.exe -m spora.train --steps 1000 --seed 31 --device cuda --run-dir runs/p1-seed31 --checkpoint checkpoints/p1-seed31.pt
```

已存在的训练输出不会被静默覆盖。断点继续用 `--resume`，并保持原先 seed、batch-size 与 pairs；`--steps` 表示额外训练步数。

## P2 独立候选

默认交互仍使用 P1。新候选位于 checkpoints/individual-p2-candidate.pt，已经历 12→5 后再纠正为 12→9。它属于新谱系，没有自动继承或替换原个体。

~~~powershell
.\.venv\Scripts\python.exe -m spora.cli --individual checkpoints/individual-p2-candidate.pt ask 12
~~~

learn 可选 --policy one、two 或 adaptive-max4，以及 --threshold。一次外部经历仅递增一次计数，内部最多四次计算后原子保存。首次缺省为一步，此后沿用个体保存的策略；查询不会修改文件。

P2 入口包括 spora/train_p2.py、compare_p2.py、stress_p2.py、protection_p2.py 和 consolidate_p2.py；scripts/report_p2.py 汇总证据。仍只支持有限符号任务，详细失败和限制见报告。

## P3 巩固修订实验

本轮重点检查转存后能否继续纠正，以及其他已学事实是否保留。新增残差写入是独立候选选项，原模型文件加载时仍采用原规则；不会自动改变默认个体。

- [P3 结果及失败边界](reports/P3-report.md)
- [固定实验协议](docs/P3-protocol.md)与[计划配置](configs/p3-plan.json)
- spora/consolidate_p3.py 执行有界开发与评估；scripts/audit_p3.py 锁定开发选择后执行三组评估。
- 精确矩阵搬移仅作不压缩对照，不等于增加容量或完成抽象学习。

本地 P3 候选为 checkpoints/individual-p3-candidate.pt，携带一次独立实验的 24 条已巩固事实。它从固定 seed7/world0 导出，没有替换原个体。测试用清单在 reports/P3-candidate.json；模型推理不读取该文件。

~~~powershell
.\.venv\Scripts\python.exe -m spora.cli --individual checkpoints/individual-p3-candidate.pt ask 56
~~~

当前此查询应回答 4。后续主动使用 learn 会改变该候选；残差写入按其检查点配置启用，无需每次传入策略。

## P4 时间记忆实验

新结构支持 current(k) 与 event(k,t)：前者回答最后一次可信赋值，后者回答在指定时刻实际收到的内容。历史包含不可信观察；记得某句话不等于认定它为真。可信度仍由外部环境提供。

- 实验方案见 [P4 协议](docs/P4-protocol.md)与 [固定配置](configs/p4-plan.json)；完成结果见 [P4 报告](reports/P4-report.md)。
- 两种结构均重新随机训练：split 分开当前及历史神经矩阵，shared 共用矩阵。两者近似匹配活动快参数，未匹配总计算量。
- 普通查询只输入键、模式和时间；经历在个体神经参数中持久保存，不读取事件表。当前时间词表只有 0–63，容量满时明确拒绝继续写入。
- 六个研究底座与审计用状态保存在本地 checkpoints/、runs/，不随源码上传。未过门槛的底座不能视为新的发布个体。

本轮审计已完成：split 在 8、16、32 事件上的历史准确率分别为 98.89%、96.42%、84.99%，相应当前值均为 100%；64 事件压力下历史降至 60.21%。以上为三种子的有限任务汇总，单个种子更早也可能失败。六个模型均未通过全部预定门槛，因此未导出 P4 发布候选。38 项回归检查通过，原有三份个体校验值不变。

复现实验（使用新的运行目录；已有结果不会覆盖）：

~~~powershell
.\.venv\Scripts\python.exe -m spora.train_p4 --kind split --seed 31 --run-dir runs/p4-split-seed31 --checkpoint checkpoints/p4-split-seed31.pt
.\.venv\Scripts\python.exe -m spora.audit_p4 --checkpoint checkpoints/p4-split-seed31.pt --output-dir runs/p4-split-seed31-audit
~~~

只在独立研究路径试用交互入口；不会自动升级现有默认个体：

~~~powershell
.\.venv\Scripts\python.exe -m spora.temporal_cli --individual checkpoints/my-p4-experiment.pt create --foundation checkpoints/p4-split-seed7.pt
.\.venv\Scripts\python.exe -m spora.temporal_cli --individual checkpoints/my-p4-experiment.pt learn 12 5
.\.venv\Scripts\python.exe -m spora.temporal_cli --individual checkpoints/my-p4-experiment.pt learn 12 9
.\.venv\Scripts\python.exe -m spora.temporal_cli --individual checkpoints/my-p4-experiment.pt learn 12 3 --trusted 0
.\.venv\Scripts\python.exe -m spora.temporal_cli --individual checkpoints/my-p4-experiment.pt ask 12
.\.venv\Scripts\python.exe -m spora.temporal_cli --individual checkpoints/my-p4-experiment.pt ask 12 --time 0
~~~

上述目标分别为当前 9、t0 观察为 5；具体回答属于模型预测，不能保证正确。无 --time 为当前查询；提供 --time 则询问过去观察。每次 learn 推进一次事件计数；ask 不保存。

## 文件索引

- spora/temporal.py：当前与历史分离、RLS 写入及未知判别；spora/growing.py：有限分段成长；spora/growing_cli.py：新个体交互入口。
- spora/language_bridge.py：未训练字节接口；spora/text_data.py 与 spora/train_language.py：待启用的数据检查和训练入口。
- scripts/report_prelanguage.py：汇总各轮证据并检查停止条件。
- `spora/model.py`：因果骨干、快速神经权重及慢速专家。
- `spora/train.py`：短展开元训练；`spora/evaluate.py`：独立随机世界与重启审计。
- `spora/checkpoint.py`：原子保存、恢复与学习状态；`spora/cli.py`：符号交互入口。
- [实施边界](docs/P1-implementation.md)与[预设审计计划](configs/p1-audit-plan.json)。
- `runs/` 保存本地指标，`checkpoints/` 保存权重；虚拟环境、经历记录与张量不进入版本控制。

重新配置环境时使用 Python 3.11 和 `requirements.txt`；完整已安装版本见 `requirements-lock.txt`。不需要下载任何预训练模型。
