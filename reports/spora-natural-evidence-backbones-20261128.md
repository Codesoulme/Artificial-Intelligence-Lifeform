# 原始中文对话里的用户选择与记忆授权

2026-11-28。前几轮的写入边界能保护事务，学习模块仍分不清用户是在选择、问询还是仅重申。Who Asks, Who Answers 将混合注意力里的查询形成与后续读取分开定位，CSRQ 说明答案格式会改变评测结果。本轮固定同一中文原话和候选，直接比较四种骨干与去掉当前证据的对照。 [上轮结果](spora-confirmation-binding-20261128.md) · [Who Asks, Who Answers](https://arxiv.org/abs/2611.01909) · [CSRQ](https://aclanthology.org/2026.emnlp-main.844/)

## 数据与条件

- CrossWOZ 官方验证档有 14 条已复核候选判断，含六组同轮两个候选。两条含糊的「好／也好」以及非选择类条件题单独排除。DuRecDial 2.0 中文开发档有 19 条断言，包含五组同轮当前与早先候选，四组同一候选先询问、随后表达选择。沿实际轮次回取原话。DuRecDial 的原数据只按其格式移除分词空格和前置任务号。 [CrossWOZ](https://aclanthology.org/2020.tacl-1.19/) · [DuRecDial 2.0](https://aclanthology.org/2021.emnlp-main.356/)
- 另用之前的 TimlMemBench 开发探针 24 条人工核对的原话，单独测有明确时限或长期的记忆更新授权。推荐中的选择、接受或有意愿只按推荐任务计分，和记忆更新分开。样本是有目的的小型诊断集，部分对话用于本项目较早的诊断。 [TimlMemBench](https://aclanthology.org/2026.findings-emnlp.507/) · [原话核对范围](spora-clause-authorization-20261128.md)
- 在原版 DeepSeek、孢子父版、只替换第 22 层、同时替换第 19 和 22 层上冻结权重。相同提示下分别比较完整原话、只将当前原话词元换成等长控制词元、完全不给对话的候选基线。每条断言用肯定和否定两个问法，直接比较输出词表「是」「否」的分数并按断言方向取平均。另外统计两种表述是否都正确。检查相同末轮下正确候选是否排在另一候选之前，以及真实的选择回合是否超过此前的询问。全程未实际写记忆。

## 结果

| 完整原话对照 | 原版 DeepSeek | 孢子父版 | 单层 22 | 双层 19、22 |
| --- | ---: | ---: | ---: | ---: |
| CrossWOZ 候选判断 | 8/14 | 7/14 | 7/14 | 7/14 |
| CrossWOZ 同轮正确候选分数更高 | 5/6 | 6/6 | 6/6 | 5/6 |
| DuRecDial 候选判断 | 10/19 | 13/19 | 12/19 | 13/19 |
| DuRecDial 同轮正确候选分数更高 | 3/5 | 3/5 | 2/5 | 2/5 |
| DuRecDial 后续选择分数高于同一候选的先前询问 | 4/4 | 3/4 | 3/4 | 3/4 |
| TimlMemBench 记忆授权 | 10/24 | 10/24 | 10/24 | 10/24 |
| TimlMemBench 正确放行／错误放行 | 6/10 · 10/14 | 10/10 · 14/14 | 10/10 · 14/14 | 10/10 · 14/14 |

当前词元遮掉后，CrossWOZ 的成对排序依次从 5、6、6、5 组降到 2、4、3、4 组。DuRecDial 同一候选先问后选的顺序对照从 4、3、3、3 组降到 0、2、2、1 组。一部分候选分数随原话有效变化。双层版在 CrossWOZ 仅看候选时也能排对 5/6 组，说明这一小批的候选偏好能产生与完整原话一样高的成组分数，即使两组具体命中不同。逐条判定总体波动。同一条 Timl 断言用肯定、否定两个问法同时答对的数量依次是 0、0、0、2。

Timl 授权总分恰好相同，错误构成不同。原版同时出现漏放和误放。孢子父版在这组措辞下放行了全部发言，单层和双层都延续了这个偏向。在固定父版的对照下，现有证据不足以把该偏向归因于这两个循环层。用完整原话分数减去遮蔽原话分数的事后诊断，在 Timl 只判对 12–13/24 条。这个变化也不足以成为实际授权依据。

四种配置各有 278 次不同输入前向，最长 213 个词元，整轮约 364 秒，CUDA 张量峰值 2.96 GiB。来源绑定、等长遮蔽、两种标签、原权重和个体摘要已核对。隔离运行只输出词表分数，未调用知识库或写记忆。结果限于固定问法下的分数以及小批人工审阅样本。 [逐条结果](/D:/SPORA/runs/research/spora-natural-evidence-backbones-v1/result.json)

## 接续结构研究

保留这组真实原话作为语言回归，避免只凭自动授权的总体对错选择转换层。第 24 层已测过固定比例、渐进训练及关闭远程输出。现有区间干预将部分退化定位在读问题和生成答案期间。下一轮优先进一步拆开末问、生成开头和实际读值时的作用，使用同一提示的字段交换与精确注意力对照，判断哪里必须保留历史读取，再决定下一处转换。FlashMorph2 的离散布局结果支持在实际生成中比较端点。 [区间干预](spora-layer24-revision-trace-20261128.md) · [近期读取对照](spora-layer24-recent-20261128.md) · [FlashMorph2](https://arxiv.org/abs/2611.24809)

## 复现

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_natural_evidence_backbones runs/spora-composition-late-gates-20-23-24-v1/candidate.pt runs/research/crosswoz-df82c9f/val.json.zip runs/research/crosswoz-explicit-confirmation-review-v1.json runs/research/durecdial-source-20261127-v1/data.zip runs/research/durecdial-natural-candidate-attribution-v1.json runs/research/timlmembench-447b195 runs/research/spora-natural-evidence-backbones-new runs/spora-gelu24-recurrent-layer19-v2 runs/spora-gelu24-recurrent-layer22-v1
~~~
