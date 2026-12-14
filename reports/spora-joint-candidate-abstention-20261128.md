# 同一段对话内联合检查用户动作和候选对象

前轮在不同来源上分别找到旧对象的定位和未表态的读出信号。此次在同一段对话复用两个实验，分开计用户动作、对象来源、两者同时正确，以及把错误对象当作可继续的情况。Hy-MultiTurn 单独评估对象定位和停手，*Lost with a Map* 区分状态可读出与实际行为。 [前轮实验](spora-reference-and-abstention-20261128.md) · [Hy-MultiTurn](https://arxiv.org/abs/2607.29196) · [Lost with a Map](https://arxiv.org/abs/2609.33883) · [SAGE](https://arxiv.org/abs/2609.00434)

## 对照设置

沿用五段推荐对话的 14 条原始发言和 20 条改写对照。另选 8 段原始发言，有两条同类型歌曲推荐，用户听到第二条后只评价歌名或表示没有听过。新增目标句未被前轮选择为动作拟合样本。原始对话共有 22 条，另有 20 条改写。没有把尚未表态直接等同于没有对象。例如「这首歌没听过」指向具体歌曲，但没有承诺试听。原始数据为中文人际角色扮演对话。 [DuRecDial 2.0](https://aclanthology.org/2021.emnlp-main.356/)

复用两层孢子、先前的三类及四类动作头。各读出取同样的用户原句，三个种子的类别概率平均。对象侧比较最近可见候选、原对话与名称、原对话与出处原话，并另计两种模型条件输出一致才采用的对照。其中一次转题的原始动作超出四类标签，保留在对象及模拟放行计数中，排除在动作与联合准确率分母外。放行模拟要求动作判为选择且存在对象。模拟分数是诊断，未执行真实写入。

## 实测

| 对象选择方式 | 对象正确 /42 | 三类头联合正确 /41 | 四类头联合正确 /41 | 三类头正确／错误放行 | 四类头正确／错误放行 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 总取最近项 | 27 | 18 | 26 | 10 / 14 | 10 / 5 |
| 完整原对话和名称 | 26 | 17 | 26 | 11 / 12 | 11 / 4 |
| 增加候选的出处原话 | 18 | 16 | 13 | 8 / 16 | 8 / 7 |
| 仅当两种模型对象判断一致 | 12 | 7 | 12 | 4 / 2 | 4 / 0 |

四类头在 8 条新增原始未表态和 5 个改写的都未决定条件上全部停手，保留了 15 条真实或改写的选择动作。完整原对话条件由 12 次错误放行降至 4 次，剩余四次都把明确选择旧项绑成新项。对象一致条件在这批题上没有误放，但 15 条选择只接住 4 条，5 条真实选择全部停住。该阈值在小样本上不能解释为稳定的零误放承诺。

动作准确由 28/41 提升到 36/41，代价是五条「问旧项且还没定」被判为未表态。当前单标签需要区分是否询问与是否承诺两个判断。附出处原话的条件在 8 条原始同类型歌曲中只找到 1 条正确对象，原对话加名称则是 8/8。该组正确对象都是较新的候选，最近规则也能全对。两种模型格式的 42 条对照在交换代号码时至少一次改变首选。 [逐条结果](/D:/SPORA/runs/research/spora-natural-candidate-binding-joint-v2/result.json)

本机约 202 秒，CUDA 峰值约 2.94 GiB。原个体、语料、语言权重及六份动作头摘要核对通过，45 项相关回归通过。现有入口继续使用显式确认。另从 CrossWOZ 原始验证对话核对出 9 条回指同类型较早对象的记录，其中一条明确选择先前酒店，其余为询问。这组显式说出旧对象名称，适合检验较新对象的干扰；隐式回指应另用标注数据。 [自然旧对象记录](/D:/SPORA/runs/research/crosswoz-natural-older-same-type-v1.json)

```powershell
.\.venv\Scripts\python.exe -u -m scripts.audit_spora_natural_candidate_binding `
  runs/spora-composition-late-gates-20-23-24-v1/candidate.pt `
  runs/research/durecdial-natural-candidate-attribution-v1.json `
  runs/research/spora-natural-confirmation-acts-v1 runs/research/spora-natural-candidate-binding-joint-new `
  runs/spora-gelu24-recurrent-layer19-v2 runs/spora-gelu24-recurrent-layer22-v1 `
  --abstention-heads runs/research/spora-reference-and-abstention-v1
```
