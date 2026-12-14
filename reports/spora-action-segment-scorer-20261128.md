# 让完整动作范围与空项竞争

上轮逐词元读出在 48 条留出题上输出了 269 个片段，标注只有 96 个。半马尔可夫分段直接给连续区间打分，SpanBERT 则强调区间边界信息。这轮在同一个冻结孢子骨干上，为整个候选片段输出一个动作或背景，解码时允许不选任何片段。 [上轮词元读出](spora-multi-action-spans-20261128.md) · [半马尔可夫分段](https://papers.nips.cc/paper_files/paper/2004/hash/eb06b9db06012a7a4179b8f3cb5384d3-Abstract.html) · [SpanBERT](https://arxiv.org/abs/1907.10529)

## 方法

每个连续范围由首尾表示、内部平均表示和长度共同打分。首尾必须在用户已经输入的词元内。每个范围取最佳动作相对背景的分差，动态规划选出总分最高的互不重叠区间；所有分差均低时可返回空项。动作之后仍沿用原话全名绑定；没有唯一名字的范围保留动作及位置，对象留空。训练只更新这个读出，原骨干和个体状态冻结。

保留原先 64 条构造训练句、45 条 DuRecDial 真实训练句、48 条构造留出和四条 CrossWOZ 自然对照。另加八条只陈述候选名单的训练背景句；32 条独立措辞及名称的校准句和四条校准背景句用于选阈值。新加的六条留出背景句用于测空输出，保持整个回合里的对象名称切分。主留出仍用原来的动作、区间、对象与整回合计分。三组种子评分平均后，在同一头上比较所有相对背景为正的范围、无重叠约束，以及无重叠加校准阈值。训练按范围分类，推理才做全局分段。校准网格以动作范围 F1 为首要指标，相同 F1 时优先压低背景句输出。

## 实测

| 条件 | 构造留出输出数（标注 96） | 动作范围恢复 /96 | 对象也正确 /96 | 完整回合 /48 | 背景留出正确留空 /6 | 原始动作范围恢复 /9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 上轮词元读出，加换名一致性 | 269 | 46 | 32 | 1 | 未测 | 6 |
| 新头，所有正分差范围 | 14 | 7 | 5 | 0 | 6 | 2 |
| 新头，互不重叠，分差须大于 0 | 13 | 7 | 5 | 0 | 6 | 2 |
| 新头，首轮校准阈值 −2.00 | 30 | 16 | 9 | 0 | 6 | 3 |
| 新头，扩展校准阈值 −7.62 | 95 | 49 | 39 | 9 | 1 | 5 |
| 扩展校准加独立的整句空项判断 | 69 | 38 | 28 | 7 | 5 | 5 |

首轮校准选到网格最低点 −2.00。复用完全相同的三份权重，仅重新提取校准与评估表示。加入实际校准分差的分位数后，阈值变为 −7.62，校准范围 F1 从 0.457 升到 0.622。前三项与首轮的逐条预测完全相同。扩展校准后，24 对换名案例有两对两个版本均完整通过。对同一批原始对话，词元头能恢复六项，新头恢复五项。两轮训练的目标及背景句不同，表中的跨结构变化包含这两项因素。 [首轮校准](/D:/SPORA/runs/research/spora-action-segment-scorer-v1/result.json) · [扩展校准逐条结果](/D:/SPORA/runs/research/spora-action-segment-scorer-calibration-v2/result.json)

独立空项判断从四条校准背景句取最高分差 −2.82，整句最高分须超过它才进入原来的范围解码。较宽的范围阈值继续留在动作句内。这样把背景留出的错误输出从五条缩到一条，也少恢复 11 个动作范围，少绑对 11 个对象。两个阈值都在校准集上确定。样本少且背景句为构造数据，误输出仍需在原始对话检验。 [整句空项复验](/D:/SPORA/runs/research/spora-action-segment-scorer-calibration-v2/turn-gate.json)

首轮训练约 162 秒，重载权重与扩展校准约 132 秒，CUDA 峰值约 2.91 GiB。三份头重载逐项一致，30 个区间调度小例与穷举一致，47 项关联回归通过。原权重、数据和个体摘要核对通过。本机入口继续使用显式确认。下一轮给出容易混淆的近边界负例和原始无动作整句，检验是否能同时提高界限与空项的可分性。保存了区间得分和位置，后续可在 CPU 上复验解码。 [复算得分](/D:/SPORA/runs/research/spora-action-segment-scorer-calibration-v2/span-scores.pt)

```powershell
.\.venv\Scripts\python.exe -u -m scripts.audit_spora_action_segment_scorer `
  runs/spora-composition-late-gates-20-23-24-v1/candidate.pt `
  runs/research/crosswoz-natural-older-same-type-v1.json `
  runs/research/durecdial-source-20261127-v1/data.zip `
  runs/research/crosswoz-natural-multi-action-spans-v1.json `
  runs/research/spora-multi-action-spans-v1/result.json runs/research/spora-action-segment-scorer-new `
  runs/spora-gelu24-recurrent-layer19-v2 runs/spora-gelu24-recurrent-layer22-v1 `
  --replay-heads runs/research/spora-action-segment-scorer-v1
```
