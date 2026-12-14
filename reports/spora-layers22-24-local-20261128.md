# 第 22、24 层循环注意力的本机试聊与证据顺序复验

2026-11-28。上轮八段餐馆对话中第 22、24 层组合更容易同时保留两个字段。本轮分别复验跨重启的记忆、普通多轮对话和跨领域长前文生成。FlashMorph2 和 GenDistill 指出实际离散布局及自回归输出需要直接测量，StateMemBench 将复述旧状态和其他错误分开。 [餐馆对照](spora-field-evidence-distance-20261128.md) · [FlashMorph2](https://arxiv.org/abs/2611.24809) · [GenDistill](https://arxiv.org/abs/2603.26556) · [StateMemBench](https://arxiv.org/abs/2608.19652)

## 本机读写与重启

新增 --recurrent-layers22-24 启动选项。顺序和每份权重摘要在加载时校验。默认档案独立。旧第 24 层权重是为第 19、22 层已启用时训练的，此处移动到仅另有第 22 层的组合，无额外训练。

| 实机回放 | 第 22 层 | 第 19、22 层 | 第 22、24 层 |
| --- | ---: | ---: | ---: |
| 首启登记、查阅和成句 | 11/11 | 11/11 | 11/11 |
| 重启后的版次查阅和成句 | 7/7 | 7/7 | 7/7 |
| 普通三轮对话评分 | 3/4 | 3/4 | 2/4 |

前两列取自此前相同脚本的结果。第 22、24 层使用实际 Windows 启动器，首启约 113 秒，重启约 125 秒。五条登记包括同人两个字段的改口以及一个相近姓名。重启之后清除临时指代，再明确读出正确的当前、上一版、首版和日期值。将当前碰面地点和上一版用品生成完整通知，前后都能读出两个值。SQLite 完整性检查通过，档案重启读回前后摘要一致。

普通对话沿用同样四个受控场景。第 22、24 层在排练与演出题把新地点给了排练，在设备尚未获准借用时回答「可以」。这两个失分分别体现角色绑定错误和执行条件丢失。该组合适合作为结构研究及本机可选入口，正式中文多轮能力仍需继续改善。25 项注意力、查阅及生成评分回归通过。 [本机对照详情](/D:/SPORA/runs/research/spora-layers22-24-local-v1/result.json) · [旧版实机对照](/D:/SPORA/reports/spora-layer22-local-20261128.md) · [本机启动方式](../docs/version-chat-local-use.md)

## 跨领域证据顺序

从 CrossWOZ 测试分区选择两个酒店和两个景点对话。每段只有评分被更正，另一项电话或地址维持。两项同近和同远都各测试两种证据相对顺序，另增加分别将某项放远的两种排列。每个场景内的六种排列提示长度严格一致，三个布局用同一组提示。格式规则沿用餐馆复查所用的五分制、地址括号和时间符号等价，另保留严格评分；这次在生成前已固定。 [CrossWOZ 论文](https://arxiv.org/abs/2002.11893)


| 24 次生成／4 个独立场景 | 第 22 层 | 第 19、22 层 | 第 22、24 层 |
| --- | ---: | ---: | ---: |
| 预设格式规则下通过 | 23/24 | 12/24 | 20/24 |
| 复核明确标注评分但省略「分」的回答后通过 | 24/24 | 24/24 | 21/24 |
| 格式复核后六种排列全过 | 4/4 | 4/4 | 2/4 |
| 格式复核后复述旧评分 | 0 | 0 | 1 |

预设规则把「评分是 4.6，电话……」判错。检查所有布局的输出后，统一允许明确标注「评分」且后接独立数字、只省略「分」的格式。第 22、24 层仍有三次真正的评分错误，另一个字段全部保留。一个酒店的目标评分是 3.9，两种证据都远的排列分别生成了 4.9 和 4.5。另一个景点的评分更新放远后，生成回到了旧评分 4.7。这表明新组合在餐馆样本上的收益尚未转移到此次两个领域。

72 次生成全部自然结束。各场景输入 619、894、807、812 词元。总耗时约 426 秒，CUDA 张量分配峰值约 3.52 GiB。三个布局的输入来源、权重和个体状态摘要一致。四个独立场景仍只用于定位差异。现有两个布局提供基线，第 22、24 层作为可选试用，仅凭本结果缺乏将其晋级或增加替换层数的依据。 [逐项生成结果](/D:/SPORA/runs/research/spora-field-evidence-cross-domain-v1/result.json) · [评分格式复核](/D:/SPORA/runs/research/spora-field-evidence-cross-domain-v1/contextual-rating-rescore.json)

## 复现

从项目根目录运行。每次使用新输出目录。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_layers22_24_local runs/research/spora-layers22-24-local-new runs/spora-composition-late-gates-20-23-24-v1/candidate.pt runs/spora-gelu24-recurrent-layer22-v1 runs/research/spora-third-recurrent-schedule-v1/direct/layer-24

.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_field_evidence_distance runs/research/crosswoz-df82c9f/test.json.zip runs/research/crosswoz-df82c9f/train.json.zip runs/research/crosswoz-df82c9f/val.json.zip runs/spora-composition-late-gates-20-23-24-v1/candidate.pt runs/research/spora-field-evidence-cross-domain-new runs/spora-gelu24-recurrent-layer19-v2 runs/spora-gelu24-recurrent-layer22-v1 runs/research/spora-third-recurrent-schedule-v1/direct/layer-24 --cross-domain runs/research/spora-field-evidence-distance-v1/cases.json --per-group 2
~~~
