# 换名册后，完整骨干能否认出同一人？

2026-12-16，第 3、4 项合成诊断。冻结 DeepSeek-R1-Distill-Qwen-1.5B。名册写作甲和乙时，四次交换前者与后者，正确人名相对另一人都获得了更高的分数变化。名册写作乙和甲时，四次变化方向都反了。仅在两个场景中观察到这一点。甲乙本身带有次序，下一步要换姓名验证。

## 实际续写

复盘[字段定位](spora-field-visibility-20261216.md)与[首词元偏差](spora-ui-receipt-choices-20261216.md)，参考 [Slot Machines](https://arxiv.org/abs/2604.21139) 的表征与行为区分和 [My Answer is C](https://arxiv.org/abs/2402.14499) 的文本核查方法。新题交叉校刊和展览两份分工表、名册两种顺序、目标职责五种取值及另一职责两人。校刊目标在先，展览目标在后，场景和字段顺序无法分离。

[原文续写](../scripts/probe_spora_role_completion.py)把自然句停在“负责某项工作的人是”，以完整词表逐步取最高分，到句末、换行、结束标记或 16 个词元停止。没有聊天模板或身份提示。预设判分只接受去掉结束标点和首尾空白后为甲、乙、未注明之一的已结束短答。严格通过 **0/40**，其中 2 次截断。这个规则衡量短答格式，不能当作语义正确率。

事后逐条看原句，11 条留空填题，25 条是问句，2 条截断，余下 2 条是陈述。一条同时写对排版和摄影，另一条在排版未注明时写了甲，恰好和摄影负责人一致。问句也可能包含正确人名。所有原文留在本机，未改变预设计分。

## 只比较三个完整句尾

在相同输入上[事后计算](../scripts/score_spora_role_completion.py)“甲。”“乙。”“未注明。”各词元条件对数概率之和。三个句尾的合计概率中位数约 1.03%。人名句尾各两个词元，未注明有三个，且“人是未注明”不够自然。以下结果局限于给定选项，不能由此认定缺证时必会捏造姓名。

| 目标 | 最高分正确 | 交换名册两侧均对 | 只换另一职责两侧均对 | 名册与取值四种组合全对 |
|---|---:|---:|---:|---:|
| 明写姓名 | 13/16 | 6/8 | 5/8 | 2/4 |
| 相对指称 | 9/16 | 1/8 | 2/8 | 0/4 |
| 未注明 | 0/8 | 0/4 | 0/4 | 不适用 |

以甲句尾减乙句尾为分差。在其余字段相同时，用目标实际指向甲的分差减去指向乙的分差。成对差值为正只表示支持方向正确。逐词复算中，明写姓名 8/8 为正，中位数 3.124。相对指称 4/8 为正，中位数 0.765。只换无关职责的人名，分差变化绝对值中位数分别为 1.870 和 3.339。相对指称尤其容易受另一职责影响。

## 复验

整段前向在第 16 条首选下划线，原续写首选问号及换行。[逐词复算](../scripts/replay_spora_role_completion.py)与原续写首选 40/40 一致，两种计算选出的最高分句尾全部相同，120 个句尾联合对数概率的最大绝对差约 0.0367。不同前向形状和解码路径同时改变，未单独定位数值差异的成因。三份产物均已另进程重算统计，峰值张量占用不超过 3,103,475,200 字节。[相关测试](../tests/test_spora_role_completion.py)及回归 156 项通过。没有训练、写入正式经历或更改聊天入口。

```powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
$r='runs/research/spora-role-completion-v1-20261216'
.venv/Scripts/python.exe -B -X utf8 -m scripts.probe_spora_role_completion $r --verify 422276d7c713247589a41228dc3242fc3cbaf1a8b6878fce89633d53509e8205
.venv/Scripts/python.exe -B -X utf8 -m scripts.score_spora_role_completion "$r/likelihood.json" --verify a7b00f31718a67ada2bd5a1c599d84f6966e4659c6932dc64bc18cdd13b867fc
.venv/Scripts/python.exe -B -X utf8 -m scripts.replay_spora_role_completion "$r/incremental.json" --verify 4a491fdb2292f1e34f16337839941528c95fdaa4de493f799a28a4b2a4dcb40c
```
