# 同类型新旧对象竞争时的当前句证据

上轮四类动作头减少了未表态引起的误放，剩余四次错误全来自把旧项选择绑到新项。StaleBench 将新旧对象区分与相似度分开，XQA-DST 从原话抽取字段证据。本轮验证当前句中明确出现的候选全名能否保护对象定位，以及在一句话提到两个同类对象时这条线索是否足够。 [上轮联合对照](spora-joint-candidate-abstention-20261128.md) · [StaleBench](https://arxiv.org/abs/2611.19752) · [XQA-DST](https://aclanthology.org/2023.findings-eacl.73/)

## 数据和条件

从固定 CrossWOZ 官方验证档使用 18 段未经改写的回合，目标是较早或较新同类候选各 9 段。每组各有一次明确选择和八次询问。来源名和轮次均复核，候选只来自目标用户句之前的系统发言。两个候选属于同一领域，用户只完整说出其中一个名称。另用两段选酒店的已知前缀构造六个末句对照，四条同时问一家的早餐并选择另一家，两条两家都未定。原始样本与构造的末句分开计分。

同一冻结的两层孢子使用同一个四类动作头（三种子平均）。对象侧比较最近候选、当前句唯一全名、对话与名称、附上该候选的出处原话，以及唯一全名优先而无法匹配时回到模型。全名对照只做 Unicode 规范化及去空白，名称多于一个或一个也没有都会返回空项。这条规则验证显式证据的影响。它的对照样本以名称可见为筛选条件，无法由此估计真实问法覆盖率。模型两种用法保持先前的三个代号轮换。用户态度仍是整句的单一标签，模拟放行不写入档案。 [旧对象复核表](/D:/SPORA/runs/research/crosswoz-natural-older-same-type-v1.json) · [CrossWOZ 固定数据](https://github.com/thu-coai/CrossWOZ/tree/df82c9fdff91b9b130f2d6b89110d3870ba6260e)

## 实测

| 对象选法 | 原始较早对象 /9 | 原始较新对象 /9 | 同句问一家选另一家 /4 | 两家未定且无对象 /2 | 模拟正确／错误放行 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 始终取最近项 | 0 | 9 | 2 | 0 | 3 / 9 |
| 当前句唯一全名 | 9 | 9 | 0 | 2 | 2 / 4 |
| 完整对话与名称 | 8 | 5 | 4 | 0 | 6 / 6 |
| 附上候选出处原话 | 9 | 2 | 2 | 0 | 3 / 9 |
| 优先唯一全名，缺失时用完整对话 | 9 | 9 | 4 | 0 | 6 / 6 |

优先使用全名让对象正确数从 17/24 提升至 22/24，正确放行和错误放行仍各 6 次。四次误放发生在原始询问，四次都已选对对象。另两次把构造的「这两家我都还没定，麻烦先等等」当成选择。动作头在 16 条原始询问中正确识别 8 条，4 条误判为选择、4 条误判为未表态。前轮在歌曲推荐中训练的未表态能力没有覆盖到这批酒店和景点问法。当前正式入口继续要求显式确认。

首次预检发现有来源轮同时推荐多项，已用复核的具体全名固定候选。实际首跑的最长提示超过检查点的 768 位置，引发 CUDA 索引错误。复用已验证的运行内扩展，把表补到 772，原有系数逐点相同。保持完整对话并重跑，复用读出新增越界前检查。最终运行约 212 秒，CUDA 峰值约 3.04 GiB。权重、原个体及输入摘要核对一致，45 项相关回归通过。 [逐条实测](/D:/SPORA/runs/research/spora-crosswoz-same-type-binding-v1/result.json)

下一轮重点按分句把用户动作与对象绑定，同时分别判定是否询问、是否选择和是否暂缓。先测试同一回合出现多个动作时能否返回多条有出处的判断，再进实际写入回放。MAC-SLU 用带多意图的原话对照提示推理、多任务监督和流水线，为这里的同句多动作评测提供参考。 [MAC-SLU](https://www.isca-archive.org/interspeech_2026/peng26d_interspeech.html)

```powershell
.\.venv\Scripts\python.exe -u -m scripts.audit_spora_crosswoz_same_type_binding `
  runs/spora-composition-late-gates-20-23-24-v1/candidate.pt `
  runs/research/crosswoz-natural-older-same-type-v1.json `
  runs/research/spora-reference-and-abstention-v1 runs/research/spora-crosswoz-same-type-binding-new `
  runs/spora-gelu24-recurrent-layer19-v2 runs/spora-gelu24-recurrent-layer22-v1
```
