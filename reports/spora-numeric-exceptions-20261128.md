# 将候选例外绑定到当时的证据

用户说某一家低一点也可以时，需要保留原评分线和其他候选的判断。近期个性化研究分别测试旧偏好继续有效、因情境而变得不确定以及明确修订。Pre-Storage Reasoning 在入库前处理经历的含义和适用范围。这里把各候选例外保存在孢子状态张量里，另外记录全局评分偏好的版本。 [Adaptive Personalization Under Preference Epistemic Uncertainty](https://arxiv.org/abs/2610.40930) · [Pre-Storage Reasoning](https://aclanthology.org/2025.findings-emnlp.1204/) · [上轮评分强度](/D:/SPORA/reports/spora-numeric-preference-20261128.md)

明确授权时，例外只能写入一个对象与要求的地址。它绑定用户看到的原要求版本和评分证据版本。两者任一被修订，就需要重新核对例外，本次实验将重新核实出同一个数字也视为新证据版本。只有已知评分确实低于门槛时才能存入例外，无法核实时继续等待。消费接口将例外标为已使用，保存重载和旧消息重放都不会重新启用。正式入口及实际选择还没有接上这套接口。

中文读出分别检查「未明确改动、只对这个候选、对以后所有候选」。每个原话为两个候选各问一次，输入可追加当前核对对象和正在讨论的候选。两条都判全局才应用全局放宽，只有一条局部且另一个不变时才给一个候选写例外。对照包括按词定位、仅原话、加候选核对，以及两个神经版本校准后保守处理。神经读出在同一两层骨干上训练三种子，各 180 步。两候选、目标属性与对话焦点来自实验提供，开放指代定位单独留待验证。

另验证一段 CrossWOZ 原始会话。用户希望评分 5 分，系统给出 4 分的比格比萨，用户说「评分差点无所谓」并询问它的地址。只标记当前候选的让步。七段跨轮状态回放则沿用原始评分，在独立构造的硬门槛下依次处理单候选例外、预算的无关例外、全局放宽、重新收紧及另一候选的例外。评分来自原始语料，用户修改和门槛是有控制的实验输入。 [原始语料修订](https://github.com/thu-coai/CrossWOZ/tree/df82c9fdff91b9b130f2d6b89110d3870ba6260e) · [评分原话来源](/D:/SPORA/runs/research/spora-numeric-conditions-v1/scoped-comparator-replay.json)

## 实机结果

| 读出 | 构造语句两个候选都判对 /72 | 原始餐馆片段 /1 | 状态回放正确阶段 /28 | 完整状态回放 /7 |
| --- | ---: | ---: | ---: | ---: |
| 初版分句规则 | 54 | 0 | 14 | 0 |
| 神经读出，仅原话 | 30 | 0 | 7 | 0 |
| 神经读出，仅原话并校准 | 36 | 0 | 7 | 0 |
| 神经读出，加候选 | 37 | 0 | 9 | 0 |
| 神经读出，加候选并校准 | 32 | 0 | 1 | 0 |
| 分句规则修正后回放 | 66 | 1 | 28 | 7 |
| 已知正确范围，仅查状态层 | — | 1 | 28 | 7 |

初版同句规则遗漏「评分这一项」的后续让步，也漏掉「无论看哪一家」与紧邻的「评分只是参考」之间的联系。七次未更新全局状态时，旧局部例外仍生效，被计为范围错误。修正后只在明确的事项开头或候选量词后连接相邻分句，并加入以已知焦点为前提的「把它的地址／电话」判断。在原餐馆例中，复核版写入比格比萨的例外，其余候选与评分约定版本均无变化。两个神经头都未识别这条原话中的局部让步。

修正规则时使用了这批结果暴露的片段，所以 66/72 和 7/7 是原批回放。另用 8 条明确窄范围、全局范围、预算范围、拒绝让步或条件未定的构造句核对，8 条均符合预期。 焦点仍来自已知对话配置。自然场景中若同时有多个活跃候选，无法靠这批测试确定「这家」的归属。 [首轮逐条结果](/D:/SPORA/runs/research/spora-numeric-exceptions-v1/result.json) · [分句范围修正回放](/D:/SPORA/runs/research/spora-numeric-exceptions-v1/scope-topic-replay.json)

共 120 条训练、20 条验证、144 条新构造查询、2 条原始语句查询和 56 条跨轮查询。首轮实机约 160 秒。六份新读出重载后输出逐项一致，骨干及原个体摘要核对通过。5 项例外版本、未核实失效、重载和一次消费单测通过。目前的快照保留有授权例外的模型工作状态，后续需要调通用户实际确认入口与选择记录，才能检查从识别、确认到重启后的整个流程。 [独立状态快照](/D:/SPORA/runs/research/spora-numeric-exceptions-v1/exception-state.pt)

## 复现

```powershell
.\.venv\Scripts\python.exe -u -m scripts.audit_spora_numeric_exceptions `
  runs/spora-composition-late-gates-20-23-24-v1/candidate.pt `
  runs/research/crosswoz-df82c9f `
  runs/research/spora-numeric-preference-v1 `
  runs/research/spora-numeric-conditions-v1 `
  runs/spora-numeric-exceptions-new `
  runs/spora-gelu24-recurrent-layer19-v2 `
  runs/spora-gelu24-recurrent-layer22-v1
```
