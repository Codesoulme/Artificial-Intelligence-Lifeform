# 双按钮组合与操作后的修订

2026-12-15。沿用[可撤回的执行回执](spora-ui-effects-20261215.md)重建排序和筛选的动作目录。参考 [Macaron-A2UI](https://arxiv.org/abs/2605.24830) 的多目标组织和 [ReGenUI-Bench](https://arxiv.org/abs/2612.18589) 的分阶段评估。冻结 DeepSeek，所有点击均来自隔离试验，查询使用临时 SQLite。

## 首版选择

四种操作分别为升序、降序、只看正数和只看负数。第一组含四条只要文字的请求，四条单按钮请求和八条双按钮请求。无按钮仅表示选择文字，未检查正文。程序按选定顺序生成固定行并核验显示内容与操作效果。只有按已知答案核对正确的页面可以模拟点击。

| 方法 | 第一组 | 含否定或干扰的另一组 | 六条同义改写 |
|---|---|---|---|
| 直接输出目录字母及结束码 | 1/16 | 未测 | 未测 |
| 按出现顺序复制目录词 | 14/16 | 2/8 | 0/6 |
| 第 21 层读出筛选文字片段 | 15/16 | 3/8 | 0/6 |

片段方案只标出每个目录词首次出现的位置，用其他八个操作的合成例子拟合保留判断。宿主提供候选和顺序。额外提供手写同义词后，六条改写答对三条。直接输出时八条双按钮请求都只选了 A。另两种方法均排对八条，点击任一按钮后却都在 16 次修订中保留了两个按钮。当前缺少自主布局、未见表达理解和连续完成两次操作的证据。

## 操作回执

独立给出八个正确的双按钮首版。各测两种点击，每次分别模拟成功与未生效。成功执行实际查询，失败分支未执行。用另外四对控件共 32 条训练例子拟合第 21 层读出。每次单独比较一个候选标签、点击标签和是否生效，检查是否保留该按钮。

| 观察结果 | 正确修订 |
|---|---|
| 生效，只留另一项 | 14/16 |
| 未生效，两项都留 | 14/16 |
| 同一首版四条分支都正确 | 6/8 |

四个错误集中在点击“只看负数”后误删“降序”。两种显示顺序下输入给模型的标签对相同，去掉顺序重复后为 14/16 个正确分支。这里的任务限定为只保留未完成的操作，已知规则可由程序直接完成。下一步要测量新任务中操作后的目标是否改变，涵盖继续显示、撤销、保留和替换，检验模型是否能从当前意图与回执共同做决定。

初版实现给两个按钮分配了相同的动作标识，协议拒绝渲染。修正后已重跑。相关回归 67 项通过。复核程序读取三份记录，检查脚本摘要，从保存分数重建选择并核对查询结果。它不重新执行 GPU 推理。当前成果仅用于研究。

## 复跑

~~~powershell
.venv/Scripts/python.exe -X utf8 -m scripts.audit_spora_ui_compose runs/research/compose-repro.json
.venv/Scripts/python.exe -X utf8 -m scripts.audit_spora_ui_spans runs/research/spans-repro.json
.venv/Scripts/python.exe -X utf8 -m scripts.audit_spora_ui_pending runs/research/pending-repro.json
.venv/Scripts/python.exe -X utf8 -m scripts.verify_spora_ui_composition runs/research/compose-repro.json runs/research/spans-repro.json runs/research/pending-repro.json
~~~
