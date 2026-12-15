# 口语动作：记忆检索、参数更新与执行效果

2026-12-15。冻结 DeepSeek-R1-Distill-Qwen-1.5B，沿用[口语反馈的签名账本](spora-ui-modalities-20261215.md#后续口语反馈撤回)。只回放合成历史，不改变当前版本，不把已经撤回的内容接入实时推理。

## 问题与方法

上次直接写入按钮参数后，旧排序筛选任务从 12/16 降至 5/16。八条确认包含十六次查询，去重后只有四种动作说法。每个短语记录全部有效来源，冲突的映射不参与检索。比较整句更新、[近邻检索](https://arxiv.org/abs/1911.00172)与独立的短语岭回归，参考[持续学习遗忘分析](https://arxiv.org/abs/2612.18964)保留旧题逐例得失。

短语方法使用宿主按三个固定句式拆出两个片段并提供顺序，不等于模型学会了通用分句。精确、字符、向量和短语回归遇到目录原名、没有答案或两个动作重复时沿用初始整句输出。下表仅评动作顺序，不测布局、是否显示或说明正文。

| 方法 | 反馈 8 | 改写 8 | 改写并重组 8 | 旧明确 8 | 旧口语 8 |
|---|---:|---:|---:|---:|---:|
| 原整句 | 1 | 0 | 0 | 8 | 4 |
| 整句更新 | 8 | 1 | 0 | 5 | 0 |
| 精确或字符检索 | 8 | 0 | 0 | 8 | 4 |
| 向量余弦 | 8 | 0 | 4 | 8 | 4 |
| 单短语岭回归 | 8 | 0 | 0 | 8 | 0 |
| 下述反向评分：仅名称 | 4 | 4 | 4 | 8 | 0 |
| 仅反馈说法 | 8 | 8 | 8 | 0 | 8 |
| 名称加说法 | 8 | 4 | 4 | 8 | 8 |

余弦在十六条单动作中答对八条，但相反要求总被归到同一边，旧口语题两对得失抵消。反向评分直接选择每个短语的最高分，不回退。四种说法和四种改写在不同组合中反复出现，不应把重复的组合当成独立语义样本。

## 选项偏差

用[内容无关输入校准](https://arxiv.org/abs/2102.09690)和[位置轮换](https://arxiv.org/abs/2612.17348)复核四选一。名称加说法在校准后答对 19/32，相反要求同时正确 4/16 对，四次轮换均正确为 0/32。将操作逐个展开，用实际 SQLite 输入和输出询问是否符合要求，未经校准时只对 16/48。交换是非选项后均正确的为零。

改用[反向条件概率](https://arxiv.org/abs/2108.04106)。每个候选单独作为前缀，计算同一请求在此前缀下的对数概率之和。只累加请求内的词元，不对操作名、补齐位置或答案字母评分。与四选一相比也改变了输入格式，不能归因于单个因素。

| 单动作 | 前 64 条 | 其中相反要求同时正确 | 最后留出的 16 条 | 留出成对 |
|---|---:|---:|---:|---:|
| 名称 | 41/64 | 12/32 | 7/16 | 2/8 |
| 说法 | 40/64 | 11/32 | 未测 | 未测 |
| 名称加说法 | 46/64 | 16/32 | 9/16 | 2/8 |

预先固定名称与组合两种方式，另起进程重新提取原分数，最大绝对差为零。最后十六条只用于检查迁移，不能证明相反意图的辨别能力提高。所有数据由实验构造，未验证真实用户改意或开放式语言。

## 撤回与执行

依次核对 64、65、72 条历史事件。部分撤销后对应来源消失，同义证据仍在，四个短语仍有支持。用独立重建的 SQLite 动作目录和含重复数值的新输入验证输出。名称加说法在 40 条双动作请求中有 32 条两次执行均符合目标。全部撤回后，恢复初始整句路径，动作和查询输出逐项一致。该检查验证离线重建，不代表活跃进程能自动淘汰过期参数。

下一轮不直接更新默认模型。将口语请求中的否定、比较和前后改意做成最小对照，尝试用有顺序的真实例证校正方向。迁移到未见目录前，先去掉固定句式切分的帮助，并测量每个候选都要推理的成本。

## 重现

先重现上轮的口语反馈。下列脚本默认拒绝覆盖结果。采集及最后一次独立计算需要本地模型和 CUDA。

```powershell
$source = 'runs/research/spora-ui-pointers-20261215'
$spoken = 'runs/research/spora-ui-modalities-20261215/spoken'
$out = 'runs/research/spora-ui-action-memory-replay'
.venv/Scripts/python.exe -m scripts.capture_spora_ui_action_memory $out
.venv/Scripts/python.exe -m scripts.audit_spora_ui_action_memory $source $spoken $out
.venv/Scripts/python.exe -m scripts.audit_spora_ui_action_choice $source $spoken $out
.venv/Scripts/python.exe -m scripts.audit_spora_ui_action_outcomes $source $spoken $out
.venv/Scripts/python.exe -m scripts.audit_spora_ui_action_outcomes $source $spoken $out --verify
.venv/Scripts/python.exe -m scripts.audit_spora_ui_action_channel $source $spoken $out
.venv/Scripts/python.exe -m scripts.verify_spora_ui_action_channel $source $spoken $out
.venv/Scripts/python.exe -m scripts.verify_spora_ui_action_channel $source $spoken $out --replay-only
```
