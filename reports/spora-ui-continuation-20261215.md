# 重启后使用历史：沿用、切换和改意

2026-12-15。冻结 DeepSeek-R1-Distill-Qwen-1.5B，限定排序与筛选两个目录。仅研究分支，未接入默认入口。所有用户点击、确认和问题均为合成，SQLite 查询实际执行。

## 为什么要做

[动作记忆实验](spora-ui-action-memory-20261215.md)靠固定句式切分并提供顺序，相反要求仅 2/8 对同时正确。本次直接给完整的单次后续请求，不切分句子。宿主仍提供两个合法候选、上一次已执行的动作及其结果，不能据此推断模型已能在开放目录中自行定位任务。

参考 [ReGenUI-Bench](https://arxiv.org/abs/2612.18589) 的保持与反转对照、[LongMemEval](https://arxiv.org/abs/2410.10813) 的更新与跨会话测试、[反向条件评分](https://arxiv.org/abs/2108.04106) 和[持续核岭回归分析](https://arxiv.org/abs/2612.18964)。本轮不以保存成功代替理解正确。

## 从执行到恢复

1. 先在四个根会话执行升序、降序、保留正数、保留负数，签名保留操作、回执及输入输出。新进程按根恢复，不重新点击。
2. 只接受有效、成功、未撤回且与目录一致的回执。使用证据的界面修订在实际写入锁内再检查账本链头。若此时已撤回、已推进或文件消失，则拒绝过期提案。该检查用于研究路径，不改通用会话的默认行为。
3. 对每条请求构造相反的两种前情。相对要求应随前情变，明确要求应当保持。再交换用户要求，四个分支全对才算一组通过。
4. 每个分支复制起始账本，按预测生成下一版、渲染、点击并查询另一批数据。核对父动作、结果、请求摘要、显示、签名和预期数据。独立进程重开 144 条基线分支、96 条模拟确认和 48 条学习后分支。恢复一致只说明按预测执行，预测本身可以错。

本地签名和原始文件共同保管，不是外部信任根。基线复算读取保存的分数，不重复运行 GPU。

## 模型有没有用对历史

基线逐个给操作打分，分数取整句请求的条件对数概率。288 次候选评分约 17.2 秒，含模型加载。下表为第一批 48 条。

| 输入方式 | 依赖上次 32 | 明确指定 16 | 四分支全对 12 |
|---|---:|---:|---:|
| 不给历史 | 16 | 10 | 1 |
| 给上次结果 | 17 | 6 | 0 |
| 再提示候选是保持或切换 | 17 | 8 | 2 |
| 根据成对确认拟合独立读出 | 22 | 7 | 2 |

从 96 次已核实的模拟选择中提取目标。每个完整请求对应两个上次结果，组成一条训练样本。仅用冻结骨干第 21 层整句加权表示及目录，输出两个条件分数，按已签名的上次操作效果选用其中一项。不给历史的对照取两项均值。

在单独留出的 48 条上，无历史为 24/48；读取历史后为 30/48（相对 16/24，明确 14/24）。相同要求在相反历史下都答对的为 10/24 对。四分支全对仍为 0/12。此处的留出集不再用于后续独立验收。

## 参数随经历增长

单独实验使用归一化向量和固定正则项。每次加入一对不同回执，扩展核矩阵的 Cholesky 因子，求解每个样本的两个系数。读出会保留样本表示，内存随条数增长，因子占用为平方级。它与前述固定宽度线性头不同，不改变语言骨干，也不是自动扩展主网络。

| 经历对 | 系数 | 保存字节数 | 第一批 48 | 留出 48 | 留出四分支全对 12 |
|---|---:|---:|---:|---:|---:|
| 8 | 16 | 101752 | 25 | 29 | 0 |
| 16 | 32 | 202496 | 31 | 32 | 3 |
| 32 | 64 | 407104 | 29 | 32 | 1 |
| 48 | 96 | 615744 | 29 | 31 | 0 |

每次追加均与整批线性方程独立重算，最大分差约 1.01e-12，符号一致。跨进程逐项核对四份参数和来源。排除首个回执后，依赖它的一对样本一起失效，剩余预测与从未加入这对样本的重建一致。全部排除后不产生决策。这是离线排除对照，不是自动消费真实用户撤回。增量方案只测了预测，未执行它的界面分支。

16 对到 32 对时，留出组修正八条同时退化八条；32 对到 48 对又修正七条退化八条。不能根据同一批数据挑选 16 对版本发布。下一轮优先验证新目录、未配对的自然反馈、部分冲突和无证据时的行为；预先固定回归组，记录每次更新前后的具体错误及恢复成本。

## 复跑

需要本地骨干与 CUDA。使用新的输出目录，每条命令独立启动进程。

```powershell
$out = 'runs/research/spora-ui-continuation-replay'
.venv/Scripts/python.exe -m scripts.audit_spora_ui_continuation $out --prepare
.venv/Scripts/python.exe -m scripts.audit_spora_ui_continuation $out
.venv/Scripts/python.exe -m scripts.verify_spora_ui_continuation $out
.venv/Scripts/python.exe -m scripts.verify_spora_ui_continuation $out --verify
.venv/Scripts/python.exe -m scripts.audit_spora_ui_transition_learning $out confirm
.venv/Scripts/python.exe -m scripts.audit_spora_ui_transition_learning $out capture
.venv/Scripts/python.exe -m scripts.audit_spora_ui_transition_learning $out train
.venv/Scripts/python.exe -m scripts.audit_spora_ui_transition_learning $out verify
.venv/Scripts/python.exe -m scripts.audit_spora_transition_bank $out
.venv/Scripts/python.exe -m scripts.audit_spora_transition_bank $out --verify
```
