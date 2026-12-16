# 全部撤回能恢复，中途仍会答错

2026-12-16。第 4 项，合成资料、CPU 离线重放。**逐条撤回第 7 条后出现两次暂时误指，第 8 条后恢复。** 两题是同一语义框架交换姓名，不是两个独立情境。全程 30 条保护样本和当时有效的训练例均未发现退步。这说明只检查保护集、有效例和最终恢复还不够。没有训练语言模型、发布参数或处理私人对话。

## 为什么重算

[角色增补](spora-reviewed-roles-20261215.md)已验证八个快照的许可、重建、保护样本及最终回退。[逐版保护](spora-role-stability-20261214.md)和[配对教学](spora-role-pairs-20261215.md)已经检查过其他材料的中途退步，未逐条核对这批签名撤回。[地点更正](spora-reviewed-recall-20261216.md)已有撤回前答对、撤回后未知及重启一致的联合指标，本次复用它，只增加按获批时是否答对分层的比较。

通过 arXiv 原始摘要核对 [Bemula](https://arxiv.org/abs/2610.18052)、[来源撤回后的主张残留](https://arxiv.org/abs/2612.12564)和[遗忘过程稳定性](https://arxiv.org/abs/2612.13291)。分别借鉴先验证获取、配对考察保留、逐步跟踪中间损失。这里的角色任务只是在冻结 DeepSeek 特征上重新求解分类参数，地点任务是上下文读答，不等于从骨干中删除知识。

## 已签角色反馈

[复核程序](../scripts/audit_spora_feedback_trajectory.py)先重现原八份快照的全部结果，再从待批、同文续签后两个起点分别顺序重放 12 次签署和 12 次撤回。每个方向包含起点共 13 个位置，逐次检查签名、原定有效集、按有效集从头拟合的参数摘要、有效例和保护项。两方向共享材料，不能当成 26 份独立样本。只使用已经签过的历史事件，不生成新许可。

| 方向与读出 | 起点正确 /56 | 终点正确 /56 | 首尾均正确 | 当中曾答错 | 全程最低正确 /56 |
|---|---:|---:|---:|---:|---:|
| 批准，局部参数 | 46 | 46 | 44 | 0 | 46 |
| 批准，最近先例 | 46 | 44 | 40 | 0 | 44 |
| 撤回，局部参数 | 46 | 46 | 44 | 2 | 44 |
| 撤回，最近先例 | 44 | 46 | 40 | 0 | 44 |

第 1、3 题（零起点）均为记录员转交住户说明，目标是第二人。第 6 步局部与最近先例都选第二人，第 7 步最近先例不变，局部分数最高者变为第一人，且仍启用局部读出。第 8 至 10 步局部分数仍偏第一人，但已回退到父版，实际选对。到第 11 步局部分数才重新偏第二人。第 12 步无局部参数。第 7 步的有效集重算也出现错误，不能把原因归结为仍加载旧版本。这个观察不证明其他顺序有相同现象。

[另一算法](../scripts/check_spora_feedback_trajectory.py)直接从预定前缀或后缀选合成例，用双精度最小二乘投影和 Cholesky 分解，逐一比较 26 × 56 个局部判断、近邻对照和是否启用，再复算首尾及中途计数。全部一致。共享特征和标签，并非独立数据复现。

## 地点回答

四个合成社团各两种问法，各组四道撤回题与四道保留题。重启后每种方法各八条均逐词元一致，包括失败。只统计获批时答对且可跟踪的题；不把重启计成新样本。

| 读取 | 撤回目标获批答对 | 其中无反馈时答错或含混 / 截断 | 这些目标撤回后 | 保留对象获批答对 | 其中撤回后仍答对 / 截断 |
|---|---:|---:|---|---:|---:|
| 全量 | 4/4 | 2 / 2 | 4 条截断 | 3/4 | 2 / 1 |
| 定向 | 3/4 | 1 / 2 | 1 条另报错误地点，2 条截断 | 2/4 | 2 / 0 |

定向组撤回后另一条报错在获批时就未明确答对，不计为已获得再失去。没有一条已答对的撤回目标在撤回后明确回答资料不足。全量组少一条保留项写完，不能据此断言有效知识被删除。地点回答只沿用原非盲评码，不重新推断未完成内容。

## 版本和复验

原始两条复验命令在当前工作树因源码摘要变化拒绝。保留旧校验不变。新脚本核对地点版 `57ba6b8` 的审阅文件、角色版 `ba645bc` 的审阅和两份生成记录文件，以及本轮开始时 `0cfcb94` 对应的 Git 文件内容，拒绝额外差异。用当前实现复核历史材料：地点的计划、模型、证据、分词、批次、历史参照、正文边界和评码；角色的特征、审批、参数及预测。属于跨版本结果核对，不是按原环境重新生成。脚本需要本地完整 Git 历史及封存目录。七个模块 48 项通过。指定正式目录仍只有一条缺生成见证的经历、零许可。

```powershell
$env:PYTHONPATH="$PWD/runs/open-base-deps"
$env:PYTORCH_CUDA_ALLOC_CONF='garbage_collection_threshold:0.91'
$result='runs/research/spora-feedback-trajectory-v1-20261216.json'
$pin='04afefb1de61c0ccbe52f14d5aab34119cebf7b18f9e30fab7fdb73a705ab523'
.venv/Scripts/python.exe -B -X utf8 -m scripts.audit_spora_feedback_trajectory $result --verify $pin
.venv/Scripts/python.exe -B -X utf8 -m scripts.check_spora_feedback_trajectory $result $pin
.venv/Scripts/python.exe -B -X utf8 -m unittest tests.test_spora_feedback_trajectory tests.test_spora_reviewed_recall tests.test_spora_reviewed_roles tests.test_spora_feedback_review tests.test_spora_explicit_feedback tests.test_spora_feedback_permission tests.test_spora_reviewed_reminders
```
