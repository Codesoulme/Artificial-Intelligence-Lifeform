# 底座、窗口与原生残差连续对照

日期：2026-11-23。

## 本轮目的

在保留原始 Qwen2 语言骨干的候选上，继续区分中文对话失败究竟来自有限注意力、记忆读出强度，还是 DeepSeek 底座与训练目标本身。所有候选均没有改写基础权重；不合格候选不进入正式检查点。

## 结果

| 实验 | 结果 | 结论 |
|---|---:|---|
| 完整预填充 + 有限生成窗口，长提示 | 0/12 | 不能修复关系、日期和格式承接 |
| 普通窗口与完整预填充，短提示对照 | 均 1/12 | 预填充裁剪不是主要瓶颈 |
| 两层零初始化残差，256 步 | 1/24；C-Eval 24；记忆 32/32 | 能改变局部输出，但出现语言回退 |
| 同路线加入有限教师回放，512 步 | 1/24；C-Eval 22；记忆 32/32 | 约束不足以防止分布回退，继续加步数没有价值 |
| 原生前馈记忆读出从 100% 降至 5% | 短提示和长提示均无变化 | 当前失败不是读出强度主因 |

完整结果：

- `runs/spora-anchored-native-twelve-full-prefill-v1/dialogue.json`
- `runs/spora-anchored-short-control-v1/result.json`
- `runs/spora-anchored-short-dialogue-residual-v1/result.json`
- `runs/spora-anchored-dialogue-teacher-preserved-v2/result.json`
- `runs/spora-anchored-ffn05-short-control-v1/result.json`
- `runs/spora-anchored-native-twelve-ffn05-v1/dialogue.json`

## 决策

1. `SPORALayerReplacement` 整层随机替换继续停用。
2. 原始 Qwen2 语言层、原始注意力协议和原始 KV 状态作为保留载体。
3. 原生残差只作为可回滚研究通道，当前候选不晋级。
4. DeepSeek 分支的主要限制已经从“结构破坏”转为“底座对话先验和中文监督规模”。继续在同一小数据集上增加步数，会优先造成局部过拟合。
5. 下一阶段应采用更适合聊天的语言底座做 SPORA 记忆接入对照，DeepSeek 分支保留用于推理段与结构迁移研究；若继续坚持 DeepSeek，则必须扩充高质量中文对话数据并使用完整词表分布约束，而不是继续扩大结构替换范围。

