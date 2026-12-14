# 可持久化的 Qwen 兼容孢子结构迁移

日期：2026-11-21。

## 目的

当前完整 `SPORALayerReplacement` 使用独立的注意力、绝对位置表和前馈计算，整层替换会改变 DeepSeek 原语言函数。本轮先把结构归属迁移与计算函数替换分开：让原生 Qwen2 层由 `SPORAPretrainedBlock` 持有，同时保留原始 RoPE、GQA、RMSNorm、SwiGLU 和 KV 缓存协议。

## 实现

- `IntegratedOpenBase.migrate_pretrained_blocks(indices)` 支持按层迁移，并记录已迁移层。
- 集成检查点新增 `compatible_layers` 元数据；重载时按元数据重建兼容包装，不复制冻结底座权重。
- 运行时保存和在线写入会保留该结构元数据，避免状态保存后退回原始层。
- 现有完整孢子替换层仍按原方式保存，兼容层与完整替换层不能重叠。

代码：

- `spora/integrated_open_base.py`
- `spora/integrated_checkpoint.py`
- `scripts/migrate_qwen_compatible_checkpoint_20261121.py`

## 隔离候选

候选检查点：`runs/qwen-compatible-persistent-v2/integrated.pt`。

- 完整孢子替换层：第 6、12 层。
- Qwen 兼容孢子包装层：其余 26 层。
- 位置编码迁移为 768 个位置的孢子位置表，表由原始旋转位置系数初始化。
- 迁移前、迁移后和全新进程重载后的三组普通中文贪心生成逐词元完全一致。
- 兼容层元数据保存为 26 个层号，位置表长度也写入检查点，重载后两者完全恢复。

结果：`runs/qwen-compatible-persistent-v2/result.json`。

## 边界

本轮证明的是结构迁移、保存和恢复的函数保持，不证明中文能力提升，也没有把候选切换为正式检查点。下一步是在这条全层兼容骨架上只替换一个内部计算部件，加入零初始化孢子状态路径，并用独立中文、多轮对话、记忆换值和缓存一致性共同验收。
