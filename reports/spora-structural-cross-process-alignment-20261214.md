# SPORA 结构记忆跨进程与身份映射校准

日期：2026-12-14

## 本轮结论

DeepSeek-R1-Distill-Qwen-1.5B 的 SPORA 结构路径已经通过三组关键检查：

1. 控制状态写入后，父进程释放模型，新 Python 进程重新加载仍能读取当前、过去和后来值。
2. 规范名、英文/拼音别名和中文别名可以选中同一地址；相似名与关系短语不会借用已知实体。
3. 已知值只按神经读者选中的有限索引渲染规范词，不再由输出头自由漂移到其他饮品或长尾重复。

自由聊天没有加入这层有限记忆约束。结构约束只作用于显式结构记忆查询。

## 发现问题

跨进程首轮表面上是 `9/9`，但逐题审计发现：

- 原生记忆索引 `1` 对应“咖啡”，索引 `2` 对应“牛奶”。
- 旧输出头训练脚本自行使用了另一套词序，结果字段与生成词不一致。
- 部分新措辞虽然答对首词，随后会继续生成无关长文。
- 实体门控使用简单子串匹配，`小林的朋友` 会被误认成 `小林`。
- 英文和拼音别名没有进入有限实体注册表。

这些问题说明“地址选对”和“答案可审计”仍是两个契约，不能只看最终文本是否碰巧包含目标词。

## 外部研究

- [ContextFact, 2026-11-22](https://arxiv.org/abs/2611.29155)：长期会话记忆需要在构造时保留事实上下文，不能只依赖检索选择。
- [MADE, 2026-12-08](https://arxiv.org/abs/2612.12621)：生成前审计应分开目标、来源、渲染顺序和记忆包暴露。
- [SCODEL, 2026-10-20](https://arxiv.org/abs/2610.27637)：同一实体的不同提及应共享规范定义，为别名归一化提供语义层。
- [DejaVuBench, 2026-12-07](https://arxiv.org/abs/2612.10884)：长时程记忆机制仍不稳定，必须用可重放检查约束“记住的经验”。

对应到本项目：

- 不新增第二套自由回答规则。
- 结构记忆保留显式索引、规范词、实体面和来源。
- 输出前先校验记忆索引，再按该索引的规范词渲染。
- 别名进入共享注册表，不靠生成模型猜。

## 实现

新增：

- `spora/value_vocabulary.py`：有限值索引的唯一规范词表。
- `spora/structural_entities.py`：规范名、别名、地址键和关系短语门控。
- `scripts/evaluate_deepseek_structural_cross_process.py`：父进程写入、子进程重载评估。
- `scripts/evaluate_deepseek_structural_alias_names.py`：规范名、别名、相似名和关系短语评估。

修改：

- `scripts/train_deepseek_structural_reply_output.py`：改用规范词表，并记录训练词表。
- `scripts/train_deepseek_structural_address_bridge.py`：加入别名监督和独立 novel 标签。
- `spora/memory_reply.py`：加入已知值精确词序列约束。
- `spora/integrated_open_base.py`：支持显式 `memory_output_tokens`。
- `scripts/deepseek_spora_runtime_chat.py`：结构查询先判实体，再选地址、读索引、渲染规范词。

## 实测

训练与桥接：

- 多步输出头 v2：`24/24` 教师强制序列精确命中。
- 别名地址桥 v3：train `1.0`，held `0.9948`，novel `1.0`。

运行时：

- 跨进程重载：`9/9`，状态游标 `2`，历史页 `1`。
- 别名与拒答：`21/21`。
- 数值当前/过去/后来：`48/48`。
- 命名实体当前/过去/后来：`48/48`。
- 自然问法：`8/8`。
- 未知值门控：`32/32`。
- 未知名称：`6/6`。
- 聚焦单测：`124/124`。
- manifest 校验 v36：8 条形成事实精确，正向路由 `24/24`，反思路由 `12/12`，负向误触发 `0/11`。

实际 `/memory` 入口：

- 当前：`牛奶`
- 过去：`咖啡`
- 后来：`牛奶`
- `Xiaolin`：命中同一个小林地址
- 未写入对象：`unknown`，不进入生成
- 未知名称和 `小林的朋友`：实体未知，不进入地址选择

## 主要产物

- `runs/research/deepseek-spora-structural-reply-output-v2/integrated.pt`
- `runs/research/deepseek-spora-structural-name-address-bridge-v3/selector.pt`
- `runs/research/deepseek-spora-structural-cross-process-v2/result.json`
- `runs/research/deepseek-spora-structural-alias-names-v1.json`
- `runs/research/deepseek-spora-structural-temporal-generation-v2.json`
- `runs/research/deepseek-spora-structural-named-temporal-v2.json`
- `runs/research/deepseek-spora-structural-natural-questions-v2.json`
- `runs/research/deepseek-spora-structural-unknown-gate-v2.json`
- `runs/research/deepseek-spora-structural-unknown-name-v2.json`
- `runs/research/spora-free-chat-runtime-verify-v36.json`

## 边界

- 实体与别名仍是有限注册表，不是开放世界实体链接。
- 关系短语拒绝目前是显式有限模式。
- 跨进程测试只覆盖一个控制地址，但保留了两条历史事件。
- 规范词约束只用于已知有限值的结构记忆查询；自由聊天继续由模型自行表达。
- 当前默认入口仍是显式研究模式，不把有限值约束自动扩大到一般对话。
- 一次不挂结构选择器、关闭形成事实注入的自由聊天仍自称“AI 助手”。这不是运行时附加的角色，而是底座预训练倾向；本轮没有用另一套提示词强行改写它。

## 下一步

1. 把实数写入、命名注册和历史页保存合成一个持久化 profile 流程。
2. 扩建别名与未知名的 held-out 题集，避免训练模板与评估模板重叠。
3. 测试多地址、多轮纠正和跨进程页面增长。
4. 评估结构记忆查询与普通 free chat 在同一进程内切换时的状态隔离。
