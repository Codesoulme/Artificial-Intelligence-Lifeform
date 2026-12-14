# DeepSeek 的 SPORA 结构函数保持基线

2026-12-14。本轮开始区分“有 SPORA 结构”和“SPORA 结构已经产生有效记忆读取”。

## 旧检查点为什么不能做 parity

现有 `deepseek-spora-memory-output-integrated-v5-20261111` 绑定当前 DeepSeek
权重 SHA，但 metadata 还包含：

- 第 5/17 层 NativeSPORAMemoryReader；
- 第 6/12 层训练后的结构替换；
- 17 值输出适配器。

因此关闭记忆时也不能期待与原始 DeepSeek 逐字等价。实测四题逐字一致为 `0/4`，
其中两题退化成 DeepSeek 公司介绍。这个检查点只能说明旧结构替换存在，不能作为
函数保持基底。

## 新结构基底

迁移器做了两项修复：

- 从脚本直接运行时补齐仓库 `sys.path`；
- 同时支持 `MemoryOutputAdapter` 和 `MemoryReplyAdapter`。

使用迁移器从旧检查点提取个体状态、Native reader 和输出头，丢弃第 6/12 层结构替换，
生成：

```text
runs/research/deepseek-spora-structural-functional-v1/integrated.pt
```

结构：

```text
base SHA       = 58858233513d76b8703e72eed6ce16807b523328188e13329257fb9594462945
memory layers  = 5, 17
memory width   = 90
reader strength = 0.5
current matrix = [1, 90, 90]
history pages  = 1
output adapter = MemoryOutputAdapter(17 values, rank 32)
structural replacements = none
```

## 函数保持

新增 `load_structural_free_chat`，并给 `free_answer` 增加显式
`structural_memory=False/True` 开关。默认关闭。

无记忆 parity 使用四题、greedy、64 token：

```text
exact_equal = 4/4
```

四题包括 self-state、观点、算术和短句。此时结构路径与原始 DeepSeek 输出逐字一致。

## 激活 current memory

同一结构检查点、同一 greedy 设置，比较 inactive 与 active：

```text
questions        = 5
changed_answers  = 1
assistant boilerplate = 0 -> 0
obvious loops    = 0 -> 0
character median = 73 -> 73
```

五个问题中：

- “平静还是混乱”不变；
- 算术不变；
- 秋天短句不变；
- 底座权重问题不变；
- 只有“一个人改变自己的想法”发生轻微措辞变化：

```text
inactive: ...准确和有用的信息...
active:   ...准确和有帮助的信息...
```

变化没有事实增量，也没有改善问题回答。因此只能证明 reader 确实连接到了生成路径，
不能证明 current memory 已被语义化读取。

## 当前结论

1. 新检查点是第一个可验证的 DeepSeek + SPORA “函数保持结构基底”。
2. 旧结构替换检查点不应再作为 parity 或普通语言能力对照。
3. Native reader 能在激活时改变输出，但无查询桥接时只会产生轻微措辞扰动。
4. 默认自由聊天仍使用原始 DeepSeek；结构记忆只在显式研究开关下启用。
5. 后续桥接证明地址选择、value readout 和多 token 输出可以分开验证。

## 查询到地址桥接

在新结构检查点上冻结主体，使用 `PooledAddress` 训练 question-only 地址头：

```text
train templates = 18
held templates  = 2
novel templates = 2
keys             = 64
steps            = 1500
```

地址选择结果：

```text
train both address accuracy = 1.000
held both address accuracy  = 1.000
novel both address accuracy = 1.000
```

这证明新结构检查点的第 6/18 层特征仍能支持编号到记忆地址的映射，且不依赖旧
第 6/12 层结构替换。

## 地址之后的 readout 校准

初始抽查直接把原始 state 的 `unknown=16` 当作值，并把旧输出头未训练的值
当作期望，因此那次 `0/8` 是评估错误，不是有效失败。

重新做三层隔离：

1. 先只在可写值 `0..7` 上训练输出头，24 个 value/prompt 组合 top-1 为
   `24/24`。
2. 再把值写入受控 current state，并验证 `native_read` 与受控值一致。
3. 最后训练最多 4 步的 `MemoryReplyAdapter`，覆盖完整值 token 序列。

结果：

```text
address bridge held/novel both-address = 1.0
single-step value top-1                = 24/24
controlled generation, 8 keys           = 8/8
controlled generation, 16 keys          = 16/16
controlled generation, 32 keys          = 32/32
```

生成时使用 `memory_output_gain=16`；低增益或旧输出头会让语言模型把已选值的
首 token 带偏。`unknown=16` 仍然保持不可当作正常值使用。

这说明当前数值记忆链路已经闭环；但评测仍是受控 current state、有限 8 个值和
合成编号问法，不等于开放记忆或历史页能力。

## 时间页扩展

在同一个受控 key 上写入旧值和新值，分别使用 current、past、later 显式问法：

```text
keys              = 8
modes             = current, past, later
templates/mode    = 2
questions         = 48
key_correct       = 48/48
answer_correct    = 48/48
```

`/memory` 显式入口现在按问题中的时间标记选择 current、past 或 later，再把 selector
地址传给对应记忆页。时间选择仍是显式词面路由，不是通用语义理解；历史页、未知值、
改名和开放问法仍需要独立验证。

## Unknown、自然问法和姓名

unknown 门在 32 个全新 current state 上验证：

```text
memory_value = unknown
answer       = null
passed       = 32/32
```

没有记录的 key 不会进入语言生成，也不会被输出头强行变成某个值。

使用 8 个未训练自然问法测试编号对象：

```text
key_correct    = 8/8
answer_correct = 8/8
```

姓名到编号的第一轮没有覆盖：原 selector 在 8 个姓名题上 `key_correct=0/8`。
把现有姓名训练问法加入 selector 后，训练/开发/新问法 both-address 仍为 `1.0`，
独立姓名复测达到：

```text
key_correct    = 8/8
answer_correct = 8/8
```

因此姓名失败是覆盖问题，不是 reader 或输出头问题。姓名与时间组合、未知姓名、
跨语言别名仍未验证。

在姓名 selector 上继续测试姓名 × 时间页：

```text
names             = 8
modes             = current, past, later
templates/mode    = 2
questions         = 48
key_correct       = 48/48
answer_correct    = 48/48
```

这说明姓名映射和时间页选择可以叠加，但仍是固定 8 个姓名、受控两事件 state 和
显式时间词，不代表未知姓名或开放语义。

姓名 selector v2 另外写入 `known_names` 元数据。即使受控 state 已包含 8 个有效值，
6 个未注册姓名仍全部返回：

```text
entity_known = false
memory_known = false
answer       = null
passed       = 6/6
```

未知姓名不会进入 address selector，也不会因为 selector 猜测某个 key 而冒认已有值。

## 产物

- `scripts/migrate_spora_memory_to_qwen.py`
- `scripts/deepseek_spora_runtime_chat.py::load_structural_free_chat`
- `scripts/audit_deepseek_spora_structural_parity.py`
- `scripts/evaluate_deepseek_structural_memory_smoke.py`
- `scripts/train_deepseek_structural_address_bridge.py`
- `scripts/evaluate_deepseek_structural_address_generation.py`
- `scripts/train_deepseek_structural_all_values_output.py`
- `scripts/train_deepseek_structural_reply_output.py`
- `scripts/evaluate_deepseek_structural_unknown_gate.py`
- `scripts/evaluate_deepseek_structural_natural_questions.py`
- `scripts/evaluate_deepseek_structural_renamed_entities.py`
- `scripts/evaluate_deepseek_structural_named_temporal.py`
- `scripts/evaluate_deepseek_structural_unknown_names.py`
- `runs/research/deepseek-spora-structural-functional-v1/integrated.pt`
- `runs/research/deepseek-spora-structural-parity-v2.json`
- `runs/research/deepseek-spora-structural-memory-smoke-v1.json`
- `runs/research/deepseek-spora-structural-address-bridge-v1/result.json`
- `runs/research/deepseek-spora-structural-address-generation-v1.json`
- `runs/research/deepseek-spora-structural-reply-output-v1/result.json`
- `runs/research/deepseek-spora-structural-address-generation-32v1.json`
- `runs/research/deepseek-spora-structural-unknown-gate-v1.json`
- `runs/research/deepseek-spora-structural-natural-questions-v1.json`
- `runs/research/deepseek-spora-structural-renamed-entities-v2.json`
- `runs/research/deepseek-spora-structural-named-temporal-v1.json`
- `runs/research/deepseek-spora-structural-unknown-name-v1.json`
