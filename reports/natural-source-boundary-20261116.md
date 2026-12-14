# 自然文本来源边界

自然文本研究接口此前默认把每条观察标为 `direct`。它不分析内容中的转述和推断，因此调用方未提供来源时，该默认值会把未知来源误记为直接来源，影响持久状态的来源标记及后续决策。

`SporaChat.observe_text` 现在默认使用 `unknown`；预览保留该标记，普通候选规则拒绝其持久化，即使解析器返回 `direct` 且授权门放行。调用方可以显式传入 `direct` 或 `report`，但这个标签是调用方提供的信息，不是模型对证据真实性的验证。`inference` 和 `simulation` 仍按现有规则拒绝。命令行自然文本入口未指定 `--source` 时也使用 `unknown`；显式数字观察 `--observe` 的默认来源仍为 `direct`，保持既有行为。

这是接口边界修正，不是模型学会了识别“听说”，也不能阻止调用方显式给转述标错来源。研究脚本直接调用 `parse_candidate` 和 `observe_candidate` 的隔离路径未统一接入此默认行为；过去依赖 `observe_text` 默认直接写入的实验，如需重跑，应明确提供来源，不能直接与旧结果混同。主体消歧、来源识别、独立事务及长期保持仍需继续研究。

实现及回归检查：`scripts/deepseek_spora_runtime_chat.py`、`tests/test_runtime_chat_persistence.py`；测试覆盖未知来源的预览及无写入、显式报告来源及现有候选规则。没有修改模型权重或个体检查点。
