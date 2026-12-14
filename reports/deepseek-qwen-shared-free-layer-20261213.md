# DeepSeek / Qwen 共享自由表达与经验层

2026-12-13。为避免把 Qwen 分支的成功误当成最终骨干决定，本轮把自由表达、聊天
模板规范化和行为经验账本提取为共享能力，并首次接入 DeepSeek 原权重。

## 共享实现

- `spora/chat_template_text.py`：统一处理不同 tokenizer 返回字符串、字符串列表或
  token id 列表的情况。
- `ValueExperienceStore`：记录回答、选择状态、六维观察和后续反馈。
- `value_reflection`：检索相关经验并作为中性回忆消息注入，不是规则。
- Qwen `answer_mode=free`：默认自由表达。
- DeepSeek `SporaChat.free_answer`：绕开有限饮料记忆路由，直接使用 DeepSeek 基座
  自由生成，同时保留孢子检查和经验账本。

## DeepSeek 实际烟测

使用：

```powershell
python -m scripts.deepseek_spora_runtime_chat `
  --free-question "你好，请用你自己的方式介绍一下你最近在做什么。" `
  --max-free-tokens 64 `
  --value-journal runs/research/deepseek-free-smoke-v1/value-experience.jsonl
```

第一条回答原样保留：

```text
</think>

您好！我是由人工智能训练而成。我擅长通过思考来帮助用户解答。如果你还想看，欢迎前往咨询。
```

运行时没有删除 `</think>`，没有替换成模板，也没有质量重写。

第二条在新进程中询问：

```text
你刚才说自己是人工智能，这让你有什么感受？
```

结果为 `value_reflection_used=true`。DeepSeek 回答引用上一条“我是人工智能”，
说明经验账本已跨进程检索到自己的历史回答。两条经验均写入 JSONL。

## 边界

- 这是共享层首次真实接通 DeepSeek，不是完整骨干等价验收。
- 只验证了自由回答、跨进程经验检索和原样输出。
- 尚未对 DeepSeek 与 Qwen 做同提示、同经验、同评测集的系统比较。
- 尚未将 Qwen 当前记忆残差位置逐步迁移到 DeepSeek。

## 下一步

1. 固定一组同提示集，Qwen 和 DeepSeek 都使用 `free` 模式与同一份空经验账本。
2. 第二组使用同一份已有经验账本，比较两边对自身历史的引用。
3. 第三组接入同一孢子记忆事实，比较普通聊天与读取答案。
4. 再决定是否迁移具体残差层和输出适配器。
