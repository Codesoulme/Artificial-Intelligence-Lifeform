# 事件论元与触发词条件：研究记录

首轮逐句提取把同一原文中的不同事件混为一组，不能检查“谁参与了哪一次事件”。查阅后续方案时，以下工作提供了可用的任务定义，不能直接将其论文结果当作本项目的成绩：

- [What the Role is vs. What Plays the Role，AAAI 2021](https://doi.org/10.1609/aaai.v35i16.17720) 将论元抽取和角色识别组织成双问答；FewFC 的问答转换版增加了标记，不能将其偏移直接用于原始文本。
- [Event Extraction by Answering (Almost) Natural Questions，EMNLP 2020](https://aclanthology.org/2020.emnlp-main.49/) 使用事件和角色条件提问、抽取文本答案；其任务及语言条件与本项目不同。
- [Multi-Sentence Argument Linking，ACL 2020](https://aclanthology.org/2020.acl-main.718/) 将触发事件与论元关联作为明确任务；跨句证据与文本中完全没有答案需要分别处理。
- [Document-Level Event Argument Extraction by Conditional Generation，NAACL 2021](https://aclanthology.org/2021.naacl-main.69/) 讨论文档级事件和共指；生成式英语实验不是中文小模型效果的证明。
- [GENEVA，ACL 2023](https://aclanthology.org/2023.acl-long.203/) 区分少样本与未见事件类别，提醒我们分别报告已见和未见事件、角色。

## 设计决定

先给模型人工标注的事件触发词和类型，以每个事件为单位输出关联的 `(角色, 原文起止)`，对不同触发词分别评分。因底座为因果解码器，触发词之前的位置不能单靠原始字符隐藏状态看到后面的触发词；小头须显式融合触发词表示。保留无需条件的句子级基线，按句子哈希分组，避免原句重复跨训练与开发；官方测试数据只在固定方案后使用。

先用与首轮相同训练数据和预算检查词元内位置信号是否改善边界，再单独训练带触发词条件的头。条件头的指标必须标注“人工触发词”，不能当作自主发现事件的结果。FewFC 未标注的论元不必然表示原文无答案，模型没有提出候选也不能证明事实缺失。自然对话、否定、猜测、来源、主体归属和写入需要单独标注与验证。
