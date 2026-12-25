# SPORA Core 研究档案

**[T1154 至 T1157 · 环境提示消失后怎样学习](feedback/PERSONAL.md)**　新增 96 组复算。两次变化后，完整反馈全程比清零多答对 74 题，但切换后的两个短窗口合计少答对 137 题。

**[T1151 至 T1153 · 沿用旧经验还是从头估计](feedback/TRANSFER.md)**　三名个体在两个分支重启后均逐步复现。规律反转后主法与清零同为 111/144，六次均未达到能力要求。

**[T1145 至 T1150 · 旧判断该不该改，经验能否迁移](feedback/REVISION.md)**　新增 132 组复算。只移交一个短期状态，早期迁移判据通过 3/12，绝对能力判据通过 0/12。

**[T1137 至 T1144 · 从误写个体继续 96 步](feedback/TIME.md)**　三份四层个体都能在刷新窗口中途重启。在线混合答对 217/288，固定各半 214/288，前者多误采纳一次。可复算 60 组时间实验及五种延迟条件的理论上界。

**[T1131 至 T1136 · 更新规则与过期读数](feedback/README.md)**　两个离线入口可重算 20 组对照。混合训练提高了连贯误导条件下的成绩，依然未超过线性对照。

**近期交付**　[连续原型](journey/README.md) · [首份逐步记录](journey/TRACE.md) · [五组对照](journey/RESULTS.md)

T1128 至 T1130 贯通建档、迁移、第二技能、冲突、更正、重启和续学。在仓库根目录运行 `python core/journey/demo.py run-1`。加 `--correlated` 并换新目录复现错误多数。

从[本轮状态](STATUS.md)、[决策依据](DECISION.md)和[语言路线](CORE_LANGUAGE_PATH.md)进入。阶段结论限于本地合成任务，不能确认 AGI 潜力。

|要验证的问题|结果与证据|
|---|---|
|重启后能否继续学|[T1102 用法](studies/portable_1102/USAGE.md) 和 [离线包](studies/portable_1102/evidence/spora_control_1102.zip)可独立运行。768 条轨迹恢复一致，换规律仍不达标。包内没有四层主干。|
|快慢更新是否值得|[T1109](studies/stream_1109/REVIEW.md) 比较了单慢、分频和回放。相同答案不能证明额外计算有益。|
|个人参数能否保存更新|[T1116](studies/route_1116/REVIEW.md) 在规范地址上有效，普通表更小且全对。|
|能否理解新说法|[引述](studies/binding_1118/REVIEW.md)、[极性](studies/polarity_1120/REVIEW.md) 和 [组合](studies/state_1121/REVIEW.md) 揭示了输入结构与措辞的影响。|
|错了怎样改|[T1122 首次计数错误](studies/local_1122/FAILURE.md) 与[重跑](studies/local_1122b/REVIEW.md) 一起保留。[T1123](studies/scope_1123/REVIEW.md) 测试相关噪声。|
|如何限制误写|[T1125](studies/lattice_1125/REVIEW.md) 用至多六问识别有限范围。[T1126](studies/restore_1126/REVIEW.md) 暴露预算不足。[T1127](studies/allocate_1127/REVIEW.md) 保住结构组原有正确首选，随机组仍误伤 121 至 133 项。|

## 复验范围

运行 `python core/check.py` 检查发布文件、链接、26 组报告与审计，以及 T1127 判据。它只复算已记录的统计，不重新训练。下载压缩包后在包所在目录按用法运行 T1102，需 Python 和 NumPy。

[早期记录](history/)按目录尾号分卷，含多次尝试与不同系列，编号不表示独立实验次数。[来源清单](sources.tsv)列出 1079 份本地复盘或失败文档的原始摘要，已排除含机器路径等信息的记录。历史文本去掉本地链接，近期 [T1102 至 T1127](studies/) 保留方案、算法、阶段源码和经收据比对的结果。代码中的重复版本用于对照每轮实现。T1118 的姓名指模拟姓名。历史材料可能有后续勘误，应结合时间顺序阅读。

本档案不分发私人经历、封存评测、旧训练权重、原始数组及实验机专用的资源监控和依赖树。历史 `stage.py` 依赖本机环境，不能直接从这个快照重跑。完整旧研发分支可在仓库的 `codex/qwen-chat-backbone` 查阅，外部模型工作与 Core 的证据分开。
