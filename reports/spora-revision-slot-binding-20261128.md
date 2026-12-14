# 改口后如何保留地点和动作的对应关系

本机试聊中，单层和双循环版都曾把「演出改场地」用到排练上。本轮检验故障发生在定位单项事实，还是把两项写到一起时。In-Context Binding Capacity 用同一组值的不同归属衡量绑定，《Lost with a Map》区分可读取的事实状态和最终行为，AFVE-Bench 单列废弃内容泄漏。 [本机对照](spora-layer22-local-20261128.md) · [In-Context Binding Capacity](https://arxiv.org/abs/2609.30634) · [Lost with a Map](https://arxiv.org/abs/2609.33883) · [AFVE-Bench](https://arxiv.org/abs/2611.10541)

## 对照设置

自行编写设备交接、档案归还、乐团安排和班组活动四个场景，每个包括两个动作、两个旧地点和一个新地点。每对只交换动作的归属，地点词和它们在前文的顺序保持不变。两个场景修改第一项，两个修改第二项。父版、第 22 层版和双循环版接收相同的用户轮次及固定的确认回复。

逐项询问每个动作的地点，再分别测试自由合答、带动作标签的合答，以及直接给出现行安排后的自由合答。合答需要两个值都用在正确动作上，并且旧地点未出现在最终答案。自动评分按同一分句内的动作与地点检查，允许地点先出现，同时独立记录两个现行值是否齐全。生成自然结束作为通过条件。角色交换配对只有两条都通过才计一对。所有组使用贪心解码和 64 新词元上限，逐条核对完整提示的词元。

## 生成结果

| 条件 | 孢子父版 | 只换第 22 层 | 双循环版 |
| --- | ---: | ---: | ---: |
| 分开问，改动项正确 | 8/8 | 8/8 | 8/8 |
| 分开问，未改项正确 | 3/8 | 4/8 | 5/8 |
| 直接合答，两项归属均正确 | 5/8 | 4/8 | 5/8 |
| 要求带动作标签的合答 | 4/8 | 4/8 | 3/8 |
| 给定正确现行状态，合答正确 | 8/8 | 8/8 | 8/8 |
| 两项分开问都正确，直接合答失败 | 1 | 3 | 2 |

按角色交换后两种归属都答对的标准，直接合答分别通过 1/4、2/4、1/4 对。单层版有四次自由合答复述旧地点，其中三次在分开问时已经给出两个正确值。例如把「彩排改到云草厅，演出照旧」拆开问，回答云草厅和鹿桐楼。两项合在一句时，却回答「彩排在明岚馆，演出照旧在鹿桐楼」。父版在未改项也有明显失分，说明问题横跨父结构和循环候选。自由合答的表现随布局与角色配置而变。

共完成 120 次生成，耗时约 208 秒，CUDA 张量峰值约 3.35 GiB。重建个体、权重和评测脚本摘要前后一致，各版逐条输入长度一致。四组题是受控改口，得分只用于定位各环节的故障。 [逐条结果](/D:/SPORA/runs/research/spora-revision-slot-binding-v1/result.json)

## 第 22 层配对训练

采用与评测词汇不重叠的十二组动作和地点，在每组内互换动作，监督当前两项地点的整句，并在首个改变的值词元拉开正确答案和配对答案的分数。两项地点各自参与平衡计算。只更新第 22 层的循环核。评测从保存的权重重新加载到同一个冻结父版，用相同的八段历史生成。*Lost with a Map* 提供状态和回答分开判分的依据，CCOPD 提供对照完整要求与分轮信息的依据，本轮监督使用固定的正确答案。 [Lost with a Map](https://arxiv.org/abs/2609.33883) · [CCOPD](https://arxiv.org/abs/2605.30251)

训练 24 步，累计处理 4,200 个输入词元，训练和回放约 160 秒，CUDA 峰值约 3.40 GiB。梯度全程非零，已核对循环核的 `q_map`、`k_map`、`gate` 和 `bias` 张量确实改变。重新加载后，16 条分问、24 条合答与训练前逐词元一致。自由合答仍是 4/8，有四次复述旧值。权重保存在实验目录，试聊继续使用已有候选。 [训练及后测](/D:/SPORA/runs/research/spora-revision-slot-training-v1/result.json)

下一轮优先测会话工作状态能否分别保留动作和地点。先在冻结骨干上控制两个动作对应的内部状态，以正确配对、对调配对和空状态验证合答是否跟随状态。随后再验证自然改口能否更新对应动作并保留另一项。已有工作状态模块曾出现给不同内置值却逐词元答出同一句的问题，因此先要求换值真的改变输出，并同步跑无关问题及持久记忆回归。 [已有层内读出与换值对照](spora-latent-working-state-20261124.md) · [按需读取及误触发记录](spora-working-state-read-gate-20261124.md)

## 复现

```powershell
.\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_spora_revision_slot_binding `
  runs/spora-composition-late-gates-20-23-24-v1/candidate.pt `
  runs/research/spora-revision-slot-binding-new `
  runs/spora-gelu24-recurrent-layer19-v2 `
  runs/spora-gelu24-recurrent-layer22-v1
```

```powershell
.\.venv\Scripts\python.exe -X utf8 -u -m scripts.train_spora_revision_slot_binding `
  runs/spora-composition-late-gates-20-23-24-v1/candidate.pt `
  runs/spora-gelu24-recurrent-layer22-v1 `
  runs/research/spora-revision-slot-binding-v1/result.json `
  runs/research/spora-revision-slot-training-new
```
