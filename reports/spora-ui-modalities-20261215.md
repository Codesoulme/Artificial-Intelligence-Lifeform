# 文字、交互和混合表达的选择

2026-12-15。冻结 DeepSeek-R1-Distill-Qwen-1.5B，隔离参数。上轮有一半带方向词的文字题被误判为交互。这次让同一组动作分别搭配只解释、只要按钮和两者都要三种要求，按三条都正确计组分。

参考 [Macaron-A2UI](https://arxiv.org/abs/2605.24830) 的混合表达、[Lost in the Middle](https://arxiv.org/abs/2307.03172) 的位置对照和 [Deep Sets](https://arxiv.org/abs/1703.06114) 的置换不变性。这里只研究短请求。未生成或评分解释正文。

## 结果

192 条训练请求使用四个旧控件目录。测试为排序和筛选，含 48 条明确名称和 48 条口语改写。各类共享两个测试句式，训练也只有两组模板。复用[前轮方向参数](spora-ui-layout-pairs-20261215.md)和初始按钮读出，形式选择与结构分开打分。

| 读取方式 | 选择方法 | 形式正确 | 整组三种形式正确 | 整组结构也正确 | 文字题多给控件 |
|---|---|---|---|---|---|
| 位置加权 | 三选一 | 83/96 | 20/32 | 3/32 | 0/32 |
| 位置加权 | 分别判断 | 39/96 | 0/32 | 0/32 | 25/32 |
| 末位 | 三选一 | 73/96 | 10/32 | 0/32 | 22/32 |
| 末位 | 分别判断 | 64/96 | 0/32 | 0/32 | 32/32 |
| 均值 | 两种方法各自 | 32/96 | 0/32 | 0/32 | 0/32 |

位置加权三选一在明确名称组的形式为 48/48，32 条交互里布局正确 16 条，按钮和次序正确 20 条，同时满足形式与结构的有 10 条。对这 10 条的每个按钮各开一次独立会话，20 次临时 SQLite 查询的效果均与声明相符。口语组形式为 35/48，32 条交互中布局正确 11 条，按钮及次序正确 0 条。选成纯文字也算交互失败。

## 位置和改意

固定上述三选一参数，将要求移到句首。两类请求分别为 33/48、28/48。两种位置都正确共 57/96，36 条改变选择。另做分句独立编码、句向量平均的对照，前后各 45/96。分句法对顺序不敏感，遇到改主意的 12 条请求仅 6 条正确。每对共享相同句子而最后要求相反，平均表示无法辨别哪个要求较新。

下一轮保留时间顺序，分开学习有效要求与动作含义。重点验证口语操作、用户改意和同一动作的相反请求。默认版保持原样。

## 重现

三份报告均跨进程复算。复核复用了原实现及采集的特征。单独运行命令可减少显存占用。依赖上轮的初始特征和布局实验目录。

```powershell
$base = 'runs/research/spora-ui-pointers-20261215'
$layout = 'runs/research/spora-ui-layout-pairs-20261215-v2'
$out = 'runs/research/spora-ui-modalities-replay'
.venv/Scripts/python.exe -m scripts.capture_spora_ui_modalities $out requests
.venv/Scripts/python.exe -m scripts.capture_spora_ui_modalities $out controls
.venv/Scripts/python.exe -m scripts.audit_spora_ui_modalities $base $layout $out "$out/pilot"
.venv/Scripts/python.exe -m scripts.audit_spora_ui_modality_position $out "$out/position"
.venv/Scripts/python.exe -m scripts.audit_spora_ui_sentence_modes "$out/sentences"
```

复核时对后三条命令分别追加 `--verify`。
