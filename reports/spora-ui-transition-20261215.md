# 界面修订、状态干扰与跨进程恢复

2026-12-15。沿用[冻结第 21 层读出](spora-ui-readout-20261215.md)。模型选择文字或目录动作，宿主将单次动作引用映射为固定按钮，并核对显示、声明与提交内容。所有操作为模拟输入。主模型权重与真实经历保持不变。

## 结果

后加的六个场景首轮复现 18/24。四个可切换状态的场景共有八个操作请求，其中五个选对。其余三个在模拟点击前拦下。五个合格请求分别回放成功和失败，十次都按选择显示和提交，三次正确修订。按全部预定分支计为 3/16。重启回放恢复了全部十次操作及其原有结果，三次完成修订，七次保持待处理。重启后复用了已保存的模型选择。

参考 [ReGenUI-Bench](https://arxiv.org/abs/2612.18589) 的成对修订评测，增加操作之后外部状态又发生变化的分支。每条合格请求对应四条路径。下表中的训练为六个额外控件的十二个状态例子。首轮选择固定。

| 修订输入 | 常规分支 | 外部再次改变 | 四条路径全对的请求 |
|---|---|---|---|
| 操作历史和现状 | 3/10 | 5/10 | 0/5 |
| 相同输入并增加训练 | 6/10 | 6/10 | 1/5 |
| 仅现状 | 7/10 | 7/10 | 2/5 |
| 仅现状并增加训练 | 7/10 | 7/10 | 2/5 |

仅使用当前状态时有重复题。按控件和状态去重，八种输入只有五种答对。另取八个新控件，比较同一目录两个相反状态下的动作分差。加入状态训练后，原句式为 12/16，同义改写只有 4/16。该对照需同时拥有两种状态的描述，暂不用于真实交互。

又取八对新动作，各有两种状态与三种新问法。用相同数量的样本比较四次重复与四种训练措辞。重复组为 26/48，多措辞组为 25/48，均无任一控件六问全对。另两组旧请求合计从 25/28 降到 22/28。交换评估候选顺序未改变选择。下一轮需验证模型能否从结果判断当前状态、从目标判断是否需要改变、再找到有效操作，分别统计三个环节。

## 恢复边界

参考[持久执行中的恢复与幂等](https://docs.langchain.com/oss/python/langgraph/durable-execution)，复用现有账本与写入锁。通过初始实例定位一条界面链，核查已归档段、渲染回执、动作声明和版本顺序。恢复时只保留问题摘要，原问题字段为空。待处理动作可由模型上下文读取，调用者得到独立副本。

两个进程共享持久状态，重复请求返回原记录，另一请求不能重复操作同一页，同一动作也不能产生两个不同的后续版本。测试覆盖交错会话、归档、未渲染与过期写入。此处仍需调用方保存初始实例标识。界面账本记录提交内容，外部执行结果由实验提供，未建立真实操作效果的持久确认。默认聊天尚未自动续接。53 项相关测试通过。

## 复跑

先按上份报告生成反馈记录，使用隔离环境。原始记录只留本机。

~~~powershell
.venv/Scripts/python.exe -X utf8 -m scripts.audit_spora_ui_reference runs/research/spora-ui-feedback-v4-20261215.json runs/research/reference-repro.json
.venv/Scripts/python.exe -X utf8 -m scripts.audit_spora_ui_transition runs/research/reference-repro.json runs/research/transition-repro.json
.venv/Scripts/python.exe -X utf8 -m scripts.audit_spora_ui_wording runs/research/wording-repro.json
.venv/Scripts/python.exe -X utf8 -m scripts.audit_spora_ui_resume runs/research/reference-repro.json runs/research/resume-repro.json
~~~
