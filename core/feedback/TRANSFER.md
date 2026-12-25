# 接着同一名个体学习，旧经验还值得信任吗

从[连续学习演示](../journey/README.md)遇到错误多数的个体出发，先重建[前一段 96 步](TIME.md)，再经历 96 步。没有从不同个体挑选最好的阶段拼接。默认例子保留三条尚未核实的消息，重启后继续处理。

## 离线复现

在 `core` 目录执行。测试使用 Python 3.11.9、NumPy 2.1.3。选用尚不存在的输出目录，保持断言开启。不同数值库可能导致严格的浮点或快照校验失败。

```sh
python -B check.py
python -B feedback/transfer.py run-change --index 0 --branch change
python -B feedback/transfer.py run-steady --index 0 --branch steady
```

把 `--index` 换为 1 和 2，并更换输出目录，即可复算另外两名个体。每次运行会依次启动三个工作进程。第一个保存第 50 步的现场，第二个从中恢复，第三个从起点连续复算，同时重跑固定沿用、清零和直接分数表。`change` 还会复核该编号的 T1151 全部对照。`Research criteria met: False` 表示复现成功但能力未达标。

编号 0 反转时可直接读[前 50 步与快照](transfer_before.json)、[后 46 步与末态](transfer_after.json)、[逐项错误](transfer_errors.json)。命令还会生成 `comparison.json`、`public.json`、`checkpoint.json` 和含模拟回执的 `remaining.json`。核对所用的旧双网参数见 [time_weights0.json](time_weights0.json)，随后改用 [context_weights0.json](context_weights0.json) 内的 `context`。状态记录权重摘要，原始权重独立保存。

|规律|主法后 48 步合计|固定沿用|清零|同规则直接分数表|
|---|---:|---:|---:|---:|
|保持|112/144|113/144|113/144|112/144|
|反转|111/144|110/144|111/144|111/144|

四层个人参数保存方向。外部程序负责选址、核实调度、回放和门控，模拟器给出传感信息和三步后的答复。清零只针对一个环境标量。系统知道阶段边界，仍要自己估计规律是否改变。各分支前半段共享，样本只有三名个体。直接表和四层共用同一个预测器，不能从这里推断四层有优势。早期独立对照另见[五种方法](../journey/RESULTS.md)。

- [T1151 信任权重](REVIEW_1151.md)与[算法](trust1151.py)记录正向迁移和误用旧经验的代价。
- [T1152 分支实测](REVIEW_1152.md)与[四层接续程序](live1152.py)保留未通过项以及[首次计分错误](FAILURE_1152.md)。
- [T1153 复算与资源](REVIEW_1153.md)对应[命令行入口](transfer.py)。这些合成任务没有验证自然语言理解或 AGI 潜力。
