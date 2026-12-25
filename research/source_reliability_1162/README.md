# SPORA Core · 连续学习与来源可靠度

Windows 可双击 [Run-SPORA-T1162.cmd](Run-SPORA-T1162.cmd)。它使用仓库根目录的 `.venv` 或系统 `python`，也可用 `SPORA_PYTHON` 指定解释器路径。结果写入系统临时目录下独立的 `SPORA-116201-*` 文件夹，窗口会显示完整路径。

从仓库根目录使用 Python 3.11 和 NumPy 2.1.3 运行。关闭优化，使用尚不存在的输出目录，单个种子可能需要约一分钟。程序只处理本地合成数据。

```sh
python -B research/source_reliability_1162/run.py demo-116201 --seed 116201
python -B research/source_reliability_1162/run.py demo-116201 --audit
python -B research/source_reliability_1162/run.py demo-all
```

第一条重跑一个种子的五种条件及七种方法，第二条对现有记录重新计算，第三条复跑全部 12 个种子。Windows 版限制单个进程工作集，实验机另用作业对象限制进程组。其他系统需自行限制资源。若数值库不同，浮点末位可能不同。可用 `--pilot` 在新目录执行单独的预检和旧入口回归。

[对照表和逐步示例](REVIEW.md) · [原始首人](results/run-116201/report.json) · [全部结果](results/summary.json) · [基础演示](../../core/journey/README.md)

首人的输入、前后段和快照直接展开。其余各份 `.json.gz` 为路径到对应 JSON 对象的映射。下面的命令从仓库根目录提取一份并审计，脚本只写固定的六个文件。

```sh
python -B research/source_reliability_1162/unpack.py 116202 unpacked-116202
python -B research/source_reliability_1162/run.py unpacked-116202 --audit
```

每份报告中的 `rows` 保存逐种子分数。`errors` 各项依次为从零起算的消息序号、误写和漏改。`totals` 是各字段之和，个人字节和共享字节按轨迹重复累计，单份成本请查研究报告。
