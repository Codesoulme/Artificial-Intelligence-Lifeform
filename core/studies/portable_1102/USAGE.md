# SPORA 离线研究包 T1102

此包仅用于小规模合成实数控制研究。没有联网、对话、执行设备操作或自动保存功能。用 Windows 实验环境中的 Python 和 NumPy 即可。将本压缩文件加入 Python 模块路径，保留压缩格式即可导入。示例在文件所在目录运行。

```python
import sys
sys.path.insert(0, 'spora_control_1102.zip')
from spora_control import Learner

points = [(x, u) for u in (-1, -1/3, 1/3, 1) for x in (-0.6, 0.35)]
base = Learner(points, [x + u for x, u in points], model='net0')
visit = [(-.7,-1),(-.1,-1/3),(.2,1/3),(.65,1)]
current = base.visit(visit, [x - u for x, u in visit])
blob = current.snapshot()
loaded = Learner.restore(blob)
print(loaded.choose([.3, -.2], [.1, .5]))
```

`net0`、`net1`、`net2` 为三份冻结的小型神经映射。`poly` 使用明确的二次特征。首批八对读数和控制量需要八个准确结果。之后每次回访提交四对和四个实数反馈，返回新的单人对象，原对象保持不变。读数范围为 −0.75 到 0.75，控制量范围为 −1 到 1。返回序号 0、1、2、3 依次对应 −1、−1/3、1/3、1。`location` 给出当前采用的内部位置，0 对应初始规律，其他三个位置按需启用。反馈模型假设后续独立测量标准差为 0.12。

`snapshot()` 返回单人的本地字节串。恢复须使用同版本、同一份权重归档。仅使用可信来源的状态，字段检查不提供防伪保证。位置用满后不会主动扩容。相近变化容易被当成旧规律，对新规律也可能混写。此包不包含四层主干和任何用户经历，不用于正式决策。
