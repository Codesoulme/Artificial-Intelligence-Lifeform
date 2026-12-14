# FewFC 来源与数据核查（2026-11-27）

## 结论与位置

FewFC 是中文金融领域句子级事件抽取数据，可用于研究事件类型、触发词及其论元。官方数据已下载到 `D:/SPORA/runs/research/fewfc-20261127/`，包含 `original/`、`rearranged/`、`partial/`、`Event_Definition.pdf`、`README.md` 和 `LICENSE.txt`。本次没有训练或生成转换后的数据。下述统计为只读扫描结果，不代表标注语义正确性已得到人工验证。

## 来源、版本和许可

- 官方仓库：[TimeBurningFish/FewFC](https://github.com/TimeBurningFish/FewFC)，固定提交 [`ec6cac90238c04b45d4512a695ee6375fc72af2f`](https://github.com/TimeBurningFish/FewFC/tree/ec6cac90238c04b45d4512a695ee6375fc72af2f)，提交时间 2021-09-02。通过 GitHub 固定提交归档下载；39 个文件的 Git blob SHA-1 与该提交的递归文件树逐项一致，总计 84,051,337 字节。
- [官方 README](https://github.com/TimeBurningFish/FewFC/blob/ec6cac90238c04b45d4512a695ee6375fc72af2f/README.md) 称由中国科学院自动化研究所 NLP 组发布、招商银行收集，内容来自互联网新闻及上市公司公告，也用于 CCKS 2020 评测；列出 10 类事件和 8,982 条句子。
- [官方许可证](https://github.com/TimeBurningFish/FewFC/blob/ec6cac90238c04b45d4512a695ee6375fc72af2f/LICENSE.txt) 和 README 指定 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。再分发需按许可保留署名、许可与免责声明、标明修改，并遵守适用的相同方式共享条款。README 要求引用 Zhou 等 AAAI 2021 论文 *What the role is vs. What plays the role: Semi-supervised Event Argument Extraction via Dual Question Answering*，完整 BibTeX 见本地 README。
- 仓库给出数据集许可，但没有逐条文章的来源、原文授权链或个人信息清理证明。不得据此推断每篇底层新闻均获得额外授权，公开再发布、商业使用及衍生数据共享前应结合许可与来源权利审查；本文不是法律结论。
- 本地 `README.md` SHA-256：`6476836b944e5059d9efed84921a73cbf98b5eafc7ad074e4c6faaf9a3fdb1db`；`LICENSE.txt` SHA-256：`bae5ccc863235f984a52c07d011e48a86c0c12f923be2dedd8624c7abdc22c6c`。

## 实际格式与跨度

`original/*.json` 和 `rearranged/*.json` 是 UTF-8 编码的 **JSON Lines**，每行一个对象，尽管扩展名是 `.json`；不是一个顶层 JSON 数组。字段为 `id`、`content`、`events`；每个事件包含 `type` 和 `mentions`，后者每项有 `word`、`span: [start, end]`、`role`。角色 `trigger` 是触发词，其余是事件论元；同一句可有多个事件，同一角色可出现多次。具体含义应参考仓库的 `Event_Definition.pdf`，不要仅凭英文名称推断人物或机构身份。

原始记录的跨度以该行 `content` 的 Unicode 字符位置为准，**从 0 开始，左闭右开**：`content[start:end] == word`。保留原始文本原样解析；任何空白清洗、Unicode 规范化或插入标记都需要重新建立位置映射；字节偏移、UTF-16 单元及模型分词位置不能直接混用。建议逐事件输出 `(事件类型, 触发词范围, 角色, 论元范围)` 并保留原句与事件内关联，先排除 `trigger` 再把其他项作为论元；不要用 `find(word)` 重定位，因为相同文本可能多次出现。

只读扫描 `rearranged` 四份文件的全部 53,177 条 mention，范围与原文切片均一致（0 处不一致）；12,890 个事件均恰有一个触发词。另扫描 `original` 六份文件，所有 mention 切片也一致。校验只保证字符串与位置一致，不保证标签完整或语义正确。

## 划分和角色

`rearranged` 四份互不交叉的记录标识合计 8,982 条；事件数和 mention 数包括触发词：

| 相对路径 | 句子 | 事件 | mention | 事件类别 |
|---|---:|---:|---:|---|
| `rearranged/train_base.json` | 2,732 | 4,682 | 20,289 | 质押、投资、股份股权转让、减持、起诉 |
| `rearranged/test_base.json` | 1,821 | 3,320 | 13,651 | 同上五类 |
| `rearranged/train_trans.json` | 820 | 895 | 3,459 | 收购、判决、中标、签署合同、担保 |
| `rearranged/test_trans.json` | 3,609 | 3,993 | 15,778 | 同上五类 |

在上述四份中观察到的 18 种论元标签及出现次数：`amount` 1,009、`collateral` 3,428、`date` 4,880、`institution` 795、`money` 2,199、`number` 1,227、`obj` 3,548、`obj-org` 6,095、`obj-per` 774、`proportion` 2,308、`share-org` 390、`share-per` 25、`sub` 3,723、`sub-org` 5,016、`sub-per` 1,269、`target-company` 2,561、`title` 508、`way` 532。另有 `trigger` 12,890 次。标签既有参与方，也有时间、数值和其他要素；若实验仅关心参与者，应先明确事件条件下的标签映射，不应把全部角色等同于人名。

`original` 是官方 CCKS 划分，计数如下：`train_base.json` 2,732；`dev_base.json` 1,821；`train_trans_2_type.json` 653；`dev_trans.json` 730；`train_trans_5_type.json` 820；`test_trans.json` 2,879。两份 base 文件与 `rearranged` 对应 train/test 字节相同；五类目标训练集也字节相同。两类训练集是另一阶段的部分数据，不能把所有文件直接相加。README 称目标域 dev 与 test 是重排测试集的组成部分。

`partial/FewFC-0.01/`、`FewFC-0.05/`、`FewFC-0.1/` 是论文的 AE/RR 问答处理版本。作者说明先将当时部分数据按 8:1:1 划分，再保留训练部分的 0.6 为未标注数据，并按目录比例选取有标注数据；这些比例不应理解为上述原始四份文件的简单百分比。各比例下 train AE/RR 行数分别为 270/244、1,381/1,226、2,807/2,508；各自 dev 为 3,799/3,340，test 为 4,193/3,686，unlabeled 为 17,563/7,920。行是问答样本而非句子。三个版本的 AE dev/test 及两类 unlabeled 文件字节相同；RR dev/test 文件字节不同，不能假设所有内容完全相同。

论文版含 `context`、`question`、`hints`、`role_label` 等字段，文本中插入 `[T]`、`[N]` 标记，位置针对转换后的 `context`。核查 `FewFC-0.01/dev_AE.json`：1,670 个有答案项使用右端点包含的切片 `context[start:end+1]`；2,129 个无答案项的 `answer` 为空且位置为 `(0,0)`。`dev_RR.json` 的 3,340 项使用右端点包含切片。此结论只覆盖所述两份文件，不应将其偏移直接套用于原句或其他文件，也不要把空答案当成位置 0 的真实实体。

## 实验风险与使用边界

- 虽然四份重排文件的记录标识两两不重叠，按 `content` 精确比较仍发现 base 训练/测试间有 84 条不同的重复文本，目标域训练/测试间有 34 条；跨域其他组合也有 2、2、5 条重复文本。计数是不同文本数，不是重复行数。评估可能因重复而偏高，应报告官方划分的结果，并视目的另做去重敏感性分析，保留原始划分供复现。
- `train_base` 有 5 条、`test_base` 有 3 条原句含 Unicode 替换字符 U+FFFD；这是下载内容中的实际字符，切片核对仍通过，但局部文本可能受损。不要静默修补或删除；记录处理规则并评估影响。
- 金融公告和新闻领域、中文句子级语料与目标场景可能存在分布差异；少数标签尤其 `share-per` 稀少。角色与事件有条件依赖，事件可共享触发词或参与者，按句子扁平化会丢失关联。
- 官方重排方案的 `test_base` 实际对应 CCKS 的 `dev_base`；目标域重排测试集也包含原开发部分。不要同时把这些重叠文件当作独立验证集与测试集。原始两阶段训练集也存在复用，实验前需固定方案。
- `D:/SPORA/.gitignore` 已忽略 `runs/`，本次未执行 Git 添加或提交；不要强制添加数据。报告本身位于 `reports/`，是否提交由项目工作流决定。