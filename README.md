# SPORA

探索从随机初始化的小型神经网络出发，形成可持续学习、保留自身经历并逐步扩展能力的人工生命候选系统。

## Core 持续学习研究

- [T1447](research/active_1447/REVIEW.md) 总反馈量相同，分歧选题和熵选分别覆盖 176、225 处旧错址。两者都可能引入新的遗失。
- [T1446](research/subsets_1446/REVIEW.md) 同馆组合少改解决一个已知冲突，另两次并列触发弃权，各丢掉一次有效纠正。
- [T1445](research/conditional_1445/REVIEW.md) 复查同时改动的两个位置，阻止一次误改也撤回一次真纠正。原证据在两项都撤回后重新出现。
- [T1444](research/peers_1444/REVIEW.md) 跨馆筛选在开发样本上把 35 次误改降到 1 次，重答仍遗失 12 对，未通过保留旧答的要求。
- [T1443](research/repair_1443/REVIEW.md) 逐地址检查反馈在另抽干净题上修正 7 处，成段错误下仍损坏 23 处。
- [T1442](research/trajectory_1442/REVIEW.md) 同用 384 次反馈，平均末段 96 份矩阵比只平均两端多遗失 84、96 对。两端平均也会漏学部分新规则。
- [T1441](research/equal_1441/REVIEW.md) 相同 384 次反馈下，冻结选读在两条题流均未通过预定判据。
- [T1440](research/retest_1440/REVIEW.md) 四个新世界复用原反馈得 71818/73728 对，比逐行高 352 对，比有限扣分低 10 对。共指成段错有一世界回退 12 对。同题重答与另抽问题分别 72596、72526 对，均多用三分之一反馈。
- [T1439](research/votes_1439/REVIEW.md) 末轮按已收反馈逐馆选择读法，六组合计 72266/73728 对，比逐行多 714 对，新得 716、遗失 2。两例目标馆回到基线。
- [T1438](research/soft_1438/REVIEW.md) 有限扣分从逐行的 71552 提升至 71914/73728 对。共指成段错的 952733 仍少 12 对，954797 目标馆的同等回退被其余馆增分掩盖。
- [T1437](research/alias_1437/REVIEW.md) 四个新世界中，强制匹配在交换两灯且成段出错时净增 360 对，改成共指时净减 272 对。干净共指的目标馆从 2988 降到 2304/3072 对。
- [T1436](research/assignment_1436/REVIEW.md) 843639 回退的 12 对源自首灯和末灯读到同处。一一匹配可恢复这 12 对。六种条件合计，按反馈选择后再施加约束，新得 610 对、遗失 32 对。
- [T1435](research/evidence_1435/REVIEW.md) 只凭已选反馈判断是否停用旧读法，每个信道均找出 64 个变化馆。突变成段错从 11892 提高到 11964/12288 对，但静态独立错有一世界比末轮少 12 对。
- [T1434](research/switch_1434/REVIEW.md) 四个新世界中，静态成段错下平均矩阵将遗失从 408 减至 72 对。突变干净组变化馆从末轮 3072 对降至平均 624 对。
- [T1433](research/average_1433/REVIEW.md) 在 T1432 的熵选开发记录上，等权平均 192 与 288 轮矩阵，连续错误组由 11534 升至 12192/12288 对，遗失由 704 减至 24 对。独立错误组末测满分，干净无降。
- [T1432](research/prefix_1432/REVIEW.md) 四个新世界同轨迹比较，熵选第 96 轮在 12 个对照中全胜。192 到 288 轮，独立错误组新得 424 对、遗失 160 对，成段错误组新得 1018 对、遗失 704 对。
- [T1431](research/preregister_1431/REVIEW.md) 按 T1424 原计划在登记前判断新名称。修正后两套干净成绩从 229、226 升至 254、235 对。三档受损两图合计仍分别比直接更新少 12、18、16 与 28、13、1 对。两遍相同，矩阵最大差 0。
- [T1430](research/blindread_1430/REVIEW.md) 九轮 734 个检查点共 751,616 个原预测全部复现。182 份终点各补测 3,072 对，13 份原测验满分的状态均完整恢复 512 个地址，新题也满分。沿用原世界与标记模板，未证明 AGI 潜力。
- [T1429](research/extend288_1429/REVIEW.md) 288 槽终点八分之一受损为 505、512，四分之一为 512、512。第一套前者回落 7 对，后者由 510 升至 512，剩余空间不足以满足加 10 对。数值判据未全部通过。
- [T1428](research/expand_1428/REVIEW.md) 同一轨迹从 96 到 192 轮，三档受损分别提高 13、18、53、42、140、147 对。数值判据通过，不能确定最终上限。
- [T1427](research/equalbudget_1427/REVIEW.md) 同为 96 槽，单次 96 轮在三档受损条件下合计 1334、1337 对，三次多数 32 轮为 713、658 对。未保留多数方案。
- [T1426](research/adaptive_1426/REVIEW.md) 按需复询用了单次约 2.43 倍的反馈，分别占固定三次的 80.9%、81.1%。未通过经济性要求。
- [T1425](research/majority_1425/REVIEW.md) 同为 32 轮，三次取多数的受损组两图合计比单次多 43 至 128 对，反馈总量为三倍。受损槽无放回抽取。
- [T1424](research/robust_1424/REVIEW.md) 原尺度规则干净组 229、226 对，低于直接更新的 250、250。实际先登记再检查新名称，更正后的对照见 T1431。
- [T1423](research/recheck_1423/REVIEW.md) 两次反馈冲突就弃权，约 23% 的更新未执行。每起点四张受损图，八次终点均低于单次。未分离弃权与错误时机的影响。
- [T1422](research/asknoise_1422/REVIEW.md) 每份 32 次反馈随机改错 4 次，熵选从干净的 250、250 对降至 179、196。仍领先对照但未达到容忍要求。
- [T1421](research/picknext_1421/REVIEW.md) 每份 96 次干净反馈，熵选 511、509 对，随机 381、388，首项 389、404。原会话内读回与计划不符，另起进程补测见 T1430。

**[T1420 · 跨进程恢复名称表与在线矩阵，隔离教学和末测](research/stateonly_1420/REVIEW.md)**　学到一半后换进程继续，两套终点状态均与连续学习逐字节一致，独立读回均答对 512/512 对。附[独立复算](research/stateonly_1420/audit.py)和[逐例对照](research/stateonly_1420/results/decisions.json.gz)。

**[T1419 · 取消预置名称编号，在教学中分配记忆地址](research/nametable_1419/REVIEW.md)**　撤掉预置编号后，只登记选中名称在两种条件、两个起点均答对 512/512 对，陌生名均拒答 512/512 次。附[独立复算](research/nametable_1419/audit.py)和[逐例对照](research/nametable_1419/results/decisions.json.gz)。

**[T1418 · 把位置共享和措辞变化分开检验](research/wordspan_1418/REVIEW.md)**　每套用 128 个最终答案从零学习，四种搭配加位置共享在六种表述下均答对 512/512 对。附[独立复算](research/wordspan_1418/audit.py)和[逐例对照](research/wordspan_1418/results/decisions.json.gz)。

**[T1417 · 交叉替换否定词和后半句，定位新读法的作用范围](research/negcross_1417/REVIEW.md)**　不带否定的“就查”在答案会改变的题上只答对 141/392、155/379 对，移除含“就”的双字后两套全对。附[独立复算](research/negcross_1417/audit.py)和[逐例对照](research/negcross_1417/results/decisions.json.gz)。

**[T1416 · 适应初期暂时减弱旧打分，检验灯与盘的误读](research/priorramp_1416/REVIEW.md)**　训练初期逐步恢复旧打分，两套环境在全旧、已适应的新句和混合句中均答对 512/512 对。附[独立复算](research/priorramp_1416/audit.py)和[逐例对照](research/priorramp_1416/results/decisions.json.gz)。

**[T1415 · 从少量最终答案学习新措辞并保留旧句读法](research/newpairs_1415/REVIEW.md)**　每套补充 128 个最终答案后，主组保留了全旧句的 512/512 对，但全新句仅答对 132、140 对，混合句为 187、178 对。附[独立复算](research/newpairs_1415/audit.py)和[逐例对照](research/newpairs_1415/results/decisions.json.gz)。

**[T1414 · 让中文角色选择直接驱动在线记忆](research/textkeys_1414/REVIEW.md)**　熟悉表达重新组合后，两套中文均答对 512/512 对。附[独立复算](research/textkeys_1414/audit.py)和[逐例对照](research/textkeys_1414/results/decisions.json.gz)。

**[T1413 · 从已到达的复核分歧学习如何更正记忆](research/pasttrust_1413/REVIEW.md)**　同环境核实历史把两套原本正确的答案损失从全采信的 120、113 次减至 72、76 次，但只改对 229、204 次，低于全采信的 328、300 次。附[独立复算](research/pasttrust_1413/audit.py)和[逐例对照](research/pasttrust_1413/results/decisions.json.gz)。

**[T1412 · 复核冲突时用下一轮观察给两种记忆加权](research/softproof_1412/REVIEW.md)**　按下一轮普通回执加权后，两套损伤由全采信的 69、65 次降至 22、33 次，但改对数也从 290、319 降至 102、130。附[独立复算](research/softproof_1412/audit.py)和[逐例对照](research/softproof_1412/results/decisions.json.gz)。

**[T1411 · 晚一轮到达的核实能否改善后续回答](research/lateproof_1411/REVIEW.md)**　核实晚一轮到达且不补改已交答案时，无错替换将两套五支含费总成本从 3629、3264 降至 2500.5、2344.75，带错替换为 2601.5、2466.75。附[独立复算](research/lateproof_1411/audit.py)和[逐例对照](research/lateproof_1411/results/decisions.json.gz)。

**[T1410 · 冻结选择规则后允许跳过不值得的核实](research/skipcheck_1410/REVIEW.md)**　新环境中，允许跳过核实把两套五支合计成本从强制组的 2735、2466 降到 2543.5、2255.75，核实次数由各 1920 次降为 1014、979 次，保留了 198/205、173/180 次错答纠正。附[独立复算](research/skipcheck_1410/audit.py)和[逐例对照](research/skipcheck_1410/results/decisions.json.gz)。

**[T1409 · 每十六题只能核实一次时如何选择](research/checkcost_1409/REVIEW.md)**　真实变化与误导合计，学习选择核实的含费成本为 930、912，低于不确定度法的 980、915，第二套只少 3。附[独立复算](research/checkcost_1409/audit.py)和[逐例对照](research/checkcost_1409/results/decisions.json.gz)。

**[T1408 · 相同回执下区分真变化和短期误导的代价](research/mirrorcost_1408/REVIEW.md)**　两种记忆一致才回答时，真实变化与短期误导合计成本为 1350、1344，高于单用局部更新的 1065、1115。附[独立复算](research/mirrorcost_1408/audit.py)和[逐例对照](research/mirrorcost_1408/results/decisions.json.gz)。

**[T1407 · 无变动提示时更正一处环境并保持其余记忆](research/pairedchange_1407/REVIEW.md)**　映射变化后，局部混合到第 40 轮两套均已改对 64/64 个变动位置，末轮保住另 448/448 项，全局衰减末轮也全对。附[独立复算](research/pairedchange_1407/audit.py)和[逐例对照](research/pairedchange_1407/results/decisions.json.gz)。

**[T1406 · 只用每题的最终答案在线更新四个环境的记忆](research/onlinekeys_1406/REVIEW.md)**　只给最终答案，浅层在线更新在第 24 轮两套各恢复 64/64 张表，七层题均为 4096/4096。附[独立复算](research/onlinekeys_1406/audit.py)和[逐例对照](research/onlinekeys_1406/results/decisions.json.gz)。

**[T1405 · 分开检验位置缩放和符号区分训练](research/axiscue_1405/REVIEW.md)**　联合缩放和符号监督后，两套各读对 1088/1088 次，1472 次空白检查均无误报，删除和恢复均通过，浅层加符号监督也全对。附[独立复算](research/axiscue_1405/audit.py)和[逐例对照](research/axiscue_1405/results/decisions.json.gz)。

**[T1404 · 从延迟读回误差学习临时记忆的寻址](research/keylearn_1404/REVIEW.md)**　第四层投影两套各读对 199、223/1088 次，完整表都是 0/32，未超过随机投影的 297、223 次。附[独立复算](research/keylearn_1404/audit.py)和[逐例对照](research/keylearn_1404/results/decisions.json.gz)。

**[T1403 · 用可识别的分数变化标记临时写入](research/shapewrite_1403/REVIEW.md)**　两套模板读出各正确识别全部 640 次已教内容，恢复 32、31/32 张完整表，但未登记输入分别误报 3、4/384 次。附[独立复算](research/shapewrite_1403/audit.py)和[逐例对照](research/shapewrite_1403/results/decisions.json.gz)。

**[T1402 · 从写入前后的答案分数读出新地址](research/readchange_1402/REVIEW.md)**　联合更新后，跨起点读出将两套最终地址正确数从 106、64 提高到 127、92/256，但各恢复 0/32 张完整表，未教位置偏移分别为 272、46/512。附[独立复算](research/readchange_1402/audit.py)和[逐例对照](research/readchange_1402/results/decisions.json.gz)。

**[T1401 · 同一预算下联合更新第二层和第四层](research/jointfast_1401/REVIEW.md)**　相对预算为一时，两套联合写入各恢复 0/32 张完整表，直接记表各为 32/32。附[独立复算](research/jointfast_1401/audit.py)和[逐例对照](research/jointfast_1401/results/decisions.json.gz)。

**[T1400 · 只要求正确选项领先时的写入代价](research/rankwrite_1400/REVIEW.md)**　只要求正确选项领先且允许回放后，两套最大相对偏移降至 4.31 和 23.40 倍，仍超出一倍预算。附[独立复算](research/rankwrite_1400/audit.py)和[逐例对照](research/rankwrite_1400/results/decisions.json.gz)。

**[T1399 · 让四层模型直接读出两个环境的地址](research/directfour_1399/REVIEW.md)**　完整保护时，四层模型原输出在两套中各恢复 32/32 张最终表，七层题各为 2048/2048，直接记表也全对。附[独立复算](research/directfour_1399/audit.py)和[逐例对照](research/directfour_1399/results/decisions.json.gz)。

**[T1398 · 用后续回答学习何时确认](research/answerstop_1398/REVIEW.md)**　首轮错误时，学习法在两套中各正确确认 112、101/128，原门槛为 53、45/128，追问从 356、358 次降至 194、223 次。附[独立复算](research/answerstop_1398/audit.py)和[逐例对照](research/answerstop_1398/results/decisions.json.gz)。

**[T1397 · 让地址概率决定何时追问和问什么](research/askbelief_1397/REVIEW.md)**　最多追问三题时，学习法主动选题使两套完整恢复数达到 115、119/128，逐例同问数的随机法为 68、81/128。附[独立复算](research/askbelief_1397/audit.py)和[逐例对照](research/askbelief_1397/results/decisions.json.gz)。

**[T1396 · 短观察下区分证据不足与推断失败](research/sparseproof_1396/REVIEW.md)**　八轮稀疏观察下，学习法和固定法都解出了全部唯一解，两套分别为 54/54 和 63/63。附[独立复算](research/sparseproof_1396/audit.py)和[逐例对照](research/sparseproof_1396/results/decisions.json.gz)。

**[T1395 · 从回答学习跨环境的地址更新](research/learnupdate_1395/REVIEW.md)**　每个环境观察 12 轮并改错一次回答时，两套各完整恢复 32/32 个新环境，七层题各答对 2048/2048，但初始参数、固定更新和 80 步求解也都满分。附[独立复算](research/learnupdate_1395/audit.py)和[逐例对照](research/learnupdate_1395/results/decisions.json.gz)。

**[T1394 · 用提议构造九道复核题](research/pathchecktree_1394/REVIEW.md)**　事实地址固定时，两套九问各保证确认 23/23 个正确提议，排除 1518/1518 个操作交换、10120/10120 个三循环及 23/23 个历史误认，原随机树加搜索各保证确认 0 组。附[独立复算](research/pathchecktree_1394/audit.py)和[逐例对照](research/pathchecktree_1394/results/decisions.json.gz)。

**[T1393 · 用组合问题复核错误确认](research/challengeprior_1393/REVIEW.md)**　最多九道七层组合题，在允许一次反馈错误时，两套分别能保证否定 23/23 和 21/23 个历史误认，单层各 4/23。附[独立复算](research/challengeprior_1393/audit.py)和[逐例对照](research/challengeprior_1393/results/decisions.json.gz)。

**[T1392 · 真表被移除后能否识别未知](research/absentmap_1392/REVIEW.md)**　两套题在保留真表时各恢复 3266/3266。附[独立复算](research/absentmap_1392/audit.py)和[逐例对照](research/absentmap_1392/results/decisions.json.gz)。

**[T1391 · 从第一问开始保留可能被错答排除的解释](research/earlyask_1391/REVIEW.md)**　从首问开始容错后，两套新题各 3266 个预定事件全部恢复。附[独立复算](research/earlyask_1391/audit.py)和[逐例对照](research/earlyask_1391/results/decisions.json.gz)。

**[T1390 · 区分收到错误回答与写后改动](research/faultreview_1390/REVIEW.md)**　两套复核均未误选，写后改动分别恢复 1229、1237/1278，初始回答出错只恢复 573、579/825，无错时恢复 64、65/71。附[独立复算](research/faultreview_1390/audit.py)和[逐例对照](research/faultreview_1390/results/decisions.json.gz)。

**[T1389 · 在四层临时状态里保存追加答案并据此继续提问](research/askstate_1389/REVIEW.md)**　两套四层起点各用 21 次提问恢复 6 条相容流，另 2 条无解时弃答。附[独立复算](research/askstate_1389/audit.py)和[逐例对照](research/askstate_1389/results/decisions.json.gz)。

**[T1388 · 从反馈补出两张表都缺少的操作解释](research/opmatch_1388/REVIEW.md)**　补出相容操作表后，追加 44 问，变化侧联合正确 3928/4608，旧二选一为 3771。附[独立复算](research/opmatch_1388/audit.py)和[逐例对照](research/opmatch_1388/results/decisions.json.gz)。

**[T1387 · 用一次追加反馈区分冲突的地址表](research/onequery_1387/REVIEW.md)**　主动法在 96 个场景追加 19 问，变化侧联合正确 4553/4608，随机一问与不提问均为 4398，均匀随机期望 4414.28。附[独立复算](research/onequery_1387/audit.py)和[逐例对照](research/onequery_1387/results/decisions.json.gz)。

**[T1386 · 用行列归一化保护未变位置](research/softassign_1386/REVIEW.md)**　三项轮换后，行列归一化让稳定位置的误改从 33 降到 3，联合正确从 756 升至 2212/2304，仍低于交换搜索的 2304。附[独立复算](research/softassign_1386/audit.py)和[逐例对照](research/softassign_1386/results/decisions.json.gz)。

**[T1385 · 匿名回访时用局部反馈修正旧地址](research/retrieved_1385/REVIEW.md)**　24 位置匿名回访中，外部交换搜索在 36 次变化后联合正确 2304/2304，连续更新为 788，直接复用为 674，从零训练为 16。附[独立复算](research/retrieved_1385/audit.py)和[逐例对照](research/retrieved_1385/results/decisions.json.gz)。

**[T1384 · 从最终答案学习可扩展的地址权重](research/softbind_1384/REVIEW.md)**　不枚举排列时，6、12、24 个位置共 36 组全部学对地址，七层树联合正确 2304/2304。附[独立复算](research/softbind_1384/audit.py)和[逐例对照](research/softbind_1384/results/decisions.json.gz)。

**[T1383 · 回访时从问答判断旧约定是否仍然适用](research/revisit_1383/REVIEW.md)**　撤去环境编号后，旧表加权与全部等权均正确识别 24 次回访和 24 次交换，四状态联合均为 4608/4608。附[独立复算](research/revisit_1383/audit.py)和[逐例对照](research/revisit_1383/results/decisions.json.gz)。

**[T1382 · 用同一选择器主动询问并记住连续到来的新布局](research/asklayout_1382/REVIEW.md)**　24 份新布局各用四至六个答案就能确定。按环境编号回访时，全部原题和三次改写均答对。附[独立复算](research/asklayout_1382/audit.py)和[逐例对照](research/asklayout_1382/results/decisions.json.gz)。

**[T1381 · 换训练样本、符号和记忆布局后复核教学顺序](research/worlds_1381/REVIEW.md)**　十六次更换材料和布局后，先单后双与交替训练并列满分，预设的严格优势条件失败。附[独立复算](research/worlds_1381/audit.py)和[逐例对照](research/worlds_1381/results/decisions.json.gz)。

**[T1380 · 先学单层选择能否减少反向寻址和长链错误](research/depthorder_1380/REVIEW.md)**　先单后双的 12/12 次训练在所有深度均答对原题和三次改写。附[独立复算](research/depthorder_1380/audit.py)和[逐例对照](research/depthorder_1380/results/decisions.json.gz)。

**[T1379 · 只看最终答案能否学会寻址并沿长链读取约定](research/chainread_1379/REVIEW.md)**　仅给二层题的最终答案后，2/3 次训练得到的离散选择器通过全部链长的四状态联合检验。附[独立复算](research/chainread_1379/audit.py)和[逐例对照](research/chainread_1379/results/decisions.json.gz)。

**[T1378 · 只改一条核实事实后，四层记忆能否保留新约定并用于组合题](research/twinrole_1378/REVIEW.md)**　两套起点分别读对 24 / 24 个方向（各 24 个），组合题各答对 864 / 864 道（各 864 道）。附[独立复算](research/twinrole_1378/audit.py)和[逐例对照](research/twinrole_1378/results/decisions.json.gz)。

**[T1377 · 用独立核实的记忆纠正名称误读并跨人迁移](research/groundrole_1377/REVIEW.md)**　由独立事实推断出 8/8 种表达的当前名称位置，错 0 种。另 16 种新表达中答对 13 种，冻结答对 10 种。未通过全部条件。附[独立复算](research/groundrole_1377/audit.py)和[逐例对照](research/groundrole_1377/results/decisions.json.gz)。

**[T1376 · 从名称上下文学习区分现用列和引文](research/mention_1376/REVIEW.md)**　三类新题中，学习选择器在新名称上选对 22/24 次，结合个人参数答对 8448/9216 次。手写法分别为 18/24 和 6912/9216。未通过全部条件。附[独立复算](research/mention_1376/audit.py)和[逐例对照](research/mention_1376/results/decisions.json.gz)。

**[T1375 · 从未标注回执提取个人标记并检验确认的作用](research/recurring_1375/REVIEW.md)**　三问后，普通分歧题答对 2304/2304 次，含原列名的干扰题答对 384/768 次。跳过正确确认的对照分别答对 1808 和 384 次。未通过全部条件。附[独立复算](research/recurring_1375/audit.py)和[逐例对照](research/recurring_1375/results/decisions.json.gz)。

**[T1374 · 三次自主选题能否学会个人约定并保持旧判断](research/convention_1374/REVIEW.md)**　三问后，主法在 3072 次分歧判断中答对 2944 次，冻结答对 1536 次，顺序三问答对 2464 次。主法损伤旧判断 0 次。未通过全部条件。附[独立复算](research/convention_1374/audit.py)和[逐例对照](research/convention_1374/results/decisions.json.gz)。

**[T1373 · 一次纠正能否迁移到未见的时间表达](research/timecue_1373/REVIEW.md)**　96 句新题中，段间比较从 92 句正确变为 84 句，整句重拟合答对 81 句。近改且一人虚报的 192 份教学中，完整恢复从 119 份变为 61 份。未通过全部条件。附[独立复算](research/timecue_1373/audit.py)和[逐例对照](research/timecue_1373/results/decisions.json.gz)。

**[T1372 · 中文回执误读会沿着哪条线索重复](research/wordfault_1372/REVIEW.md)**　重组答对 12/12 句，六种新表达答对 22/24 句。每组 288 份教学，只换一种句式时主法误撤 0 处，换两种时误撤 0 处。未通过全部条件。附[独立复算](research/wordfault_1372/audit.py)和[逐例对照](research/wordfault_1372/results/decisions.json.gz)。

**[T1371 · 追问与初始反馈含错时的记忆保护](research/faultask_1371/REVIEW.md)**　每个起点在 288 份教学的三种约定内条件中共测试 864 次，主法完整恢复 573 / 564 次，误撤 0 处，漏撤 562 / 576 处。连续两次答错的条件下误撤 227 / 205 处。未通过全部条件。附[独立复算](research/faultask_1371/audit.py)和[逐例对照](research/faultask_1371/results/decisions.json.gz)。

**[T1370 · 用三次追问区分关系线索与单项核实](research/verifyone_1370/REVIEW.md)**　384 份新样本中，混合网络完整恢复 361 / 367 份，只问关系 328 / 330 份，只核实单项 357 / 366 份。未通过全部条件。附[独立复算](research/verifyone_1370/audit.py)和[逐例对照](research/verifyone_1370/results/decisions.json.gz)。

**[T1369 · 主动追问能否减少仍未修复的记忆](research/askrepair_1369/REVIEW.md)**　共同的 384 份新教学中，学习选题完整恢复 325 / 329 份，不问 230 份，随机 265 份。未通过全部条件。附[独立复算](research/askrepair_1369/audit.py)和[逐例对照](research/askrepair_1369/results/decisions.json.gz)。

**[T1368 · 未知错误数量下的多处撤销与证据保留](research/multiedit_1368/REVIEW.md)**　两起点在共同的 768 份新教学中分别恢复 1129 / 1129 个有充分依据的位置，误撤销 0 / 0 次。通过本轮预设条件。附[独立复算](research/multiedit_1368/audit.py)和[逐例对照](research/multiedit_1368/results/decisions.json.gz)。

**[T1367 · 从成对反馈学习撤销位置并在四层副本上重放](research/pairloc_1367/REVIEW.md)**　两个起点在六位、八位测试分别找回 201 / 201 和 207 / 207 个可定位项。通过本轮单错条件。附[独立复算](research/pairloc_1367/audit.py)和[逐例对照](research/pairloc_1367/results/decisions.json.gz)。

**[T1366 · 交错更正后只撤销一处并保留另一处](research/keepedit_1366/REVIEW.md)**　撤销 A 后，局部重放保住 B 共 64/64 次，直接回填为 0/64 次。通过本轮预设条件。附[独立复算](research/keepedit_1366/audit.py)和[逐例对照](research/keepedit_1366/results/decisions.json.gz)。

**[T1365 · 恢复后逐组替换快状态并复测后续写入](research/swaps_1365/REVIEW.md)**　按预设条件，读数差异的主要来源为 F2。通过本轮预设条件。附[独立复算](research/swaps_1365/audit.py)和[逐例对照](research/swaps_1365/results/decisions.json.gz)。

**[T1364 · 换位修订后对照未更正分支的后续学习](research/retest_1364/REVIEW.md)**　两起点在恢复与后续写入时，已教位置分数相对未更正分支最大相差 2.98686e-05 / 0.000152236。未通过全部条件。附[独立复算](research/retest_1364/audit.py)和[逐例对照](research/retest_1364/results/decisions.json.gz)。

**[T1363 · 四层快状态中的单条更正、撤回与复教](research/relesson_1363/REVIEW.md)**　两起点实测快状态驱动的长请求判断分别有 640 / 640 项与显式表一致，每组 640 项。通过本轮预设条件。附[独立复算](research/relesson_1363/audit.py)和[逐例对照](research/relesson_1363/results/decisions.json.gz)。

**[T1362 · 保留被截断解释的允许范围](research/omitted_1362/REVIEW.md)**　每步概括被丢弃的解释，五标记可判题答对 230 道，共 328 道。六标记答对 226 道，共 352 道。未通过全部条件。附[独立复算](research/omitted_1362/audit.py)和[逐例对照](research/omitted_1362/results/decisions.json.gz)。

**[T1361 · 用有限的教学路径核对长指令预测](research/pathrank_1361/REVIEW.md)**　学习排序在五、六标记中分别保留真实规则 49 / 48 和 46 / 47 次，每档 96 次。未通过全部条件。附[独立复算](research/pathrank_1361/audit.py)和[逐例对照](research/pathrank_1361/results/decisions.json.gz)。

**[T1360 · 局部确定的转移能否防止长指令高置信误答](research/clamped_1360/REVIEW.md)**　轮内固定后，按随机和固定四轮两种教学，三标记代价为 1003 / 991、812 / 796，五标记为 1064 / 1051、896 / 899。未通过全部条件。附[独立复算](research/clamped_1360/audit.py)和[逐例对照](research/clamped_1360/results/decisions.json.gz)。

**[T1359 · 固定教学后用转移概率预测更长的指令](research/longread_1359/REVIEW.md)**　按随机和固定四轮两种教学，学习系数预测长指令的代价在三标记为 957 / 947、787 / 791，五标记为 966 / 975、811 / 826。未通过全部条件。附[独立复算](research/longread_1359/audit.py)和[逐例对照](research/longread_1359/results/decisions.json.gz)。

**[T1358 · 从实际答复学习跨指令的证据传递](research/factorlearn_1358/REVIEW.md)**　每档 3072 条请求，学习传递在三标记上答对 1413 / 1414，五标记上答对 1125 / 1111。固定四轮对照分别为 1462 和 1152。未通过全部条件。附[独立复算](research/factorlearn_1358/audit.py)和[逐例对照](research/factorlearn_1358/results/decisions.json.gz)。

**[T1357 · 交叉复验追问网络在不同经历上的差距](research/policycross_1357/REVIEW.md)**　相同的八批新题，每档 6144 条。两个冻结网络在三标记上答对 2588 / 2418 条，在五标记上答对 1727 / 1560 条。未通过全部条件。附[独立复算](research/policycross_1357/audit.py)和[逐例对照](research/policycross_1357/results/decisions.json.gz)。

**[T1356 · 从历史反馈学习追问并迁移到更多标记](research/questionvalue_1356/REVIEW.md)**　每批 3072 条长请求，学习追问在未见三标记约定下答对 1110 / 1331，直接迁移到五标记后答对 985 / 695。未通过全部条件。附[独立复算](research/questionvalue_1356/audit.py)和[逐例对照](research/questionvalue_1356/results/decisions.json.gz)。

**[T1355 · 把顺序遗漏拆成重复访问、选位和教学关联](research/pathjoins_1355/REVIEW.md)**　尝试各个分支位置后，三标记主动教学的可判题答对 409/420、411/449，三标记随机教学 300/370、248/295，五标记随机教学 159/194、149/201。未通过全部条件。附[独立复算](research/pathjoins_1355/audit.py)和[逐例对照](research/pathjoins_1355/results/decisions.json.gz)。

**[T1354 · 用教学路径核对网络推断并定位可判的写入](research/pathcheck_1354/REVIEW.md)**　六问后，未见约定各 384 题中，网络选位再核对答对 384 / 384，首位法 384 / 384，不分支 336 / 384。未通过全部条件。附[独立复算](research/pathcheck_1354/audit.py)和[逐例对照](research/pathcheck_1354/results/decisions.json.gz)。

**[T1353 · 六次反馈能否教会小网络推断未见转移组合](research/inversion_1353/REVIEW.md)**　未见的 24 套约定中，小网络完整推断出 4 / 6 套，384 条长指令答对 290 / 308 条。未通过全部条件。附[独立复算](research/inversion_1353/audit.py)和[逐例对照](research/inversion_1353/results/decisions.json.gz)。

**[T1352 · 从短指令的六次反馈推断长指令的写入位置](research/ordered_1352/REVIEW.md)**　每套底座在六次教学后各收到 128 条长指令，写对 128 / 128，错写 0 / 0，暂缓 0 / 0。通过本轮预设条件。附[独立复算](research/ordered_1352/audit.py)和[逐例对照](research/ordered_1352/results/decisions.json.gz)。

**[T1351 · 冻结分组模型后的多环境配对复验](research/pairedrep_1351/REVIEW.md)**　每档十六个新环境合计，在分组选出的相同名单上，更新回答的代价降幅为六选一 43 / 50，八选一 74 / 49。未通过全部条件。附[独立复算](research/pairedrep_1351/audit.py)和[逐例对照](research/pairedrep_1351/results/decisions.json.gz)。

**[T1350 · 部分对象变化与旧规律恢复时的分组记忆](research/regimes_1350/REVIEW.md)**　分组推断在六选一的全程代价为 5198 / 5178，逐档更新为 5257 / 5219。八选一相应代价为 4888 / 4868 与 4926 / 4952。未通过全部条件。附[独立复算](research/regimes_1350/audit.py)和[逐例对照](research/regimes_1350/results/decisions.json.gz)。

**[T1349 · 只用可见线索和延迟核实校准复核来源](research/cuefit_1349/REVIEW.md)**　线索反转后，六选一在线修正的后半程代价为 2514 / 2518，冻结表为 2618 / 2559。八选一在线修正为 2544 / 2559，冻结表为 2663 / 2666。通过本轮预设条件。附[独立复算](research/cuefit_1349/audit.py)和[逐例对照](research/cuefit_1349/results/decisions.json.gz)。

**[T1348 · 按预期代价选题能否改善连续复核](research/utility_1348/REVIEW.md)**　每档 8192 题，代价选题在六选一的总代价为 4909 / 4907，八选一为 5096 / 5090。无记忆代价选题分别为 4964 / 4958 和 5113 / 5110。通过本轮预设条件。附[独立复算](research/utility_1348/audit.py)和[逐例对照](research/utility_1348/results/decisions.json.gz)。

**[T1347 · 连续复核中的选择偏差与延迟反馈](research/pending_1347/REVIEW.md)**　连续六十四期，主动核实在六选一时有 0 个对象从未入选，八选一时有 0 个。后半程净修复分别为 34 / 41 项和 43 / 37 项。通过本轮预设条件。附[独立复算](research/pending_1347/audit.py)和[逐例对照](research/pending_1347/results/decisions.json.gz)。

**[T1346 · 从交错经历推断每对来源的稳定程度](research/pairmemory_1346/REVIEW.md)**　为每对来源单独估计稳定度后，六选一净修复 50 / 51 项，八选一净修复 59 / 54 项。通过本轮预设条件。附[独立复算](research/pairmemory_1346/audit.py)和[逐例对照](research/pairmemory_1346/results/decisions.json.gz)。

**[T1345 · 从共同记录学习来源关系改变速率](research/dynamics_1345/REVIEW.md)**　多次切换后，六选一学习转移净修复 31 项，固定关系净修复 18 和 19 项。八选一学习转移净修复 26 项，固定关系净修复 20 和 19 项。未通过全部条件。附[独立复算](research/dynamics_1345/audit.py)和[逐例对照](research/dynamics_1345/results/decisions.json.gz)。

**[T1344 · 未知转述关系下的纠错与恢复](research/dependence_1344/REVIEW.md)**　六选一只给新十二期时净修复 43 和 45 项，加上过时的十二期后为 36 和 41 项。八选一分别为 27 和 13 和 16 项。未通过全部条件。附[独立复算](research/dependence_1344/audit.py)和[逐例对照](research/dependence_1344/results/decisions.json.gz)。

**[T1343 · 从纠错经历学习有限复核顺序](research/recheck_1343/REVIEW.md)**　学习排序在六选一独立复核中直接修复 89 项、误改 9 项，在未参与训练的八选一中修复 94 和 95 项、误改 1 项。通过本轮预设条件。附[独立复算](research/recheck_1343/audit.py)和[逐例对照](research/recheck_1343/results/decisions.json.gz)。

**[T1342 · 有限核实预算下保留独立证据](research/budgeted_1342/REVIEW.md)**　转述率 50% 时，核实 1387 道同值题，综合排序使独立乙报告的误隔离数从 735 降至 266。通过本轮预设条件。附[独立复算](research/budgeted_1342/audit.py)和[逐例对照](research/budgeted_1342/results/decisions.json.gz)。

**[T1341 · 同值报告的独立性与撤回范围](research/provenance_1341/REVIEW.md)**　一半转述组撤回甲后，按群体比例隔离乙，残留副本 0 份，同时隔离了 2049/6145 份独立报告。未通过全部条件。附[独立复算](research/provenance_1341/audit.py)和[逐例对照](research/provenance_1341/results/decisions.json.gz)。

**[T1340 · 从历史反馈估计来源可靠性并局部撤回](research/sources_1340/REVIEW.md)**　变化后的 4608 题中，逐来源过滤答对 3127 和 3096 题，误答 228 和 218 题，暂缓 1253 和 1294 题。撤回指定来源后，未涉及该来源的题目有 0 处变化。通过本轮条件。附[独立复算](research/sources_1340/audit.py)和[逐例对照](research/sources_1340/results/decisions.json.gz)。

**[T1339 · 稳定保持与及时改判能否同时实现](research/reversals_1339/REVIEW.md)**　512 对样本在八条正负相抵的反馈后，混合训练保留了 275 和 390 对正确区分。规律反转八条后判对 408 和 381 对，十六条后为 465 和 482 对。未通过全部条件。附[独立复算](research/reversals_1339/audit.py)和[逐例对照](research/reversals_1339/results/decisions.json.gz)。

**[T1338 · 相同近期反馈下检验较早经历和顺序的作用](research/suffix_1338/REVIEW.md)**　近期八条反馈相同的 256 对题中，切换训练网络在单段题正确区分 66 和 119 对，正反总数也相同的顺序题区分 66 和 119 对。未通过全部主条件。未满足全部延长条件。附[独立复算](research/suffix_1338/audit.py)和[逐例对照](research/suffix_1338/results/decisions.json.gz)。

**[T1337 · 从跨期观察学习何时信任同伴并在关系改变后恢复](research/truststream_1337/REVIEW.md)**　稳定及两种切换条件每档共 13824 项判断。循环网络在六、八代号上的代价为 9736 和 9947、9758 和 10042，已知结构过滤为 9736、9758。未通过全部主条件。附[独立复算](research/truststream_1337/audit.py)和[逐例对照](research/truststream_1337/results/decisions.json.gz)。

**[T1336 · 分别校准旧值保持与跨对象更新](research/separate_1336/REVIEW.md)**　按保持和迁移分别设阈值后，六代号 5760 题答对 1044 和 491，单阈值答对 783 和 395。八代号 7680 题答对 641 和 309，单阈值答对 379 和 187。未通过全部条件。附[独立复算](research/separate_1336/audit.py)和[逐例对照](research/separate_1336/results/decisions.json.gz)。

**[T1335 · 不同变化率与共享程度下的受限误答和知识保持](research/riskcap_1335/REVIEW.md)**　六代号测试共 5760 题，新训练校准后答对 728 和 1246 题，最差组误答率 1.56% 和 3.47%。八代号测试共 7680 题，答对 337 和 914 题，最差组误答率 0.26% 和 0.52%。未通过全部条件。附[独立复算](research/riskcap_1335/audit.py)和[逐例对照](research/riskcap_1335/results/decisions.json.gz)。

**[T1334 · 在新旧记录间学习选择并迁移到未更新的对象](research/epochs_1334/REVIEW.md)**　只看没有新记录的对象，共享变化时六代号组 432 道失效旧答案直接改对 363 道，八代号组 576 道直接改对 459 道。未通过全部条件。附[独立复算](research/epochs_1334/audit.py)和[逐例对照](research/epochs_1334/results/decisions.json.gz)。

**[T1333 · 从其他对象的经历学习条件变化与选择性共享](research/donors_1333/REVIEW.md)**　循环与合并两组各有 864 道实际变化题。选择性共享答对 831 和 831 道。相对原学习器，直接把误答改对 0 和 0 道。未通过全部条件。附[独立复算](research/donors_1333/audit.py)和[逐例对照](research/donors_1333/results/decisions.json.gz)。

**[T1332 · 在相同追问记录上比较局部例外与整列分割](research/exceptions_1332/REVIEW.md)**　相同反馈下，例外组每个起点 1152 题。局部模型答对 256，误答 56，原读出答对 330，误答 79。未通过全部条件。附[独立复算](research/exceptions_1332/audit.py)和[逐例对照](research/exceptions_1332/results/decisions.json.gz)。

**[T1331 · 按剩余分歧停止追问的跨样本检验](research/stopping_1331/REVIEW.md)**　每个起点 192 个任务共 4608 题。独立校准得到停止阈值 0.2。自适应共问 173 和 175 次，总成本 3319 和 3327，固定两次为 3548 和 3549，不问为 3734。未通过全部条件。附[独立复算](research/stopping_1331/audit.py)和[逐例对照](research/stopping_1331/results/decisions.json.gz)。

**[T1330 · 主动选择补充示例并检验撤回后的恢复](research/acquisition_1330/REVIEW.md)**　每个起点共 3456 道测试题，无补充答题代价为 2831。每个任务补充四条，按分歧选题、预测熵与随机的答题代价依次为 2382、2683、2447。分歧法计入请求后为 2958。未通过全部条件。附[独立复算](research/acquisition_1330/audit.py)和[逐例对照](research/acquisition_1330/results/decisions.json.gz)。

**[T1329 · 联合评估字段组合并从查询反馈学习权重](research/joint_1329/REVIEW.md)**　修正后每个起点共 5760 题，学习权重、固定六代号、零参数和最短函数约束的总代价依次为 4243、4412、5696、4613。未通过全部条件。附[独立复算](research/joint_1329/audit.py)和[逐例对照](research/joint_1329/results/decisions.json.gz)。

**[T1328 · 多对一映射、条件例外与失效的重复线索](research/collisions_1328/REVIEW.md)**　合并组每次 1152 题，正确代号出现过 1067 题，完整依据出现过 493 题。混合训练在后者中答对 52 和 56 题，函数约束答对 320 题。未通过全部条件。附[独立复算](research/collisions_1328/audit.py)和[逐例对照](research/collisions_1328/results/decisions.json.gz)。

**[T1327 · 从少量示例学习多值约定与撤回后的组合迁移](research/labels_1327/REVIEW.md)**　只统计答案曾出现的未教组合，修正后学习模型在常规、加宽与高阶组的正确率分别为 99.07%、97.20% 和 98.05%、75.25% 和 76.25%。通过本轮预定条件。附[独立复算](research/labels_1327/audit.py)和[逐例对照](research/labels_1327/results/decisions.json.gz)。

**[T1326 · 分块保留转移矩阵的空间、编辑与恢复开销](research/blocks_1326/REVIEW.md)**　目标历史 2048 条、另外七项各 6 条时，八对象索引的矩阵从 25,632,768 降到 847,872 字节，缩小为原来的 3.31%。通过本轮预设条件。附[独立复算](research/blocks_1326/audit.py)和[逐例对照](research/blocks_1326/results/decisions.json.gz)。

**[T1325 · 旧经历更正与撤回后，跨对象判断能否恢复](research/revision_1325/REVIEW.md)**　两套参数共 144 份八对象经历，七个阶段的 32256 项概率均与独立顺序重算相差低于 1e−10，动作逐项一致。通过本轮预设条件。附[独立复算](research/revision_1325/audit.py)和[逐例对照](research/revision_1325/results/decisions.json.gz)。

**[T1324 · 八对象在线记忆、来源分组与跨进程恢复](research/population_1324/REVIEW.md)**　八对象交错写入，六种条件下每套参数共 44544 次判断。群体分布的条件期望代价为 16857.75 和 16858.52，二选一为 16856.87 和 16852.05，各自估计为 17065.95 和 17065.16。通过本轮预设条件。附[独立复算](research/population_1324/audit.py)和[逐例对照](research/population_1324/results/decisions.json.gz)。

**[T1323 · 四对象交错读写与来源关系的选择性共享](research/interleaved_1323/REVIEW.md)**　五种条件共 49920 次写入，选择共享的条件期望代价为 18816.64 和 18816.10，逐对象运行 T1322 为 19022.54 和 19036.22，忽略地址为 23159.81 和 23173.81。通过本轮预设条件。附[独立复算](research/interleaved_1323/audit.py)和[逐例对照](research/interleaved_1323/results/decisions.json.gz)。

**[T1322 · 按观测证据选择来源关系变化速度](research/speed_1322/REVIEW.md)**　四组有变化的经历从第 65 步起合计条件期望代价，按证据加权为 8956.24 和 8955.49，固定 1/32 为 8963.00 和 8957.00，从不重抽为 9450.87 和 9453.52。通过本轮预设条件。附[独立复算](research/speed_1322/audit.py)和[逐例对照](research/speed_1322/results/decisions.json.gz)。

**[T1321 · 转述关系中途改变时的更新与稳定期代价](research/switching_1321/REVIEW.md)**　两个切换方向后 96 步合计条件期望代价，部分重抽为 6574.57 和 6579.54，固定模型为 7267.28 和 7276.64，每步重抽为 6924.05 和 6927.60。未通过全部条件。附[独立复算](research/switching_1321/audit.py)和[逐例对照](research/switching_1321/results/decisions.json.gz)。

**[T1320 · 从成对观测估计转移规律，再在线推断重复来源](research/latent_1320/REVIEW.md)**　五种环境后段共 46080 项，估计参数的条件期望总代价为 13411.18 和 13425.09，混合循环网络为 14822.95 和 14585.41，已知测试参数的参照为 12991.31。通过本轮预设条件。附[独立复算](research/latent_1320/audit.py)和[逐例对照](research/latent_1320/results/decisions.json.gz)。

**[T1319 · 混合训练与从可见历史估计来源分歧和变化速度](research/adaptive_1319/REVIEW.md)**　四种环境后 96 步合计条件期望代价，混合加统计为 11903.44 和 11784.85，混合无统计为 11818.74 和 11737.18，固定训练为 11866.75 和 11852.22。未通过全部条件。附[独立复算](research/adaptive_1319/audit.py)和[逐例对照](research/adaptive_1319/results/decisions.json.gz)。

**[T1318 · 无可靠起点的连续更新与已知生成过程的在线参照](research/continuous_1318/REVIEW.md)**　改变概率为 8% 时，每组 16384 项的条件期望总代价，主模型为 3579.87 和 3669.09，同值才答为 5126.20，精确参照为 3487.48。未通过全部条件。附[独立复算](research/continuous_1318/audit.py)和[逐例对照](research/continuous_1318/results/decisions.json.gz)。

**[T1317 · 从首次偏离初值开始更新，检验来源身份与稳定时长](research/relative_1317/REVIEW.md)**　主模型在独立来源下代价为 6002 和 5882，延后八步为 6002 和 5882。未通过全部条件。附[独立复算](research/relative_1317/audit.py)和[逐例对照](research/relative_1317/results/decisions.json.gz)。

**[T1316 · 双路联合记忆与第三路标签的误报校正](research/fusion_1316/REVIEW.md)**　独立来源的最低代价为 3630，仅保留每步两路之和时为 4362。联合校正模型原时段代价为 5139 和 4983，推迟八步后为 6014 和 9693。未通过全部条件。附[独立复算](research/fusion_1316/audit.py)和[逐例对照](research/fusion_1316/results/decisions.json.gz)。

**[T1315 · 从另一来源学习当前值，检验共同误报与时间外推](research/peer_1315/REVIEW.md)**　在 20280 个计分位置上，必须当场给出二元答案时，重复读同一来源至少错 2080 项，读独立来源至少错 1252 项。未通过全部条件。附[独立复算](research/peer_1315/audit.py)和[逐例对照](research/peer_1315/results/decisions.json.gz)。

**[T1314 · 用延迟观测替代隐藏标签，检查多次变化与相同经历](research/delayed_1314/REVIEW.md)**　单次事件下，延迟两步构造的标签与隐藏真值完全一致。双事件下，1458 个训练位置中有 186 个多数标签错误。即使读完整段观测，确定二元标签至少会错 84 个。未通过全部条件。附[独立复算](research/delayed_1314/audit.py)和[逐例对照](research/delayed_1314/results/decisions.json.gz)。

**[T1313 · 分开训练时点与监督内容，检查不变经历中的暂缓](research/timing_1313/REVIEW.md)**　把训练中可能发生变化的时段延后两步，在恒定输入上预测下一条反馈时，两套初值的暂缓重心分别从第 5.00 步移到第 6.71 步和从第 4.71 步移到第 7.00 步。未通过全部条件。附[独立复算](research/timing_1313/audit.py)和[逐例对照](research/timing_1313/results/decisions.json.gz)。

**[T1312 · 从下一次反馈学习个人记忆，区分持续变化和短暂反转](research/subsequent_1312/REVIEW.md)**　十二个随机对象时，两套初值在 128 个歧义项中分别暂缓 126 和 122 项。出现区分证据后，持续变化组分别答对 154 和 157 项，短暂反转组分别答对 137 和 155 项，两组各 160 项。未通过全部条件。附[独立复算](research/subsequent_1312/audit.py)和[逐例对照](research/subsequent_1312/results/decisions.json.gz)。

**[T1311 · 连续错误反馈下的误答来源与核实代价](research/verification_1311/REVIEW.md)**　从头允许两次反馈错误，十二问主方案在七种指定干预中，原表组最低答对 372/2928，暗换组 1527/2928。未通过全部条件。附[独立复算](research/verification_1311/audit.py)和[逐例对照](research/verification_1311/results/decisions.json.gz)。

**[T1310 · 固定循环筛选器，按剩余轮数和容错余量选择问题](research/balance_1310/REVIEW.md)**　在新增档案的原表组，可信反馈及指定一次反转共十三种情形，每种有 2928 个有效旧项。最低答对数按人数平分为 790，禁止重复为 2087，按容错余量为 2722。达到全部条件。附[独立复算](research/balance_1310/audit.py)和[逐例对照](research/balance_1310/results/decisions.json.gz)。

**[T1309 · 错误位置未知时，从短反馈序列学习保留哪些解释](research/filtering_1309/REVIEW.md)**　训练只看一至六步，枚举一至十二步共 8190 条序列。两次初始化分别错判 0 和 0 条。未通过全部条件。附[独立复算](research/filtering_1309/audit.py)和[逐例对照](research/filtering_1309/results/decisions.json.gz)。

**[T1308 · 在四层快状态中更正早期反馈，保留实际问过的问题](research/retraction_1308/REVIEW.md)**　每套底座有四人收到首条错误反馈，四人作对照。更正前误答 307 项，改正首答后误答 0 项，再补问后答对 647 项。未通过全部条件。附[独立复算](research/retraction_1308/audit.py)和[逐例对照](research/retraction_1308/results/decisions.json.gz)。

**[T1307 · 比较单项提问、关系提问和全部已知答复的上限](research/comparisons_1307/REVIEW.md)**　十四位新档案的原表组，最多八次反馈时单问答对 251 项，允许比较后答对 2928 项。同样限制八次对象判断时答对 237 项。全池共识可答 2928 项。达到预设条件。附[独立复算](research/comparisons_1307/audit.py)和[逐例对照](research/comparisons_1307/results/decisions.json.gz)。

**[T1306 · 两列暗中互换后，用个人答复主动校准](research/calibration_1306/REVIEW.md)**　十二位暗换组共有 1776 项有效旧记录。每人最多问八次时，主动校准答对 1652 项，误答 0 项，随机询问答对 665 项。未通过全部条件。附[独立复算](research/calibration_1306/audit.py)和[逐例对照](research/calibration_1306/results/decisions.json.gz)。

**[T1305 · 从配对图学习跨位读取，检验未见对象组合](research/messages_1305/REVIEW.md)**　十位新档案在一处错配和部分记录不可用时，每套 800 项。两次初始化分别答对 194 和 194 项，答错 0 和 0 项。达到本轮条件。附[独立复算](research/messages_1305/audit.py)和[逐例对照](research/messages_1305/results/decisions.json.gz)。

**[T1304 · 错配与缺证并存时，用配对次数学习来源可靠性](research/multiplicity_1304/REVIEW.md)**　一处配对错误且部分记录缺失或冲突时，十二位新档案每套共 1072 项。两次初始化都答对 411 项，暂缓 661 项，没有误答。达到限定条件。附[独立复算](research/multiplicity_1304/audit.py)和[逐例对照](research/multiplicity_1304/results/decisions.json.gz)。

**[T1303 · 分别学习正反证据，重测缺失、冲突与错误配对](research/evidence_1303/REVIEW.md)**　两次初始化各测同一批 8192 份快照，证据状态和动作判断均正确。八位测试有一处错配时，每次直接读取 1392 项，均答对 442 项、错 9 项、暂缓 941 项。未通过全部判据。附[独立复算](research/evidence_1303/audit.py)和[逐例对照](research/evidence_1303/results/decisions.json.gz)。

**[T1302 · 冻结读取网络，检验缺失证据、冲突和新组合](research/absence_1302/REVIEW.md)**　八位新档案中，原来两位活跃且来源完整时答对 256 / 256 项（每组 256 项）。移除真实来源后四种活跃位数合计强答 86 / 58 项（每组 1024 项）。未通过。附[独立复算](research/absence_1302/audit.py)和[逐例对照](research/absence_1302/results/decisions.json.gz)。

**[T1301 · 固定训练样本，分离输入尺度与候选读取的影响](research/pooling_1301/REVIEW.md)**　首轮无错配时，八位的 1344 个旧项中，固定计数加学习权重答对 1344 / 1344 个，原频率加平均答对 0 / 0 个（按两次初始化列出）。达到本轮条件。附[独立复算](research/pooling_1301/audit.py)和[逐例对照](research/pooling_1301/results/decisions.json.gz)。

**[T1300 · 只用答复监督学习迁移和暂缓，四位训练六位复测](research/setnet_1300/REVIEW.md)**　零错配对首轮，四位训练范围内的 288 个旧项答对 288 / 288 个，六位的 720 个旧项答对 0 / 0 个（两次初始化分别计数）。未通过本轮条件。附[独立复算](research/setnet_1300/audit.py)和[逐例对照](research/setnet_1300/results/decisions.json.gz)。

**[T1299 · 逐条对齐时区分冲突、陌生对象与约定变化](research/online_1299/REVIEW.md)**　每套底座，单条配对出错时共 28800 次选择，允许一错的方法答对 23808 次，错 576 次，暂缓 4416 次。末两段未答对 0 次。达到限定条件。附[独立复算](research/online_1299/audit.py)和[逐例对照](research/online_1299/results/decisions.json.gz)。

**[T1298 · 打乱两域表示后是否仍能取回正确答复](research/align_1298/REVIEW.md)**　列顺序未知时有两种解释。每套底座补齐后，定向给一个配对可判对 2304/2304，不问时判对 1728 项。若把同一配对给反则错 576 项。附[独立复算](research/align_1298/audit.py)和[逐例对照](research/align_1298/results/decisions.json.gz)。

**[T1297 · 用学到的答复组合直接读写四层快状态](research/address_1297/REVIEW.md)**　两套底座共 32 份隔离状态。首次跨域写对 288 项，错 0 项，暂缓 96 项。补齐与更正后反向写对 384/384，错 0 项。达到本轮条件。附[独立复算](research/address_1297/audit.py)和[逐例对照](research/address_1297/results/decisions.json.gz)。

**[T1296 · 从答复组合学习何时可以沿用一次反馈](research/signature_1296/REVIEW.md)**　每套底座、每类输入各 8 种制度。开放池写对 72/96，暂缓 24 项。受限池写对 48/96，其余暂缓。仅通过原八种制度的判据。附[独立复算](research/signature_1296/audit.py)和[逐例对照](research/signature_1296/results/decisions.json.gz)。

**[T1295 · 从历史答复学习候选行为并测试未见制度](research/induction_1295/REVIEW.md)**　每套底座，开放池已见制度的点阵写错 9/48，波形写错 0/48。换成四个新制度后，波形错 12/48，即使给定两项条件仍错 12/48。未通过。附[独立复算](research/induction_1295/audit.py)和[逐例对照](research/induction_1295/results/decisions.json.gz)。

**[T1294 · 一条例子能否确定迁移边界](research/contrasts_1294/REVIEW.md)**　每套底座、每类输入各四个制度。开放池两问后写对 48/48，随机两问平均写对 37 项。受限池只问一次，写对 30 项，其余 18 项暂缓，无误写。附[独立复算](research/contrasts_1294/audit.py)和[逐例对照](research/contrasts_1294/results/decisions.json.gz)。

**[T1293 · 学习两条输入能否共用反馈并跨任务复测](research/locality_1293/REVIEW.md)**　每套底座四种答复下，前 32 条中文请求合计错 14 次，全局重拟合错 10 次。符号分流错 20 次，多于不补问的 12 次。两任务都未能限定反馈的适用范围。附[独立复算](research/locality_1293/audit.py)和[逐例对照](research/locality_1293/results/decisions.json.gz)。

**[T1292 · 固定问题后交叉检验反馈与初值](research/crossover_1292/REVIEW.md)**　两套底座各 16 种组合，改初值不改变选择。每套关联题 96 次全对，仅用初值错 48 次。翻转 B 同时改变了无关的第 17 项，未过局部性和保持判据。附[独立复算](research/crossover_1292/audit.py)和[逐例对照](research/crossover_1292/results/decisions.json.gz)。

**[T1291 · 逐句决策时两次反馈能否跨词族迁移](research/causal_1291/REVIEW.md)**　两套底座各 46 次内容写入。逐句筛选两问后，误写各由 14 次降到 5 次，12 个新词族请求各由错 6 项降到 2 项。达到本轮合成判据。附[独立复算](research/causal_1291/audit.py)和[逐例对照](research/causal_1291/results/decisions.json.gz)。

**[T1290 · 两次补问能否减少错误写入并保留旧用法](research/inquiry_1290/REVIEW.md)**　两套底座分别在 44 项中从误写 11 次降至 4 次，未询问的 12 个新组合从错 5 项降到 2 项。整批可见、两次正确答复条件下通过本轮判据。附[独立复算](research/inquiry_1290/audit.py)和[逐例对照](research/inquiry_1290/results/decisions.json.gz)。

**[T1289 · 从其他词组学会选择影响动作的修饰片段](research/selector_1289/REVIEW.md)**　在四组其他词上训练后，两套底座各选对 18/20 个位置，包含原错例的修饰片段。新增十项各错两项，未过零错判据。附[独立复算](research/selector_1289/audit.py)和[逐例对照](research/selector_1289/results/decisions.json.gz)。

**[T1288 · 更正教学反馈后沿写入历史修复关联内容](research/repair_1288/REVIEW.md)**　两套四层底座共四种出错条件，每次倒查 12 条中的 6 条，只写 1 次就恢复了两处内容的正确值。全量重放需 14 次写入。后续三步两者均正确。附[独立复算](research/repair_1288/audit.py)和[逐例对照](research/repair_1288/results/decisions.json.gz)。

**[T1287 · 把确认写入四层快状态后能否迁移和纠错](research/transfer_1287/REVIEW.md)**　两次确认后，两套底座首轮跨动作各 6 句选对全部位置。遇到“等车停止后立即停止”，均选错一次，累计留下 3 个方向偏差，未过总判据。附[独立复算](research/transfer_1287/audit.py)和[逐例对照](research/transfer_1287/results/decisions.json.gz)。

**[T1286 · 迟到的确认能否安全更正四层快状态](research/confirm_1286/REVIEW.md)**　两套底座各 33 步，逐位置记录修订次数后，每套 11 次提问，执行 13 次写入，拦下 4 次过期答复，按预定生效时间逐步核对无误。附[独立复算](research/confirm_1286/audit.py)和[逐例对照](research/confirm_1286/results/decisions.json.gz)。

**[T1285 · 由中文判断选择四层快状态的更正位置](research/livewrite_1285/REVIEW.md)**　中文选段首次在本组实验直接驱动四层隔离副本的更正。两套底座各 12 步，主方案每套漏写 2 次，留下 3 个方向错误。拒绝时矩阵保持，未过入口判据。附[独立复算](research/livewrite_1285/audit.py)和[逐例对照](research/livewrite_1285/results/decisions.json.gz)。

**[T1284 · 陌生修饰语的主动核实与更正后的方向回读](research/grounding_1284/REVIEW.md)**　四次是非答复纠正了“防止、忘记”和共享字符的误读，32 路各答对 3888 句。固定顺序首轮也全部正确，未通过主动选题须更优的判据。附[独立复算](research/grounding_1284/audit.py)和[逐例对照](research/grounding_1284/results/decisions.json.gz)。

**[T1283 · 只教一种动作后迁移修饰语的作用](research/modifier_1283/REVIEW.md)**　仅在一种动作上追加四次是非答复，32 路均消除“避免、忘了”旧反例。每路在另一动作上的 972 句反转题全对，保持 20580 句已有正确判断。附[独立复算](research/modifier_1283/audit.py)和[逐例对照](research/modifier_1283/results/decisions.json.gz)。

**[T1282 · 跨词选段能否识别否定和干扰动作](research/scope_1282/REVIEW.md)**　增加三到四次是非答复，跨词选择在受控的插词、组合否定、引文干扰题上每次 7776 句全对，保持 6972 句旧判断。附[独立复算](research/scope_1282/audit.py)和[逐例对照](research/scope_1282/results/decisions.json.gz)。

**[T1281 · 从未标注的句对找新搭配并用二值答复校正](research/acquire_1281/REVIEW.md)**　从 72 条未标注整句找到两组新搭配。每组各问一次正误，16 种设置中每次都答对 3888 句并保持 6972 句旧判断。附[独立复算](research/acquire_1281/audit.py)和[逐例对照](research/acquire_1281/results/decisions.json.gz)。

**[T1280 · 相反用法的分阶段学习与旧判断保持](research/retention_1280/REVIEW.md)**　先后学习“要讲”和“要略过”，投影保护和全量重放在旧题、两种已教用法及混用上各自 6972 句全对。直接更新在先学用法上分别错 778 和 866 句。附[独立复算](research/retention_1280/audit.py)和[逐例对照](research/retention_1280/results/decisions.json.gz)。

**[T1279 · 从方向答案训练分句选择与内容分类](research/attention_1279/REVIEW.md)**　从 28 条完整答复训练时，每种约定在旧题强答 24 次、新组合强答 36 次。增教 108 句后，旧题 168 句和新组合 972 句各自全对。附[独立复算](research/attention_1279/audit.py)和[逐例对照](research/attention_1279/results/decisions.json.gz)。

**[T1278 · 从方向反馈学习中文请求的取舍](research/mandarin_1278/REVIEW.md)**　中文请求换序和改词测试未通过。八问以内，三套旧主干各测 336 句次，分别错 88、24、104 次，固定顺序错 116、184、124 次。附[独立复算](research/mandarin_1278/audit.py)和[逐例对照](research/mandarin_1278/results/decisions.json.gz)。

**[T1277 · 从已见输入组合区分性问题](research/compose_1277/REVIEW.md)**　把已见符号组合成新问题并加入原池后，原来 5 对和 10 对会在测试时分歧的解释均可分开。三个旧约定在原池和混合池均逐题正确。附[独立复算](research/compose_1277/audit.py)和[逐例对照](research/compose_1277/results/decisions.json.gz)。

**[T1276 · 题池能否分开相容的解释](research/coverage_1276/REVIEW.md)**　从 27 个条件出发，错位题池即使给出全部答案仍有 215 道漏答。允许混用两种布局后，每次主动问 4 至 5 题，两套读出各自正确 6048/6048。附[独立复算](research/coverage_1276/audit.py)和[逐例对照](research/coverage_1276/results/decisions.json.gz)。

**[T1275 · 沉默、明确否定与单次错误反馈](research/verdict_1275/REVIEW.md)**　四条件组每次最多两次是非提问就能解决本批测试。一次错误反馈最多引出 250 次具体误答。每轮改用三个题位核对后，全部单错路径通过。附[独立复算](research/verdict_1275/audit.py)和[逐例对照](research/verdict_1275/results/decisions.json.gz)。

**[T1274 · 隐藏答题约定后只问一次](research/query_1274/REVIEW.md)**　每种提示从 216 题中主动问一次，获得明确反馈后，两套读出各自正确 6048/6048，其中 1300 道需给出具体答案。附[独立复算](research/query_1274/audit.py)和[逐例对照](research/query_1274/results/decisions.json.gz)。

**[T1273 · 同一条新证据何时有用](research/condition_1273/REVIEW.md)**　同一批 6912 个问题按两种示范分别判断，两套读出均逐题正确。未见关系在原约定下干扰 2180 题，在交叉约定下有 1232 题必须用到。附[独立复算](research/condition_1273/audit.py)和[逐例对照](research/condition_1273/results/decisions.json.gz)。

**[T1272 · 三组任务与错开目标位置](research/offset_1272/REVIEW.md)**　三组任务中 16/32 段逐步通过。两套冻结读出在 6912 道目标上分别错 860、580 道，已教回读错 0 次。未达到保留条件。附[独立复算](research/offset_1272/audit.py)和[逐例对照](research/offset_1272/results/decisions.json.gz)。

**[T1271 · 分开学习暂缓与类别](research/split_1271/REVIEW.md)**　单独训练是否作答后，离散读法两组均正确 2560/2560，连续读法各为 2432/2560，仍误答全部 128 道冲突题。附[独立复算](research/split_1271/audit.py)和[逐例对照](research/split_1271/results/decisions.json.gz)。

**[T1270 · 冲突时为什么仍然作答](research/factor_1270/REVIEW.md)**　两组原读出各误答全部 128 道测试冲突题。可答时类别首选全对，但原最高分无法用单阈值分隔冲突和可答题。附[独立复算](research/factor_1270/audit.py)和[逐例对照](research/factor_1270/results/decisions.json.gz)。

**[T1269 · 从答题示范一起学习选取、读值和暂缓](research/reader_1269/REVIEW.md)**　只根据 1152 道旧示范共同训练筛选和答题。两套初始化在 2560 道跨轨迹目标上分别正确 2365、2362 道，原组合正确 2560 道。未达到预设判据。附[独立复算](research/reader_1269/audit.py)和[逐例对照](research/reader_1269/results/decisions.json.gz)。

**[T1268 · 新配对下反复更正与恢复旧值](research/cycle_1268/REVIEW.md)**　反复更正的新配对中，二十步全对 32/32 段。已教项错误 0 次，未教目标错误 0 次。达到保留判据。附[独立复算](research/cycle_1268/audit.py)和[逐例对照](research/cycle_1268/results/decisions.json.gz)。

**[T1267 · 当前回执与先前响应的共同约束](research/response_1267/REVIEW.md)**　在 32 段已知交替经历上，十八步全对 32 段。已教项错误由 464 变为 0，未教题错误由 307 变为 0。达到保留判据。附[独立复算](research/response_1267/audit.py)和[逐例对照](research/response_1267/results/decisions.json.gz)。

**[T1266 · 哪些错误能由通道或读出解释](research/breakdown_1266/REVIEW.md)**　加入历史输入核对后，1544 次误开全部消失，未教题仍错 307 次。逐项用答案选两层权重仍有 215 项无解。附[独立复算](research/breakdown_1266/audit.py)和[逐例对照](research/breakdown_1266/results/decisions.json.gz)。

**[T1265 · 同一快状态交替学习两个环境](research/interleave_1265/REVIEW.md)**　两个环境交替写入同一个体后，十八步全对 0/32 段，独立存储为 32/32。已教项错 464 次，未教题错 307 次。未达到保留标准。附[独立复算](research/interleave_1265/audit.py)和[逐例对照](research/interleave_1265/results/decisions.json.gz)。

**[T1264 · 用答题反馈筛选经历](research/pool_1264/REVIEW.md)**　从 864 道旧示范学习筛选。混合三个环境后，主组正确 1728/1728，原分组正确 1728，逐题差异 0 处。达到保留标准。附[独立复算](research/pool_1264/audit.py)和[逐例对照](research/pool_1264/results/decisions.json.gz)。

**[T1263 · 新配对上从头复测初教保护](research/fresh_1263/REVIEW.md)**　新配对从头各跑 96 段，九步全对由仅更正时的 96 段变为第二步起保护的 96 段。逐项修复 0 处，新增失分 0 处。仅满足保留判据，未证明增益。附[独立复算](research/fresh_1263/audit.py)和[逐例对照](research/fresh_1263/results/decisions.json.gz)。

**[T1262 · 新学一项时也检查先前记忆](research/early_1262/REVIEW.md)**　将保护提前到第二步，等权读法在 384 段中九步全过 384 段，原范围为 381 段。初教保护 3 步，更正保护 21 步。达到已知开发样本判据。附[独立复算](research/early_1262/audit.py)和[逐例对照](research/early_1262/results/decisions.json.gz)。

**[T1261 · 两层读数怎样合并](research/blend_1261/REVIEW.md)**　旧经历选出第二层 57%、第四层 43%。等权组 5 次误读、4 次误拒，拟合后各剩 2 次，九步全对从 381/384 升至 383/384。未过全对判据。附[独立复算](research/blend_1261/audit.py)和[逐例对照](research/blend_1261/results/decisions.json.gz)。

**[T1260 · 平局暂缓的适用范围](research/ties_1260/REVIEW.md)**　冻结参数后，最高正分并列时暂缓，消除了压力题的 208 次误答。精确算术核验覆盖 2 至 64 类的合法计数。旧模型题仍有 4 次误拒。附[独立复算](research/ties_1260/audit.py)和[逐例对照](research/ties_1260/results/decisions.json.gz)。

**[T1259 · 给出类别数能否改变迁移结果](research/scale_1259/REVIEW.md)**　提供类别总数后，读出层在五种留出规模的 8651 项上全对，含 27 项应作答。另测大规模压力题错 208/399，均在正分平局时错误出答。附[独立复算](research/scale_1259/audit.py)和[逐例对照](research/scale_1259/results/decisions.json.gz)。

**[T1258 · 从旧经历学习补全和暂缓](research/learned_1258/REVIEW.md)**　在条件保护的 6912 道目标题中，旧判断正确 6887，学习读出正确 6908，修复 21，新增失分 0。达到本轮增益判据。类别数变化检查未通过。附[独立复算](research/learned_1258/audit.py)和[逐例对照](research/learned_1258/results/decisions.json.gz)。

**[T1257 · 只在读数变化时保护](research/trigger_1257/REVIEW.md)**　条件保护在 1152 次更正中调用 24 次。AA、AB、BA、BB 新损伤依次为 0 / 0 / 0 / 0，九步全对为 88 / 94 / 86 / 96 段（各 96 段）。未达到预设标准。相对普通组新增 0 项失分，阻止自身候选恢复 0/3 次。附[独立复算](research/trigger_1257/audit.py)和[逐例对照](research/trigger_1257/results/decisions.json.gz)。

**[T1256 · 更正前能否找出易损记忆](research/warning_1256/REVIEW.md)**　写前联合分差在 AA、BA 分别找到 7/11、8/11，未过预设标准。写后回读发现全部 22 次损伤，另有 6 次变化全部是恢复。附[独立复算](research/warning_1256/audit.py)和[逐例对照](research/warning_1256/results/decisions.json.gz)。

**[T1255 · 教学经历和输入位置交叉检查](research/cross_1255/REVIEW.md)**　AA、AB、BA、BB 的更正后新损伤依次为 11 / 0 / 11 / 0 次，九步全对依次为 78 / 94 / 77 / 96 段（各 96 段）。优先检查 A 坐标。附[独立复算](research/cross_1255/audit.py)和[逐例对照](research/cross_1255/results/decisions.json.gz)。

**[T1254 · 更换配对复验输入保护](research/shift_1254/REVIEW.md)**　更换配对后，未保护组与保护组均为 96/96 段九步全对。两组新损伤均为零，没有可修复的错误，未通过额外收益判据。附[独立复算](research/shift_1254/audit.py)和[逐例对照](research/shift_1254/results/decisions.json.gz)。

**[T1253 · 保护其余五个输入](research/shield_1253/REVIEW.md)**　主组更正阶段的新损伤从 11 次降至 0，九步全对由 78/96 提到 93/96。保护判据通过，整段仍未全过。附[独立复算](research/shield_1253/audit.py)和[逐例对照](research/shield_1253/results/decisions.json.gz)。

**[T1252 · 分开测量移除与写入](research/stages_1252/REVIEW.md)**　更正阶段主组 11 次先前回执从对变错，全部发生在移除之后的写入环节。直接写入重现其中 6 次，新值正确数却从 288 降到 201。附[独立复算](research/stages_1252/audit.py)和[逐例对照](research/stages_1252/results/decisions.json.gz)。

**[T1251 · 回读损伤与自行恢复](research/damage_1251/REVIEW.md)**　18 次先前回执错读拆为 13 次从对变错和 5 次持续错读。13 次中 8 次发生在另一任务写入后。另有 8 道未教题在三项均读对时仍答错。附[独立复算](research/damage_1251/audit.py)和[逐例对照](research/damage_1251/results/decisions.json.gz)。

**[T1250 · 连续三次局部更正](research/successive_1250/REVIEW.md)**　主方案九步全对 78/96 段。每次刚教的回执 864/864 读对，先前改值保持 288/288，但其他已教项错读 18 次，可确定目标 727/752，复验未通过。附[独立复算](research/successive_1250/audit.py)和[逐例对照](research/successive_1250/results/decisions.json.gz)。

**[T1249 · 个人回读与任务占比](research/routing_1249/REVIEW.md)**　只用列空间覆盖判断个人回读后，三组共消除 27 次漏开和 24 次错读，没有新增错误。只有清动量组在这批存档上全对。附[独立复算](research/routing_1249/audit.py)和[逐例对照](research/routing_1249/results/decisions.json.gz)。

**[T1248 · 连续写入与非交替教学](research/stream_1248/REVIEW.md)**　清动量让可确定的未教题从 380/384 提至 384/384，但刚教的回执错读从 8 次增至 9 次。三组均未通过。附[独立复算](research/stream_1248/audit.py)和[逐例对照](research/stream_1248/results/decisions.json.gz)。

**[T1247 · 末步动量与历史读数](research/inherit_1247/REVIEW.md)**　在相同前五步后，只清第六步继承动量修复了唯一错读，末条两层分歧从 5 次降到 4 次。单独移除待写输入原有读数也修复错读，分歧为零。附[独立复算](research/inherit_1247/audit.py)和[逐例对照](research/inherit_1247/results/decisions.json.gz)。

**[T1246 · 分层回读分歧的代价](research/disagreement_1246/REVIEW.md)**　更正前两层有 5 次分歧，覆盖已知的 1 次错读，另有 4 次正确回读会被误拒。普通更正后 146 次错读中有 109 次两层一致却都错。附[独立复算](research/disagreement_1246/audit.py)和[逐例对照](research/disagreement_1246/results/decisions.json.gz)。

**[T1245 · 新组合更正复验](research/novel_1245/REVIEW.md)**　换组合后，定向更正的新值回读与未教目标均为 96/96，普通写入两项均为 21/96。更正前有一次把刚收到的 1 读成 2，六项回读共 575/576，未达到全对要求，整轮未过。附[独立复算](research/novel_1245/audit.py)和[逐例对照](research/novel_1245/results/decisions.json.gz)。

**[T1244 · 定向移除旧贡献再写入](research/erase_1244/REVIEW.md)**　同批 96 段中，先移除待改输入的旧贡献再写入一次，新值回读和未教目标正确数均从 25 升至 96。恢复 71 项，未损失原先正确项。与显式替换表持平。附[独立复算](research/erase_1244/audit.py)和[逐例对照](research/erase_1244/results/decisions.json.gz)。

**[T1243 · 更正前后的类别分数变化](research/change_1243/REVIEW.md)**　只看更正后的校正分数，新值读对 25/96。对照同一输入写前与写后的分数，六选一位置和新类别同时答对 96/96，包含全部 71 个旧值残留案例。附[独立复算](research/change_1243/audit.py)和[逐例对照](research/change_1243/results/decisions.json.gz)。

**[T1242 · 一次真实更正后的读出](research/amend_1242/REVIEW.md)**　收到一次授权更正后，只有 25/96 段读回新值并答对未教目标。另 71 段仍读出旧值并暂缓，其中 69 段的目标首选已正确。显式替换回执表答对 96/96。四格均未通过。附[独立复算](research/amend_1242/audit.py)和[逐例对照](research/amend_1242/results/decisions.json.gz)。

**[T1241 · 回读能否发现矛盾](research/consistency_1241/REVIEW.md)**　在两批第六步记录中，校正回读配合外部重复检查挡住 384/384 项可见矛盾，保留 576/576 项正确补全，重复教学时 0/192 出答。显式回执表同样全对。附[独立复算](research/consistency_1241/audit.py)和[逐例对照](research/consistency_1241/results/decisions.json.gz)。

**[T1240 · 任务约束与证据覆盖](research/contract_1240/REVIEW.md)**　有可靠约束且证据齐全时答对 288/288，证据尚少或声明不适用时出答 0/4320。但已见回执推翻保证时仍出答 288/288，显式补全对照为 0/288。主方法未过。附[独立复算](research/contract_1240/audit.py)和[逐例对照](research/contract_1240/results/decisions.json.gz)。

**[T1239 · 证据间隔排序复核](research/ordering_1239/REVIEW.md)**　主读法的 36 次误拒都在初值 282000、提示 34，其中 30 项在同格已有未确定题分数更高。同题只改一条回执时有 2/192 对倒序。限制每组未确定题出答至多 1/24 时，单靠此间隔单调出答的最弱组上界为 17/24，达不到 22/24。附[独立复算](research/ordering_1239/audit.py)和[逐例对照](research/ordering_1239/results/decisions.json.gz)。

**[T1238 · 只读动量估计](research/carry_1238/REVIEW.md)**　只读估计让换回执翻转从 20 降到 6，换序从 54 降到 8。可确定题实际答对从 318/384 升到 348/384，但初值 282000 的先教侧退步，最弱格仅 14/24，主检验未过。附[独立复算](research/carry_1238/audit.py)和[逐例对照](research/carry_1238/results/score.json)。

**[T1237 · 末步动量干预](research/momentum_1237/REVIEW.md)**　清除末步继承动量改变了 69/384 次决定。后教侧误拒从 56 降至 41，先教侧却从 10 增至 50。原投影实际答对从 318 降到 293，未通过。附[独立复算](research/momentum_1237/audit.py)和[逐例对照](research/momentum_1237/results/score.json)。

**[T1236 · 校正与任务分离](research/separation_1236/REVIEW.md)**　读出校正使可确定题实际答对从 318/384 升至 332/384。另一任务回执和先后顺序造成的翻转分别从 20 降到 14、54 降到 42，均未减半。主检验未通过。附[独立复算](research/separation_1236/audit.py)和[逐例对照](research/separation_1236/results/score.json)。

**[T1235 · 区分另一任务反馈和教学先后](research/order_1235/REVIEW.md)**　保持本侧可确定时，只换另一任务的一条回执，20/192 对改变是否作答。只交换教学先后，54/192 对改变。两种对照中的原首选都没变。附[独立复算](research/order_1235/audit.py)和[逐例对照](research/order_1235/results/decisions.json.gz)。

**[T1234 · 混合教学复验](research/mixed_1234/REVIEW.md)**　换坐标和配对后，隐向量校正把已教项从 1707/1728 提至 1728/1728，修复 21 项且零新增，主检验通过。单独测暂缓对照时，一一组两题同时正确仅 64/96，未过。附[独立复算](research/mixed_1234/audit.py)和[逐例对照](research/mixed_1234/results/score.json)。

**[T1233 · 证据不足时暂缓作答](research/abstain_1233/REVIEW.md)**　未确定的 576 项全部暂缓，Brier 从 0.8624 降到 0.7500。代价是一一对应组少答 13 道原本正确的新题，两题同时答对从 96/96 降到 83/96，最弱组 17/24，未达 22/24。附[独立复算](research/abstain_1233/audit.py)和[逐例对照](research/abstain_1233/results/decisions.json.gz)。

**[T1232 · 第二快矩阵回读](research/residual_1232/REVIEW.md)**　直接读取救回 21/24 个旧错，新增 1/1512 个错误，最弱位置 21/24，主检验未过。隐向量校正对照答对 1536/1536。附[独立复算](research/residual_1232/audit.py)和[逐例对照](research/residual_1232/results/score.json)。

**[T1231 · 换配对与重复反馈](research/variation_1231/REVIEW.md)**　换坐标和配对后，一一对应组两题同时正确 96/96。三组已教项共答对 1512/1536，最弱一项 19/24。未确定答案的 576 项平均最高概率 43.81%，Brier 0.8624，超过 0.76 上限。两初值均未通过。附[独立复算](research/variation_1231/audit.py)和[逐例对照](research/variation_1231/results/score.json)。

**[T1230 · 从列空间识别已教问题](research/span_1230/REVIEW.md)**　按第一快矩阵的列空间识别已教问题，六个漏读全部修复，回读由 1142/1152 升至 1148/1152，四个原始差量错误仍在。两道新题同时正确 192/192。附[独立复算](research/span_1230/audit.py)和[逐例对照](research/span_1230/results/score.json)。

**[T1229 · 按问题分离证据](research/binding_1229/REVIEW.md)**　需要不同答案时，两题同时答对从 0/96 升至 96/96，交换类别证据后回到 0/96。已教内容回读 1142/1152，最弱一项 19/24，低于预设 22/24。全版未通过。附[独立复算](research/binding_1229/audit.py)和[逐例对照](research/binding_1229/results/score.json)。

**[T1228 · 双任务交替写入](research/interleave_1228/REVIEW.md)**　两任务交替写入后，需要同一答案时两题同时正确 95/96，需要不同答案时 0/96。单独学习两种情形均为 96/96。共享排序无法把反馈归给对应任务。附[独立复算](research/interleave_1228/audit.py)和[逐例对照](research/interleave_1228/results/score.json)。

**[T1227 · 固定门槛复验](research/holdout_1227/REVIEW.md)**　固定 1/8 在另一组坐标通过全部四组预设检查。同状态回读从 135/1536 增至 1536/1536。两族等权新题 58.62%，但有重复的规则仅 17.24%，低于禁写 25%。附[独立复算](research/holdout_1227/audit.py)和[逐例对照](research/holdout_1227/results/score.json)。

**[T1226 · 已教题漏读定位](research/readback_1226/REVIEW.md)**　两种顺序共 1536 次回读，原门控正确 140 次，原生 728 次，写后减空态分数正确 1530 次。门关闭时漏掉了 1390 个本可直接读对的答案。附[独立复算](research/readback_1226/audit.py)和[分组对照](research/readback_1226/results/report.json)。

**[T1225 · 连续三次教学与排序](research/rank_1225/REVIEW.md)**　三次不同教学后，带人工偏好的软排序在两族等权时从 28.74% 升至 58.62%，四组均达到该分布首选上界。但正常顺序回读仅 61/768，第三项 0/256，四组均未通过。附[独立复算](research/rank_1225/audit.py)和[逐例对照](research/rank_1225/results/score.json)。

**[T1224 · 唯一性与额外反馈](research/ambiguity_1224/REVIEW.md)**　在唯一与重复两族各半的四值任务中，即使已知正确属性且看完另外三个取值，覆盖至少一半时最低条件误排率仍为 7.89%，高于 5% 上限。目标答对的理论上界从 28.74% 增至 58.62%。附[独立复算](research/ambiguity_1224/audit.py)和[逐例对照](research/ambiguity_1224/results/prefixes.json)。

**[T1223 · 从个人更新识别任务范围和排除类别](research/scope_1223/REVIEW.md)**　单次教学后，主组从快矩阵读对 256/256 个回执类别，留出题按相关采用、无关排除通过 192/192 对，关闭排除时 144/192。第一批提示 35 的固定门也通过 48/48，未达到预设领先要求。附[独立复算](research/scope_1223/verify.py)和[逐例对照](research/scope_1223/results/score.json)。

**[T1222 · 快矩阵改动与证据适用范围](research/energy_1222/REVIEW.md)**　用当前问题读取快矩阵的改动，强制四选一从 34/192 提高到 144/192。允许无依据时暂缓则通过 192/192。第一批提示 35 与固定门同为 36/48，没有达到领先 5 对的要求。附[独立复算](research/energy_1222/verify.py)和[逐例对照](research/energy_1222/results/score.json)。

**[T1221 · 第四层无写入偏好校准](research/prior_1221/REVIEW.md)**　保护组把留出配对从 34/192 提高到 54/192。第一批 34→32，第二批 0→22，四条件均低于 24/48。自由组通过 48/192。附[独立复算](research/prior_1221/verify.py)和[逐例对照](research/prior_1221/results/score.json)。

**[T1220 · 竞争类约束与等量原目标](research/margin_1220/REVIEW.md)**　两组各追加 96 批训练后，竞争类目标通过 44/192 对，原目标通过 42/192 对，未追加训练时为 34/192。第二批两组都只过 1/96。附[独立复算](research/margin_1220/verify.py)和[逐例对照](research/margin_1220/results/score.json)。

**[T1219 · 两侧任务损失](research/pressure_1219/REVIEW.md)**　任务提示乘法开启后，64 对原例的两项平均损失逐对优于禁写与错配，仍有 53 对未答对。四条件的相关损失都下降，无关排除损失都上升。附[独立复算](research/pressure_1219/recount.py)和[逐例对照](research/pressure_1219/results/rows.json)。

**[T1218 · 冻结终点重放实际训练配对](research/replay_1218/REVIEW.md)**　冻结终点重放训练时的教学与问题配对，原提示门通过 9/64 对，加上任务提示乘法后为 11/64。第二批两种设置均为 0/32。附[独立复算](research/replay_1218/audit_replay.py)和[逐例对照](research/replay_1218/results/score.json)。

**[T1217 · 在读写键中保留任务提示](research/context_1217/REVIEW.md)**　任务提示参与读写键后，旧题误触发从 1108/4096 降到 75/4096。实际配对从 27/192 升到 34/192，第二批仍为 0/96。隔离检查通过，答题未过。附[独立复算](research/context_1217/verify.py)和[逐例对照](research/context_1217/results/score.json)。

**[T1216 · 换任务后的个人响应](research/boundary_1216/REVIEW.md)**　提示开启组的 724 次旧题误触发中，714 次保留了教学指定属性。同内容换到旧任务后，363/512 次仍触发。实际旧题损坏为零。附[独立复算](research/boundary_1216/recount.py)和[逐例对照](research/boundary_1216/results/rows.json)。

**[T1215 · 同题参照与旧题误触发](research/selfread_1215/REVIEW.md)**　以重答原题的分数变化为参照，提示门开关中心均能区分 192/192 对，但开启时原模型只答对 23 对，旧题相似度误触发 724/4096 次。附[独立复算](research/selfread_1215/recount.py)和[逐例对照](research/selfread_1215/results/rows.json)。

**[T1214 · 减去个人写入的共同响应](research/center_1214/REVIEW.md)**　提示组相关升、无关降从 16/192 增至 118/192 对，实际答题却从 27 对降至 23 对。第二批方向过线，最终通过 0/96 对。附[独立复算](research/center_1214/verify.py)和[逐例对照](research/center_1214/results/score.json)。

**[T1213 · 无关教学也会推高回执类别吗](research/sign_1213/REVIEW.md)**　176/192 对出现共同上升。无关复述 50 次，其中 48 次沿用写前首选。附[复算入口](research/sign_1213/signs.py)。

**[T1212 · 学习怎样读出个人写入](research/projection_1212/REVIEW.md)**　开启后通过 27/192 对，关闭时为 7 对，第二批只过 1 对。附[独立计分](research/projection_1212/verify.py)和[逐例对照](research/projection_1212/results/response.json)。

**[T1211 · 整体放大一次教学的影响够用吗](research/gain_1211/REVIEW.md)**　遍历所有非负倍数，四条件中最弱一项至多通过 8/48 对。附[离线复算](research/gain_1211/gain.py)和[计数复核](research/gain_1211/audit.py)。

**[T1210 · 选对内容之后，答案会改变吗](research/cuepool_1210/REVIEW.md)**　提示组通过 7/192 对，固定输入组通过 6 对，第二批未通过。附[逐题回放](research/cuepool_1210/viewer.py)与[独立复核](research/cuepool_1210/audit.py)。

**[T1209 · 改变回执向量的训练能否改善迁移](research/valuelearn_1209/REVIEW.md)**　接通组和原生组都只通过 0/192 对。附[逐题回放](research/valuelearn_1209/viewer.py)与[独立复核](research/valuelearn_1209/audit.py)。

**[T1208 · 写入目标能收到后续任务的梯度吗](research/valuepath_1208/REVIEW.md)**　8 组检验通过，尚未测量训练后的迁移。附[离线回放](research/valuepath_1208/viewer.py)与[独立复核](research/valuepath_1208/audit.py)。

**[T1207 · 跨提示教学能让模型切换依据吗](research/cuepairs_1207/REVIEW.md)**　排序组通过 1/192 对，唯一通过项换回执后仍给同一组答案。附[逐题回放](research/cuepairs_1207/viewer.py)与[独立复核](research/cuepairs_1207/audit.py)。

**[T1206 · 共用投影能选对经历吗](research/alignment_1206/REVIEW.md)**　3 组均为 0/384 对。相同坐标在两种提示下常偏向同一属性。附[逐题回放](research/alignment_1206/viewer.py)与[独立复核](research/alignment_1206/audit.py)。

**[T1205 · 把属性放到最后有用吗](research/position_1205/REVIEW.md)**　排除组 14/16 项写入差异增强。六种顺序均未通过迁移检验。附[逐例回放](research/position_1205/viewer.py)与[独立复算](research/position_1205/audit.py)。

**[T1204 · 教学题变了，两层矩阵和回答怎样变](research/localize_1204/REVIEW.md)**　单独读取第二或第四层写入均为 0/384 对。附[九格回放](research/localize_1204/viewer.py)与[只读核验](research/localize_1204/audit.py)。

**[T1203 · 排除一种错误答案能教会迁移吗](research/exclusion_1203/REVIEW.md)**　首批相关采用与无关复述均为 95/128。留出考题两组均为 0/192 对。附[逐例回放](research/exclusion_1203/viewer.py)与[独立核验](research/exclusion_1203/audit.py)。

**[T1202 · 两种经历，同样的回执](research/pairing_1202/REVIEW.md)**　成对组 0/256，打散组 3/256。附[逐题回放](research/pairing_1202/viewer.py)与[只读复核](research/pairing_1202/audit.py)。

**[T1201 · 能否分清反馈对应的内容](research/specificity_1201/REVIEW.md)**　扣除共同变化后，重答从 22/64 回到 16/64。附[逐题比较](research/specificity_1201/viewer.py)与[独立复核](research/specificity_1201/verify.py)。

**[T1200 · 回执写到了哪道题](research/feedback_1200/REVIEW.md)**　第二批重答净增 6 题，两批在相关和无关题上使用回执的比例相同。附[逐题交互对照](research/feedback_1200/viewer.py)和[只读核验](research/feedback_1200/audit1200.py)。

**[T1199 · 改答是不是学会了新规则](research/episodes_1199/REVIEW.md)**　两批改答 69 次，实际少答对 4 题。附[交互回放生成器](research/episodes_1199/viewer.py)、14 组对照及回执干预。

**[T1198 · 第三层更新与少样本迁移](research/transfer_1198/REVIEW.md)**　[T1197 的梯度与复原检查](research/inplace_1197/REVIEW.md)通过。两批 256 个留出答案均未随开关改变，附七种方案、逐例轨迹和机制诊断。

**[T1196 · 同预算下的复查时机](research/block_1196/REVIEW.md)**　相对固定日程少漏改 1,008 条、多错用 747 次。附可逐帧查看方向参数的[离线回放生成器](research/block_1196/viewer.py)、双进程演示和五种记忆对照。

**[T1195 · 重新核实旧规律](research/renew_1195/REVIEW.md)**　变化后 510/512 条轨迹获得新配对证据，但过早双查挤占了后续预算。附连续个体演示与失败分析。

**[T1194 · 旧关系何时失效](research/history_1194/REVIEW.md)**　同回执下少暂停 8,509 项，多错用 2,524 次。附风险估计、反转失败案例和跨进程演示。

**[T1193 · 如何减少漏改](research/miss_1193/REVIEW.md)**　同预算下少漏改 2,614 条，但多暂停 2,748 项，代价未过关。附跨进程演示、逐条更正记录和五类记忆对照。

**[T1192 · 什么时候值得多查一项](research/allocation_1192/REVIEW.md)**　同预算下按个人经历调整核实时机，总价低于错配日程，错用增加，漏改未过关。附五类对照和跨进程演示。

**[T1191 · 把同样的 16 次核实用在不同时间](research/probe_1191/REVIEW.md)**　六个个体、五类对照、23 阶段跨进程演示。配对能分清纯同向和反向，在独立与反转时失效。

**[T1190 · 过去的预测误差能否告诉个体何时值得等待](research/trust_1190/REVIEW.md)**　12 项预设检验有 7 项未通过。直接重训联合模型更省。附十种环境、五类个体对照和两进程接力演示。

**[T1189 · 什么时候值得等核实结果](research/paired_1189/REVIEW.md)**　每步仍查一项，三步变化恢复期节省 23.23，稳定和局部变化未通过。附跨进程演示、相同回执下的五个个体和等待成本。

**[T1188 · 从核实反馈学会何时沿用旧答](research/discrete_1188/REVIEW.md)**　同一询问下，持续互换后八步少花 10.25，局部互换全程多花 16.5。附不可区分的经历、五个个体的重启对照和复现入口。

**[T1187 · 旧判断还在，为什么没有恢复使用](research/dual_1187/REVIEW.md)**　短暂变化后，慢分支建议沿用而快分支建议暂停的 42 题中，旧答正确 39 次，混合只沿用 1 次。附概率阈值、持续变化对照及断点复验。

**[T1186 · 预测落空后如何调整旧判断](research/surprise_1186/REVIEW.md)**　整体互换时比常数更新少花 36，稳定时比逐源多花 35。附相同询问下的对照、恢复期失败及单步干预。

**[T1185 · 旧知识何时应暂停使用](research/suspension_1185/REVIEW.md)**　每步只核实两条撤回中的一条。联合更新在来源互换时胜过指数更新，在稳定环境落后。附同题回放、四层断点和未通过项。

**[T1184 · 怎样区分学过与未知](research/occupancy_1184/REVIEW.md)**　四个底座共 1536 次单址教学，直接用零行判空错拒 360 次。显式位图增加 12 字节，另附预留零行、核实与重启对照。

**[T1183 · 一次询问能否改善对其他来源的判断](research/matching_1183/REVIEW.md)**　换组后比单状态少错 23 次，区间仍跨零。附未询问来源的检验、四层对未知地址的强制作答及中断复核。

**[T1182 · 学会调整旧证据的权重后，选源更准了吗](research/relevance_1182/REVIEW.md)**　三种留出历史上预测优于手工加权，换组后仍错 395 次，未超过累计频率。附训练回执、跨进程续学和逐步风险复核。

**[T1181 · 回执由谁收集，会改变选源的效果吗](research/handover_1181/REVIEW.md)**　换组时六种历史只有一种支持加权的即时优势。自主换组后与单状态各错 391 次，附双向交接与恢复记录。

**[T1180 · 预测分歧和实际决策](research/blend_1180/REVIEW.md)**　相同历史下软加权比单状态少选同组 107 次，自行收集回执后却多选 11 次。附完整双状态重启、失败与资源记录。

**[T1179 · 保留旧经验后，能否判断何时再用它](research/recall_1179/REVIEW.md)**　按回执预测切换，换组后比单状态多错 23 次，未通过。附清空旧记忆的对照和舍入错误复核。

**[T1178 · 来源重新分组后怎样修订旧判断](research/recovery_1178/REVIEW.md)**　循环网络在换组后比旧法少错 53 次，但未确认超过累计频率，原分组恢复时也未达标。

**[T1177 · 可运行的来源学习与断点续学原型](research/sources_1177/REVIEW.md)**　从第一份回执恢复未完成的核实。稳定分组优于随机，来源重新分组后优势消失。附七条个体轨迹和 [Windows 入口](research/sources_1177/Run-SPORA-T1177.cmd)。

**[T1176 · 暂存异常能否避免误改](research/provisional_1176/REVIEW.md)**　清除个人待核实标记会改变后续作答。连续误报仍可能诱发错误改判，附七支恢复和干预记录。

**[T1175 · 第一条异常反馈能说明什么](research/feedback_1175/REVIEW.md)**　配对测试误报与真实反转。穷举短历史发现八种条件只有两种能触发切换，综合未通过。

**[T1174 · 比较不同询问的实际收益](research/paired_1174/REVIEW.md)**　增加训练监督仍未超过简单日程。附独立诊断、连续轨迹和中途恢复记录。

**[T1173 · 让个体根据疑点选择核实对象](research/inquiry_1173/REVIEW.md)**　保存经历和待查队列，恢复后继续选题。覆盖规则减少漏查，主窗口错误仍高于交替抽查。

**[T1172 · 另一类证据会怎样改变判断](research/timing_1172/REVIEW.md)**　加入核实时间与跨类内容后，在同步变化中超过同类网络，单独变化时仍可能误改无关判断。附四层首人恢复记录。

**[T1171 · 短暂反转后何时改判](research/duration_1171/REVIEW.md)**　相同的核实历史在不同环境中可能需要相反判断。附九组配对检验及同一记录能否兼顾三项要求的复核。

**[T1170 · 更早的核实证据能否改善判断](research/history_1170/REVIEW.md)**　循环网络会用到历史，但在五步后恢复的条件下错误更多，综合未通过。另见 [T1169 · 四级更新为何只跟最近反馈](research/speed_1169/REVIEW.md)。

**[T1167 · 四层读写与跨进程主动核实](research/active_1167/REVIEW.md)**　首个体恢复三份待查记录。另见 [T1168 · 消息一致时的漏查](research/coverage_1168/REVIEW.md)，增加抽查覆盖后仍未超过交替抽查。

**[T1162 · 可运行的连续个体和七方法对照](research/source_reliability_1162/README.md)**　从学习、核实、更正到新进程续学。附 420 条合成轨迹、失败记录与成本。

**[T1154 至 T1157 · 环境提示消失后怎样学习](core/feedback/PERSONAL.md)**　新增 96 组复算。两次变化后，完整反馈全程比清零多答对 74 题，但切换后的两个短窗口合计少答对 137 题。

**[T1151 至 T1153 · 沿用旧经验还是从头估计](core/feedback/TRANSFER.md)**　三名个体在两个分支重启后均逐步复现。规律反转后主法与清零同为 111/144，六次均未达到能力要求。

**[T1145 至 T1150 · 旧判断该不该改，经验能否迁移](core/feedback/REVISION.md)**　新增 132 组复算。只移交一个短期状态，早期迁移判据通过 3/12，绝对能力判据通过 0/12。

**[T1137 至 T1144 · 从误写个体继续 96 步](core/feedback/TIME.md)**　三份四层个体都能在刷新窗口中途重启。在线混合答对 217/288，固定各半 214/288，前者多误采纳一次。可复算 60 组时间实验及五种延迟条件的理论上界。

**[T1131 至 T1136 · 更新规则与过期读数](core/feedback/README.md)**　两个离线入口可重算 20 组对照。混合训练提高了连贯误导条件下的成绩，依然未超过线性对照。

**[运行同一个体的连续学习原型](core/journey/README.md)** · [一条完整经历](core/journey/TRACE.md) · [对照与失败](core/journey/RESULTS.md)

从仓库根目录运行 `python core/journey/demo.py run-1`，需要 NumPy。三个种子合计，新组合从 72 提高到 96/96。门网络加表达到相同成绩。两个来源同时出错时，三次都误写并漏改。

[研究导航与复验入口](core/README.md) · [状态](core/STATUS.md) · [决策](core/DECISION.md) · [失败记录和早期实验](core/history/)

近期工作覆盖个人参数、组合迁移、冲突核实和跨进程恢复。固定范围内的更正有所改善，任意范围、开放语言和成本优势仍未解决。现有证据不足以确认 AGI 潜力。

## 早期 P1 版本说明

当时阶段为 **P1 最小参数记忆实验**（2026-11-05），依据 v2.0 设计开始实现。首版模型为 SPORA T，969,576 个参数，随机初始化，使用真实梯度学习符号关联。

- [在线阅读完整设计](docs/SPORA-v2.md)
- [下载 Word 文档](SPORA%20%E6%9E%B6%E6%9E%84%EF%BC%9A%E9%9D%A2%E5%90%91%E6%8C%81%E7%BB%AD%E5%AD%A6%E4%B9%A0%E4%B8%8E%E7%94%9F%E6%80%81%E6%BC%94%E5%8C%96%E7%9A%84%E6%99%BA%E8%83%BD%E4%BD%93%E7%B3%BB%E7%BB%9F%E8%AE%BE%E8%AE%A1.docx)
- [首轮实践结果与已知问题](reports/P1-report.md)

核心路线是自定义结构、无预训练权重和可持久保存的神经参数记忆；巩固与局部扩容以独立验证通过为发布条件。普通推理不读取身份文档或原始经历；通过清空工作状态、冷启动和参数回退检验所学内容的来源。

设计包含最小网络规格、读写时序、从零课程、资源估算、对照实验和阶段门槛。参考文献支持局部机制，完整方案的有效性、长期成长与生命性仍是待研究问题。

当前原型能训练、保存个体、重新启动及进行只读查询。它只处理符号任务；语言、慢速巩固、环境行动和结构增长尚未完成。

P1 目录不包含训练权重。在本工作目录内模型已保存在 `checkpoints/`；在另一台电脑克隆源码后，需要从随机初始化运行训练，再通过 `create` 建立个体。

## 本地运行

工作目录：`D:\SPORA`。现有独立环境位于 `.venv`，已使用 GTX 1060 Max-Q 验证前向、反向与二阶梯度。

```powershell
Set-Location 'D:\SPORA'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m spora.cli info
.\.venv\Scripts\python.exe -m spora.cli learn 12 5
.\.venv\Scripts\python.exe -m spora.cli ask 12
```

`learn 12 5` 表示亲历一次“符号 12 对应结果 5”。`ask 12` 在新进程中读取参数，不读取前次命令或事件文本。当前键范围 0–63，结果范围 0–15；默认操作同一份 `checkpoints/individual.pt`。模型容量有限，不承诺无限记忆。

已知限制：初次学新关联与纠正旧关联并不等价。当前模型的一次纠错成功率较低，不能用于要求可靠覆盖旧事实的任务；增加经历数量会干扰早期记忆。默认个体已经历一次演示映射 `12 → 5`。

新建分支个体，或运行新的有限训练：

```powershell
.\.venv\Scripts\python.exe -m spora.cli --individual checkpoints/branch.pt create --foundation checkpoints/p1-seed7.pt
.\.venv\Scripts\python.exe -m spora.train --steps 1000 --seed 31 --device cuda --run-dir runs/p1-seed31 --checkpoint checkpoints/p1-seed31.pt
```

已存在的训练输出不会被静默覆盖。断点继续用 `--resume`，并保持原先 seed、batch-size 与 pairs；`--steps` 表示额外训练步数。

## 文件

- `spora/model.py`：因果骨干、快速神经权重及慢速专家。
- `spora/train.py`：短展开元训练；`spora/evaluate.py`：独立随机世界与重启审计。
- `spora/checkpoint.py`：原子保存、恢复与学习状态；`spora/cli.py`：符号交互入口。
- [实施边界](docs/P1-implementation.md)与[预设审计计划](configs/p1-audit-plan.json)。
- `runs/` 保存本地指标，`checkpoints/` 保存权重；虚拟环境、经历记录与张量不进入版本控制。

重新配置环境时使用 Python 3.11 和 `requirements.txt`；完整已安装版本见 `requirements-lock.txt`。不需要下载任何预训练模型。
