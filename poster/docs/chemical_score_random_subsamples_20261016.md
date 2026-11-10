# 随机子样本中的 chemical score 组成解释

2026-10-16。研究者澄清 subsample 指从 106 株中随机抽取一部分。**在固定现有四项 score 的条件下，此前六个非成员分子的组成解释对随机子抽样较稳定。** 此结论针对现有混合菌属队列，不意味着每个属内都成立，也不是独立外部验证。

每株等概率、每次无放回抽取 27、53、80 株，各 5,000 次，随机种子 20261016。四项成员、权重和原全队列标准化参数全部固定；六个解释分子及预期方向沿用此前描述。只在抽中菌株内重算秩与相关，不重新选组、拟合 score 或选择解释分子。

高分对应的三个正向特征：Glucaric acid、Glycerol 3-phosphate、Pantothenic acid；三个负向特征：2-Hydroxycaproic acid、p-Hydroxymandelic acid、Phenyllactic acid。调整分析仍使用每个目标所在测量 family 之外的 B，并固定原全队列 family 中心。这是在检验已定义指标对子集的稳定性，不是检验一套从子集重新学习 score 的流程。

## 六个方向是否同时保留

| 每次抽取株数 | 原始关联：六方向同时保留 | 调整 B 后：六方向同时保留 |
|---:|---:|---:|
| 27 | 4977/5000（99.54%） | 4748/5000（94.96%） |
| 53 | 5000/5000（100.00%） | 5000/5000（100.00%） |
| 80 | 5000/5000（100.00%） | 5000/5000（100.00%） |

100% 表示本次 5,000 次抽样均保留，不保证所有可能子集都保留。抽取 27 株时，调整后最弱的单项是 Pantothenic acid，方向保留率 97.90%；六项联合保留率更低，为 94.96%。

## 抽取一半菌株时，相关强度也保留

下表为每次随机抽取 53 株、调整 B 后的相关中位数及中央 95% 子样本范围。该范围是现有有限队列的抽样分布，不是总体置信区间。

| 分子 | 相关中位数 | 中央 95% 子样本范围 |
|---|---:|---:|
| Glucaric acid | 0.527 | 0.326 至 0.686 |
| Glycerol 3-phosphate | 0.436 | 0.225 至 0.622 |
| Pantothenic acid(VB5) | 0.352 | 0.164 至 0.524 |
| 2-Hydroxycaproic acid | -0.414 | -0.585 至 -0.223 |
| p-Hydroxymandelic acid | -0.417 | -0.583 至 -0.224 |
| Phenyllactic acid | -0.421 | -0.587 至 -0.229 |

因此，对 Figure 4 的全局 score，可以保留这样的描述：**高分标记前三个命名分子较高、后三个命名羟基酸较低的总体组成状态；这一描述在随机抽取约一半或更多菌株时保留，在约四分之一的样本中也大多保留。**

## 与此前属内结果的区别

随机抽样在平均意义上保留原队列的菌属构成及属间差异；限定单个菌属会改变比较范围。随机子集稳定与属内关系改变并不矛盾。本次结果不能证明组成解释独立于菌属，也不能给 Figure 4 中另行学习的两个局部 score 自动赋予相同含义。

这些六分子例子最初来自全队列的事后观察；抽样仍复用同一批数据，且不同子集大量重叠。不将抽样次数当生物重复，不作普通 p 值或机制推断。测量资料不可补足的限制沿用研究者已确认的处置，不重新开启人工核实待办。

## 文件与核对

- [汇总表](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_score_random_subsamples_20261016/summary.csv)与[六方向联合稳定性](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_score_random_subsamples_20261016/joint_stability.csv)。
- [每次抽中的菌株](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_score_random_subsamples_20261016/draw_samples.csv.gz)与[每次关联值](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_score_random_subsamples_20261016/draw_correlations.csv.gz)，均为 gzip 压缩 CSV，可独立复算。
- [执行参数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_score_random_subsamples_20261016/execution_parameters.json)及[来源记录](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_score_random_subsamples_20261016/manifest.json)。
- [现有 Notebook](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/notebooks/03_global_chemical_neural.ipynb)末尾两个单元可复现；仅执行这两个单元，之前内容保留。

核对：全队列基线重建与已有原始/调整关联一致；三个针对性测试通过，包括并列秩与独立残差回归核对、无放回抽样与种子重放、全样本抽取恒等检查。全部 15,000 个抽样名单核对株数、唯一性和来源；另对九个预定抽样的六项原始/调整关联独立复算，均一致。所有输入哈希不变。
