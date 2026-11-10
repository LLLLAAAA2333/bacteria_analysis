# Figure 4 的子样本是否保留同一种 chemical score 含义

2026-10-16。按当前 Figure 4 中 Bacteroides（29 株）和 Bifidobacterium（11 株）理解 subsample。此处不包括随机抽样或其他子样本定义。

**前述组成解释仅部分保留，不能把“前三项较高、三种羟基酸较低”整句话用于两个属内面板。** Figure 4 的全体与两个属内面板各自使用不同的 score。三个全局正向例子在局部 score 中仍为正相关，但三种羟基酸的负向关系没有保留。

下表均为各自菌株范围内的原始 Spearman ρ，没有 B 调整或显著性检验。仅检验此前明确列出的六个分子，不重新挑选局部有利特征；六项均不是相应 score 的成员，也不与其共享测量 family。

| 分子 | 全体：全局 score | Bacteroides：图中属内 score | Bifidobacterium：图中属内 score |
|---|---:|---:|---:|
| Glucaric acid | 0.721 | 0.809 | 0.818 |
| Glycerol 3-phosphate | 0.610 | 0.456 | 0.218 |
| Pantothenic acid(VB5) | 0.608 | 0.649 | 0.345 |
| 2-Hydroxycaproic acid | -0.463 | 0.557 | 0.527 |
| p-Hydroxymandelic acid | -0.463 | 0.449 | 0.055 |
| Phenyllactic acid | -0.457 | 0.529 | 0.055 |

Bacteroides 中，Glucaric acid、Pantothenic acid 与三个羟基酸共同正相关，说明全局的组成对比不能照搬到该属内 score。Bifidobacterium 中，Glucaric acid 仍为明显正向，另外两个正向特征较弱；2-Hydroxycaproic acid 为正向，另外两个羟基酸接近零。仅 11 株，不据此断言存在确定的反向机制。

这不只是重新选了局部 score 导致的差异：保持原全局四项 score 及其标准化参数不变，在 Bacteroides 内三种羟基酸的 ρ 也变为 0.052、0.266、0.261；在 Bifidobacterium 内则为 0.373、−0.209、−0.209。原先全队列负相关不能解释为普遍的属内负相关，属间组成差异可能参与形成全局关系。

已有逐属剔除结果回答的是“去掉一个属后，其余菌株的全局关联是否保留”，不能替代“单独在这个属内是否成立”。本次没有重拟合任何 score、神经模型或投影，也没有据结果更换局部成员。

**对 Figure 4 的影响：**全体面板可以使用此前的总体组成描述；两个属内面板需要各自的组成解释，当前不能给三列共享同一条具体化学含义。本次尚未为两个属内 score 搜索新的解释。

结果表：[完整五组比较](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_score_subsamples_20261016/composition_correlations.csv)

复现入口：[现有 Notebook](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/notebooks/03_global_chemical_neural.ipynb) 的末尾两格，只运行这两格即可，不依赖前面分析变量。

研究者随后澄清 subsample 指随机抽取部分菌株；本页仅保留为两属检查，不能用来回答随机子抽样问题。随机子样本结果见[对应分析](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/chemical_score_random_subsamples_20261016.md)，六分子解释在随机子样本中较稳定。
