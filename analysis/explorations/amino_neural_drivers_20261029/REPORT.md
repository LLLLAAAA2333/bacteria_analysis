# 氨基酸/肽类：神经元、具体成分与菌属差异

2026-10-29

这次分析把线索收敛到了 **ADF—1-甲基组氨酸、ADF—瓜氨酸和 AWCON—精氨酸**。其中，1-甲基组氨酸是全部 52 个氨基酸/肽类测量家族中预测收益最高的单项；瓜氨酸与原类别读数正向一致，并有更广的逐属改善；精氨酸的关系更依赖菌属。原类别读数仍有预测价值，但它的总体收益主要集中在 Limosilactobacillus。

所有比较都沿用来源分组的嵌套交叉验证：106 株进入相应训练分区，52 株、9 个菌属可在“训练集中有同属菌株”的条件下接受跨来源评估。外层 5 个来源组的训练/测试不共享神经记录日期或动物。每个模型重新在训练来源内选择 Ridge 惩罚，神经时间模板也只使用相应训练分区。

下文“改善”统一指 **相对于训练期同属化学均值，预测平方误差下降的百分比**，不是分类准确率。相对成分读数是该成分的 log2 报告浓度减去全部 149 个测量家族的平均 log2 值；类别读数是 52 个氨基酸/肽类家族的均值减去同一总体均值，不等同于摩尔占比。

**哪些神经元对应哪些具体成分**

| 相对化学读数 | 13 神经元联合预测 | 主要神经元 | 去掉该神经元后重训 | 只用该神经元 | 仅从其他属学习斜率 |
|---|---:|---|---:|---:|---:|
| 1-Methylhistidine，1-甲基组氨酸 | 42.31% | ADF | 4.30% | 23.62% | 39.91% |
| Citrulline，瓜氨酸 | 14.85% | ADF | −0.69% | 15.48% | 9.64% |
| Arginine，精氨酸 | 8.05% | AWCON | 5.03% | 6.04% | 9.06% |

![Neural predictors of three chemical readouts](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/amino_neural_drivers_20261029/figures/candidate_neural_links.png)

*Three relative chemical readouts under source-held-out prediction. Every model is independently tuned within training sources. Bars show pooled squared-error reduction against the training-genus-mean baseline; negative values indicate worse prediction. Chemical candidates and highlighted neurons were selected within this cohort; these comparisons localize exploratory signals rather than independently validate their selection.*

1-甲基组氨酸的联合预测最依赖 ADF：删除后损失 **38.02 个百分点**；删除 ADL、ASJ 分别损失 13.21、11.27 个百分点。ADF 单独能保留 23.62% 的改善，联合信息还提供了额外收益。它的未减去总体背景的 log2 浓度也可预测，改善 15.93%，且五个来源组均为正。

瓜氨酸的对应关系最简洁：ADF 单独预测改善 15.48%，五个来源组和 8/9 个菌属都有改善；删除 ADF 后，13 神经元模型原有的收益基本消失。完整模型对原始 log2 浓度的改善为 10.36%。单神经元与完整模型的小幅差异是本队列的描述性结果，尚不构成两者性能优劣的独立检验。

精氨酸以 AWCON 为主要贡献者，删除后损失 3.02 个百分点，ASK、ASG 次之。单独使用 AWCON 的改善为 6.04%；原始 log2 浓度的完整模型改善为 8.22%。

按已经对齐的时间模板幅度，ADF 对 1-甲基组氨酸的条件回归系数在五折均为正，对瓜氨酸在五折均为负；AWCON 对精氨酸在五折均为正。因此不宜把 ADF 概括成一个“氨基酸总量探测器”：它的响应包含能区分不同成分的预测信息。这里的正负是模板幅度的模型方向，不直接代表神经兴奋/抑制或分子因果作用。

**预测关系在不同菌属中是否一致**

存在可共享的关系，但不同成分适用的菌属不同。斜率迁移检验在预测某个属时，完全排除该属的化学数据参与斜率拟合和惩罚选择；该属其他来源的训练菌株仍提供神经和化学均值校准，神经模板也沿用来源训练数据。因此它检验的是已校准菌属之间的关系迁移。

| 读数 | 联合模型改善的菌属数 | 迁移模型改善的菌属数 | 联合模型改善的来源组数 | 迁移模型改善的来源组数 |
|---|---:|---:|---:|---:|
| 1-甲基组氨酸 | 6/9 | 6/9 | 5/5 | 5/5 |
| 瓜氨酸 | 7/9 | 6/9 | 5/5 | 3/5 |
| 精氨酸 | 4/9 | 4/9 | 5/5 | 5/5 |

1-甲基组氨酸在 **Bifidobacterium、Escherichia、Lactiplantibacillus、Leuconostoc、Limosilactobacillus、Pediococcus** 六个属内均改善，迁移后保留同样的六个属；Enterococcus、Lactobacillus、Streptococcus 未改善。它的收益并不集中在原类别读数的主要贡献属：仅从评分中移除 Limosilactobacillus，完整模型仍有 41.31% 的改善；移除 A249 后仍有 41.12%。

方向与预测精度也有所区别：1-甲基组氨酸在九个属中，观测偏差与预测偏差的样本相关系数均为正；六个有收益的属为 0.72–0.98，但 Lactobacillus 仅为 0.038。未改善的三个属中，共享模型给出的变化幅度相对观测偏大。因此现有结果支持较一致的预测方向，同时保留菌属间的幅度差异。

![Genus-specific 1-Methylhistidine prediction](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/amino_neural_drivers_20261029/figures/methylhistidine_genus_prediction.png)

*Held-out RMSE for relative 1-Methylhistidine, by genus. Smaller errors indicate better prediction. Transferred slopes exclude the evaluation genus from supervised slope fitting and tuning while retaining its source-training mean calibration. Counts are held-out strains, not independent experimental replicates; each genus spans two to four source groups.*

瓜氨酸的完整模型只在 Enterococcus、Leuconostoc 未改善；迁移模型另在 Bifidobacterium 失去收益。去掉 Limosilactobacillus 的评分样本后，完整模型仍改善 14.64%，去掉 A249 后仍改善 13.05%，说明这条具体成分线索比类别总读数分散得多。

精氨酸的改善集中于 **Enterococcus、Lactobacillus、Limosilactobacillus、Pediococcus**；其余五个属的同属均值预测更好。这也说明“来源组均改善”不能替代逐属检查。几个属的精氨酸基线波动很小，百分比误差增幅会很大，下图保留绝对 RMSE 供比较。

![Genus-specific Citrulline and Arginine prediction](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/amino_neural_drivers_20261029/figures/candidate_genus_prediction.png)

*Held-out RMSE for relative Citrulline and Arginine under the same baseline, shared-slope and transferred-slope comparisons. Axes share a scale between these two panels. The separate 1-Methylhistidine figure uses a narrower RMSE scale. All nine eligible genera and their sample counts are shown; full numerical results include negative gains.*

**回到原来的氨基酸/肽类总读数**

联合预测的改善复现为 16.16%；仅从其他属学习斜率后为 18.44%。对这个总读数，删除 ASJ、ASH、ADF 分别损失 **7.05、4.80、4.14 个百分点**，它们是主要的联合贡献者。AWCOFF 单独预测最好，改善 8.35%，但删除后只损失约 0.03 个百分点，提示它的信息可被其他神经元部分替代。ASJ 单独的改善为 −7.85%，说明其贡献依赖与其他响应联合使用。

| 菌属 | 菌株数 | 来源组数 | 联合预测改善 | 迁移预测改善 |
|---|---:|---:|---:|---:|
| Bifidobacterium | 11 | 4 | −36.15% | 1.27% |
| Enterococcus | 6 | 4 | −224.52% | −239.21% |
| Escherichia | 5 | 2 | 25.38% | 27.40% |
| Lactiplantibacillus | 4 | 3 | −27.51% | −34.01% |
| Lactobacillus | 5 | 3 | 6.70% | 1.75% |
| Leuconostoc | 3 | 2 | 21.43% | 21.45% |
| Limosilactobacillus | 6 | 4 | 58.33% | 58.03% |
| Pediococcus | 7 | 4 | 22.80% | 26.84% |
| Streptococcus | 5 | 3 | −13.95% | −23.31% |

Enterococcus 的类别读数基线 RMSE 只有 0.0393，联合模型为 0.0708，因此相对误差增幅很大；绝对尺度见下图。

Limosilactobacillus 贡献了联合模型 **97.17% 的净误差改善**，其中 A249 一株贡献 77.10%。只从评分中移除该属后，总改善降至 0.63%；移除 A249 后为 4.60%。迁移模型中该属仍贡献 84.73% 的净改善。因此，原来的总类别信号具有明显的菌属和菌株集中性，具体成分拆分确实提供了新的、更分散的信息。

![Genus-specific amino-class prediction and influence](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/amino_neural_drivers_20261029/figures/genus_amino_transfer.png)

*Amino-class prediction error and each genus's share of the net squared-error reduction. Negative shares are losses that offset improvements elsewhere; shares sum to 100% within each model. These influence summaries use fixed saved predictions. Removing a genus or strain from scoring does not refit the models and is not a jackknife confidence interval.*

**哪些化学成员构成了原类别线索**

把类别读数精确拆成氨基酸/肽类部分与其他化学背景后，前者贡献了神经预测增量与观测偏差的净匹配量的 +126.55%，后者为 −26.55%。负数表示抵消；它们是有符号的交叉乘积贡献，不是解释方差比例。正向匹配的主要来源确实在氨基酸/肽类内部。

下表按原类别预测的正向匹配贡献排列前八个家族，保留单项预测失败的结果。名称按现有测量注释。

| 成分 | 占净匹配量 | 相对读数预测改善 | 原始 log2 浓度预测改善 |
|---|---:|---:|---:|
| Cysteic acid | 14.64% | 9.12% | −3.56% |
| Cystathionine | 10.74% | −0.27% | 0.62% |
| Citrulline | 10.07% | 14.85% | 10.36% |
| Arginine | 9.46% | 8.05% | 8.22% |
| Leucyl-Glycine | 8.20% | −7.48% | −4.76% |
| 3-Methylhistidine | 8.10% | −4.47% | −4.36% |
| S-Carboxymethyl-cysteine | 6.73% | 5.89% | 11.89% |
| Gama-glutamylalanine | 5.70% | −7.44% | 4.57% |

瓜氨酸、精氨酸同时具有较高的正向类别贡献和可复现的单项预测收益，因而成为第一轮具体候选。S-Carboxymethyl-cysteine 也值得保留；Leucyl-Glycine 和 Gama-glutamylalanine 虽参与类别共同变化，相对读数的单项预测尚未改善。

**1-甲基组氨酸与表中的 3-甲基组氨酸是两个不同的测量家族。** 1-甲基组氨酸对原类别匹配的贡献为 −3.06%，所以没有进入前八个正向贡献成员，却在完整单项筛查中给出最高的 42.31% 改善。它是另一个可解码的成分模式，不能只根据类别均值的贡献排序发现。完整筛查还保留了 5-Aminopentanoic acid 的相对读数 5.79%、原始 log2 浓度 7.16% 改善。

**当前结果支持的研究重点**

优先围绕 **ADF 与 1-甲基组氨酸/瓜氨酸的相反预测方向**组织这条线索，ADL、ASJ 作为 1-甲基组氨酸联合信息的补充；AWCON—精氨酸保留为菌属依赖更强的分支。已有结果支持神经群体包含成分层面的信息，下一步实验验证可以围绕这些明确候选展开。当前分析定位的是预测贡献，尚未识别直接受体、代谢通路或分子因果机制。

本轮的成分和神经元排序来自同一队列中的探索。52 个家族均已完整评估，三个候选的深入比较按先后发现分别记录于协议文件，未把它们当作预注册的独立验证。每属只有 3–11 株、2–4 个来源组；五折训练集相互重叠，图表给出描述性估计，不报告将这些折视为独立重复的 p 值。Bacteroides 的 29 株同在一个来源组，无法进入这里要求训练同属校准的跨来源检验；全部 29 个菌属的覆盖情况另存。

**复核与文件**

原类别与候选完整模型的预测、惩罚选择已精确复现。共独立核对 492 个拟合状态、1,191 个目标惩罚选择，独立正规方程与保存预测的最大误差为 2.53×10⁻¹³ 以下；来源隔离、迁移属排除、完整样本覆盖及化学/神经分解恒等式均通过，6 个针对性合成测试通过。已复核的输入、此前结果、Notebook 和正式海报文件哈希保持一致；未改写原始数据。

- [原分析协议](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/amino_neural_drivers_20261029/PROTOCOL.md)、[瓜氨酸/精氨酸跟进](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/amino_neural_drivers_20261029/CANDIDATE_FOLLOWUP.md)、[1-甲基组氨酸跟进](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/amino_neural_drivers_20261029/METHYLHISTIDINE_FOLLOWUP.md)、[结果后影响诊断](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/amino_neural_drivers_20261029/DIAGNOSTIC_NOTE.md)。
- [全部化学家族结果](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/amino_neural_drivers_20261029/chemical_summary.csv)、[类别神经元比较](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/amino_neural_drivers_20261029/neuron_summary.csv)、[全部菌属覆盖](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/amino_neural_drivers_20261029/genus_coverage.csv)。
- [1-甲基组氨酸逐属结果](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/amino_neural_drivers_20261029/methylhistidine_details/performance_by_genus.csv)、[瓜氨酸/精氨酸逐属结果](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/amino_neural_drivers_20261029/candidate_details/performance_by_genus.csv)、[完整图注](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/amino_neural_drivers_20261029/FIGURE_CAPTIONS.md)。

所有逐株预测、训练身份、模型参数、调参损失、来源与菌属影响表均保存在本目录及两个候选子目录；图同时提供 PNG、PDF、SVG。
