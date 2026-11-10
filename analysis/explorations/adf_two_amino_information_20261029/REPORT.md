# ADF 与两个氨基酸成分：方向稳定性和增量信息

2026-10-29

**总体上支持 ADF 与 1-甲基组氨酸正向、与瓜氨酸负向的关系，但各菌属内的稳定程度不同。两个成分共享大量反向变化的信息，1-甲基组氨酸保留了更明确的额外预测信息；瓜氨酸的额外信息较小，也更依赖菌属。**

本轮固定考察这两个成分，沿用 106 株训练池、52 株评估样本、9 个菌属和 5 个来源组。所有预测均为来源留出预测，内层重新选择 Ridge 惩罚，神经模板、尺度与条件回归均在相应训练分区内拟合。下文 M 指 1-甲基组氨酸，C 指瓜氨酸。主要化学读数是各自 log2 报告浓度减去全体 149 个测量家族的平均 log2 值 G。

此前报告的是联合神经模型中的 ADF 系数；本轮直接计算每个菌属内 ADF 与成分的关系，并控制另一个成分。每株 ADF 幅度来自排除该株来源组后学习的模板，保留此前的响应筛选规则。全部 15 个内外层 ADF 模板同向，与参考模板的余弦相似度为 0.974–1.000。

**相反方向在各属内有多稳定**

只控制菌属均值时，M 与 C 的相关为 **−0.625**；ADF 与 M 为 **+0.449**，与 C 为 **−0.411**。进一步控制伙伴成分后，两条偏相关分别为 **+0.269** 和 **−0.188**。逐一删除任一菌属或来源组，这两个合并偏相关的方向都保留。

同时控制菌属和来源组后，M-C 仍为 −0.518，ADF-M|C 为 +0.193，ADF-C|M 为 −0.102。此时删除不同来源组，M 的偏相关维持 +0.152 至 +0.255；C 的偏相关为 −0.246 至 +0.132，出现翻转。合并层面的 M 增量方向更稳定。

| 菌属（菌株数） | ADF–M | ADF–C | ADF–M，控制 C | ADF–C，控制 M |
|---|---:|---:|---:|---:|
| Bifidobacterium（11） | +0.624 | −0.338 | +0.568 | +0.131 |
| Enterococcus（6） | +0.171 | −0.203 | +0.259 | −0.281 |
| Escherichia（5） | +0.468 | −0.657 | +0.020 | −0.522 |
| Lactiplantibacillus（4） | +0.699 | −0.795 | −0.814 | −0.870 |
| Lactobacillus（5） | +0.131 | −0.945 | −0.615 | −0.965 |
| Leuconostoc（3） | −0.455 | +0.471 | — | — |
| Limosilactobacillus（6） | −0.157 | −0.458 | −0.594 | −0.690 |
| Pediococcus（7） | +0.872 | −0.873 | +0.338 | −0.342 |
| Streptococcus（5） | +0.474 | −0.771 | +0.164 | −0.701 |

表中是属内 Pearson 相关或线性偏相关，不是显著性检验。控制后剩余相关自由度不足 1 时不计算，所以 Leuconostoc 的偏相关留空。未控制伙伴成分时，7/9 个属同时符合 M 正、C 负；控制彼此后，8 个可计算的属中有 4 个仍同时符合这组方向，其中 Escherichia 的 M 偏相关接近零。

![Genus-specific ADF associations](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_two_amino_information_20261029/figures/genus_adf_directions.png)

*Within-genus associations between outer-held-out ADF amplitudes and relative chemical levels. Gray circles show marginal correlations; teal diamonds show partial correlations controlling the other chemical. All nine genera are retained. The conditional correlation is undefined for Leuconostoc (n=3) under the minimum residual-degrees-of-freedom rule. Lines connect two estimates, not confidence limits.*

几个具体的属内结果值得区分：

- **Pediococcus 最清楚地保留 M 的条件方向。** 控制 C 后 r=+0.338；逐一去掉菌株时 7/7 次仍为正，逐一去掉来源组时 4/4 次仍为正，但幅度可下降到 +0.013。C 的条件方向随删除来源变化。
- **Bifidobacterium 更偏向 M。** 控制 M 后，原先 ADF–C 的负相关消失；M 的条件相关为 +0.568。不过去掉 A189 后变为 −0.126，去掉其所在 S2 来源后为 −0.016，因此需要保留这个影响点信息。
- **Lactobacillus 更偏向 C。** C 的偏相关为 −0.965，逐株删除 5/5 次仍为负；M 原来的弱正相关在控制 C 后转为负。Streptococcus 的 C 偏相关也在逐株删除 5/5 次中保持负向。
- **Limosilactobacillus 的 M 方向不稳定。** A300 是关键影响株：去掉它后，ADF–M 从 −0.157 变为 +0.992。该属有 4/6 株在现有响应筛选后的 ADF 幅度为零，剩余方向非常依赖少数非零响应。高删除后相关不能当作新的独立验证。
- **Lactiplantibacillus、Leuconostoc 难以拆开两个成分。** 两者的 M-C 相关分别为 −0.985、−0.9998，加上只有 4 株和 3 株，条件系数的符号容易受近共线性和样本影响。

所有逐株、逐来源、逐属删除结果均保存；这些检查保留已经计算的 ADF 坐标，重新计算关联，属于影响与稳定性诊断，不是重新拟合后的置信区间。

**控制另一个成分后，ADF 还能提供多少信息**

为预测 M，先用“菌属 + C”作为基线，再加入 ADF；为预测 C，先用“菌属 + M”，再加入 ADF。伙伴成分和菌属均值不受惩罚，ADF 的惩罚在内层来源分组中选择。测试时提供真实伙伴成分，所以这是一项条件信息检验。

| 预测对象 | 伙伴成分基线 RMSE | 加入 ADF 后 RMSE | 额外平方误差改善 | 来源组结果 |
|---|---:|---:|---:|---|
| 1-甲基组氨酸 | 0.3582 | 0.3410 | **9.40%** | 5/5 改善 |
| 瓜氨酸 | 0.8354 | 0.8312 | **1.01%** | 2 改善、2 为零、1 变差 |

RMSE 单位为 log2 读数。这里的百分比以伙伴成分基线的误差为分母，与上一轮以同属均值为基线的 42.3%、14.8% 不是同一个指标。控制 C 后，ADF 对 M 的系数五折均为正；控制 M 后，ADF 对 C 在三折为负、两折被完全收缩到零。

改用未减去 G 的 log2 原始浓度，并显式控制伙伴原始浓度和 G，额外改善仍分别为 **9.23% 和 1.83%**。因此主要的不对称结果在控制总体化学水平后仍保留。

![Conditional ADF information](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_two_amino_information_20261029/figures/conditional_adf_information.png)

*Extra held-out squared-error reduction after adding ADF to an unpenalized genus-plus-partner model. The raw-level sensitivity additionally controls the overall panel log mean. Bars show pooled gain; points show the five source groups and are not independent replicates. Zero gains occur when nested tuning selects infinite shrinkage for ADF. Both chemicals retain their negative or zero source results.*

条件信息也有属间差异。M 的主要正向收益来自 Bifidobacterium、Escherichia、Lactiplantibacillus、Pediococcus 和 Enterococcus；逐一移除任一菌属的评分后，合并改善仍为正，范围 3.95%–15.94%。C 的小幅总体收益较脆弱：移除 Lactobacillus 后为 −0.57%，移除 Streptococcus 后为 −0.09%。不过这两个属内 C 的额外改善分别达到 7.84%、25.68%，值得作为局部关系保留。

逐属偏相关估计该属自身的线性关系；逐属预测收益评估跨属共享系数和训练期同属校准对留出样本是否有用。两者的中心化方式、拟合样本不同，数值与排序不必一致。

**两个成分联合预测 ADF，是否明显优于单项**

反过来，以 ADF 响应为预测对象，在完全相同的来源留出样本上比较固定的五种化学表示。每个内层分区的 ADF 目标也重新使用该内层训练模板表达，避免内层验证使用外层已拟合模板。

| 化学预测信息 | 相对同属 ADF 均值的平方误差改善 |
|---|---:|
| 只有 1-甲基组氨酸 | 21.39% |
| 只有瓜氨酸 | 15.67% |
| 两个成分联合 | **22.36%** |
| 两者 log2 浓度比，M−C | **21.49%** |
| 两者相对读数的均值，(M+C)/2 | 1.65% |

![Joint chemical information about ADF](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_two_amino_information_20261029/figures/joint_chemical_information.png)

*Source-held-out prediction of ADF from the fixed chemical representations. Gains use the same genus-mean ADF baseline. M−C equals the raw log2 concentration ratio because the shared panel mean cancels. Each model is independently tuned; the both-chemical and transformed-coordinate Ridge penalties are not assumed invariant under reparameterization. This reverse prediction evaluates information, not causal direction.*

在已有 M 的基础上加入 C，ADF 预测误差只再下降 **1.24%**，五个来源组中三个改善、两个变差；在已有 C 的基础上加入 M，误差再下降 **7.94%**，五个来源组全部改善。这里的 1.24% 和 7.94% 以对应单项模型误差为分母；联合模型相对 M 单项的改善增加了 0.97 个百分点，相对 C 单项增加了 6.70 个百分点。

原始化学读数控制 G 后，这两个额外误差改善为 2.39%、10.37%，结论方向相同。两个成分在联合预测 ADF 时仍然五折保持 M 正、C 负，但系数异号本身不表示它们携带两套完全独立的信息。

浓度比模型已接近联合模型，而两者共同水平的预测收益很小。**结果更符合 ADF 的信息主要沿两者“一升一降”的方向分布，并保留以 M 为主的额外信息。** 这既解释了相反系数，也解释了为什么单独看到两条较好的预测关系，不能直接把两条收益相加。

**对 ADF 主线的更新**

ADF 与这两个成分的预测联系仍值得推进，研究表述可以进一步聚焦为“共享的反向化学变化，加上菌属依赖的成分增量”。优先考察 M 的条件信息，以 Pediococcus 为较稳定的属内方向案例；同时保留 Lactobacillus、Streptococcus 中更突出的 C 信息。A189、A300 是需要单独核对的影响株，而非预先排除的样本。

这里的“额外信息”指线性条件预测信息，不意味着两个成分统计独立或具有独立的直接感受通路。候选沿用此前同一队列的探索发现；各属只有 3–11 株和 2–4 个来源组，报告保留了小样本、近共线性和零幅度造成的边界。

**复核与结果文件**

6 个针对性合成测试通过；90 个拟合状态、90 个惩罚选择、360 个内层目标表达已独立核对。25 个不同训练/测试分区均无共享神经记录日期或动物。独立增广最小二乘与模型预测最大差异为 1.96×10⁻¹³ 以下；16 个逐属偏相关通过独立三相关公式复核。此前两个 ADF 单独预测模型的结果与惩罚精确复现。受保护输入、此前结果和 Notebook 保持不变。

- [分析协议](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_two_amino_information_20261029/PROTOCOL.md)；[关联与偏相关](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_two_amino_information_20261029/associations.csv)；[删除敏感性](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_two_amino_information_20261029/association_stability.csv)。
- [逐属预测表现](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_two_amino_information_20261029/performance_by_genus.csv)；[联合与单项的配对比较](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_two_amino_information_20261029/encoding_paired_comparisons.csv)；[英文图注](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_two_amino_information_20261029/FIGURE_CAPTIONS.md)。
- [Notebook 可调用的计算函数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/src/poster_analysis/adf_conditional.py)；[数值与来源复核](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_two_amino_information_20261029/verification.json)。

方法依据采用线性残差化的[偏回归解释](https://www.statsmodels.org/v0.12.2/examples/notebooks/generated/regression_plots.html)，以及[在训练分区内拟合预处理的交叉验证原则](https://scikit-learn.org/stable/modules/cross_validation.html)。完整预测、参数、训练身份、调参损失与图的 PNG/PDF/SVG 均保存在本目录。
