# ADF 主线：混淆矩阵与模型表现曲线

2026-10-29

**已经完成混淆矩阵、ROC／PR 曲线、预测—实测图和误差累积分布图。** 在这批留出样本中，1-甲基组氨酸更受益于 13 个神经元的联合预测；瓜氨酸的高低排序由 ADF 单独预测表现更好。

全部图使用此前保存的 **52 株、9 个菌属、5 个来源组的来源留出预测**，每株的预测均由排除该来源组的数据训练得到。本轮未重新拟合模型。原任务预测连续化学读数；为绘制混淆矩阵，将读数分为“高于训练期同属均值”与“低于或等于该均值”。阈值来自训练数据，未用测试结果选择切点。两个成分分别评价，同一株可以同时属于两个成分的高水平组。

化学读数沿用 log2 报告浓度减去 149 个测量家族的平均 log2 水平；这里的“高”是相对训练期同属参考的高水平。1-甲基组氨酸有 17 株高、35 株低；瓜氨酸有 29 株高、23 株低。

| 预测对象 | 神经模型 | ROC AUC | PR 平均精确率 AP | 准确率 | 平衡准确率 | RMSE（log2） |
|---|---|---:|---:|---:|---:|---:|
| 1-甲基组氨酸 | 仅 ADF | 0.730 | 0.601 | 69.2% | 66.6% | 0.384 |
| 1-甲基组氨酸 | 13 个神经元 | **0.827** | **0.691** | **76.9%** | **79.8%** | **0.334** |
| 瓜氨酸 | 仅 ADF | **0.885** | **0.907** | **76.9%** | **75.7%** | **0.862** |
| 瓜氨酸 | 13 个神经元 | 0.760 | 0.818 | 65.4% | 64.9% | 0.865 |

平衡准确率是两类召回率的平均值，可避免样本数较多的类别主导评价。举例来说，将所有 1-甲基组氨酸样本都判为低水平，普通准确率也有 67.3%，但平衡准确率只有 50%。AP 的参考水平随正类比例而变，两种成分分别为 0.327 和 0.558，因此跨成分比较时需结合各自参考线。AP 使用召回率增量加权的精确率，不采用梯形积分。[计算定义](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

![High / low chemical prediction](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/figures/confusion_matrices.png)

*Observed classes are rows; predicted classes are columns. Cells show strain counts and within-row percentages. “Above” means above the outer-training same-genus mean. All models use the same 52 held-out strains and fixed class labels.*

对 1-甲基组氨酸，联合模型识别出 15/17 个高水平样本，ADF 单独识别出 10/17 个；低水平样本的误报则由 9 个变为 10 个。对瓜氨酸，ADF 单独识别出 25/29 个高水平样本，联合模型识别出 20/29 个，同时 ADF 的低水平误报也略少（8 个对 9 个）。

![ROC and precision-recall curves](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/figures/roc_pr_curves.png)

*ROC and PR curves pool the continuous prediction deviations across held-out sources. Circles mark the fixed zero cutoff. Dashed lines show the ROC no-discrimination reference and each target's positive prevalence. AUC and AP summarize ranking; the scores are not probabilities.*

**高低判断与浓度数值预测提供了不同的信息。** 瓜氨酸的 ADF AUC 达到 0.885，但预测幅度明显向同属均值收缩，RMSE 为 0.862，相比同属均值基线 0.938，平方误差下降 15.5%。它更擅长判断高低，仍未充分还原偏离均值的幅度。1-甲基组氨酸的联合模型 RMSE 为 0.334，相比基线 0.439，平方误差下降 42.3%。这些改善比例使用同属均值作分母，不是通常以测试集总体均值计算的 R²。

![Observed and predicted deviations](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/figures/regression_predictions.png)

*Each point is one held-out strain. Observed and predicted values subtract the same training-genus reference. Dashed lines show exact prediction. Scales match between models within each chemical.*

![Absolute-error cumulative distributions](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/figures/error_ecdf.png)

*The vertical axis gives the fraction of strains with absolute error at or below the horizontal-axis value. At a fixed fraction, a curve further left has smaller errors. The two chemicals use different horizontal scales; all errors are retained.*

**控制另一成分后的比较也已完成。** 下表的“伙伴成分”指预测 1-甲基组氨酸时提供真实瓜氨酸读数，预测瓜氨酸时提供真实 1-甲基组氨酸读数；两个模型都包含菌属信息。它们使用相同的高低标签，但测试时需要额外的化学测量。

| 预测对象 | 输入信息 | ROC AUC | AP | 平衡准确率 | RMSE（log2） |
|---|---|---:|---:|---:|---:|
| 1-甲基组氨酸 | 伙伴成分 | 0.835 | 0.640 | 78.3% | 0.358 |
| 1-甲基组氨酸 | 伙伴成分 + ADF | 0.803 | 0.624 | 81.3% | 0.341 |
| 瓜氨酸 | 伙伴成分 | 0.838 | 0.844 | 75.3% | 0.835 |
| 瓜氨酸 | 伙伴成分 + ADF | 0.853 | 0.853 | 79.6% | 0.831 |

控制瓜氨酸后，ADF 仍使 1-甲基组氨酸的平方误差额外下降 9.40%，固定阈值下净多判对 1 株；但 AUC 从 0.835 降至 0.803，AP 也略降。因此此前的“额外预测信息”具体体现在连续值误差和这个固定阈值的判断上，并非所有排序指标都改善。预测瓜氨酸时，加入 ADF 后平方误差额外下降 1.01%，固定阈值下净多判对 2 株，AUC 略升。这些高低评价没有替代此前的连续条件信息分析。

[条件模型混淆矩阵](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/supporting_figures/conditional_confusion_matrices.png) · [条件模型 ROC／PR 曲线](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/supporting_figures/conditional_roc_pr_curves.png)

合并表现不代表每个来源或菌属都同样稳定。瓜氨酸的 ADF 各来源 AUC 为 0.714–1.000，但固定阈值的平衡准确率为 35.7%–96.2%；来源内的排序较好，并不保证同一零阈值都适用。逐属结果也保留了反例：Leuconostoc 只有 3 株，瓜氨酸两个神经模型均为 AUC 0、全部高低判断错误。其他小属出现的 AUC 1 同样来自少量样本。完整的来源和菌属表保留样本数及两类支持数，便于对应此前的属内稳定性结果。

本轮回答的是已有菌属中新来源样本的预测表现。候选来自同一队列的先前探索，尚不构成独立队列的验证。图中没有将相关菌株当作独立重复来构造置信区间。现有 Ridge 模型采用闭式求解，没有按 epoch 记录的训练过程，因此本次曲线展示 ROC、PR 和实际留出误差分布。

全部 163 个既有结果文件通过前后哈希核验；所有模型的样本、实测值和参考均值一致。10 组模型／目标的 AUC 已用正负样本两两排序独立复核，AP 已用并列分数分组计算复核；混淆矩阵计数、曲线端点及固定切点均通过检查。5 个针对并列分数、完全收缩、单类样本和数值舍入的检查通过，之前的 RMSE 与误差改善精确复现。6 张图已逐张检查，均提供 PNG、PDF、SVG。

- [总体指标](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/metrics_overall.csv) · [逐来源指标](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/metrics_by_source_group.csv) · [逐菌属指标](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/metrics_by_genus.csv)。
- [逐株预测与分类](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/per_strain_predictions.csv) · [ROC／PR 原始坐标](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/curve_coordinates.csv) · [英文图注](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/FIGURE_CAPTIONS.md)。
- [计算脚本](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/evaluate_predictions.py) · [绘图脚本](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/render_figures.py) · [固定分析规则](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/PROTOCOL.md) · [数值复核](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/adf_prediction_performance_20261029/verification.json)。

复现命令（仓库根目录）：

```bash
.pixi/envs/default/bin/python analysis/explorations/adf_prediction_performance_20261029/evaluate_predictions.py
.pixi/envs/default/bin/python analysis/explorations/adf_prediction_performance_20261029/render_figures.py
```
