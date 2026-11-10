# 按化学 score 分箱的神经趋势热图

2026-10-17。将单株矩阵改为分箱后的观测均值展示，化学 score、a/u、原拟合及留出结果均不改变。

![Binned observed neural means](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_independent_global_score_binned_means.png)

- 横轴：仅按化学 score 划分的 5 个等样本量分位箱；刻度为各箱 score 中位数，同时列出株数。
- 纵轴：原顺序的全部 13 个神经元；类别没有连续数值，不能对神经元身份进行数值分箱。
- 颜色：箱内实测系数均值减该神经元全部 106 株的均值。仅移除基线，保留 a/u 原单位，不做行 z-score。
- 分箱数在查看分箱均值前固定为 5，没有按趋势强弱搜索箱数、筛神经元或调换顺序。
- 不把系数称为行为概率或响应概率。SD、四分位数和全部分箱成员另存；它们是描述性变异，不是置信区间。
- 颜色图概括组内均值，不能代替单株变异或此前的留出验证。原独立 score 的预测收益仍然很小。

[完整分箱数值和成员](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/independent_global_score_binned_20261017) · [原拟合结果](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/independent_global_score_results_20261017.md)

English caption: All 106 strains grouped into five equal-count bins of the same neural-independent chemical score (22, 21, 21, 21, 21 strains). Columns show bin median scores. Every cell is an observed within-bin mean minus that neuron's full-cohort mean. Left, signed amplitude a in delta F/F0; right, unit coefficient u. All 13 neurons are retained in fixed order. No neuron SD scaling, smoothing, model-predicted values or color clipping. a and u have separate unit-specific symmetric color scales. Within-bin SD and quartiles are exported as descriptive variation, not confidence intervals. This is a descriptive view of this mixed-genus cohort, not additional held-out predictive evidence.
