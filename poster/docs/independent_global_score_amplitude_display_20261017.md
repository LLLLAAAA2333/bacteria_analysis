# 以 amplitude 为主的神经趋势热图

2026-10-17。研究者明确选择未单位化 amplitude a 作为当前主神经目标，关注实际响应量级及神经配置；u 仅保留为历史比较。当前图只展示 a，沿用 10 箱和趋势排序。

![Binned observed neural means](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_independent_global_score_amplitude_binned10.png)

- 横轴：仅按化学 score 划分的 10 个等样本量分位箱，每箱 10–11 株；刻度为中位数，并列出株数。箱的数值范围不同，绘图列宽相同。
- 纵轴：按箱均值与 score 箱中位数的 Spearman 相关从正到负排序，完整保留 13 个神经元；相关相同按原顺序排列。
- 颜色：箱内实测 amplitude 均值减该神经元全部 106 株的均值。仅移除固定基线，保留 ΔF/F₀ 单位及箱间幅度差异；不做每株 L2 单位化或行 z-score。
- a 为现有 SNR 筛选、未分箱时间模板提取的有符号系数。保留整体向量量级；系数符号仍遵循各神经元模板，不能直接等同于兴奋/抑制。
- 排序只用于展示，不是显著性检验；没有重新拟合神经模板或 chemical score。
- 分箱数根据本次“更细分箱”的要求设为 10，没有按趋势强弱搜索箱数或筛选神经元。排序指标和方向事先固定。
- 不把系数称为行为概率或响应概率。SD、四分位数和全部分箱成员另存；它们是描述性变异，不是置信区间。
- 颜色图概括组内均值，不能代替单株变异或此前的留出验证。原独立 score 的预测收益仍然很小。

[完整分箱数值和成员](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/independent_global_score_amplitude_binned10_20261017) · [原拟合结果](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/independent_global_score_results_20261017.md)

English caption: All 106 strains grouped into 10 equal-count bins of the same neural-independent chemical score (11, 11, 10, 11, 10, 11, 10, 11, 10, 11 strains). Columns show bin median scores; equal-width columns have unequal score ranges. Every cell is an observed within-bin mean minus that neuron's full-cohort mean, retaining signed amplitude a in delta F/F0. All 13 neurons are retained and ordered by descending Spearman correlation between the ten bin means and bin median score; ties use the original neuron order. Positive trends are above negative trends. This ordering is descriptive, not a significance test. No neuron SD scaling, smoothing, model-predicted values or color clipping. No per-strain unit normalization is applied. Subtracting a fixed neuron mean preserves between-bin amplitude differences and physical units. Within-bin SD and quartiles are exported as descriptive variation, not confidence intervals. This is a descriptive view of this mixed-genus cohort, not additional held-out predictive evidence.
