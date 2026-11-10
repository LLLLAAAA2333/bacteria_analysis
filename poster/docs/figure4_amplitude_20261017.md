# 历史 Figure 4：独立 global score 与 amplitude

此处保留 2026-10-17 版本。2026-10-18 的正式 Figure 4 已改为固定 PLS chemical score、unit-response 投影与同 score 的 amplitude 分箱热图，见[当前坐标说明](figure4_pls_coordinates_20261018.md)。本页旧数据、图件及图注按原版本保留。

![Figure 4](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/main/fig04_global_score_amplitude.png)

2026-10-17。按研究者要求将 amplitude 散点和已选定的 10 箱、13 神经元趋势热图合并为当前 Figure 4。

- 两面板使用同一个独立于神经数据的全 QC score：162 个注释，149 个测量 family 等权。
- A 的纵轴显示范围为 -0.8 到 0.9 ΔF/F₀；7 个点低于下界、0 个点高于上界。三角标记保留它们的真实 score 横坐标。
- 纵轴收紧只影响展示。全部 106 株仍用于原拟合、投影中心、分箱均值和留出验证；没有按此窗口删除数据或重新拟合。
- B 保留全部 13 个神经元、10 个等样本量箱及原有 Spearman 趋势排序。颜色仍为箱均值减该神经元全体均值，保留 ΔF/F₀ 单位。
- 神经投影方向从数据学习，其正拟合斜率由构造决定；此图不替代留出预测检查。

[完整纵轴支持图](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_global_score_amplitude_full_range.png) · [所有超界点及真实数值](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/figure4_amplitude_20261017/offscale_points.csv) · [原拟合及验证](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/independent_global_score_results_20261017.md)

## English caption

A, the neural-independent global chemical score versus the projection of signed neural amplitude a in all 106 strains. The display window is −0.8 to 0.9 ΔF/F₀; 7 lower-range observations are marked by downward triangles at their true chemical scores. All observations remain in the fit and heatmap. B, observed amplitude means in ten equal-count score bins (10–11 strains), minus each neuron’s full-cohort mean. All 13 neurons are ordered by descending Spearman trend across bin means. The line and heatmap are descriptive. The chemical score uses all 162 QC annotations: training-standardized log₂ concentrations are averaged within each of 149 measurement families and then equally across families; no neural feature selection is used. The plotted amplitude projection is (a − mean(a)) dotted with the unit-length saved 13-neuron OLS slope vector, and the line projects saved OLS predictions. Its positive slope follows from this learned direction and is not independent predictive evidence. The axis restriction changes display only: no observation is removed from fitting, centering, binning, or validation. A full-range companion retains all actual coordinates. Heatmap columns show bin medians at equal width despite unequal score ranges; ties in neuron trend use original neuron order. No per-strain unit normalization, row SD scaling, smoothing, or heatmap color clipping is applied. Signs follow the existing templates and zeros include SNR-gated values. This assembly performs no refitting or new statistical testing.
