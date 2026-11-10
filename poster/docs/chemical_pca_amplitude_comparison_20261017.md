# 纯化学 PCA：PC1、PC2 与 amplitude，及 global 对照

2026-10-17。按研究者指定方法，全部 106 株、162 个 QC 注释、149 个固定测量 family、13 个神经元。

## 方法与预先固定的选择

- 输入为现有 106 × 149 family score 矩阵：注释 log2 浓度标准化后在 family 内平均。PCA 仅中心化 family 列，不再按 family SD 标准化。
- PC1 和 PC2 固定为化学方差最大的前两个主成分；没有检查神经关系后选择、调换或旋转主成分。正负号固定为该 PC 最大绝对载荷为正，并列按 family ID。
- PC1、PC2 分别解释 24.99% 和 12.05% 的 family-score 总化学方差，合计 37.04%。这些比例不是神经方差解释率。
- 三个散点面板的纵坐标完全相同，沿用当前 Figure 4A 的 `(a − mean(a)) · d_global`，不重新寻找 PC 专属神经投影。保留原始 amplitude 的 ΔF/F₀ 单位，不做每株 L2 归一化。
- 每个横轴分别用纯化学数值划分 10 个等样本量箱，10–11 株/箱；global 继续使用原有分箱。横坐标为箱中位数，纵坐标为箱内投影的算术均值。
- 区间为 20,000 次全队列菌属 cluster bootstrap 的逐点 95% percentile 区间，随机种子 20261017。三个横轴共用同一组菌属抽样权重；所有菌株及超界点保留。区间条件于固定化学坐标、分箱及现有神经投影，不是独立验证。
- 散点使用不同单位的化学横轴、同一纵轴和同一纵轴显示范围；线条角度不能直接用来比较关系强弱。虚线是各横轴到相同投影的描述性 OLS。

## 关系与完整 amplitude 的验证

投影相关只描述当前共同纵轴。该方向原先由 global 与神经数据共同拟合，偏向 global 的神经方向；它不是对 PC 关系的中立或独立验证。另以完整 13 维原始 amplitude 评价每个固定化学轴，避免只凭投影判断全部神经信息。

| 化学横轴 | 固定投影 Pearson r | 固定投影 Spearman ρ | 13 维训练 R² | 留一菌株改善 | 留一属改善 | 留一属改善（属等权） |
|---|---:|---:|---:|---:|---:|---:|
| global | 0.231 | 0.259 | 2.70% | 0.16% | 2.27% | 1.95% |
| PC1 | 0.287 | 0.333 | 4.34% | 2.74% | 1.44% | 1.70% |
| PC2 | 0.375 | 0.574 | 7.30% | 6.51% | 1.72% | 1.26% |

留出改善为 `1 − test SSE_model / test SSE_training_mean`，负数表示比训练均值基线更差。每个化学轴分别拟合全部 13 坐标，不是把两个 PC 合并，也不是逐神经元 R² 的平均。

沿用相同 106 个留一菌株折和 29 个留一属折。每折只使用训练株化学数据估计分子尺度、family score、PCA 中心和载荷，固定保留该训练集的 PC1 和 PC2；神经回归只读取训练 amplitude。评估不使用 full-data 的神经显示投影，因此不会把该投影中的测试神经信息引入验证。模板和 QC 仍为固定的既有处理，不是从原始实验开始的端到端验证。

![PCA and global comparison](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04a_chemical_pca_amplitude_comparison.png)

预览共享纵轴范围为 -1.199 至 0.900 ΔF/F₀，完整纵轴范围为 -2.495 至 1.036。原 Figure 4、图注、计算指南、Notebook 和数据源均保留原样。

## 核对

- 全部 149 个 family 保留；两列载荷正交、单位长度，PC 方差与独立 covariance 特征值吻合，误差 6.39e-14。
- 三个面板全部原始纵坐标与旧 4A 相同；global 的横坐标、拟合线和 10 箱均值/区间从既有结果重建，最大差异 2.22e-16。
- global 留出预测与既有 amplitude 结果重建最大误差 5.55e-16；135 折、三个模型的独立最小二乘最大差异 4.02e-16。
- 11 个针对性单元检查通过，包括化学 PCA 对神经值完全不敏感、留出隔离、符号规则、全 family 保留、分箱及菌属 bootstrap。所有绘图坐标、30 个均值和区间端点均核对。

[比较汇总](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_pca_amplitude_20261017/comparison_summary.csv) · [全部 family 载荷](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_pca_amplitude_20261017/family_pca_parameters.csv) · [完整留出表现](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_pca_amplitude_20261017/validation_performance.csv) · [完整纵轴图](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04a_chemical_pca_amplitude_comparison_full_range.pdf) · [执行脚本](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/scripts/compare_chemical_pca_amplitude.py)
