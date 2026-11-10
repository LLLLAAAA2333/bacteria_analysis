# 全样本统一 score：主要结果

2026-10-12。全部 **106 株、29 个菌属**均符合既定配对数据条件，已建立单一 score 的逐神经元线性模型。**该流程具有小幅跨属预测能力，但当前证据提示它主要反映菌属层面的差异；在菌属信息之外，未观察到额外的属内预测收益。**这不是“每个菌属都能预测好”，也不是对菌属差异的因果归因。

![Global score validation](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/main/fig04_global_score_validation.png)

图中越靠左误差越低。左侧比较均值参照和统一 score；右侧在相同的 90 株上比较是否加入菌属信息。主模型始终只有一个化学 score；菌属相关模型仅作为解释性对照。

## 能否预测未参与训练的菌属

每次完整留出一个菌属，所有化学标准化、聚类、选组和直线拟合都只使用其他属。下表“平方误差降低”均相对该折训练全局均值，正数表示改善，不是 RMSE 的百分比变化。

| 测试方式 | 权重 | 均值参照 RMSE | Score RMSE | 平方误差降低 |
|---|---|---:|---:|---:|
| 留一株，106 株 | 每株等权 | 0.19750 | 0.19027 | 7.18% |
| 留一整个菌属，106 株 | 每株等权 | 0.20336 | 0.19815 | 5.06% |
| 留一整个菌属，29 属 | 每属等权 | 0.21675 | 0.21124 | 5.03% |

两种跨属汇总方式都给出约 5% 的误差降低，因此整体收益并不只依赖样本最多的 Bacteroides 获得较大权重。但收益并不普遍：29 个留出菌属中，13 个优于均值参照、16 个劣于参照；16 个菌属只有一株，不能据单株结果精确判断该属的总体表现。这里可以说有**有限的跨属预测信息**，还不能称为普遍、强效的跨属规律。

## 是否主要来自菌属间差异

在留一株验证中，仅对具有其他同属训练样本的 90 株进行配对比较（13 个至少两株的属）。四个模型使用完全相同的观测和留出划分。

| 输入信息 | RMSE | 相对训练全局均值的平方误差降低 |
|---|---:|---:|
| 无输入，仅训练全局均值 | 0.19288 | 0.00% |
| 仅统一 score | 0.18587 | 7.14% |
| 仅菌属身份／训练属均值 | 0.16860 | 23.59% |
| 菌属身份 + 同一 score | 0.16957 | 22.71% |

知道菌属身份比只知道 score 更有预测力。在此基础上再加入 score，平方误差反而增加 **1.15%**；按属等权时增加 **0.36%**，判断一致。因此，当前统一 score 尚未提供超出菌属身份的、可复现的共同属内线性预测收益。

作为描述性支持，全数据所选 score 的变异中 **68.68%** 位于菌属均值之间。但这个比例是 score 自身的变异构成，**不是“68.68% 的神经预测效果由菌属造成”**。结合留出对照，较合适的解释是：score 与菌属相关的神经配置结构存在重叠，现有预测信息主要体现为菌属层面的差异。

这与小幅跨属预测并不矛盾：一个化学状态可以帮助估计新菌属的大致神经配置，同时不足以区分同一属内部的不同菌株。不能因此宣称属内不存在其他化学信息；本次只检验当前统一 score 和一个共享属内斜率。

## 统一 score 的定义与稳定性

以全部 13 神经元坐标的训练 SSE 为统一选组目标，从 19 个合格化学组中选出包含 4 个 annotations、4 个 families 的一组。每项均使用训练 log₂ 浓度的均值和样本 SD 标准化，再等权平均：Arginine、Nicotinuric acid、Trimethyllysine、O-Phosphoethanolamine，各占 0.25。这是当前数据中的选择结果，不表示这些分子已被确认为因果信号。

全数据拟合及训练均值/SD已保存。外层验证重新选择组，以避免使用测试神经值：106/106 个留一株折、28/29 个留一属折选中与全数据完全相同的成员；留出 Limosilactobacillus 时选择了另一组 5 个 annotations。该折照常保留，不按结果改选组。因此，上面的验证严格对应**统一 score 学习流程**，不是对事后固定这四项公式的独立外部验证。

预测目标是原 13 维 signed coefficient 的单位向量，反映配置而不是绝对响应幅度。每个神经元有自己的截距和斜率。未增加多元 family 回归、非线性项、神经元方差缩放或预测截断。

## 完成范围和核对

- 106 株全部纳入主分析，无缺失填补；16 个单株菌属只缺少属内均值对照，仍完整参与跨属预测。
- 完成 106 个留一株折和 29 个留一属折，共 135 折、2,756 条 strain×neuron×scheme 预测。每株每神经元每方案恰好预测一次。
- 所有折都有合格化学组，无训练均值退回折。测试 score 超出训练范围的菌株分别为留一株 2 株、留一属 9 株；均未删点。
- 导出化学权重、训练均值/SD、神经参数和属均值后独立重建全部预测，与保存预测的最大差值为 0。
- 16 项针对性和相关科学约定检查通过，包括完整菌属隔离、外层测试神经值不影响拟合、独立哑变量 OLS 核对菌属对照、未知菌属不填补、纳入规则和两种误差加权。分析运行约 5.8 秒。
- 原始数据、神经筛选/模板/单位化和以前的属内结果保持不变；未运行完整 Notebook。全样本验证图成为 Figure 4 的主入口，原两属图按原文件内容保留为补充。

这些是固定神经表示和全局化学 QC 下的内部验证点估计。折间训练集重叠，历史探索已使用过此数据，没有独立外部队列；记录菌属也不是完整的系统发育、培养介质或实验批次控制。本次不报告将折当独立样本的置信区间或“显著改善”，也不将菌属对照解释为精确的因果贡献。

## 文件

- [执行前确定的方法](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/global_score_protocol.md)
- [总体预测比较](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/global_score_20261012/overall_comparison.csv)
- [逐株预测](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/global_score_20261012/predictions.csv)
- [逐菌属及神经元结果](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/global_score_20261012/genus_performance.csv)
- [统一 score 的化学参数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/global_score_20261012/full_chemical_parameters.csv)
- [统一 score 的神经线性参数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/global_score_20261012/full_neural_parameters.csv)
- [Notebook 可调用函数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/src/poster_analysis/global_score.py)
- [代码、数据和输出哈希](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/global_score_20261012/manifest.json)
