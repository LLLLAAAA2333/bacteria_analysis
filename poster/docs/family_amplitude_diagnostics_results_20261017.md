# 各 chemical family 与 amplitude：全 family 诊断

2026-10-17。全部 106 株、162 个 QC 注释、149 个固定测量 family、13 个神经元。

**family 是 Mass × column 测量分组，不是生化通路或 Class。** 全部分子完整保留；神经数据只用于拟合和评估关系，未用于定义、选取、翻转或调权 family score。原 Figure 4 及 global score 均未修改。

本次结果支持：**一维等权 global 平均掩盖了部分 family 与 amplitude 的关联；各 family 的关系并不一致，既有正负方向相抵，也有强弱差别。** 因此 global 的弱表现不能概括为所有 family 均无预测信息。描述性抵消分解不能单独量化噪声、弱关联稀释和真实反向关联分别造成多少预测损失。

## 单个 family 的关系是否强于 global？

每个 family 分别拟合完整 13 维原始 amplitude，不建立新的监督投影。R² 按原始 ΔF/F₀ 各坐标的总平方变异计算，幅度变异较大的神经元贡献更大；不是逐神经元 R² 的等权平均。

| 指标 | 149 个 family 中位数 | 最小值 | 最大值 | Global |
|---|---:|---:|---:|---:|
| 训练 R²（13 维整体） | 1.90% | 0.17% | 24.61% | 2.70% |
| 留一菌株误差改善，株等权 | 0.29% | -6.71% | 20.44% | 0.16% |
| 留一属误差改善，株等权 | -0.74% | -19.91% | 17.98% | 2.27% |
| 留一属误差改善，属等权 | -0.71% | -22.72% | 21.60% | 1.95% |

52/149 个 family 在留一菌株与留一属的株等权验证中均优于训练均值基线；19/149 个在两种验证中均超过 global。这里只计数，未以此筛选分子或重新构建 score。

验证改善为 `1 − SSE_model / SSE_training_mean`，负数表示更差。最大值是全 149 项探索中的观察最大值，不是经过选择校正的独立发现。全部 family 及逐神经元结果均导出。

以留一属、株等权表现的**观察最大值**说明：F048（Arginine；175.1 / 70.0 | Amide）训练 R² = 24.61%，留一菌株改善 20.44%，留一属改善 17.98%（属等权 21.60%）。其训练内解释变异的 92.2% 来自 AWCON；不能解释为 13 个神经元均具有同样强的关系。报告这一结果没有把该 family 选入新 score。

## 哪些方向在平均中相抵？

`c_fj = Cov(s_f, a_j)`；global 的 covariance 严格等于 `mean_f(c_fj)`。下表正负贡献均已除以 149，可直接相加得到 global covariance。

| Neuron | 正贡献 | 负贡献 | Global 净值 | 净值绝对值 / 正负绝对值之和 | 正/负 family 数 |
|---|---:|---:|---:|---:|---:|
| ASK | 0.005346 | -0.008790 | -0.003444 | 24.4% | 66/83 |
| ADL | 0.003621 | -0.002707 | 0.000914 | 14.4% | 94/55 |
| ASI | 0.001376 | -0.003612 | -0.002236 | 44.8% | 51/98 |
| AWA | 0.009991 | -0.007984 | 0.002007 | 11.2% | 81/68 |
| AWB | 0.009460 | -0.005448 | 0.004012 | 26.9% | 85/64 |
| ASG | 0.001137 | -0.000758 | 0.000379 | 20.0% | 93/56 |
| ADF | 0.031544 | -0.012742 | 0.018802 | 42.5% | 101/48 |
| ASH | 0.022565 | -0.012886 | 0.009678 | 27.3% | 91/58 |
| ASJ | 0.003045 | -0.008428 | -0.005383 | 46.9% | 50/99 |
| ASEL | 0.005511 | -0.009224 | -0.003713 | 25.2% | 62/87 |
| ASER | 0.002186 | -0.002580 | -0.000394 | 8.3% | 71/78 |
| AWCON | 0.031887 | -0.059237 | -0.027350 | 30.0% | 60/89 |
| AWCOFF | 0.004180 | -0.007825 | -0.003646 | 30.4% | 54/95 |

13 维 covariance 合成向量长度 / 各 family 向量长度之和 = **29.1%**；family 对之间方向余弦为负的比例为 46.7%。

这些数值量化当前样本中关联方向相抵的程度，**不能解释为相同比例的 R² 被损失，更不代表能够恢复相同比例的预测能力**。不同 family 相关，其 R² 不可相加。

## Score 范围收缩是否主要来自 family 的化学反向变化？

化学 family 间平均 Pearson r = 0.0731。实际 global score 方差 = 0.078066；仅保留各 family 方差项、令交叉 covariance 为零时为 0.006659；全部交叉 covariance 项合计 +0.071407。

因此需区分 family 的化学浓度变化方向，和它们与神经 amplitude 的关联方向。前者用化学 covariance 判断，后者用上面的有符号神经 covariance 判断。

## 检查图与完整数据

![Family cancellation and prediction](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_family_amplitude_diagnostics.png)

[全部 149 × 13 的有符号斜率与相关热图（PDF）](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_family_amplitude_all_families.pdf)。按化学 SuperClass、Class、注释名排序，不按神经关联或预测表现排序。左侧为每一 family-score SD 对应的 amplitude 变化，右侧为 Pearson r；后者仅描述相关程度，拟合目标始终为原始 amplitude。所有 family 显示，色标无截断。

## 解释边界与验证

正负关联混合本身也可由噪声、化学共变或属间差异形成。跨属留出只检验本队列中对未见属的预测，不能据此认定属内机制或因果方向。全部 149 项探索的逐项比较未做多重检验显著性声明；本次不搜索新的组合或权重。

- 全部 135 个折保留 162 个注释和 149 个 family，每株在每方案恰好留出一次。
- 逐折化学均值和 SD 与其训练株独立核对；global 留出预测重建最大误差 4.44e-16。
- 每折以固定化学次序的 3 个 family 及 global 做独立最小二乘检查，最大误差 6.66e-16。
- 全部 150 个全数据模型逐项重建最大误差 1.11e-16；covariance 恒等式最大误差 1.04e-17。
- 输入及现有 Figure 4、Notebook、图注、计算指南的 SHA256 前后相同。预测压缩包保留轴标签、全部观测、基线、预测及逐折模型参数；所有数组维度写入 manifest。

[全部 family 汇总](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/family_amplitude_diagnostics_20261017/family_summary.csv) · [逐 family × 神经元参数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/family_amplitude_diagnostics_20261017/full_parameters.csv) · [完整留出表现](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/family_amplitude_diagnostics_20261017/validation_performance.csv) · [方法](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/family_amplitude_diagnostics_protocol_20261017.md) · [脚本](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/scripts/diagnose_family_amplitude.py)
