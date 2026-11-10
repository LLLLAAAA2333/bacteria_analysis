# 独立于神经数据的全 QC 化学 global score：a 与 u

2026-10-17，Asia/Shanghai。依据研究者指定的化学定义直接执行。全部 106 株、162 个 QC 合格注释、149 个测量 family 参与。

## Score 的确切定义

输入仍为 log₂(c / 1 ng/mL)。对每个分子按化学训练集均值与样本 SD（ddof=1）标准化，在各 family 内平均，再对全部 149 个 family 等权平均。

\[s_i=\frac{1}{149}\sum_f\frac{1}{n_f}\sum_{m\in f}\frac{\log_2 c_{im}-\mu_m}{\sigma_m}.\]

所有 162 个注释的权重均为正，每个 family 的权重和为 1/149。没有神经监督选组、候选组、聚类、PCA 或预测导向调权；a 与 u 使用完全相同的 score。最终 score 不再除以自身 SD。

全队列 score 范围为 -1.5109 至 0.7042，样本 SD 为 0.2794；一单位 score 不等于该 score 的一 SD。

完整数据图使用全队列化学标准化参数；留出验证仅用该折训练株估计化学均值和 SD，测试株应用训练参数。全部 135 个训练折均无零方差分子，因此没有删减分子或尺度回退。

## 留出预测比较

下表是全部 13 坐标的总平方误差相对各自训练均值基线的降低。正数表示优于均值，负数表示比均值更差；不是 RMSE 的降低比例。a 与 u 是不同目标，原始 RMSE 单位不同。

| 目标 | 留一株，株等权 | 留一菌属，株等权 | 留一菌属，属等权 |
|---|---:|---:|---:|
| a：保留模板系数幅度 | 0.16% | 2.27% | 1.95% |
| u：单位神经向量 | -0.21% | 0.52% | -0.29% |

![Held-out prediction comparison](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_independent_global_score_validation.png)

| 目标 | 留出方案 | 汇总权重 | 均值基线 RMSE | Score RMSE |
|---|---|---|---:|---:|
| a | leave_one_genus_out | strain_equal | 0.225450 | 0.222882 |
| a | leave_one_genus_out | genus_equal | 0.244851 | 0.242453 |
| a | leave_one_strain_out | strain_equal | 0.217973 | 0.217795 |
| a | leave_one_strain_out | genus_equal | 0.242454 | 0.240832 |
| u | leave_one_genus_out | strain_equal | 0.203364 | 0.202837 |
| u | leave_one_genus_out | genus_equal | 0.216753 | 0.217062 |
| u | leave_one_strain_out | strain_equal | 0.197499 | 0.197702 |
| u | leave_one_strain_out | genus_equal | 0.215056 | 0.215386 |

a 的 RMSE 单位为 ΔF/F₀，u 为无量纲单位系数。每个目标分别相对自身训练均值评价，不能通过两个 RMSE 的绝对大小判定 a 或 u 更好。

全数据训练内描述性 R²：a = 2.70%；u = 2.18%。该值不是独立预测结果。

## 散点和完整 13 神经元热图

两种目标的横轴均为同一个纯化学 global score，热图菌株列顺序完全一致（score 后按 ID 打破并列）。每列是一株，等宽列表示排序，不表示 score 数值间距。全部 13×106 个实际观测值保留，无行 z-score、均值中心化、删株或颜色截断。a/u 使用各自单位和完整范围的对称色标。

散点纵轴是观测神经向量减全体均值后，投影到对应 a 或 u 模型的单位斜率方向。化学 score 独立于神经数据，投影方向仍从神经数据拟合；因此正拟合斜率由构造决定，散点及线仅作描述，预测效果以留出结果为准。两种目标的神经投影方向不同。

a 为既有未分箱、RMS=1 时间模板得到的 SNR 筛选后有符号系数；u = a / ||a||₂。零值包括筛选零，符号遵循各自模板方向，不能直接等同于兴奋/抑制。

### a：保留模板系数幅度

![a scatter and heatmap](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_independent_global_score_a.png)

### u：单位神经向量

![u scatter and heatmap](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_independent_global_score_u.png)

## 核对与范围

- a 与 u 的 106 个留一株折、29 个留一菌属折完全相同；每株、每神经元、每方案只预测一次。
- 162 个注释完整保留在全数据和每一训练折中；各 family 总权重相等，两级平均与注释加权点积一致。
- 全数据和逐折 score 在 a/u 之间一致，构造函数不接收神经目标；化学标准化仅读取训练化学值。
- 两种目标共 270 折的预测从导出参数重建，最大差异 0；独立最小二乘核对最大差异 8.6e-16。
- 两张图全部点、拟合线和各 1,378 个热图值与导出表逐项核对。所有源文件、既有结果及 Notebook 保持不变。
- 完整逐神经元、逐属和既有已知属对照结果均保存，不按效果筛选。
- 神经模板、筛选及化学 QC 固定，仍是本队列的内部预测检查；没有把重叠折当独立实验计算置信区间或显著性。
- 先前的四项 score 是另一套神经监督定义，其六分子化学解释不自动适用于这里的新 score。

[方法](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/independent_global_score_protocol_20261017.md) · [全部数据和参数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/independent_global_score_20261017) · [执行脚本](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/scripts/fit_independent_global_score.py)
