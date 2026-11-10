# Chemical score 拟合未单位化神经系数：结果

2026-10-17，Asia/Shanghai。按研究者要求执行 a 拟合，并为原 u 与两种 a 拟合增加完整热图。全部 106 株、29 属、13 神经坐标保留。

a 是既有 SNR 筛选、未分箱时间模板的有符号系数（ΔF/F₀）；u = a / ||a||₂。未重新筛选或拟合神经模板。

## 留出预测

下表为总平方误差相对各自训练均值基线的降低比例；正值为改善，负值为更差。不同神经目标的原始 RMSE 不能直接排名，改善比例也不能证明某种表示普遍优越。

| 神经目标与选组 | 留一株，株等权 | 留一菌属，株等权 | 留一菌属，属等权 |
|---|---:|---:|---:|
| u，原 score | 7.18% | 5.06% | 5.03% |
| a，同 score | 15.56% | 5.37% | 9.91% |
| a，重新选组 | 15.56% | 13.97% | 14.35% |

**两种 a 拟合之间的差异范围。**以下仅比较同一 a 目标上的预测误差，区分改用 a 与更换化学选组的影响。

- leave_one_genus_out，Limosilactobacillus（6 株）：同 score 的 MSE 为 0.291614，重新选组后为 0.214410。

两种 a 拟合的留一株预测相同；跨属汇总的额外收益全部来自上述一折。因此，重新选组后的较大跨属改善不表示各菌属普遍改善。

**幅度目标的误差权重。**在 a 重新选组、留一菌属、株等权汇总中，AWCON 占训练均值基线总平方误差的 65.27%，其预测改善贡献了总基线误差的 11.55%。因此，整体改善主要反映大幅度坐标，不能解释为全部 13 个神经元均改善；完整逐神经元结果已保留。

- **同 score 对照**：每折复用原 u 分析仅在该训练折发现的化学组与标准化，再用训练 a 拟合；没有把全数据四项公式固定传入验证。
- **a 重新选组**：每折以 a 的 13 坐标训练总 SSE 选择一个化学组；其余方法与原流程相同。
- 每种情况均为原来的 106 个留一株折和 29 个留一菌属折；每株、每神经元、每种方案恰好预测一次。

![Held-out comparison](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_score_amplitude_validation.png)

### 留出 RMSE 与单位

| 模型 | 留出方案 | 汇总权重 | 单位 | 均值基线 RMSE | Score RMSE |
|---|---|---|---|---:|---:|
| u，原 score | leave_one_genus_out | strain_equal | unit coefficient | 0.203364 | 0.198151 |
| u，原 score | leave_one_genus_out | genus_equal | unit coefficient | 0.216753 | 0.211236 |
| u，原 score | leave_one_strain_out | strain_equal | unit coefficient | 0.197499 | 0.190273 |
| u，原 score | leave_one_strain_out | genus_equal | unit coefficient | 0.215056 | 0.207660 |
| a，同 score | leave_one_genus_out | strain_equal | ΔF/F₀ | 0.225450 | 0.219315 |
| a，同 score | leave_one_genus_out | genus_equal | ΔF/F₀ | 0.244851 | 0.232404 |
| a，同 score | leave_one_strain_out | strain_equal | ΔF/F₀ | 0.217973 | 0.200295 |
| a，同 score | leave_one_strain_out | genus_equal | ΔF/F₀ | 0.242454 | 0.222975 |
| a，重新选组 | leave_one_genus_out | strain_equal | ΔF/F₀ | 0.225450 | 0.209115 |
| a，重新选组 | leave_one_genus_out | genus_equal | ΔF/F₀ | 0.244851 | 0.226604 |
| a，重新选组 | leave_one_strain_out | strain_equal | ΔF/F₀ | 0.217973 | 0.200295 |
| a，重新选组 | leave_one_strain_out | genus_equal | ΔF/F₀ | 0.242454 | 0.222975 |

### 菌属身份之外的对照

沿用原方案，只在留一株时训练集仍有同属样本的 90 株上评价。下列数值是菌属截距加 score 相对仅菌属均值的平方误差降低；正值才表示加入 score 有益。

- u，原 score：-1.15%，90 株。
- a，同 score：-0.62%，90 株。
- a，重新选组：-0.62%，90 株。

## 全数据选组与描述性拟合

| 模型 | 注释数 | 测量 family 数 | 训练内总 R² |
|---|---:|---:|---:|
| u，原 score | 4 | 4 | 9.35% |
| a，同 score | 4 | 4 | 19.39% |
| a，重新选组 | 4 | 4 | 19.39% |

原 u 与 a 同 score 的完整数据成员：Arginine、Nicotinuric acid、Trimethyllysine、O-Phosphoethanolamine。

a 重新选组的完整数据成员：Arginine、Nicotinuric acid、Trimethyllysine、O-Phosphoethanolamine。

各成员权重见 full_members.csv；仍为选中组内 family 等权、family 内成员等权。该训练 R² 来自选择后的全数据拟合，不是预测验证。

本次两种 a 拟合的全数据 score、预测线与热图相同；分开保存是为了对应不同的留出选组规则，不能当作两次独立重复验证。

- leave_one_genus_out：a 与 u 选中完全相同成员的折数为 28/29。
- leave_one_strain_out：a 与 u 选中完全相同成员的折数为 106/106。
- leave_one_genus_out / Limosilactobacillus：原 u 训练选组为 3-Hydroxymethylglutaric acid、Hexanoic acid、Malic acid、Methylsuccinic acid、Quinolinic Acid；a 训练选组为 Arginine、O-Phosphoethanolamine、Trimethyllysine。

## 散点与全部 13 神经元热图

每张图上方为同一模型的描述性 score–神经投影散点，下方为实际观测的 13×106 系数矩阵。所有菌株均保留，按该模型全数据 score、再按 ID 排序；每列为一株，等宽列表示排序，不表示数值 score 间距。

热图不做行 z-score、均值中心化、异常值删除或颜色截断。u 与 a 使用各自单位和完整范围的对称色标，颜色深浅不可跨目标直接比较。正负遵循既有神经模板方向，零值包含 SNR 筛选零，不能一概解释为无生理响应。

散点纵轴为 (观测向量 − 全体神经均值) · (斜率向量 / 斜率范数)，线为保存的 13 条 OLS 预测在同方向上的投影。方向用展示样本学习，正拟合斜率由构造决定；留出预测表才提供泛化检查。

### u，原 score

![u_original](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_global_score_with_heatmap.png)

### a，同 score

![a_same_score](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_global_score_amplitude_same_score.png)

### a，重新选组

![a_selected](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_global_amplitude_score_with_heatmap.png)

## 检查与范围

- a 的两套拟合各 135 折，预测从导出化学与神经参数重建，并用独立最小二乘求解核对。
- 最大预测重建差异 0；独立 OLS 最大差异 2.45e-15。
- 4 项新增幅度/投影检查与 7 项既有全局模型检查通过，涵盖测试目标隔离、幅度缩放、独立 OLS、组间隔离和完整热图。
- 所有实际绘图点、预测线及 13×106 热图值均与导出的展示表逐项核对。
- 原 u 预测、原化学与神经源表、现有 Figure 4、Notebook 和输入哈希保持不变。
- 固定全数据神经模板、筛选和既有化学 QC；这是当前菌株队列的内部探索，不能当作外部验证、原始测量端到端验证或因果机制。折间训练集重叠，没有计算朴素折间置信区间。

[执行前方法](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/score_amplitude_protocol_20261017.md) · [完整结果与 manifest](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/global_score_amplitude_20261017) · [执行脚本](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/scripts/compare_score_amplitude.py)
