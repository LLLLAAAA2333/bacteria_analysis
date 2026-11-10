# Figure 4 的坐标与颜色如何得到

2026-10-18。按研究者最后确认的两张预览整理：A 使用固定 chemical score 与 unit-response 投影，B 使用同一 score 的 10 箱 amplitude 热图。全部 106 株、149 个化学测量 family 和 13 个神经元保留。

![Figure 4](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/main/fig04_chemical_neural_correspondence.png)

| 图中量 | 输入和变换 | 单位 |
| --- | --- | --- |
| A 横轴 | 浓度取 log₂，按注释标准化，family 内平均，再投影到固定化学权重 w | 无量纲 |
| A 纵轴 | 每株 13 维 amplitude 向量除以自身 L2 范数，减去全队列 unit 均值，再投影到固定神经权重 v | 无量纲 |
| B 横轴 | 按同一个固定 chemical score 分成 10 个等样本量箱，刻度标出箱中位 score 和株数 | score 无量纲；列宽相等 |
| B 颜色 | 箱内原始 amplitude 均值减去该神经元全部 106 株的均值 | ΔF/F₀ |

## A 横轴：162 项浓度变成一个固定化学坐标

设 c_im 是第 i 株、第 m 个化学注释的报告浓度，单位为 ng/mL。162 项输入均为已有完整、正值且通过 QC 的注释。本图不补值、不加伪计数，也不重新筛选。

先取 log₂，再用冻结时保存的全队列均值 μ_m 和样本标准差 s_m 标准化。样本标准差采用 ddof=1：

\[
L_{im}=\log_2\!\left(\frac{c_{im}}{1\,\mathrm{ng/mL}}\right),
\qquad z_{im}=\frac{L_{im}-\mu_m}{s_m}.
\]

162 个注释按已有 Mass×column 测量 family 归为 149 组。同一 family 内的注释先平均，使同一测量组不会因包含多个名称而重复计权。family 是测量分组，不能直接等同于已确认的单一分子或代谢通路：

\[
S_{if}=\frac{1}{|M_f|}\sum_{m\in M_f}z_{im},
\qquad h_{if}=S_{if}-\mu_{S,f}.
\]

用保存的 family 中心 μ_S 和全部 149 个权重计算横坐标：

\[
\boxed{x_i=\sum_{f=1}^{149}w_fh_{if}}.
\]

family 内平均后没有再次除以 family 的标准差。w 为固定的单位长度向量，方向和尺度沿用冻结版本。当前 score ID 为 `pls_chemical_score_v1_unit_full_cohort_20261018`。

这里的 w 由神经配对信息参与学习。冻结后，只凭化学测量及保存参数就能计算 x，但其构造仍属于监督学习。它与之前的 149-family 等权 global score、四分子选择 score 是不同变量。

## A 纵轴：amplitude 向量变成神经配置坐标

每株的 a_i 包含 13 个有符号 amplitude，单位为 ΔF/F₀。它们是已有 SNR 筛选、RMS=1 时间模板提取的系数，并非未经处理的原始荧光时程。筛选产生的零值仍保留，符号遵循各神经元的既有模板。

先计算每株整条向量的长度，再把 13 个坐标同时除以这个长度：

\[
r_i=\sqrt{\sum_{j=1}^{13}a_{ij}^{2}},
\qquad u_{ij}=\frac{a_{ij}}{r_i}.
\]

全部 106 株的 r_i 均非零。**单位化在减均值之前进行**，使用每株自身的长度，不逐神经元除以 SD。这样会移除整体向量量级，保留各神经元之间的相对响应配置。

随后减去保存的全队列 unit-response 均值 μ_U，并沿固定神经方向 v 投影：

\[
\boxed{y_i=(u_i-\mu_U)^\top v}.
\]

y 无量纲。图中纵轴的 `Neural configuration score` 指这个投影，不能标为原始 amplitude 或 ΔF/F₀。

w 和 v 来自已有单成分 PLS-SVD：对中心化后的化学 family 矩阵 H 与单位响应矩阵 U_c 的交叉乘积 HᵀU_c 取第一对奇异向量，使用 `scale=False`。它寻找这两侧线性坐标的协变方向，未进一步按 Pearson 或 Spearman 相关搜索坐标。本次组图直接读取冻结结果，没有重新拟合。

现有神经方向中 ADF、ASH 的权重为正，AWCON 为负，其余 10 个神经元也参与。y 增大描述的是整个单位响应向量沿该方向移动，不能据此要求某个神经元的原始 amplitude 必然增大或减小。

A 的虚线是原有标量校准 `saved_trend = gamma × x`，gamma≈0.04846，未另拟合散点曲线。图中标注 R²=0.41，采用已有一维投影拟合优度 R²=0.412722，计算为 `1 − Σ(y − saved_trend)² / Σ(y − mean(y))²`。

## B：同一个 x 分箱，颜色保留 amplitude 的物理单位

按冻结的 x 用 `pandas.qcut(q=10)` 分为 10 个等样本量箱，株数依次为 11、11、10、11、10、11、10、11、10、11。所有菌株各进入一个箱。

B 的每列宽度相同，刻度是该箱的 score 中位数及株数。各箱的 score 数值跨度不同，因此 B 的列位置不是 A 横轴的线性距离。

每个热图单元为第 b 箱、第 j 个神经元的原始 amplitude 均值，减去该神经元全部 106 株的均值：

\[
\boxed{D_{bj}=\frac{1}{n_b}\sum_{i\in b}a_{ij}
-\frac{1}{106}\sum_{i=1}^{106}a_{ij}}.
\]

B 没有使用 A 中的 u_i，也没有按神经元除以 SD。减去固定均值后，箱间 amplitude 差异和 ΔF/F₀ 单位仍保留。红色表示该箱平均幅度高于该神经元的全队列均值，蓝色表示低于均值；不能直接解释为兴奋或抑制。

13 个神经元按箱均值与箱中位 score 的 Spearman 趋势从正到负排序，平局沿用原神经元顺序。此规则与上一版正式热图一致，只用于展示。统一的零中心红蓝色标覆盖全部 130 个值，范围约为 ±0.945 ΔF/F₀，不截断颜色。

## 化学端点标签与证据范围

A 下方列出既有 family-score Pearson loading 最负的三个和最正的三个 family，解释坐标两端的组成方向。它们只是展示示例，全部 149 个 family 仍参与 score。成员与 score 的相关描述同一指标的内容，不是独立生物学验证，也不是物理浓度比值。

两条轴都曾由本队列的配对数据学习，因此图中 R² 是左图一维投影的样本内拟合优度，不是完整 13 维响应的留出预测解释率。已有四块普通菌属留出 ρ 为 −0.244、0.455、0.293、0.409，跨属对应不稳定；来源清理后的训练样本数未满足原有 40 株底线，未做相应拟合。该图支持当前队列的对应关系描述，不据此声称独立预测、因果关系或通路机制。

## 文件与复现

- 正式图：`poster/figures/main/fig04_chemical_neural_correspondence.{png,pdf,svg}`。
- 固定参数：`poster/data/prepared/fixed_pls_chemical_score_20261018/`；含 162 项注释变换、149 个 family 权重、13 个神经权重及均值。
- 绘图表、图注、验证与来源：`poster/data/prepared/figure4_pls_20261018/`。
- 组图入口：`.pixi/envs/default/bin/python poster/scripts/render_fig04_pls.py`。仅组装保存结果，不运行 Notebook、重新分箱或拟合模型。
- 上一版独立 score/amplitude 图保留在原路径，并按字节备份为 `poster/figures/supporting/fig04_independent_global_score_amplitude_20261017.{png,pdf,svg}`。

本次核对了全部 A 坐标和 B 热图值，并用冻结参数重建 x、y。最大误差分别为 3.55×10⁻¹⁵、0；130 个箱均值偏移的重建最大误差为 2.78×10⁻¹⁷。
