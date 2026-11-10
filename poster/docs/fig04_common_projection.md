# Figure 4：统一投影显示与 family 多元回归示意

2026-10-11，按研究者要求更新绘图，不重新拟合。

当前主图 `figures/main/fig04_local_chemical_states.*` 两属均绘制

\[
p_i=(\mathbf u_i-\bar{\mathbf u})^T\frac{\boldsymbol\beta}{\|\boldsymbol\beta\|_2},
\]

其中 u 为保存的 13 维单位神经向量，β 为该属已保存的 13 个 score 回归斜率。两图使用相同坐标范围、颜色和图层规则，拟合线直接投影保存的预测值。旧混合读出图保留为 `figures/supporting/fig04_before_common_projection_20261011.*`。

两个属的方向各自学习，且都来自图中同一批数据。训练线斜率为 ‖β‖，正向趋势不是额外验证。Bacteroides 原 ADF−ASH 选组目标及 14 项化学组、Bifidobacterium 原全 13 维选组目标及 21 项化学组均保留。统一显示不等于统一选择方法。

## 不触发拟合的复现入口

从仓库根目录运行：

```sh
.pixi/envs/default/bin/python poster/scripts/render_fig04_common_projection.py
```

Notebook 中也可直接调用：

```python
from poster_analysis.local_state_display import plot_main_projections
fig_main = plot_main_projections(tables)
```

`tables` 是现有 `local_states_unbinned` 的五张显示表。新的渲染模块独立于缓存拟合模块；旧 notebook 和拟合 manifest 保留其计算时版本，旧 notebook 的原 `plot_main` 调用仍代表历史混合读出画法。本次新主图以此渲染入口为准，无需重跑 notebook。显示表另存于 `tables/fig04_common_projection_display.csv`；哈希、检查及导出信息在 `tables/fig04_common_projection_render.json`。

## 多元回归增加的科学问题

令 F_j 为一个 family 内标准化 log 浓度的均值，当前 score 为 S=(1/K)ΣF_j。对某个神经元，当前模型 α+bS 等价于对每个 family 使用同一个系数 b/K。family 多元回归 α+Σβ_jF_j 允许各 family 对该神经元具有不同的统计系数。

它增加的问题是：**平均化学状态相同或相近时，family 之间的组合差异，是否还携带可预测的神经信息？**“Score 是否足够”与“哪个 family 是因果驱动者”是不同层次的问题。

示意图使用两个虚构样本：P=(2,0)、Q=(0,2)，都得到 S=1。选定的 score 模型 0.4S 为两者预测 0.4；选定的 family 模型 0.3F1+0.1F2 分别预测 0.6、0.2。数字仅解释模型允许表达什么，不是两株真实细菌或这批数据的拟合结果。

如果将来拟合，最直接的结果图是：每个神经元在同一批留出样本上的 score 模型误差与 family 模型误差对照；这回答增加 family 信息是否真正改善预测。family×neuron 系数热图用于展示模型如何分配权重，但不独立证明可重复贡献；需同时说明系数稳定性与 family 共变。部分回归图也依赖其他变量可被可靠调整，不能在当前高维小样本条件下无条件解读。

当前选组范围中，Bacteroides 有 29 株、13 个 family；Bifidobacterium 有 11 株、20 个 family。后者每神经元需估计 21 个自由参数（含截距），普通最小二乘不能唯一识别全部系数。正则化可给出数值解，但不能保证每个 family 的独立效应被识别。前者参数数目较少，仍需检验共线性、稳定性及留出预测，不能仅凭样本数大于参数数判定可靠。

这里的神经目标仍是单位化后的相对配置。多元回归自身不会解决 SNR 置零、单位化分母、记录日期差异或因果解释问题，也不会因为有 13 个输出神经元而增加独立菌株样本数。

方法依据：[NIST 回归诊断与多重共线性](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/regrdiag.htm)。本次只生成示意图，没有执行上述多元回归或模型比较。
