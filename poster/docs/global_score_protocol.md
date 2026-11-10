# 全样本统一 score：执行前确定的方法

2026-10-12。研究者授权：用全部符合条件的样本建立统一 score 线性模型，检验跨菌属预测及菌属间差异的贡献；属内结果作为补充。本轮只使用一个化学 score，不搜索多元或非线性模型。

## 输入与主模型

使用当前 162 个完整、正浓度、通过原化学 QC 的 annotation 的 log₂ 浓度，以及当前 13 神经元的 signed coefficient。纳入同时具备有限化学值、有限非零神经向量和完整菌属标签的配对菌株；记录全部样本的纳入/排除理由，不补值、不改原始数据。当前核对得到 106 株、29 个记录菌属，全部符合条件。

神经目标仍为每株 13 维系数的单位向量，不是原始反应幅度；筛选生成的零值保留。每个神经元拟合 y_j = a_j + b_j S，预测不裁剪、不重新单位化。

统一 score 沿用已有规则，在全体训练样本上计算化学样本均值/SD、Pearson 距离 1−r、average linkage、cut=0.5、至少 3 annotations 和 3 families。各化学组内部 family 等权、family 内 annotation 等权。从候选组中选择训练内 13 坐标总 SSE 最小的一组，完全平局沿用成员名排序；无组时退回训练均值。这次统一采用全 13 神经元目标，不再用 Bacteroides 的 ADF−ASH 特例。每株等权，神经坐标不再标准化。

全数据拟合给出可描述的最终统一 score；留出评估每折重新学习 score，不能固定全数据选出的组再声称无泄漏验证。折间组成员可能改变，额外记录与全数据组的重合度；全数据组不影响逐折拟合。

## 两类预测检验

1. **留一株（106 折）**：训练其余 105 株，比较 score 模型和训练全局均值。对于多株菌属，训练集仍可见同属样本；因此这不单独证明跨属泛化。
2. **留一菌属（29 折）**：完整留出一个记录菌属，以其他属训练。比较同一个 score 学习流程与训练全局均值。所有 106 株每种方案恰好获得一次预测，包括单株菌属。

所有训练内标准化、聚类、候选选择及 OLS 都排除测试菌株；没有超参数网格或新的调参循环。固定神经表示和全局化学 QC 沿用既有分析。

主指标为所有留出菌株×13 神经元的 pooled RMSE 和相对参照的 SSE 改善（1−SSE_model/SSE_reference）。同一模型还报告等菌属权重：先算各属 MSE，再对菌属平均并开方，避免 Bacteroides 的 29 株主导整体判断。分属、分神经元指标留作支持表，不挑选有利结果。

## 菌属差异的贡献

在同一留一株折、同一训练选出的 score 上，额外拟合两个解释性对照：

- **Genus only**：预测该菌属其他训练菌株的神经均值。
- **Genus + score**：每个菌属有独立截距，但共享一个 score 斜率（每神经元各自一条共同斜率）。先在训练内按属中心化 S 和 y，用属内残差估计斜率，再以该属训练均值恢复预测。这等价于菌属类别固定效应加一个连续 score 的 OLS。

主 score 模型依旧是单 score；这两个对照只回答预测收益是否超出菌属身份。它们共用主模型所选组，不重新搜索一个属内最优 score。比较 Genus + score 与 Genus only 的留出误差，可以评价当前统一 score 的额外属内信息；不能把对照差异直接当成因果分解。

该比较要求测试菌属在训练集存在。16 个单株菌属没有可估计的训练属均值，不为其虚构或填补属效应；仅在 13 个至少两株的菌属、共 90 株的同一测试子集上比较四个模型（全局均值、score、菌属均值、菌属+score）。其余 16 株仍完整进入上述全样本主比较。留一菌属时不评价需已知属截距的模型。

另报告全数据所选 score 的总变异中菌属均值间变异所占比例，以及总 S–y 交叉乘积的属间/属内分解，作为描述性支持。交叉乘积不是因果解释百分比，不能将其拆成未经定义的“预测贡献比例”。全数据拟合的表观解释度不替代留出预测。

## 解释与展示

主图集中展示全样本预测与菌属对照；原两属图和已做的属内比较保留为支持资源。数值均为内部验证的点估计，不将重叠折当独立重复计算普通置信区间或显著性。单株属可以参与跨属测试，但不能单独估计可靠的属内性能。记录菌属不是完整系统发育、培养介质或实验批次控制；跨记录菌属预测也不等于独立外部队列验证。已有筛选、神经模板、化学 QC 和历史探索限制仍然存在。

方法参考：[LeaveOneGroupOut](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneGroupOut.html)；[OLS 中的类别变量](https://www.statsmodels.org/stable/examples/notebooks/generated/formulas.html)。具体 score 定义和比较范围以上述执行前方案为准。

## 复现

```sh
PYTHONPATH=poster/src .pixi/envs/default/bin/python -m unittest tests.poster.test_global_score tests.poster.test_scientific_contracts -v
.pixi/envs/default/bin/python poster/scripts/fit_global_score.py
```

Notebook 可调用 `poster_analysis.global_score.run_validation(...)`；不新建或整本运行 Notebook，不重新拟合神经模板。结果独立保存至 `poster/data/prepared/global_score_20261012/`。
