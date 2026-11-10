# Score 直线与简单曲线：配对留出比较

2026-10-12。研究者要求保留 score 输入，用相同的留出划分比较各神经元的线性拟合与简单非线性模型。本协议在执行正式比较前写定。不改变主图、神经模板、筛选、单位化或既有结果。

## 比较问题

检验同一个训练内选择的 score 上，增加一个二次项是否改善留出神经坐标的预测。线性模型为每个神经元的带截距 OLS；曲线模型为带曲率收缩的二次多项式。二次模型仅增加一个曲率自由度，不能检验所有可能的非线性关系。

沿用 Bacteroides 的 ADF−ASH 选组目标和 Bifidobacterium 的全 13 坐标 SSE 选组目标。这些选组规则仍基于原线性目标，不为二次模型另选化学状态。同一折内，两种模型的输入 score 和目标神经坐标完全相同。score 仍为 family 等权、family 内 annotation 等权的标准化 log₂ 浓度均值。

## 曲率模型与预定参数

训练 score 使用训练集均值和样本 SD 标准化为 z。将 z² 对截距和 z 回归，取残差并除以其训练 RMS，得到与直线正交、均方为 1 的曲率项 q。模型为 a + b S + γq，目标为 SSE/n_train + λγ²；仅惩罚曲率，截距与线性部分不收缩。λ=0 等价于普通二次回归，λ=∞ 精确回到当前直线。q 无可辨识变化时退回直线，无可用化学组时沿用训练均值。

候选 λ 在计算正式结果前固定为 0、0.01、0.1、1、10、100、∞。每个神经元分别通过内层 pooled MSE 选择 λ；数值平局容差为 10⁻¹²×max(1,最小MSE)，平局选较大的 λ。这样每个神经元可选择不同曲率，包括直线。不会根据外层误差增加模型、扩展网格或重新选 λ。

主比较为原直线与内层选择曲率的二次模型。普通二次回归仅作为同一路径的预定端点保存在审计表中，不参与结果驱动的模型选择。训练均值也保存作数值参照。

## 划分与指标

精确复用 62 个外层折：Bacteroides 留一株 29 折、留一记录物种 16 折；Bifidobacterium 分别 11、6 折。内层使用相同类型的分组，每个内层训练集重新标准化、聚类和选化学组，再构造 score 和曲率项。外层测试值不能参与选组或调参。

每株每种方案仅获得一次留出预测。主图展示全部 13 神经元的 pooled RMSE；整体 RMSE 汇总所有菌株×神经元，SSE 变化报告平方误差的相对变化。物种折按菌株计权，不把大小不同的折等权平均。预测不截断、不重新单位化。另记录测试 score 是否超出对应训练 score 范围，以识别曲率外推；该标记不用于删点或改模型。

## 验证和解释边界

- 原直线每折选组成员必须与保存结果一致，全部 13 坐标预测必须重现原逐折参数及上次 score/family 比较的 score 预测。
- λ=0 与独立普通二次最小二乘求解一致；有限 λ 与仅惩罚曲率的增广最小二乘求解一致；λ=∞ 回到原直线。
- 验证常数/两水平 score 的退回、外层测试神经值不影响拟合、外层测试化学值不影响选组调参、物种不跨内层训练/验证、逐神经元选择及 pooled 指标。

固定神经筛选、模板、单位坐标和全局化学 QC，与现有验证一致。这是当前数据中的条件性内部比较；留出划分曾用于前次模型比较，不能当作全新独立确认样本。训练折重叠，不报告把折当独立样本的普通 t 检验或朴素置信区间。模型胜负是描述性的预测证据，不是证明真实关系线性/非线性，也不能解释为因果效应。

模型和嵌套调参依据可参见 [scikit-learn 多项式拟合示例](https://scikit-learn.org/stable/auto_examples/model_selection/plot_underfitting_overfitting.html) 与 [nested CV 示例](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)。本次具体候选和曲率单独惩罚为上文预先规定。

## 复现与 Notebook 使用

```sh
PYTHONPATH=poster/src .pixi/envs/default/bin/python -m unittest tests.poster.test_score_nonlinear tests.poster.test_scientific_contracts -v
.pixi/envs/default/bin/python poster/scripts/compare_score_nonlinear.py
```

Notebook 可调用 `poster_analysis.score_nonlinear.compare_models(...)` 和 `plot_prediction_errors(...)`。仅读取已保存的化学表和神经系数，独立输出至 `poster/data/prepared/score_nonlinear_20261012/`，不运行完整 Notebook。
