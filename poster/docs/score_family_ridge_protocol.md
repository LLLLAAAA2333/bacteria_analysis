# Score 与 family Ridge：同划分预测比较

2026-10-12。范围来自研究者明确要求：在各属内用相同留出划分比较当前 score 与 family 正则化多元回归，绘制逐神经元预测误差。本协议在正式数据比较前确定；不重新拟合神经模板、不调整 SNR 筛选、不改主图选组目标。

## 比较问题与输入范围

检验当前所选化学状态中，将所有 family 平均为 score 是否丢失了可用于预测神经配置的信息。每个训练折，三个模型都使用同一个训练内选中的化学组。family 自变量是该组内、每个 family 的标准化 log₂ 浓度均值；不会额外加入其他化学组。Bacteroides 保留 ADF−ASH 选组目标，Bifidobacterium 保留全 13 坐标 SSE 选组目标。

当前完整数据选组的 family 数不固定传入验证：成员和 family 数可随折改变，且内层验证也重新标准化、聚类和选组。其问题是原选择流程是否受益于 family 独立权重，不是比较最佳的所有 family 搜索流程。

## 三个模型及参照

- Score：当前逐神经元带截距的单 score OLS。
- Families + Ridge：选中组内的各 family 为自变量，13 个神经元为输出。
- Score + Ridge：对同一个单 score 正则化，用以区分收缩效应和额外 family 自由度。
- 训练均值：仅作数值参照，保存在结果表中。

Ridge 使用每个训练折内的自变量均值和样本 SD 进行标准化；零方差列不贡献预测。神经元不做方差标准化，保持原单位坐标和原 13 维 SSE 的权重。截距不惩罚，预测不截断、不重新单位化。

目标函数：SSE/n_train + λ∑β²。λ 固定为 10⁻⁴ 到 10⁴、每半个数量级一个值，共 17 个。每个外层训练集分别为 score Ridge 和 family Ridge 选择 λ，同一模型的 13 个神经元共用一个 λ；以内层所有留出菌株和神经元的 pooled MSE 最小为准。数值平局容差为 10⁻¹²×max(1,最小MSE)，平局选较大的 λ。记录边界选择，不看外层结果后扩展网格。无可用化学组时退回训练均值，不删掉该折。

## 划分、调参与误差

直接复用原保存的外层划分：Bacteroides 29 个留一株折、16 个留一记录物种折；Bifidobacterium 11 个留一株折、6 个留一记录物种折，共 62 折。内层使用同类型的留出方式，留一物种的内层也按记录物种分组。每个内层训练集重新选组，不能使用外层训练集预先选定的组来调参。

每株在每种方案下仅被预测一次。逐神经元报告 pooled RMSE，单位为 unit coefficient；不同物种折大小不一时仍按菌株等权，不对折误差做简单平均。整体指标是所有菌株×13 神经元的 pooled SSE/MSE/RMSE。报告 family 相对原 score、相对 score Ridge、相对训练均值的 SSE 改善；不把 RMSE 百分比与 SSE 百分比混用。

比较通过以下条件验证：原 score 每折选组成员完全匹配；全部 13 坐标预测与原保存的 fold_parameters 一致；Bifidobacterium 与原预测表额外核对；每株每神经元外层预测唯一；Ridge 求解与 sklearn 独立求解器对照；改变外层测试神经值不影响选组、调参或预测；修改外层测试化学值不影响选组与调参。

## 解释边界

固定的神经筛选、模板、单位坐标及全局化学 QC 沿用当前 score 验证。这是内部化学预测比较，不是从原始神经测量开始的完整嵌套验证或独立外部验证。训练集相互重叠，不能把折当独立重复给出普通 t 检验或朴素置信区间。图报告点估计，逐株误差与折记录可审计。

Family 优于原 score、但不优于 score Ridge 时，改善不足以归因为额外 family 信息。即使优于两者，也仅支持当前流程和输入范围下的预测改善，不能把正则化系数解释为 family 的独立因果效应。

## 复现

```sh
PYTHONPATH=poster/src .pixi/envs/default/bin/python -m unittest tests.poster.test_family_prediction tests.poster.test_scientific_contracts -v
.pixi/envs/default/bin/python poster/scripts/compare_score_family_ridge.py
```

Notebook 可直接调用 `poster_analysis.family_prediction.compare_models(...)` 和 `plot_prediction_errors(...)`。运行器读取已保存的化学表和神经系数，不运行整个 notebook。输出独立保存于 `poster/data/prepared/score_family_ridge_20261012/`，既有结果不被覆盖。
