# Score 与 family Ridge：预测比较结果

2026-10-12。**本次比较未支持额外 family 自变量带来整体预测改善。**在两属、两种留出方案的四个组合中，family Ridge 的误差均高于当前 score OLS，也高于 score Ridge 对照。这个结论限于当前化学组选取流程、现有样本量和本次预先指定的 Ridge 策略，不表示 family 差异不存在生物信息。

## 逐神经元结果

![Held-out errors](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_score_family_ridge_errors.png)

蓝圆点为当前 score，橙圆点为 family Ridge，灰三角为 score Ridge 对照。横轴为留出预测 RMSE，越靠左越好；四个面板使用相同刻度。各神经元均展示，未按结果筛选。

## 整体误差

以下 RMSE 汇总所有留出菌株×13 神经元坐标，单位为 unit coefficient。最后一列是总平方误差 SSE 的增加比例，不是 RMSE 的增加比例。

| 属 | 留出方式 | Score RMSE | Score Ridge RMSE | Family Ridge RMSE | Family 相对 Score 的 SSE 增加 |
|---|---|---:|---:|---:|---:|
| Bacteroides | 留一株 | 0.11899 | 0.11987 | 0.12471 | 9.84% |
| Bacteroides | 留一记录物种 | 0.12067 | 0.12131 | 0.12256 | 3.15% |
| Bifidobacterium | 留一株 | 0.18791 | 0.19089 | 0.19750 | 10.47% |
| Bifidobacterium | 留一记录物种 | 0.19235 | 0.19892 | 0.20648 | 15.24% |

相对 score Ridge，family Ridge 的 SSE 也分别增加 8.24%、2.07%、7.05%、7.74%。因此本次没有观察到 family 模型超出“只对 score 正则化”的额外收益。

训练均值参照的整体 RMSE，依上表顺序分别为 0.12163、0.12294、0.20474、0.21252。当前 score 在四种比较中均优于此参照；family Ridge 在 Bacteroides 留一株中劣于参照，另外三种仍略优于或优于参照。不能将“family 未优于 score”误读为所有化学预测均无信息。

## 哪些神经元发生变化

Bifidobacterium 中，AWCOFF 的恶化最突出：留一株 RMSE 为 0.14977→0.20959，留一记录物种为 0.16804→0.28595。AWA 分别为 0.27669→0.28820、0.28266→0.31686；ASH 分别为 0.29191→0.32392、0.30594→0.32800。这些是同一批留出样本上的配对误差比较。

部分神经元较原 score 有小幅改善。Bacteroides 在留一株和留一物种中分别有 2/13、7/13 个神经元改善；Bifidobacterium 分别为 6/13、8/13。但加入 score Ridge 对照后，每个面板只有 1–2 个神经元优于该对照；**没有一个神经元在两种留出方案中都同时优于两个 score 模型。**改善神经元个数不按误差大小加权，因此不能替代整体误差。

本次报告配对交叉验证点估计，不报告“显著改善/恶化”的统计结论。不同折训练集重叠，特别是 Bifidobacterium 只有 11 株、6 个记录物种，不适合把折当独立重复计算普通 t 检验或朴素置信区间。

## 实际执行和验证

- 完全复用 62 个外层划分：Bacteroides 29+16，Bifidobacterium 11+6。共保存 1,040 条 strain×neuron×scheme 留出记录，每条都包含相同目标下的三个模型预测和训练均值。
- 共执行 1,192 个内层留出折；每折重新计算化学标准化、聚类和选组，再用训练内统计形成 family 自变量。三个模型在同一个外层折共享选中化学组。
- 为每个 Ridge 模型分别选择 λ；13 个神经元共用一个 λ，按未缩放神经坐标的 pooled 内层 MSE 调参。family λ 为 1–1,000，无一落在 10⁻⁴ 或 10⁴ 网格边界。score Ridge 有 1 折选择网格下界。
- 没有外层或内层折缺少可用化学组。每折重选组导致 Bacteroides family 数为 10–52、Bifidobacterium 为 8–24；没有将全数据选定的 13/20 个 family 固定传入验证。
- 所有外层选组成员与既有结果完全一致。1,040 个 score 坐标预测与原保存的逐折参数重现值最大偏差为 6.66×10⁻¹⁶；Bifidobacterium 还与原保存预测表核对一致。
- 14 项针对性与相关科学约定检查通过，包括与 sklearn Ridge 独立求解器比对、高维共线输入、训练均值退回规则、外层测试值不影响调参，以及不等大小物种折的菌株等权汇总。
- 输入哈希未改变，未重跑完整 notebook，未重拟合神经筛选、模板或单位坐标，未修改原始数据或既有分析结果。

Bacteroides 本次 score 是主图沿用的 ADF−ASH 目标选组后、对全部 13 神经元的 score 预测；不是另一个全 13 维目标重新选组的支持分析。由此得到的整体误差不能与该支持分析的旧数字混为一谈。

## 文件与解释范围

- [预先确定的方法](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/score_family_ridge_protocol.md)
- [逐神经元误差表](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/score_family_ridge_20261012/performance.csv)
- [逐株留出预测](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/score_family_ridge_20261012/predictions.csv)
- [每折成员与正则化强度](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/score_family_ridge_20261012/selections.csv)
- [输入、代码、输出哈希及执行记录](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/score_family_ridge_20261012/manifest.json)

这次直接比较的判断是：**保留当前 score 作为这组数据中的预测基线，现有证据不支持用本次 family Ridge 替换它。**这不排除其他预先定义的模型或更大样本下出现改善，也不证明化学—神经关系真正只有一维。本次没有据此扩大模型搜索。
