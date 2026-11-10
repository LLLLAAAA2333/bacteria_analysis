# Score 直线与二次曲线：留出预测结果

2026-10-12。**本次增加曲率没有带来跨两属的一致整体改善。Bacteroides 整体小幅改善，主要来自 ADF；Bifidobacterium 整体变差。**Bacteroides 的 ADF、ASJ 等神经元存在两种留出方案均改善的信号，因此也不能据此说每个神经元都应该是直线。主图和当前 score 基线保持不变。

## 看图

![Linear and quadratic held-out prediction errors](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_score_nonlinear_errors.png)

蓝圆点为原直线，橙菱形为内层验证选择曲率的二次模型；越靠左误差越低，重叠表示误差接近。四个面板共用 RMSE 刻度，展示全部 13 个神经元，未按改善大小筛选。目标单位是 unit coefficient，不是原始 ΔF/F₀，也不是绝对反应幅度。

每个神经元分别选择曲率惩罚，候选含精确退回直线。这里只检验一个二次项；没有尝试样条、分段或更高阶多项式，也没有看外层结果后再挑模型。

## 整体比较

RMSE 汇总同一批留出菌株×13 神经元。最后一列为二次模型相对直线的**总平方误差 SSE 变化**，负数改善、正数变差；不是 RMSE 的百分比变化。

| 属 | 留出方式 | 直线 RMSE | 二次模型 RMSE | SSE 变化 |
|---|---|---:|---:|---:|
| Bacteroides | 留一株 | 0.11899 | 0.11883 | −0.28% |
| Bacteroides | 留一记录物种 | 0.12067 | 0.11893 | −2.87% |
| Bifidobacterium | 留一株 | 0.18791 | 0.19374 | +6.31% |
| Bifidobacterium | 留一记录物种 | 0.19235 | 0.19381 | +1.53% |

Bacteroides 留一株几乎持平；留一记录物种有小幅改善。Bifidobacterium 两种方案均恶化。结果不足以支持对所有神经元统一替换成二次模型。

## 逐神经元差异

下表为二次模型相对直线的 SSE 变化，单位 %；包括全部神经元。报告小数差异是为了审计，接近零的变化不应被解读为可靠优势。

| Neuron | Bacteroides 留一株 | Bacteroides 留一物种 | Bifidobacterium 留一株 | Bifidobacterium 留一物种 |
|---|---:|---:|---:|---:|
| ASK | +7.795 | −0.816 | −0.145 | −1.225 |
| ADL | +0.085 | +0.939 | −1.056 | +0.757 |
| ASI | −11.716 | −4.936 | +0.870 | +2.638 |
| AWA | +2.546 | +3.468 | +10.310 | +6.123 |
| AWB | +2.242 | +1.696 | +5.852 | +0.988 |
| ASG | −0.233 | −0.088 | −1.318 | −1.084 |
| ADF | −12.493 | −16.752 | +11.326 | +2.281 |
| ASH | −5.191 | −4.009 | +13.543 | −0.033 |
| ASJ | −14.750 | −14.204 | +0.685 | +0.090 |
| ASEL | +1.374 | +0.449 | +5.060 | +16.578 |
| ASER | +5.648 | +0.554 | +3.492 | −0.010 |
| AWCON | +2.480 | +0.766 | +0.863 | −0.713 |
| AWCOFF | +15.966 | +0.215 | −6.920 | −0.960 |

Bacteroides 有 5 个神经元在两种方案中均改善：ADF、ASI、ASH、ASJ、ASG，其中 ASG 的变化很小。ADF 的 RMSE 分别从 0.17797→0.16648、0.18190→0.16597；ASJ 从 0.06849→0.06323、0.07236→0.06702。整体净改善主要由 ADF 贡献，其他神经元部分抵消，不能理解为 13 个神经元普遍改善。

Bifidobacterium 两种方案均改善的为 ASK、ASG、AWCOFF，但幅度较小或依赖留出方式；AWA 在两种方案中均变差，留一株的 ASH 也恶化。两属的 AWA 都未从本次曲率模型获益，因此本次结果不支持用简单二次关系来解释其预测偏差。筛选产生的零值仍按原方案保留。

## 外推与收缩

测试 score 超出对应训练 score 范围的情况如下。所有这些样本都保留在主比较中，没有删点、裁剪预测或重新单位化。

| 属 | 留出方式 | 超出训练范围的菌株 |
|---|---|---|
| Bacteroides | 留一株 | A049（1/29） |
| Bacteroides | 留一记录物种 | 无（0/29） |
| Bifidobacterium | 留一株 | A184（1/11） |
| Bifidobacterium | 留一记录物种 | A178、A257（2/11） |

Bacteroides 留一株中，范围内样本的二次模型合计少了 0.07651 SSE，A049 则多了 0.06171，抵消大部分收益。例如 A049 的 ADF 观测为 0.79617，直线预测 0.66540，二次预测 1.01158。这是外推风险的具体实例，但不能据单株外推误差另行删点。Bifidobacterium 留一物种的两个外推样本反而合计改善，因此整体恶化不能一概归因为外推。

内层选择精确直线退回的 fold×neuron 次数依次为：Bacteroides 留一株 160/377、留一物种 96/208；Bifidobacterium 85/143、40/78。这些折相互重叠，次数不等于独立证据强度。

预先保留的普通二次回归端点（λ=0、不收缩曲率）在 Bifidobacterium 中尤其不稳定：留一株和留一物种 SSE 分别增加 13.36%、67.27%。曲率收缩缓解了恶化，但未取得整体优势。Bacteroides 普通二次端点分别降低 2.05%、3.08%；没有根据这些外层数字改选模型。

## 方法和执行核对

- 复用 62 个既有外层划分，完成 1,192 个内层留出折。每折训练内重做化学标准化、聚类、原目标选组和 score 构造；两模型共用该折 score。
- 二次模型仅增加一个曲率项，截距和线性部分不惩罚。预定 λ 为 0、0.01、0.1、1、10、100、∞，按每个神经元的 pooled 内层 MSE 选择。没有任何折因缺少化学组而退回均值，所有折都具备可辨识曲率项。
- 保存 1,040 条 strain×neuron×scheme 留出记录，每条含相同观测、直线、调参二次、普通二次和训练均值预测。每株每神经元每方案恰好预测一次。
- 所有外层选组成员均重现原结果；与原保存参数重建的直线预测最大偏差 6.66×10⁻¹⁶，与上次 score/family 比较的直线预测最大偏差 9.89×10⁻¹⁷。使用导出参数重建二次预测的最大偏差为 0。
- 16 项针对性和相关科学约定检查通过，包括独立最小二乘求解比对、精确直线退回、不可辨识曲率、训练/验证隔离、物种完整留出和不等折大小的 pooled 指标。数据分析运行约 15.4 秒。
- 原始数据、神经筛选/模板/单位化、既有模型和主图均未改动；未运行完整 Notebook。

这是固定神经表示和全局化学 QC 下的内部预测比较。Bacteroides 有 29 株、16 个记录物种，Bifidobacterium 仅 11 株、6 个记录物种；折间训练集重叠，且这批划分已用于之前的 family 比较。这里报告描述性点估计，不宣称“显著改善”，不把二次模型失利当作真实关系必然线性的证明。现有结果也不能排除其他非线性形状。

## 文件

- [预先确定的方法](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/score_nonlinear_protocol.md)
- [逐神经元误差](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/score_nonlinear_20261012/performance.csv)
- [逐株预测及外推标记](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/score_nonlinear_20261012/predictions.csv)
- [每折逐神经元参数与曲率选择](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/score_nonlinear_20261012/parameters.csv)
- [输入、代码和输出哈希](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/score_nonlinear_20261012/manifest.json)
- [Notebook 可调用的函数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/src/poster_analysis/score_nonlinear.py)
