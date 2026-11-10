# XGBoost 岭回归与随机森林的来源留出预测比较

2026-10-29

**加入 XGBoost 后，13 个神经元预测这两个成分时仍由岭回归取得最低误差。仅 ADF 预测瓜氨酸时，XGBoost 的总体误差最低，但与随机森林相差很小，且没有一致的跨来源优势。** 这进一步支持保留岭回归作为当前的主分析模型，并将两类树模型作为非线性对照。

本次沿用原有 106 株训练池、5 个外层来源组、全部内层来源划分，以及同一批 52 株评估样本和 9 个菌属。比较的是已见菌属的新来源样本。所有模型使用相同的神经响应幅度和训练期同属均值基线；内层神经特征仍来自各自内层训练分区的时间模板。两个化学成分分别建模，输入分别为全部 13 个神经元或仅 ADF。

| 预测对象 | 神经输入 | 岭回归 RMSE | 随机森林 RMSE | XGBoost RMSE | XGBoost 相对岭回归的平方误差变化 | XGBoost 相对随机森林的平方误差变化 |
|---|---|---:|---:|---:|---:|---:|
| 1-甲基组氨酸 | 13 个神经元 | **0.3335** | 0.3944 | 0.3861 | 增加 34.0% | 降低 4.2% |
| 瓜氨酸 | 13 个神经元 | **0.8653** | 0.8772 | 0.8876 | 增加 5.2% | 增加 2.4% |
| 1-甲基组氨酸 | 仅 ADF | 0.3838 | **0.3816** | 0.3872 | 增加 1.8% | 增加 3.0% |
| 瓜氨酸 | 仅 ADF | 0.8621 | 0.8540 | **0.8528** | 降低 2.1% | 降低 0.3% |

RMSE 越低越好，单位为 log2。预测目标沿用此前的相对化学水平：该成分的 log2 报告浓度减去 149 个测量家族的平均 log2 水平。表中按菌株等权汇总；百分比比较平方误差，分母为对应参照模型的平方误差。同属均值基线的 RMSE 分别为 0.4391 和 0.9378，三类模型的总体误差都低于这个基线。

![Matched prediction errors](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/figures/model_error_comparison.png)

*Pooled RMSE on the same 52 held-out strains. Dashed lines show the training-genus-mean baseline. Chemical panels use different horizontal scales; point offsets separate the models within each input set.*

**瓜氨酸的 ADF 模型是本轮唯一同时降低两个参照模型总体误差的 XGBoost 模型。** 它相对岭回归只在 S3 改善，S3 的平方误差降低 24.1%；其余四个来源均变差。相对随机森林，它在 S1、S5 改善，另外三个来源变差。S3 有 16 株，是样本数最多的来源。因此，将来源等权后，XGBoost 相对岭回归的平方误差变为增加 0.6%。

| 瓜氨酸仅 ADF 的汇总方式 | XGBoost 相对岭回归 | XGBoost 相对随机森林 |
|---|---:|---:|
| 菌株等权 | 平方误差降低 2.1% | 平方误差降低 0.3% |
| 来源等权 | 平方误差增加 0.6% | 平方误差降低 0.5% |
| 菌属等权 | 平方误差降低 2.3% | 平方误差增加 0.3% |

菌属内的结果也有差异：瓜氨酸 ADF 的 XGBoost 在 3/9 个菌属中优于岭回归、在 6/9 个菌属中优于随机森林，但菌属等权后随机森林的误差略低。改善的菌属数量和总体改善幅度回答不同的问题。各属有 3–11 株，完整结果和样本数保存在分组表中。

13 神经元模型的主要结论在三种汇总方式下均保持：两个成分的岭回归误差都低于 XGBoost。对于 1-甲基组氨酸，XGBoost 虽然比随机森林有所改善，仍明显落后于岭回归；只用 ADF 时也未超过两个参照模型。

![Source-specific prediction differences](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/figures/source_error_comparison.png)

*Positive values indicate lower XGBoost squared error than the named comparator. Pooled values use pooled errors, not an average of source percentages. The two input sets share a vertical scale within each chemical.*

高低排序仍以“高于训练期同属均值”为正类，以预测值减去同属均值为连续分数。以下为 ROC AUC 和平均精确率 AP，二者均越高越好；没有按测试结果选择切点。

| 预测对象 | 神经输入 | 岭回归 AUC / AP | 随机森林 AUC / AP | XGBoost AUC / AP |
|---|---|---:|---:|---:|
| 1-甲基组氨酸 | 13 个神经元 | 0.827 / 0.691 | 0.776 / 0.617 | 0.773 / 0.724 |
| 瓜氨酸 | 13 个神经元 | 0.760 / 0.818 | 0.732 / 0.761 | 0.705 / 0.763 |
| 1-甲基组氨酸 | 仅 ADF | 0.730 / 0.601 | 0.744 / 0.598 | 0.695 / 0.580 |
| 瓜氨酸 | 仅 ADF | 0.885 / 0.907 | 0.808 / 0.820 | 0.813 / 0.800 |

瓜氨酸的 ADF 岭回归仍有最好的整体高低排序；XGBoost 的连续误差小幅优势没有转化为更高的 AUC 或 AP。固定零阈值下，ADF XGBoost 的平衡准确率为 80.1%，对应 25 个真阳性、17 个真阴性、6 个假阳性和 4 个假阴性；岭回归和随机森林分别为 75.7% 和 77.9%。训练优化连续平方误差，固定切点和整体排序的表现可以不同。

1-甲基组氨酸的 13 神经元 XGBoost 则取得最高 AP（0.724），但 RMSE 和 AUC 都落后于岭回归。这项改善保留在结果中，不据此替换本轮预先指定的连续误差评价。

[13 神经元 ROC／PR 曲线](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/supporting_figures/roc_pr_all.png) · [ADF 单独 ROC／PR 曲线](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/supporting_figures/roc_pr_adf.png)

[13 神经元连续预测图](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/supporting_figures/predictions_all.png) · [ADF 单独连续预测图](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/supporting_figures/predictions_adf.png)

**固定选定参数后，三个随机种子的 XGBoost 相对两个参照模型主运行的误差排序均保持。** 主种子为 20261029，另外两个为 20261030、20261031。没有重新调参或从三个种子中选择最佳结果。

| 预测对象 | 神经输入 | XGBoost RMSE 范围 | 主运行岭回归 RMSE | 主运行随机森林 RMSE |
|---|---|---:|---:|---:|
| 1-甲基组氨酸 | 13 个神经元 | 0.3656–0.3861 | 0.3335 | 0.3944 |
| 瓜氨酸 | 13 个神经元 | 0.8814–0.9017 | 0.8653 | 0.8772 |
| 1-甲基组氨酸 | 仅 ADF | 0.3872–0.3886 | 0.3838 | 0.3816 |
| 瓜氨酸 | 仅 ADF | 0.8502–0.8528 | 0.8621 | 0.8540 |

这反映固定参数下的算法随机性，不是数据抽样置信区间。瓜氨酸 ADF 的小幅总体改善在这三个种子下保持，但来源间差异仍是判断其适用范围的关键。

XGBoost 在每个训练分区内先扣除神经响应和化学读数的同属均值，再用逐轮加入的树学习化学偏离量，最后加回训练期同属化学均值。模型学习跨菌属共享的响应关系，并没有为每个菌属单独拟合一套树。全部 13 个神经元模型允许非线性与神经元间交互；仅 ADF 模型允许单变量非线性。两个成分分别训练，未输入另一个成分的实测值。

使用 XGBoost 3.2.0，平方误差目标，学习率 0.05；树深为 1、2、3，最小子节点权重为 2、5，L2 正则化为 1、10，迭代轮数为 25、100、400，共 36 种设置，另加入仅同属均值基线候选。行抽样比例为 0.8，特征抽样比例为 1。每个外层训练集根据相同内层验证样本的总平方误差选参，然后重新拟合；20 个外层模型都选中了树模型，轮数为 100 或 400。轮数与结构一起在内层选择，未使用外层测试集早停，也未根据外层结果扩展网格。[XGBoost 参数说明](https://xgboost.readthedocs.io/en/stable/parameter.html)

岭回归和随机森林使用此前保存的主运行预测，保留原调参结果与种子。三种模型在相同划分和评价目标上比较，但各自的参数空间不同。当前结果适用于这些神经特征和预先固定的搜索范围；两个候选仍来自同一队列的先前探索。它支持当前的模型选择，不将“树模型没有总体胜出”解释为生物关系严格线性。

6 项针对性测试通过；25 个内外层划分均无共享来源、动物或记录日期，80 组内层训练与验证身份与前次一致。740 条参数设置的损失和选参结果可由保存的内层预测复算，80 次选定轮数的独立短模型拟合与长模型前缀预测完全相同。20 个 XGBoost 原生 JSON 模型经独立遍历数值树结构重建全部外层预测，误差为零；原有岭回归、随机森林预测与排序分数精确保留。290 个受保护文件通过前后核验。

- [总体连续表现](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/performance.csv) · [全部配对比较](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/paired_comparisons.csv) · [逐来源表现](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/performance_by_source.csv) · [逐菌属表现](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/performance_by_genus.csv)。
- [高低判别与混淆计数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/classification_metrics.csv) · [逐株预测](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/predictions.csv) · [选定参数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/selected_parameters.csv) · [种子敏感性](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/seed_sensitivity_metrics.csv)。
- [固定分析规则](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/PROTOCOL.md) · [英文图注](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/FIGURE_CAPTIONS.md) · [运行核验](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/verification.json) · [保存结果独立核验](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/saved_result_verification.json)。
- [Notebook 可调用函数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/src/poster_analysis/xgboost_amino.py) · [运行脚本](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/run_analysis.py) · [绘图脚本](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/render_figures.py) · [复现环境与命令](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/xgboost_amino_20261029/ENVIRONMENT.md)。

全部 6 张图均提供 PNG、PDF、SVG；内层预测、模型、训练均值和代码快照保存在同一分析目录。
