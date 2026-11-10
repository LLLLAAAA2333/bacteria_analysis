# 随机森林与岭回归：两个氨基酸成分的来源留出预测

2026-10-29

**随机森林已完成同条件比较，目前没有显示出整体优于岭回归的预测能力。使用全部 13 个神经元时，两个成分均由岭回归预测得更准；只使用 ADF 时，随机森林有小幅误差改善，但没有一致的跨来源优势。** 这次比较支持保留岭回归作为主模型，将随机森林作为非线性对照。

沿用此前 106 株训练池、5 个外层来源组、原有内层来源划分，以及相同的 52 株评估样本和 9 个菌属。两类模型都使用同一批筛选后的神经响应幅度，时间模板来自各自训练分区；内层验证使用内层训练模板。两个成分分别建模，训练、调参均不使用外层测试化学读数。这里的化学读数仍是 log2 报告浓度减去 149 个测量家族的平均 log2 水平。

为对齐原模型，随机森林拟合的是扣除训练期同属均值后的神经响应与化学读数，预测后再加回同属化学均值。因此比较回答的是：在相同菌属基线和神经信息上，学习非线性关系能否提高新来源样本的预测。

| 预测对象 | 神经输入 | 岭回归 RMSE | 随机森林 RMSE | 随机森林相对岭回归的平方误差变化 | 改善的来源组 |
|---|---|---:|---:|---:|---:|
| 1-甲基组氨酸 | 13 个神经元 | **0.3335** | 0.3944 | 增加 39.9% | 1/5 |
| 瓜氨酸 | 13 个神经元 | **0.8653** | 0.8772 | 增加 2.8% | 2/5 |
| 1-甲基组氨酸 | 仅 ADF | 0.3838 | **0.3816** | 降低 1.1% | 2/5 |
| 瓜氨酸 | 仅 ADF | 0.8621 | **0.8540** | 降低 1.9% | 2/5 |

RMSE 单位为 log2；百分比比较的是平方误差，分母为对应岭回归的误差。上表按菌株等权汇总。同属均值基线 RMSE 分别为 0.4391 和 0.9378；全部模型仍优于这个基线。13 神经元随机森林对两个成分的平方误差改善分别为 19.3% 和 12.5%，对应岭回归为 42.3% 和 14.8%。

![Matched held-out errors](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/figures/model_error_comparison.png)

*Pooled held-out RMSE for matched Ridge and random-forest models. Lines connect models evaluated on identical strains. Dashed vertical lines show the training-genus-mean baseline. Chemical panels use different horizontal scales.*

**ADF 单独模型的微小收益需要结合来源差异解读。** 1-甲基组氨酸的随机森林主要在 S1 改善，S5 也略有改善，另外三个来源变差。瓜氨酸主要在 S3 改善（平方误差降低 24.8%），S4 小幅改善，另三个来源变差；S3 有 16 株，是评估样本最多的来源。将五个来源等权后，瓜氨酸的 ADF 随机森林误差变为增加 1.1%，原先的小优势翻转。1-甲基组氨酸 ADF 模型在来源等权下仍降低 2.3%。

13 神经元模型的结论则在菌株等权、来源等权和菌属等权下都保持：岭回归的误差更低。逐菌属比较也已保留在表格中；各属只有 3–11 株，局部改善与变差都没有被筛除。

![Source-specific error comparison](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/figures/source_error_comparison.png)

*Positive values indicate lower forest squared error than Ridge. Circles show individual held-out sources; diamonds pool all 52 strains. Source counts are displayed. Pooled improvement uses pooled errors, not an average of source percentages; points are not independent replicates.*

高低判别沿用“高于训练期同属均值”为正类，未调整测试切点。ROC AUC 的结果如下：

| 预测对象 | 神经输入 | 岭回归 AUC | 随机森林 AUC |
|---|---|---:|---:|
| 1-甲基组氨酸 | 13 个神经元 | 0.827 | 0.776 |
| 瓜氨酸 | 13 个神经元 | 0.760 | 0.732 |
| 1-甲基组氨酸 | 仅 ADF | 0.730 | 0.744 |
| 瓜氨酸 | 仅 ADF | 0.885 | 0.808 |

瓜氨酸的 ADF 随机森林虽然略微降低了连续预测误差，高低排序能力却下降了：AP 也由 0.907 降到 0.820。固定零阈值下，平衡准确率从 75.7% 升到 77.9%，说明一个固定切点的表现可以改善，而整体排序变差。模型的训练目标是连续平方误差，这些指标不必同步变化。

[13 神经元 ROC／PR 曲线](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/supporting_figures/roc_pr_all.png) · [ADF 单独 ROC／PR 曲线](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/supporting_figures/roc_pr_adf.png)

连续预测图中，13 神经元随机森林对 1-甲基组氨酸的预测更集中在同属均值附近，未能还原部分样本较大的偏离幅度。这与它较高的 RMSE 一致。随机森林通过多棵树的预测取平均；本轮每棵树预测的是训练化学残差，森林不会超出训练残差范围。这是本次树模型的预测特征，不能仅凭这一现象断定所有非线性模型都会有同样结果。[随机森林方法说明](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)

[13 神经元连续预测图](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/supporting_figures/predictions_all.png) · [ADF 单独连续预测图](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/supporting_figures/predictions_adf.png)

**结果对森林随机种子的变化保持相同排序。** 主运行使用 500 棵树、种子 20261029；固定内层选定参数后，用 20261030、20261031 再拟合，未重新选择种子或超参数。三个种子的随机森林 RMSE 范围如下：

| 预测对象 | 神经输入 | 随机森林 RMSE 范围 | 对应岭回归 RMSE |
|---|---|---:|---:|
| 1-甲基组氨酸 | 13 个神经元 | 0.3906–0.3944 | 0.3335 |
| 瓜氨酸 | 13 个神经元 | 0.8772–0.8819 | 0.8653 |
| 1-甲基组氨酸 | 仅 ADF | 0.3804–0.3821 | 0.3838 |
| 瓜氨酸 | 仅 ADF | 0.8540–0.8548 | 0.8621 |

这是算法随机性的检查，不是数据抽样置信区间，也没有重复整个内层选参过程。它说明上述模型排序没有因这几次森林抽样而翻转；来源间异质性仍然存在。

模型设置已在拟合前固定：最小叶节点样本数为 2、5、10，最大深度为 2 或不限制；13 神经元模型每次分裂考虑 50% 或全部特征，ADF 模型使用唯一特征。每个外层训练集对 13 神经元比较 12 种森林设置，对 ADF 比较 6 种，另加入同属均值基线候选；20 个外层模型均由内层验证选中了森林。各参数按全部符合条件的内层验证菌株的总平方误差选择，与岭回归使用相同样本和目标。训练均值只用于对应训练分区；没有测试集均值校准，也没有输入另一种化学成分。

这个结果为当前分析提供了实际模型选择依据：**1-甲基组氨酸保留 13 神经元岭回归；瓜氨酸的 ADF 岭回归仍提供更好的高低排序，ADF 随机森林的连续误差微小优势尚不具备一致的跨来源支持。** 结论限于当前神经特征、样本和预先固定的随机森林设置；它不证明生物关系严格线性。候选仍来自同一队列的先前探索，评估针对已见菌属的新来源样本。

6 项针对性合成测试通过，覆盖训练中心化、菌属偏移、基线回退、未知菌属、内外层隔离、内层特征缓存和树预测重建。25 个来源划分均无共享来源、动物或记录日期；80 组森林内层身份与原岭回归完全匹配。20 组岭回归目标拟合精确复现此前结果，最大预测差异 4.45×10⁻¹⁶ 以下。20 个保存的森林包含 10,000 棵树，已通过独立遍历树结构重建预测；参数选择由保存的内层预测重新计算。217 个受保护文件通过前后核验，原始数据、此前分析、Notebook 和正式海报文件保持不变。

- [总体连续表现](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/performance.csv) · [配对比较及分组结果](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/paired_comparisons.csv) · [高低判别指标](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/classification_metrics.csv)。
- [逐株预测](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/predictions.csv) · [选定参数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/selected_parameters.csv) · [种子敏感性](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/seed_sensitivity_metrics.csv)。
- [分析规则](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/PROTOCOL.md) · [英文图注](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/FIGURE_CAPTIONS.md) · [数值与来源复核](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/verification.json) · [保存模型的独立复核](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/evaluation_checks.json)。
- [Notebook 可调用函数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/src/poster_analysis/nonlinear_amino.py) · [运行脚本](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/run_analysis.py) · [绘图脚本](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/random_forest_amino_20261029/render_figures.py)。

全部 6 张图提供 PNG、PDF、SVG；完整内层预测、调参损失、模型文件、训练身份和代码快照保存在本目录。复现命令（仓库根目录）：

```bash
.pixi/envs/default/bin/python analysis/explorations/random_forest_amino_20261029/run_analysis.py
.pixi/envs/default/bin/python analysis/explorations/random_forest_amino_20261029/render_figures.py
```
