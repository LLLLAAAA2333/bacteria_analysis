# 肠道细菌培养液的化学—感知共同变化维度

2026-10-27。本研究以不同肠道细菌培养液引发的线虫感知差异为起点，考察这些差异能否沿着与化学组成相联系的低维结构得到解释。分析保留单成分 PLS-SVD、149 个化学 family 和 13 个神经元。

主验证把时间模板、化学标准化、两端 PLS 权重、中心和校准线全部放在训练折内学习。来源连通组留出保证当前记录中训练/测试不共享菌株、日期或动物。固定模板来源验证与普通随机折是事先指定的对照。

## PLS 为培养液间的感知差异提供了可解释坐标

PLS 从化学组成和神经响应配置中提取出一个共同变化维度。现有全队列投影的 Pearson r=0.642，投影拟合 R²=0.413。这个维度把分散在多项化学测量和多个神经元中的变化组织为可以直接比较的坐标，为培养液间的感知差异提供了一个与化学组成相联系的量化解释。

交叉验证进一步支持这一对应关系能够延伸到未参与拟合的培养液。隔离日期和动物、在训练折重学时间模板与 PLS 后，五个来源留出组的相关全部为正，r=0.187–0.743，中位数为 0.463。其中 S3 的训练集没有任何 Bacteroides，且 56 株留出菌中有 40 株来自训练中未出现的菌属，仍观察到 r=0.393 的正相关。这些结果支持来源多样的培养液之间存在可提取的化学—神经共同变化结构。

普通随机 5 折的留出 r 中位数为 0.594，范围 0.446–0.609，五折也都保留正相关；这组读数反映共享实验来源条件下的样本推广。在来源分组验证中，重学或固定神经时间模板时，各折留出 r 的最大绝对差只有 0.013。化学—感知对应在这些不同的验证条件下均可观察到。

## 关联维度的证据与数值预测的精度

主验证训练 r 的中位数为 0.682，3/5 折的留出 r 低于同折训练 r。各折训练校准线在 3/5 个留出组中的误差大于该组均值基线，相对训练均值预测则有 4/5 折获得误差改善。这些差异界定了校准线跨来源预测分数的精度，应与留出组中保留的正相关分别解读。本研究的主要发现是一个能够组织感知差异的化学关联维度，各来源的相关强度和校准差异则描述这一维度在不同样本构成中的表现。

## 三种划分／表示条件的比较

| Validation | Median training r | Median held-out r | Min held-out r | Max held-out r | Folds with held-out R² > 0 |
| --- | --- | --- | --- | --- | --- |
| Source groups; training templates | 0.682 | 0.463 | 0.187 | 0.743 | 2 |
| Source groups; fixed templates | 0.683 | 0.463 | 0.184 | 0.743 | 2 |
| Random strains; fixed templates | 0.652 | 0.594 | 0.446 | 0.609 | 4 |

中位数和范围描述这五折，不是合并潜变量相关，也不是独立重复的置信区间。普通随机折仍共享实验来源，不能替代主验证。

![Training versus held-out association](training_vs_heldout.png)

English caption: Training and held-out Pearson correlations for the prespecified single-component PLS. Each connected pair is one fitted model evaluated on its training and held-out strains. Left: source groups with training-only temporal templates (primary). Middle: identical source groups with the original full-data templates. Right: ordinary random strain folds, which retain shared sources. All chemistry transformations, PLS directions and calibration coefficients are training-only. Test sizes are shown; no cross-fold latent coordinates are pooled.

## 主验证的逐折结果

| fold | n_train | n_test | training_pearson_r | held_out_pearson_r | training_r2_testmean | held_out_r2_testmean | held_out_trainmean_gain | Test strains from unseen genera |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 93 | 13 | 0.682 | 0.187 | 0.465 | -6.206 | -1.284 | 4 |
| S2 | 93 | 13 | 0.682 | 0.463 | 0.465 | 0.143 | 0.171 | 6 |
| S3 | 50 | 56 | 0.693 | 0.393 | 0.480 | -0.244 | 0.183 | 40 |
| S4 | 93 | 13 | 0.630 | 0.690 | 0.397 | -0.338 | 0.508 | 1 |
| S5 | 95 | 11 | 0.634 | 0.743 | 0.402 | 0.173 | 0.604 | 3 |

![Source-separated train and held-out scatter](source_refit_scatter.png)

English caption: Training (blue) and held-out (orange) projections under the training-template source-group validation. Dashed lines are training-only calibrations. Each panel retains all training and test points. Axes and temporal templates are learned separately in every fold; coordinates and axis ranges across panels are not a single common embedding.

## 指标与解释范围

- `r2_testmean` 是训练校准线的 `1−SSE/Σ(y−本分区均值)²`；负值表示该线比本分区均值基线差，不表示负相关。留出均值只用于定义评估指标，不参与拟合。
- `trainmean_gain` 以训练均值预测为基线；y 减过训练均值，所以该基线为零。它与前一个 R² 分开报告。
- Pearson r 反映同一折坐标的线性关联；Spearman rho、RMSE 及两种误差基线也完整保存。各折的神经投影方向不同，这些量不是完整 13 维神经响应的预测解释率。
- 五个来源组大小为 13、13、56、13、11。大组 S3 留出全部 Bacteroides；部分测试菌属在训练中从未出现。来源差异、菌属构成、训练样本量与参数估计均可能影响训练—留出差距；不能将差距全部归因于纯 PLS 过拟合。
- 每折训练集相互重叠，五折不能视为独立重复来计算普通显著性检验。没有额外执行置换、bootstrap 或模型筛选。
- 主验证在训练折重学时间模板，消除了这一步的全数据模板学习；仍以保存的条件均值、每条件 SNR/动物数规则、既有化学 QC 和研究者已选模型为条件，不能等同于全新、未探索队列的确认性验证。

## 数据、代码与核验

完整数值：[逐折比较](comparisons.csv)、[全部指标](metrics.csv)、[逐株坐标](scores.csv)、[来源审计](design.csv)、[划分记录](source_assignments.csv)、[模型参数](model_parameters.npz)、[训练折时间模板](fold_templates.csv)、[核验](verification.json)。

复现：在仓库根目录运行 `.pixi/envs/default/bin/python analysis/explorations/pls_cross_validation_20261027/run_validation.py`。核心函数可从既有 Notebook 调用；本次没有创建或执行 Notebook，也没有改动正式 poster 图。

全样本模板重建最大误差 1.11e-16；全部导出坐标重建最大误差 1.67e-16。每个训练方向与独立直接 SVD 核对，训练参数仅来自训练集，全部指标独立重算。

方案在拟合前固定，见 [PROTOCOL.md](PROTOCOL.md)。方法依据：[分组交叉验证](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)、[避免预处理泄漏](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)。
