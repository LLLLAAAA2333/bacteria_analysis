# 当前主图与支持图

当前四组神经结果均来自 `responses_unbinned` 的 40 点模板。下表文件位于 `poster/figures/`，各有 PNG、SVG、PDF；绘图数据和来源位于 `poster/tables/` 或各图的 `poster/data/prepared/` 目录，生成文件不提交 Git。

| 图组 | 主图 stem | 支持图 stem（supporting/） |
|---|---|---|
| 01 | main/fig01_response_atlas、main/fig01_method_strip | fig01_observed_vs_reconstructed_example、fig01_templates_and_amplitudes、fig01_condition_support、fig01_snr_sensitivity、fig01_threshold_templates |
| 02 | main/fig02_repeatability | fig02_full_similarity_matrix、fig02_split_support、fig02_matched_representation_controls、fig02_heldout_prediction |
| 03 | main/fig03_global_chemical_neural | fig03_global_chemical_neural_162concentration、fig03_pair_calculation_example、fig03_pooled_within_between、fig03_genus_balanced_distances、fig03_neural_genus_centered_profiles |
| 04 | main/fig04_chemical_neural_correspondence（固定全 family PLS score；unit-response 投影与 amplitude 的 10 箱热图） | fig04_independent_global_score_amplitude_20261017（上一版正式图备份）、fig04_global_score_amplitude_full_range（历史独立 score 完整纵轴）、fig04_independent_global_score_amplitude_binned10（历史独立热图）；以下为历史选择 score 或属内分析：fig04_independent_within_genus（两个属各自拟合的 score 与投影）、fig04_global_score_validation（历史四项 score 留出验证）、fig04_global_score_meaning（独立化学解释小图）、fig04_global_score_neurons（106 株逐神经元散点）、fig04_global_score_projection（全样本斜率方向投影）、fig04_score_neurons_bacteroides_scatter、fig04_score_neurons_bifidobacterium_scatter、fig04_score_neurons_bacteroides_residuals、fig04_score_neurons_bifidobacterium_residuals、fig04_local_chemical_states（原两属主图，现作补充）、fig04_bifidobacterium_member_covariance、fig04_example_score_contributions、fig04_individuals_bacteroides、fig04_neural_iqr_effects、fig04_bifidobacterium_leaveout_by_neuron、fig04_family_regression_schematic（假设示意，非拟合结果）、fig04_score_family_ridge_errors（同划分留出误差）、fig04_score_nonlinear_errors（直线与二次曲线的同划分留出误差） |
| 迁移依据 | — | fig01_binning_template_comparison、fig01_binning_prediction_comparison（保留原独立共同目标比较） |

**当前 Figure 4（2026-10-18）。**两面板使用同一个冻结的全队列 PLS chemical score，全部 162 个注释和 149 个 measurement family 保留。A 展示全部 106 株、完整范围的 chemical score 与 unit-response 投影，两轴均无量纲；B 展示同一 score 的 10 个等样本量箱，颜色为原始 amplitude 箱均值减该神经元全队列均值，保留 ΔF/F₀ 单位，不逐神经元除以 SD。13 个神经元按箱均值的 Spearman 趋势排序。原两张预览的数值、score、权重、分箱和色标均未改变，没有重新拟合。坐标、图注与来源见 [Figure 4 坐标说明](figure4_pls_coordinates_20261018.md)，绘图表在 `data/prepared/figure4_pls_20261018/`，复现入口为 `scripts/render_fig04_pls.py`。这是本队列监督描述，不能把全队列投影 R² 当作留出验证。

2026-10-17 的独立全 QC score/amplitude 版本保留在原 main 路径，并按字节备份至 `supporting/fig04_independent_global_score_amplitude_20261017`。该版本的 score、验证和完整纵轴图均属于历史结果；旧四项 score 的化学解释也不能移植到当前 PLS score。

Figure 1 每神经元显示 25 个真实点、间隔 5 列，整体尺寸不变。Figure 2 有 106 个同株均值、5396 个有限异株对、169 个未定义异株对；这些数量是本次重算结果，不是硬编码验收值。

此前神经监督版本的 Figure 4 使用全部 106 株、29 属的选择 score，并检验留一菌属预测以及超出菌属身份的增量信息；结果位于 `data/prepared/global_score_20261012/`。原两属图按字节原样复制到 supporting，原 main 路径保留以免历史链接失效；其拟合和已有属内比较均未重算。

2026-10-17 较早的四项 score 版本（现归入历史）含两个面板：A 为全部 106 株的 global score–neural projection 散点，B 为同一个 global score 的六个非成员化学关联。A 统一点色；B 的点为全队列丰度调整相关，线为 5,000 次随机抽取 53 株的中央 95% 范围，非置信区间。两个属各自拟合的 score、投影和神经热图移至 `supporting/fig04_independent_within_genus`，明确使用 genus-specific 坐标标签；已有留出验证也列为支持图。展示表、短图注、完整图注及核对记录位于 `data/prepared/figure4_global_focus_20261017/`，复现入口为 `03_global_chemical_neural.ipynb` 末尾绘图单元。全部原始展示值保留，未重新拟合或抽样。旧三列总览 `main/fig04_global_and_local_states`、上一版 `main/fig04_global_and_local_interpreted` 及旧 main 验证文件保留以维持历史链接，均不再列为当前 Figure 4 主图。

| 化学版本 | Pearson r | Spearman ρ | 神经热图范围 | hexbin |
|---|---:|---:|---|---|
| 380 项 log2FC 主版 | 0.257832 | 0.209697 | 0–2 | RdBu_r / 27 |
| 162 项浓度支持版 | 0.175217 | 0.185952 | 0–1.2 | Blues / 25 |

两版共用 106 株与 5,565 个唯一配对的新神经距离；共享菌株的配对不独立。支持版超过 1.2 的神经距离有 67 对，计算不裁剪。

来源：00 的四个审核缓存；02 的历史实际分组表与实际种子 20261001；03 的 380 项 log2FC 及 162 项浓度/metadata/context；04 的同一新神经系数和 162 项化学数据。旧神经系数、距离与局部预测仅进入迁移对照。

纯化学属模块图可以复用；历史 HMDS 中的旧神经面板及七神经元 A231/A232 图在 Notebook 内明确标注历史，不列入当前神经输出。新旧变化见 `tables/migration_report.md` 与 `migration_*.csv`，计算约定见 [architecture](architecture.md)，英文图注见 [captions](captions.md)。
