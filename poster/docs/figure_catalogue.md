# 当前主图与支持图

当前四组神经结果均来自 `responses_unbinned` 的 40 点模板。下表文件位于 `poster/figures/`，各有 PNG、SVG、PDF；绘图数据和来源位于 `poster/tables/`，生成文件不提交 Git。

| 图组 | 主图 stem | 支持图 stem（supporting/） |
|---|---|---|
| 01 | main/fig01_response_atlas、main/fig01_method_strip | fig01_observed_vs_reconstructed_example、fig01_templates_and_amplitudes、fig01_condition_support、fig01_snr_sensitivity、fig01_threshold_templates |
| 02 | main/fig02_repeatability | fig02_full_similarity_matrix、fig02_split_support、fig02_matched_representation_controls、fig02_heldout_prediction |
| 03 | main/fig03_global_chemical_neural | fig03_global_chemical_neural_162concentration、fig03_pair_calculation_example、fig03_pooled_within_between、fig03_genus_balanced_distances、fig03_neural_genus_centered_profiles |
| 04 | main/fig04_local_chemical_states | fig04_bifidobacterium_member_covariance、fig04_example_score_contributions、fig04_individuals_bacteroides、fig04_individuals_bifidobacterium、fig04_neural_iqr_effects、fig04_bifidobacterium_leaveout_by_neuron |
| 迁移依据 | — | fig01_binning_template_comparison、fig01_binning_prediction_comparison（保留原独立共同目标比较） |

Figure 1 每神经元显示 25 个真实点、间隔 5 列，整体尺寸不变。Figure 2 有 106 个同株均值、5396 个有限异株对、169 个未定义异株对；这些数量是本次重算结果，不是硬编码验收值。

| 化学版本 | Pearson r | Spearman ρ | 神经热图范围 | hexbin |
|---|---:|---:|---|---|
| 380 项 log2FC 主版 | 0.257832 | 0.209697 | 0–2 | RdBu_r / 27 |
| 162 项浓度支持版 | 0.175217 | 0.185952 | 0–1.2 | Blues / 25 |

两版共用 106 株与 5,565 个唯一配对的新神经距离；共享菌株的配对不独立。支持版超过 1.2 的神经距离有 67 对，计算不裁剪。

来源：00 的四个审核缓存；02 的历史实际分组表与实际种子 20261001；03 的 380 项 log2FC 及 162 项浓度/metadata/context；04 的同一新神经系数和 162 项化学数据。旧神经系数、距离与局部预测仅进入迁移对照。

纯化学属模块图可以复用；历史 HMDS 中的旧神经面板及七神经元 A231/A232 图在 Notebook 内明确标注历史，不列入当前神经输出。新旧变化见 `tables/migration_report.md` 与 `migration_*.csv`，计算约定见 [architecture](architecture.md)，英文图注见 [captions](captions.md)。
