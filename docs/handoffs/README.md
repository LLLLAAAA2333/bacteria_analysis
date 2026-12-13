# 交接记录

当前目录规则见 [仓库结构](../repository_layout.md)，分析入口见 [Poster 工作区](../../poster/README.md)。

145 株单菌上清的化学谱与线虫神经响应选图讨论保存在迁移包内。解压后，本目录的 `HANDOFF_chemical_neural_figures_145strains_20261202.md` 记录扩充后的数据口径、59 页图册中的比较和待定问题，`CONSULT_chemical_neural_figures_145strains_20261203_pro.txt` 保存次日咨询原文。

**Figure 4 多轮讨论整理：[HTML 总览](figure4_discussion_summary_20261018.html)。** 汇总问题与定义的演变、用户已确定的选择、当前主图、全部模型对照和待定绘图问题；内嵌保存图件，可离线查看并切换完整纵轴、模型及验证方案。此页仅整理截至 2026-10-18 的已有材料，没有新增分析或替换主图。

**历史交接：[2026-10-18 Figure 4 的 amplitude、化学预测与绘图讨论](HANDOFF_figure4_amplitude_models_20261018.md)。** 当前使用原始 amplitude，以及全部 162 个 QC 注释、149 个测量 family 构建的独立 global score。单 family、纯化学 PCA、共享参数 Ridge、逐神经元 Ridge 与 RBF 核 Ridge 对照均已执行；最近两种新模型没有改善总体折外预测。模型探索未替换 Figure 4 主图，用户要求下一个 session 继续讨论绘图，目前没有待启动的新分析。

[2026-10-10 未分箱模板迁移](HANDOFF_poster_unbinned_templates_20261010.md) 是已完成任务的历史计划，不能再按待执行任务启动。[2026-10-13 全样本 score 交接](HANDOFF_poster_global_score_20261013.md) 与 [2026-10-17 较早的 score 含义交接](HANDOFF_poster_score_meaning_20261017.md) 保留四分子 score、unit response 及此前主图的背景；它们的当前定义和待执行状态已由后续工作更新。探索使用独立脚本，尚未把最新模型接入 Notebook、HTML 或正式主图；接手时以当前交接及保存结果为准。

历史记录按分析推进顺序保留原文；它们描述各自当时的状态，不会自动成为当前图的定义。

1. [早期 poster](HANDOFF_poster_20261001.md)
2. [化学分数与神经预测探索](HANDOFF_chemical_score_neural_prediction_20261003.md)
3. [属内神经与化学模式](HANDOFF_genus_neural_chemical_20261003.md)
4. [Bacteroides 局部化学–神经关系](HANDOFF_bacteroides_local_chemical_neural_20261003.md)
5. [Poster 工作区整理](HANDOFF_poster_workspace_20261003.md)
6. [未分箱模板迁移计划，已完成](HANDOFF_poster_unbinned_templates_20261010.md)
7. [GPT-6 Pro 讨论与两株 AWA 核对](fig04_chatgpt6pro_20261011/a178_a199_audit_report.md)
8. [全样本 score 与 Poster 更新](HANDOFF_poster_global_score_20261013.md)
9. [Figure 4 的 score 含义与属内浓度分析](HANDOFF_poster_score_meaning_20261017.md)
10. [Figure 4 的 amplitude、化学预测与下一轮绘图讨论](HANDOFF_figure4_amplitude_models_20261018.md)

Handoff 只在本目录保存；根目录副本与兼容链接已经移除。旧文档中的路径按当时状态保留，迁移映射见 `analysis/explorations/catalogue.csv`。
