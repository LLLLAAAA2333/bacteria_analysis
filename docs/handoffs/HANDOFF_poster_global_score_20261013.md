# Poster 全样本 score 与图件更新交接

更新日期：2026-10-13。记录截至 2026-10-12 已完成的分析与展示。工作区为 `/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis`，当前 HEAD 为 `cc26deb`，相关工作仍有未提交修改和未跟踪文件。本文以保存结果和本轮只读核对为依据，本轮仅更新交接文档，没有重新拟合或运行 Notebook。

## 当前已完成，没有待启动的新分析

用户已确定保留化学分数（score）线性模型，以全部符合条件的样本为主、属内分析为补充。两属中，以 family 为自变量的正则化多元回归和简单非线性比较均已完成，没有一致的整体预测优势，暂不继续扩展模型。

用户还要求两属统一绘图方式，将全样本总览与 Bacteroides、Bifidobacterium 放在一起，并扩展 poster HTML。以上均已交付。后续根据用户的具体问题继续，遵守 [AGENTS.md](../../AGENTS.md)，不要因旧交接写着待执行而再次启动迁移、全量计算或模型搜索。

当前查看入口是 [Poster 计算指南](../../poster/poster_computation_guide.html)，Figure 4 位于 `#score`，附图位于 `#score-support`。文件已内嵌图像和数学字体，可离线打开。浏览器中的 `127.0.0.1` 地址只是临时预览，端口不属于项目的固定入口。

## 当前数据与模型定义

未分箱迁移已经完成。神经模板使用 0–39 s 的 40 个 1 秒个体均值点，Figure 1 只显示 0–24 s。SNR 阈值为 0.5，每条件至少两只动物，模板 RMS=1。Figure 4 的目标为每株 13 维有符号系数的 L2 单位向量，描述神经配置，不代表绝对响应幅度。

神经元顺序固定为 `ASK, ADL, ASI, AWA, AWB, ASG, ADF, ASH, ASJ, ASEL, ASER, AWCON, AWCOFF`。筛选置零、缺失、动物不足和生理无响应不能混为一谈。

化学输入仍为 162 项完整、正浓度且 QC RSD≤0.30 的注释，来自 149 个测量 family。每个训练集内对 log₂ 浓度按样本标准差标准化，用 Pearson 距离 `1−r`、average linkage、距离 0.5 切树，保留至少三个注释且来自至少三个 family 的候选组。组内先平均同 family 的注释，再对 family 等权平均。每个神经元分别拟合带截距的直线，不对神经元再次做方差标准化。

| 分析范围 | 样本 | 化学选组目标 | 全数据所选组 |
|---|---:|---|---|
| 全样本统一模型 | 106 株、29 属 | 全部 13 坐标训练 SSE | 4 注释、4 families |
| Bacteroides 属内模型 | 29 株 | 固定 ADF−ASH 对比 | 14 注释、13 families |
| Bifidobacterium 属内模型 | 11 株 | 全部 13 坐标训练 SSE | 21 注释、20 families |

统一 score 的四项为 Arginine、Nicotinuric acid、Trimethyllysine、O-Phosphoethanolamine，标准化后各占 0.25。全样本及两属分别学习自己的 score、神经中心与投影方向。两属是全样本的子集，三个面板不能视为独立样本或同一化学轴。

## 模型比较和全样本预测的已保存结果

属内比较共用原来的留一菌株、留一记录菌种划分，合计 62 个外层折，每次比较各有 1,192 个内层折。多元回归只使用该折选中化学组内的 family，各模型共用选组；没有检验将全部 149 个 family 一起输入的模型。二次模型仅惩罚曲率，按神经元选择惩罚强度，并包含精确直线退回。选组及标准化在内外层各自的训练集内重做。

| 属与留出方式 | Family Ridge 相对 score 的 SSE 变化 | 调参二次模型相对直线的 SSE 变化 |
|---|---:|---:|
| Bacteroides，留一株 | +9.84% | −0.28% |
| Bacteroides，留一记录菌种 | +3.15% | −2.87% |
| Bifidobacterium，留一株 | +10.47% | +6.31% |
| Bifidobacterium，留一记录菌种 | +15.24% | +1.53% |

正数表示误差增加。Family Ridge 在四种组合中也均劣于 score Ridge 收缩对照。简单非线性在 Bacteroides 有小幅总体改善，在 Bifidobacterium 变差；这支持当前保留直线的选择，不证明真实关系必然线性。方法和逐神经元结果见 [family 比较](../../poster/docs/score_family_ridge_results.md)与[非线性比较](../../poster/docs/score_nonlinear_results.md)。

统一模型完成 106 个留一株折及 29 个留一整个菌属折，共 135 折。每折只用训练菌株标准化、聚类、选组和拟合，每株每种验证方案恰好被预测一次。

| 验证方式 | 汇总权重 | 训练均值 RMSE | Score RMSE | 相对均值的 SSE 降低 |
|---|---|---:|---:|---:|
| 留一株，106 株 | 每株等权 | 0.19750 | 0.19027 | 7.18% |
| 留一整个菌属，106 株 | 每株等权 | 0.20336 | 0.19815 | 5.06% |
| 留一整个菌属，29 属 | 每属等权 | 0.21675 | 0.21124 | 5.03% |

29 个留出属中，13 个优于均值参照、16 个更差。统一 score 提供有限的跨属预测信息，不能称为普遍、强效的跨属规律。

菌属身份对照只使用留一株后仍有同属训练样本的 90 株、13 属。相同观测上的 RMSE 为：全局均值 0.19288、score 0.18587、训练属均值 0.16860、属截距加共享 score 斜率 0.16957。加入 score 后，相对属均值的 SSE 增加 1.15%；按属等权时增加 0.36%。当前预测信息主要与菌属层面的差异重叠，未看到额外的共同属内预测收益。16 个单株属只排除于这项对照，仍参与主模型验证。

全数据 score 自身变异的 68.68% 位于属均值之间，这个比例不能解释成神经预测效果的因果贡献。详细结果、成员稳定性及限制见[全样本结果](../../poster/docs/global_score_results.md)。神经筛选、模板、单位化和全局化学 QC 在上述验证中固定；折间训练集重叠，也没有独立外部队列。全数据描述图中的正投影斜率由学习方向的构造决定，不能充当预测证据。

## A178 / A199 核对已结束

GPT-6 Pro 讨论后，用户批准了两株 AWA 的只读核对。A199 的精确零来自 SNR 筛选：5 只动物，SNR=0，现有模板下置零前系数约 −0.001725。A178 对应系数约 0.380452，筛选后单位坐标为 0.522857。两株差异在置零和单位化之前已存在，删除其他低 SNR 坐标使保留坐标增加的比例分别约为 0.47% 与 0.89%。

本核对固定已有模板，没有重新训练无筛选模板，也未检查全部单动物轨迹。两株记录日期不同，不能据此分离菌株与批次效应。报告及 26 行核对表见 [AWA 核对](fig04_chatgpt6pro_20261011/a178_a199_audit_report.md)。该目录的讨论、计划和 `discussion_state.json` 是历史记录，不代表后续模型比较仍未获用户授权，也不代表新结果已送交 ChatGPT 复核。

## Figure 4 和 HTML 的当前版本

| 位置 | 内容 |
|---|---|
| [主图 4A](../../poster/figures/main/fig04_global_and_local_states.png) | 三列依次为全样本、Bacteroides、Bifidobacterium；上排投影散点，下排观测神经偏差 |
| [主图 4B](../../poster/figures/main/fig04_global_score_validation.png) | 全样本留出预测，以及在同样本上控制菌属身份后的比较 |
| [全样本逐神经元散点](../../poster/figures/supporting/fig04_global_score_neurons.png) | 每个神经元 106 个观测点及保存的线性拟合，共 13 个面板 |
| [全样本投影](../../poster/figures/supporting/fig04_global_score_projection.png) | 全局中心化神经向量在保存斜率方向上的投影 |
| [两属总览](../../poster/figures/supporting/fig04_local_chemical_states.png) | 原两属主图保留为补充，两属都改用完整 13 维斜率方向投影 |

上述图件均有同名 SVG、PDF。投影为 `(u − panel_mean) · (beta / ||beta||)`，直线是已有逐神经元预测的投影，没有另做回归。颜色为各面板 score 排名三等分，全样本 36/35/35 株，两属分别 10/10/9、4/4/3 株。热图为各组观测均值减面板均值，共享色标且没有神经元 z-score。逐神经元散点保留筛选零值，y 轴按神经元单独取范围。

HTML 全页共有 38 张内嵌图，第四部分为 2 张主图和 16 张附图。附图分为散点与投影、预测比较与拟合检查、化学构成与属内神经配置三组。计算方式与原属内验证默认折叠，所有图均可点击放大。前三部分及已有交互脚本在本次扩展中保持原样。完整清单见[图目录](../../poster/docs/figure_catalogue.md)，科学定义见[英文图注](../../poster/docs/captions.md)。

`fig04_before_common_projection_20261011.*` 是旧混合画法的历史备份，不作为当前展示。`fig04_family_regression_schematic.*` 使用假设样本和指定系数，必须保留其示意性质，不能描述为真实拟合结果。

## 接手时使用哪些文件

代码入口在 `poster/` 下，路径表中的脚本只用于定位；本交接不要求再次执行。

| 内容 | 可供 Notebook 调用的模块 | 脚本 | 保存结果目录，位于 `poster/data/prepared/` |
|---|---|---|---|
| Family 比较 | `src/poster_analysis/family_prediction.py` | `scripts/compare_score_family_ridge.py` | `score_family_ridge_20261012/` |
| 非线性比较 | `src/poster_analysis/score_nonlinear.py` | `scripts/compare_score_nonlinear.py` | `score_nonlinear_20261012/` |
| 全样本拟合与验证 | `src/poster_analysis/global_score.py` | `scripts/fit_global_score.py` | `global_score_20261012/` |
| 全样本散点展示 | `src/poster_analysis/global_score_display.py` | `scripts/render_global_score_scatter.py` | `global_score_scatter_20261012/` |
| 全样本与两属合图 | `src/poster_analysis/global_local_display.py` | `scripts/render_fig04_global_local.py` | `global_local_display_20261012/` |
| 两属统一投影展示 | `src/poster_analysis/local_state_display.py` | `scripts/render_fig04_common_projection.py` | 渲染记录在 `poster/tables/fig04_common_projection_render.json` |

前五个结果目录均保存 `manifest.json`，记录输入、代码和输出来源。原神经及属内结果仍在 `responses_unbinned/`、`repeatability_unbinned/`、`local_states_unbinned/`。全样本逐株预测见 `global_score_20261012/predictions.csv`，总体数字见 `overall_comparison.csv`，描述性 score 和神经系数见 `full_scores.csv`、`full_neural_parameters.csv`。

新模型比较、全样本分析和显示函数尚未接入原 04 Notebook。原 `local_states.py::plot_main` 仍含 Bacteroides 的 ADF−ASH 旧画法，直接重跑原 Notebook 可能覆盖新版两属图。10 月 10 日的 HTML 构建器也只包含旧图清单。维护当前页面时应以现有 HTML 和本交接所列图件为准。

HTML 扩展的原页面备份、一次性更新脚本、图源清单与核对记录在 `reports/poster/guide_expansion_20261012/`。其中 `update_guide.py` 从固定备份构建，未来直接重跑会丢失后续页面编辑，不是持续维护入口。页面变更记录中的 SHA-256 为 `0ac08cbd1bb2df62fff7802668ea735c9570961a9c540558da34bb6ee9e2fa57`，本轮读取确认仍匹配。

## 已保存的验证与工作区状态

以下是先前执行时保存的结果，本次文档更新没有重跑这些测试：

- 未分箱迁移的 00–04 Notebook 均有 `passed` 记录，见 `reports/poster/notebook_execution.json`，已执行副本在 `reports/notebooks/poster/`。
- Family 比较保存了 14 项测试通过，非线性和全样本分析各保存了 16 项通过，日志在对应结果目录的 `tests.log`。全样本 2,756 条逐神经元预测由导出参数独立重建，最大差值为 0。
- 全样本散点核对 1,484 个点坐标及 14 条线；合并总览核对 146 个点、3 条线、117 个热图格。原两属热图数值和同株观测坐标保持一致，详见两个显示目录的 `verification.log`。
- HTML 的 18 张 Figure 4 内嵌图与源 PNG 完全一致。浏览器成功解码全部 38 张图，桌面 1440 px 与手机 390 px 无横向溢出，放大、折叠检查通过，控制台无错误。记录在 `reports/poster/guide_expansion_20261012/verification.json`，截图在 `output/playwright/`。

当前 HTML、图注、图目录已修改，新增分析模块、脚本、测试、方法与结果文档，以及 10 月 11 日讨论目录中仍有未跟踪文件。开始后续编辑前查看 `git status`，保留这些工作，不重置或自动清理。图件、准备数据和 reports 多为 Git 忽略的本地产物，迁移到新 checkout 时需同时携带所需文件，不能只靠代码仓库还原当前展示。本次未提交或推送。
