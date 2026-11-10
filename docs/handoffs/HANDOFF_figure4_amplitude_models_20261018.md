# Figure 4：amplitude、化学预测与下一轮绘图讨论

更新日期：2026-10-18，Asia/Shanghai。工作区为 `/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis`，HEAD 为 `cc26deb`，相关工作尚未提交。

用户最后要求：“先写一个交接文档，我们再下一个session继续讨论figure4的绘图问题”。全部 family 的共享参数 Ridge、逐神经元 Ridge 和非线性对照均已运行并核对，Figure 4 主图尚未被这些探索替换。目前没有运行中的分析，也没有待执行的已授权模型比较。本轮仅写交接并更新索引，没有重新拟合、运行 Notebook 或绘图。

## 接手后先看这些文件

| 用途 | 文件 |
|---|---|
| 当前磁盘上的 Figure 4 主图 | [fig04_global_score_amplitude.png](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/main/fig04_global_score_amplitude.png) |
| 最新逐神经元模型对照 | [neuron_model_comparison.png](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/chemical_amplitude_model_comparison_20261018/figures/neuron_model_comparison.png) |
| 三种模型、两套验证的完整散点，共 6 页 | [all_oof_scatters.pdf](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/chemical_amplitude_model_comparison_20261018/figures/all_oof_scatters.pdf) |
| 最新完整结果及逐神经元表 | [模型对照报告](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/chemical_amplitude_model_comparison_20261018/REPORT.md) |
| 最新方法、参数与授权 | [2026-10-18 协议](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/chemical_amplitude_model_comparison_protocol_20261018.md) |

旧交接 [HANDOFF_poster_score_meaning_20261017.md](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/docs/handoffs/HANDOFF_poster_score_meaning_20261017.md) 记载的是更早的四分子 score 和 unit response 阶段。它对历史分析仍有用，但其中的当前定义和“新模型尚未执行”已经过时。本交接接续其后的工作，不改写旧记录。

## 用户已经确定的科学定义

**神经目标用原始 amplitude `a`。** 用户关心菌株间整体响应量级的差异，已明确放弃把每株向量归一化为 `u = a / ||a||` 作为本轮目标。保留全部 13 个有符号模板系数，不做神经元 SD 标准化、删零或删极值。单位为 ΔF/F₀；符号遵循既有模板方向，不能直接等同于兴奋或抑制。筛选置零也不能直接解释为生理无响应。

固定神经元顺序为：

`ASK, ADL, ASI, AWA, AWB, ASG, ADF, ASH, ASJ, ASEL, ASER, AWCON, AWCOFF`。

神经输入是 [strain_coefficients.csv](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/responses_unbinned/tables/strain_coefficients.csv)，106 株 × 13 神经元。既有模板覆盖 0–39 s 的 40 个点、RMS=1，SNR 阈值为 0.5，每条件至少两只动物。本轮没有从原始神经记录重拟合模板或筛选。

**独立 global score 用全部通过 QC 的注释。** 106 株、29 属，共 162 个完整 QC 注释、149 个固定测量 family。先对注释的 log₂ 浓度按均值和样本 SD 标准化，再在 family 内等权平均，最后对 family 等权平均；不根据神经数据筛选、翻转或调权分子。family 是 Mass × 色谱柱测量分组，不能写成化学生物学通路或 chemical Class。

描述图使用保存的全队列参数；交叉验证时，每个内、外层训练集分别拟合注释均值和样本 SD，`ddof=1`，不再对 family score 做一次 SD 标准化。原来只含 Arginine 等四项的神经监督 score 已属于历史版本，不能把它的成员、解释或验证数字套到当前 global score。

化学源文件位于 [2026-10-03 化学表目录](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables)：`fresh_chemical_log2.csv`、`fresh_feature_metadata.csv`、`sample_context.csv`。独立 global score 的保存参数和拟合结果位于 [independent_global_score_20261017](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/independent_global_score_20261017)。

## 当前主图仍是独立 score 的双面板图

当前主图是 `poster/figures/main/fig04_global_score_amplitude.{png,svg,pdf}`，数据保存在 [figure4_amplitude_20261017](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/figure4_amplitude_20261017)，定义见 [主图说明](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/figure4_amplitude_20261017.md)。

- A：横轴是独立 global score，纵轴是 `(a − mean(a)) · d_global`。`d_global` 是该 score 对 13 维 amplitude 的全数据 OLS 斜率向量单位化后的方向。它保留幅度尺度，但只显示一个学习得到的神经方向，正拟合斜率由构造决定。
- A 的保存显示范围是 −0.8 到 0.9 ΔF/F₀，7 个低于下界的观测用三角标记。它们没有从拟合、中心、热图或验证中移除。[完整纵轴版本](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_global_score_amplitude_full_range.png) 保留真实坐标。
- B：横轴为同一 score 的 10 个等样本量箱，每箱 10–11 株；纵轴为全部 13 个神经元。颜色是箱内实测 amplitude 均值减该神经元全队列均值，保留原单位。神经元按箱均值对箱中位数的 Spearman 趋势从正到负排序，并列时沿用原神经元顺序。列宽相同，score 数值跨度不同。

用户最初要求热图能显示 score 增加时哪些神经元响应变化，因此才采用分箱并排序。热图描述组均值，不能把颜色叫行为概率，也不能当作独立预测证据。后来用户明确指出，散点分箱不会改变原始相关性；最新散点探索已去掉分箱。这个要求针对散点展示，不意味着此前分箱热图已被删除。

用户觉得收紧纵轴后趋势仍弱，大部分 score 集中在 −0.5 到 0.5。后续探索一直在检验是否存在更有信息的化学表示或预测模型，没有通过继续裁剪、分箱或重投影来制造更强关系。最近两轮模型均按用户要求暂不替换 Figure 4，Notebook、HTML、正式图注和图目录也没有接入这些模型结果。

## 已完成的单 family 与纯化学 PCA 探索

全部 149 个 family 曾分别拟合完整原始 amplitude，检验等权 global 平均是否掩盖不同方向的关系。149 项的留一属误差改善中位数为 −0.74%，52 项在留一株和留一属中都优于均值，19 项在两种验证中都超过 global。没有据此重选分子或构建新 score。

Arginine 是留一属表现的观察最大值，改善 17.98%，其训练解释变异的 92.2% 来自 AWCON。它是全 149 项探索后的观察最大值，不能作为经过独立验证的最佳分子或代表全部神经元。详见 [family 诊断报告](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/family_amplitude_diagnostics_results_20261017.md)。报告中的 covariance 抵消比例不等于可恢复的预测能力。

纯化学 PCA 使用全部 family，仅中心化，不按神经结果选择、旋转或翻转成分。PC1、PC2 分别解释 24.99%、12.05% 的化学方差；它们不是神经方差解释率。三种横轴的散点共用旧主图的 `d_global` 神经投影，投影相关与完整 13 维预测效果应分别读取。

最新无分箱比较图为 [fig04a_chemical_pca_amplitude_raw_scatter.png](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04a_chemical_pca_amplitude_raw_scatter.png)，另有 [完整纵轴图](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04a_chemical_pca_amplitude_raw_scatter_full_range.png)。计算结果在 [chemical_pca_amplitude_20261017](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_pca_amplitude_20261017)，最新显示坐标在 [chemical_pca_amplitude_raw_display_20261017](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_pca_amplitude_raw_display_20261017)。早期带分箱均值的 PCA 图仍保留，不是最新散点版本。

## 用户已接受监督预测 amplitude，但尚未确定新版主图

用户认为 global、PC1、PC2 与 amplitude 的关系都不够明显，随后要求通过 `codex-with-chatgpt` 咨询 ChatGPT Pro。原文和咨询材料保存在 [fig04_amplitude_axes_chatgpt_pro_20261017](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/docs/handoffs/fig04_amplitude_axes_chatgpt_pro_20261017)，[Pro 会话](https://chatgpt.com/c/6ad39486-7f48-83e8-a3f0-a315f9814cc4) 可供追溯。咨询目录里的待讨论草案和当时未授权状态是历史记录；后续两次用户指令已经分别授权实际分析，执行协议记录了原话。

用户接受横轴改成监督预测 amplitude。新散点每个面板对应一个神经元，每个点对应一株菌：横轴是用全部 149 个 family 预测的该神经元 amplitude，纵轴是实测原始 amplitude，虚线是 `y=x`。训练时整个测试属被留出，两轴单位相同。横轴属于神经监督预测值，不能继续标作独立于神经数据的 chemical score。

用户注意到多数面板呈竖条，并提出是否模型不合适。竖条说明预测范围比实测变化小，许多预测接近训练均值。它本身不足以区分线性表达受限、样本量不足、噪声或跨属分布变化，也不能据此断言全部化学信息没有预测能力。

## 两轮模型分析均已执行完成

2026-10-17 完成全部 family 到 13 维原始 amplitude 的共享参数 Ridge，同时保留均值、global、PC1、PC2 单轴对照。结果位于 [chemical_amplitude_ridge_20261017](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/chemical_amplitude_ridge_20261017)。

2026-10-18 用户明确要求逐神经元调参 Ridge，再加一个非线性模型，全部输入、原始 amplitude、留一属及去共享动物验证不变。该轮也已完成，非线性模型为 RBF 核 Ridge，两个新模型都在内层按神经元分别调参。结果位于 [chemical_amplitude_model_comparison_20261018](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/chemical_amplitude_model_comparison_20261018)。

两轮使用完全相同的 58 个外层折：29 个留一属、29 个去共享动物的留一属，共 1,479 个内层划分。去共享动物也在内层训练集执行。49 只真实动物的身份为 `date::worm_key`，局部 `w1` 等标签会跨日期复用。

普通验证外层训练为 77–105 株，内层为 66–104 株。去共享动物后，外层为 44–95 株，内层为 11–82 株。本数据中动物隔离同时清除了日期交叠，因此两种验证间的差异不能分别归因于动物、日期或训练规模。

化学预处理、模型拟合与调参都在各自训练集内完成。原始神经模板、筛选和化学 QC 仍冻结为既有全队列表示，这属于条件内部验证。

| 模型 | 留一属，株等权 | 留一属，属等权 | 去共享动物，株等权 | 去共享动物，属等权 |
|---|---:|---:|---:|---:|
| Global score 单轴 OLS | 2.27% | 1.95% | −1.11% | 1.14% |
| PC1 单轴 OLS | 1.44% | 1.70% | −1.76% | −0.84% |
| PC2 单轴 OLS | 1.72% | 1.26% | −3.65% | −3.52% |
| 全 family，共享参数 Ridge | 9.09% | 5.88% | −0.59% | 0.21% |
| 全 family，逐神经元 Ridge | 6.27% | 3.91% | −1.74% | −1.18% |
| 全 family，逐神经元 RBF 核 Ridge | −2.89% | −0.22% | −1.66% | −2.70% |

表中均为 `1 − pooled SSE_model / pooled SSE_fold_training_mean`，基线使用各外层训练集的神经均值，汇总完整原始 13 维 amplitude。负数表示比基线更差。这些数字不是相关系数平方，也不是逐神经元 R² 的平均。

逐神经元表完整保留在最新报告中。AWCOFF 是普通留一属下，逐神经元 Ridge 相对共享 Ridge 改善最多的坐标，收益从 24.55% 到 40.94%；去共享动物后为 −19.41%，RBF 对应为 3.02%。ASI 在去共享动物后的两个新模型中约有 5.35%、5.39% 改善。整体表没有显示两个新模型优于共享 Ridge，个别坐标的提升也不能推广为全部神经元的强预测关系。

共享 Ridge 普通验证的 9.09 个百分点中，6.08 个百分点来自原始 13 维幅度最大的六株；它们占均值基线 SSE 的 53.21%。大幅度神经元和极端株会影响原始平方误差，但全部样本仍应保留，不能为改善结果而删掉它们。

### 固定参数可从导出文件复核

线性 Ridge 最小化 `mean raw SSE + λ ||B||²`，截距不惩罚。网格固定为 `10**[-4,-3,-2,-1,0,1,2,3,4]` 加无穷大；无穷大严格退回训练均值。旧模型共用一个 λ，新模型每个神经元分别选择。

RBF 核为 `exp(-γ ||s-t||²)`。每个训练集独立计算 family 向量的正距离平方中位数，`γ = c / median_distance_squared`，固定 `c = 0.1, 1, 10`。使用中心化核、同一惩罚网格及一次均值退回，共 28 个候选；每个神经元分别选择宽度和 λ。数值并列优先更强惩罚，再优先更宽核。没有根据外层结果扩大网格或继续搜索模型。

最新目录的 `predictions.csv.gz`、`overall.csv`、`neuron_performance.csv`、`genus_performance.csv`、`strain_performance.csv` 保存完整结果；`selection.csv`、`tuning.csv.gz`、`fold_parameters.npz`、`inner_parameters.npz` 保存参数、内层损失和可重建状态。全部三种模型、两套验证的散点均保留 106 株 × 13 神经元，无分箱、裁剪、重校准或最佳神经元筛选，同一神经元在所有模型和方案间共用横纵范围。

## 实现、核对与工作区状态

| 内容 | 实现入口 |
|---|---|
| 第一轮共享参数 Ridge | [chemical_amplitude_ridge.py](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/src/poster_analysis/chemical_amplitude_ridge.py)、[执行脚本](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/scripts/explore_chemical_amplitude_ridge.py) |
| 第二轮逐神经元与非线性对照 | [chemical_amplitude_models.py](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/src/poster_analysis/chemical_amplitude_models.py)、[执行脚本](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/scripts/compare_chemical_amplitude_models.py) |
| 对应测试 | [共享参数测试](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/tests/poster/test_chemical_amplitude_ridge.py)、[模型对照测试](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/tests/poster/test_chemical_amplitude_models.py) |

第一轮保存了 17 项检查通过；第二轮保存了 16 项检查通过，实际命令和日志见各结果目录的 `execution_evidence/`。第二轮重现第一轮共享模型，最大预测差约 `1e-16`；新预测独立重建最大差为 `9.4e-15`。已核对全部 58 个外层、1,479 个内层来源划分及训练化学尺度、核距离基准，另独立重算 1,508 个逐神经元调参选择和全部总体指标。78 个散点面板均有 106 个点，未删零或极值。

原始数据、前一轮结果、Notebook、主图、HTML、图注和图目录均通过前后哈希核对。已有神经到化学的反方向探索位于 `analysis/explorations/neural_chemical_prediction_20261017/`，它与本轮化学到 amplitude 的预测任务不同，不能混用其结果或重新启动。

`codex-with-chatgpt` 的整个仓库快照超过大小限制，归档和快照尝试失败。两轮均保存了真实失败日志、用户授权、方法协议、代码与输入哈希、测试及运行退出码，没有伪造成功的 C2C 记录。接着讨论不需要启动服务、安装依赖、修改配置或再次发消息给 Pro。

环境沿用 `.pixi/envs/default/bin/python`，最新检查版本为 Python 3.11、NumPy 2.4.6、pandas 2.3.3、scikit-learn 1.9.0。结果目录已有完成标记，执行脚本遇到现存 manifest 会拒绝覆盖。复核可读取导出表和参数，无需再次拟合。

仓库有大量既有未提交修改和未跟踪文件，先看 `git status`，保留它们。本次交接只新增本文并更新交接索引，没有提交或推送。图件、准备数据和探索结果有不少属于 Git 忽略的本地产物，换 checkout 时需另行携带，代码提交本身不能还原所有当前结果。

## 下一个 session 继续讨论绘图

用户希望 Figure 4 能清楚呈现神经与化学的关系，也已接受监督预测 amplitude 作为候选横轴。独立 global、纯化学 PC 和全部 family 的模型对照都已给出实际关系强度；最近两轮没有形成已获批准的新版主图方案。

待讨论的是 Figure 4 要表达的具体结果，以及 A 的坐标、完整 13 维信息和 B 的热图如何配合。需要让读者区分描述性关联与折外预测，保留弱关系、来源敏感性和原始幅度差异。现有文件可以直接用于讨论；下一步绘图、主图替换或新增分析仍由用户决定，不按旧交接自动重跑 Notebook 或扩展模型搜索。
