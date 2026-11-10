# Poster Figure 4 的 score 含义与属内浓度分析交接

更新日期：2026-10-17，Asia/Shanghai。工作区为 `/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis`，HEAD 为 `cc26deb`，本轮工作尚未提交。本文接续 [2026-10-13 交接](HANDOFF_poster_global_score_20261013.md)，以当前保存结果为准；本次交接只写文档，没有重新分析数据。

全局 score 的组成解释、随机子抽样检查、Figure 4 简化，以及两个属各自 score 的浓度关联均已执行。最近完成的是 Bacteroides 与 Bifidobacterium 的非成员浓度分析，共 288 项关联，并生成独立探索图。用户当前要求先做交接，没有正在运行的分析，也没有待确认才能执行的已授权任务。

## 用户已明确的工作方式

- **分析以执行和结果为交付。** 用户要求分析后，应在授权范围内完成计算、检查和解释，不要写好脚本就停下来询问是否运行。用户最近明确说：“我们的重点不是写脚本，而是去执行分析，所以之后的分析其实没有必要写好脚本问我。”
- **当前探索先用脚本，不加入 Jupyter。** 用户此前的“先进行探索性脚本撰写”是对工作载体的要求，后来已明确纠正为继续执行分析。最近属内探索因此已运行，但未加入 Notebook。
- **主图服务于 chemical score 的含义。** 用户接受“高 score 对应某种具体的上清化学组成状态”，暂不需要在主图展开完整化学谱、具体神经时相或验证流程，也未要求把它命名为特定生理功能。
- **人工测量核实已关闭。** 标准品、鉴定等级、校准、LOD/LOQ、原始峰和进样记录无法取得。不要再次索取，或把补齐资料作为继续工作的条件。缺失资料仍是解释限制；当前处置见 [measurement_review_disposition.json](../../poster/data/prepared/chemical_score_interpretation_20261015/measurement_review_disposition.json)。旧表里的 `pending` 是历史记录。
- **新的研究问题仍由用户决定。** 自动完成已授权分析不等于自动扩展模型搜索。预测方案目前只讨论过，尚未授权执行新一轮模型比较。仓库约定见 [AGENTS.md](../../AGENTS.md)。

## 三个 score 分别定义

| 范围 | 样本数 | score 成员 / 测量 families | 原始选组目标 |
|---|---:|---:|---|
| Global | 106 株、29 属 | 4 / 4 | 全部 13 神经坐标训练 SSE |
| Bacteroides | 29 株 | 14 / 13 | ADF−ASH 固定对比 |
| Bifidobacterium | 11 株 | 21 / 20 | 全部 13 神经坐标训练 SSE |

Global score 的四项是 Arginine、Nicotinuric acid、Trimethyllysine、O-Phosphoethanolamine。各项 log₂ 浓度按保存的均值和样本 SD 标准化后等权平均，每项占 0.25。近期解释分析均冻结现有 score，不重新选组或优化权重。

三个模型各有自己的化学 score、神经中心和投影方向。属内 score 不是 global score 的属内切片，两个属内投影也不是同一个神经轴。用户已明确选择“分别解释各属自己的 score”，不要切换成固定 global score 后只在某属内计算关联。

神经表示仍为 13 维有符号系数的 L2 单位向量。它描述相对配置，不能直接解释为绝对响应幅度。全数据拟合方向上的正投影斜率由构造决定，Figure 4 散点和拟合线不是独立预测验证。

## Global score 的化学含义已经得到描述性支持

原四步分析按 [2026-10-15 方案](../../poster/docs/chemical_score_interpretation_plan_20261015.md)执行，可计算结果见 [解释报告](../../poster/docs/chemical_score_interpretation_results_20261015.md)。之后用户收窄了 poster 的展示问题；不要把原方案中的所有神经响应和影响检查重新扩展回主图。

化学输入为 106×162 项 QC 通过的 log₂ 浓度。排除 score 成员及共享测量 family 后，检查 157 个非成员、145 个 families。这里的 family 来自测量分组，不是生物学通路分类。

| 非成员分子 | 原始 Spearman ρ | 丰度调整后 ρ |
|---|---:|---:|
| Glucaric acid | 0.721 | 0.527 |
| Glycerol 3-phosphate | 0.610 | 0.433 |
| Pantothenic acid | 0.608 | 0.351 |
| 2-Hydroxycaproic acid | −0.463 | −0.412 |
| p-Hydroxymandelic acid | −0.463 | −0.415 |
| Phenyllactic acid | −0.457 | −0.419 |

六个分子是全队列原始相关中最强的三个正向和三个负向例子，属于事后描述性选择。可表述为：**高 global score 对应前三种命名分子较高、后三种命名羟基酸较低的组成状态。** 不能推广为所有羟基酸下降，也不能据此命名为多胺、营养、吸引或排斥功能。

广泛丰度参照 B 的计算为：同 family 内 log₂ 浓度均值，减该 family 的全队列中位数，再对各 family 取中位数。所有 score 成员 family 都排除，每个目标的控制量还排除其自身 family。调整值为移除 B 的秩效应后，score 与目标秩残差之间的相关。score 与 B 的原始 ρ 约 0.593；调整并不能排除未测技术因素或建立因果机制。

Nicotinuric acid 原始变幅较小，但标准化后仍占四分之一。这一限制已检查并记录，没有修改其权重。不要把无法进一步测量核实解释为该成员已被验证可靠。

## 随机 subsample 检查已完成

用户所指的 subsample 是从 106 株中随机抽取一部分。先前按两个菌属理解 subsample 的检查保留在 [旧属内核对](../../poster/docs/chemical_score_subsample_interpretation_20261016.md)，不能用它替代随机子抽样结果。

随机分析固定四项成员、权重、全队列标准化、六个解释分子及其预期方向，并固定全队列 B 中心。每株等概率，每次无放回抽取，子集间可以重叠；在每个子集内重算秩与相关。每种规模 5,000 次，种子为 20261016。

| 每次株数 | 六方向同时保留，原始关联 | 六方向同时保留，丰度调整后 |
|---:|---:|---:|
| 27 | 99.54% | 94.96% |
| 53 | 100.00% | 100.00% |
| 80 | 100.00% | 100.00% |

这支持现有混合菌属队列内的解释稳定性。它不意味着每个属内成立，不验证从子集重新学习 score 的流程，也不是外部验证。100% 只指已执行的 5,000 次，不能推广为所有可能子集。详见 [随机子样本报告](../../poster/docs/chemical_score_random_subsamples_20261016.md)及 [结果目录](../../poster/data/prepared/chemical_score_random_subsamples_20261016/)。

## 当前 Figure 4 是一张双面板主图

主图为 [fig04_global_score_interpretation.png](../../poster/figures/main/fig04_global_score_interpretation.png)，有同名 SVG、PDF。

- **A：**全部 106 株的 global chemical score 与保存的 neural projection。点统一为蓝灰色，线沿用已有模型预测，没有新拟合。
- **B：**同一个 global score 与六个非成员浓度的相关。标题为 `Metabolite concentrations vs global score`，横轴为 `Correlation with global score (ρ)`。
- B 的点是全队列丰度调整后的相关，横线是 5,000 次随机抽取 53 株的中央 95% 范围，**不是置信区间**。丰度调整和抽样定义放在图注，不写成长段图内说明。

两个属原有的 score–projection 与神经热图已移到 [fig04_independent_within_genus.png](../../poster/figures/supporting/fig04_independent_within_genus.png)，标题和坐标明确标为 independently fitted / genus-specific。已有预测验证放在 [fig04_global_score_validation.png](../../poster/figures/supporting/fig04_global_score_validation.png)。

旧 `main/fig04_global_and_local_states.*`、中间版 `main/fig04_global_and_local_interpreted.*`、旧 main 目录下的验证图都保留历史链接，不能因文件位于 main 就当成当前主图。不要再把三个不同 score 放在看似共同的化学轴上。

当前 [HTML 指南](../../poster/poster_computation_guide.html) 已同步主图、图注及属内补充图，Figure 4 部分为 1 张主图、17 张附图；全页仍为 38 张内嵌图。最新的属内浓度探索图尚未加入 HTML、正式图目录或主图。图目录和图注分别见 [figure_catalogue.md](../../poster/docs/figure_catalogue.md)、[captions.md](../../poster/docs/captions.md)。

## 两属自己的浓度解释已执行，不是待运行脚本

最近一次计算使用 [explore_genus_score_chemistry.py](../../poster/scripts/explore_genus_score_chemistry.py)。输入仍为保存的浓度、属内 score、成员与标准化参数，逐属重建 score 与缓存一致。Bacteroides 检查 148 个非成员、136 个 families；Bifidobacterium 检查 140 个非成员、129 个 families。成员及其整个测量 family 均排除。

这次 B 的 family 中心在**各属内部**计算，每个目标仍排除自身 family。它与 global 分析的全队列中心不同，应保留这一区别。score–B 的原始 ρ 分别为 0.592、0.284。

每属按原始相关绝对值选择最多六个例子，同 family 最多一个，精确并列时按分子名称排序，不强制正负各半。丰度调整不会改变入选名单；完整关联表保留全部 288 项。

| 属 | 非成员分子 | 原始 ρ | 丰度调整后 ρ |
|---|---|---:|---:|
| Bacteroides | Phenylethylamine | 0.919 | 0.873 |
| Bacteroides | Glucaric acid | 0.809 | 0.700 |
| Bacteroides | Hydroxypyruvic acid | 0.796 | 0.676 |
| Bacteroides | Creatinine | 0.795 | 0.667 |
| Bacteroides | Vitamin B2 | 0.777 | 0.631 |
| Bacteroides | N-Acetylalanine | 0.775 | 0.642 |
| Bifidobacterium | Nicotinic acid(VB3) | 0.909 | 0.901 |
| Bifidobacterium | Acetylcarnitine | −0.882 | −0.871 |
| Bifidobacterium | Cysteic acid | −0.873 | −0.864 |
| Bifidobacterium | Glyceric acid | −0.873 | −0.861 |
| Bifidobacterium | Cholic acid (CA) | 0.845 | 0.831 |
| Bifidobacterium | meso-Tartaric acid | −0.836 | −0.820 |

可给出的含义是：Bacteroides 高 score 伴随 Phenylethylamine 等这些非成员浓度较高；Bifidobacterium 高 score 伴随 Nicotinic acid、Cholic acid 较高，以及 Acetylcarnitine、Cysteic acid、Glyceric acid、meso-Tartaric acid 较低。这里的 Nicotinic acid 与 global score 成员 Nicotinuric acid 是不同注释，不要混淆。

十二个展示例子的方向在丰度调整后均保留。选择与估计用的是同一批菌株，强相关可能偏乐观，尤其 Bifidobacterium 只有 11 株。这次没有做属内随机抽样、留出验证或机制分析，不能写成已经验证的属内功能规律。

探索图为 [fig04_genus_score_chemistry_20261017.png](../../poster/figures/supporting/exploratory/fig04_genus_score_chemistry_20261017.png)，另有同名 SVG、PDF。空心点是原始相关，实心点是丰度调整后相关，线只连接这两个估计。**这些线既不是主图 B 的随机抽样范围，也不是置信区间。**

结果目录：[genus_score_chemistry_exploration_20261017](../../poster/data/prepared/genus_score_chemistry_exploration_20261017/)。`associations.csv` 为完整结果，`examples.csv` 为绘图选择，`summary.csv` 为各属范围及重建误差，`reference.csv`、`centers.csv` 保存 B 和中心，`caption.txt` 保存英文图注，`manifest.json` 保存来源和核对记录。

## 预测只讨论了下一步，未新增模型

用户问过目前如何建模预测，讨论按“化学浓度预测神经响应”理解。已有模型可以用冻结的四项浓度标准化参数计算新 score，再按各神经元的 `a_k + b_k × score` 预测 13 维配置。模型不直接预测绝对 ΔF/F₀ 或完整时程。

此前已执行的统一 score 学习流程在留一整个菌属时，相对训练均值的 MSE 降低约 5.06%，每属等权为 5.03%。已知菌属的 90 株对照中，属均值优于单独 score；在属均值上加入共享 score 斜率，MSE 增加约 1.15%。这些内部验证结果见 [global_score_results.md](../../poster/docs/global_score_results.md)，并不独立验证新化学解释或事后固定的四项公式。

已讨论的候选比较是当前 score 线性模型、全部合格化学特征的多输出 Ridge，以及已知菌属条件下的菌属信息对照。此前属内 family Ridge 仅用各折选中组内的 family，不能说全部化学谱 Ridge 已经检验失败。新比较尚未执行，也不是本交接要求启动的任务。

若用户继续这一问题，需按预测对象区分新菌株与新菌属，训练内完成标准化、选择和调参，优先评估留出样本的 13 维配置误差。不要把全数据学出的 neural projection 当成未使用测试信息的目标；若验证投影本身，方向与中心也要从训练集获得。B 图用于解释的六个分子也不自动成为最佳预测特征。

## 接手入口与执行范围

| 内容 | 代码入口 | 保存结果目录，位于 `poster/data/prepared/` |
|---|---|---|
| Global score 解释、神经响应及影响检查 | [score_interpretation.py](../../poster/src/poster_analysis/score_interpretation.py) | `chemical_score_interpretation_20261015/` |
| 全局六分子在两个属内的旧核对 | 结果及当时 Notebook 段落 | `chemical_score_subsamples_20261016/` |
| 固定 global score 的随机子抽样 | [score_subsampling.py](../../poster/src/poster_analysis/score_subsampling.py) | `chemical_score_random_subsamples_20261016/` |
| 当前双面板主图和独立属内支持图 | [figure4_interpretation.py](../../poster/src/poster_analysis/figure4_interpretation.py) | `figure4_global_focus_20261017/` |
| 两属各自 score 的新浓度探索 | [explore_genus_score_chemistry.py](../../poster/scripts/explore_genus_score_chemistry.py) | `genus_score_chemistry_exploration_20261017/` |

当前 [03_global_chemical_neural.ipynb](../../poster/notebooks/03_global_chemical_neural.ipynb) 共 50 个单元。最后两个单元的标题是 `Figure 4: global score and chemical meaning · 2026-10-17`，仅渲染保存结果。旧报告中“末尾两个单元运行随机抽样”的定位已过时，应按小节标题找代码。最近的属内浓度探索未写入此 Notebook，后续也不要未经要求将探索批量迁入。

运行环境为仓库内 `.pixi/envs/default/bin/python`。若用户要求调整或重跑属内探索，在仓库根目录执行：

```sh
.pixi/envs/default/bin/python poster/scripts/explore_genus_score_chemistry.py
```

脚本会覆盖自己的派生表和探索图，读取原输入，不修改原始数据。当前不需要为了接手再次运行。`figure4_interpretation.py::render_interpreted_figure4(root)` 只从缓存渲染图件；重渲染后若要更新 HTML，还需同步其内嵌 PNG 与图注。旧 HTML 构建器使用历史备份和图清单，直接运行可能丢失后续编辑。

## 核对和工作区状态

最近属内探索的 288 项原始、调整后相关已用独立的 Spearman / 最小二乘秩残差实现核对，最大差异为 `5.55e-16`。此前六个全局例子在两个局部 score 中的 12 项原始相关也与旧结果一致。24 个绘图点、12 条连接线与保存表一致，两个面板已做视觉检查。没有重拟合 score、神经模型或运行随机抽样。

主图组装核对了 146 个散点、3 条保存拟合线、78 个属内热图格，以及 6 个化学点和 6 条子集范围。最近一次主图标签更新只执行 Notebook 最后两个显示单元，前 48 个单元保持原样。HTML 中主图内嵌 PNG 与导出文件一致，其他图块未改。

上述两组当前核对分别记录在 `genus_score_chemistry_exploration_20261017/manifest.json` 与 `figure4_global_focus_20261017/manifest.json`。历史 manifest 的 Notebook 或代码哈希反映保存当时的版本，不应未经区分要求所有旧哈希都对应当前可编辑文件，也不要为消除差异改写历史分析记录。

仓库已有大量未提交修改与未跟踪脚本、模块、测试和文档，接手先看 `git status`，保留这些工作。图件、准备数据和报告多为 Git 忽略的本地产物，迁移 checkout 时需同时携带，不能只靠代码仓库复原。当前未提交或推送；这次交接仅新增本文件并更新交接索引。
