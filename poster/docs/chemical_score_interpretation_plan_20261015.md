# 全菌 chemical score 的解释方案

2026-10-15。文献调查与分析提案，供研究者审阅；本次没有执行新的拟合、相关分析或数据筛选。解释对象是当前全部 106 株、29 个菌属的统一 score，局部属内结果不作为本方案的论据。

要回答的问题是：在全部菌株中，是否存在一种共同的化学变化，对应一种可以描述清楚的神经群体响应变化？这种对应可能反映什么刺激属性？

建议把当前四项 score 视为一种待解释的化学状态指示量。最有希望补上的证据是：它在其他已测分子上留下什么化学特征，以及这些特征对应什么可观察的感觉响应。四个成员可以是状态的标记，其中未必包含真正起作用的配体，也未必属于同一条代谢通路。最终命名应来自可检查的化学组成或刺激属性；再拟合一个没有明确含义的潜变量不能解决这个问题。

目前最值得比较的两个解释是：**广泛的共丰度变化／有效刺激强度变化**，以及**特定含氮小分子组成变化**。后者受到多胺感知文献启发，但当前数据不支持把它直接命名为“多胺评分”或“营养评分”。如果培养基参照能够确认，还可以进一步辨别底物残留与净积累；这属于解释升级的条件，不是现有事实。

**1. 先明确现有 score 实际表示什么**

当前 score 是四个 log₂ 浓度经样本均值和 SD 标准化后的等权平均。它度量相对于本批菌株的共同高低，没有浓度单位；增加 1 分不是固定的浓度增量，也不等于增加固定量的氮、营养或代谢活性。

| 成员 | 权重 | log₂ 浓度的 SD | QC RSD | 色谱字段 / RT 原值 |
|---|---:|---:|---:|---|
| Arginine | 0.25 | 2.26246 | 7.20% | Amide / 9.60 |
| Nicotinuric acid | 0.25 | 0.12404 | 8.17% | Amide / 9.11 |
| Trimethyllysine | 0.25 | 0.69399 | 11.73% | Amide / 9.48 |
| O-Phosphoethanolamine | 0.25 | 1.03860 | 28.38% | Amide / 9.45 |

来源：[化学参数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/global_score_20261012/full_chemical_parameters.csv)、[身份与 QC 元数据](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables/fresh_feature_metadata.csv)。原表浓度标作 ng/mL，RT 字段未附单位。Nicotinuric acid 的样本变幅较小，标准化后仍占四分之一；O-Phosphoethanolamine 的 QC RSD 接近现有 0.30 截止。四项同属 Amide 测量且 RT 接近。这些是人工检查原峰、校准和漂移的理由，不足以证明存在伪影。QC RSD 与 log₂ 样本 SD 不可直接作数值比较。

神经目标是每株 13 维 signed coefficient 的单位向量。其投影沿着用 chemical score 拟合出来的方向，因此投影散点是同一关联的展示，不能作为第二条独立证据。单位化描述相对配置，也保留了不同神经元被招募时产生的方向变化；不能据此排除刺激强度。单个坐标下降还可能来自其他坐标上升引起的相对变化。

现有内部验证文件记录留一菌属预测相对训练均值约降低 5.06% 的平方误差；在可比较的 90 株中，属身份之上加入 score 未改善预测。这些结果需要人工审阅后使用，支持的范围至多是有限的全局关联，不能写成普适规则。另一方面，菌属相关的化学状态仍可具有全局意义，不应把“必须在每个属内成立”设为本问题的前提。[现有方法](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/global_score_protocol.md)；[已有结果](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/global_score_results.md)。

**2. 文献提供的具体灵感**

| 原始研究 | 实际证据与本项目可借鉴之处 | 不能直接迁移的结论 |
|---|---|---|
| Brissette et al., 2024, *Chemosensory detection of polyamine metabolites guides C. elegans to nutritive microbes*, Science Advances. [全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10959419/)，[DOI](https://doi.org/10.1126/sciadv.adj4387) | 多胺可引起 ADF 刺激加入响应、AWC 刺激移除响应，并影响 AIB 和趋化；细菌合成突变进一步连接了代谢物与行为。启发是：少数化学线索可以代理复杂微生物状态，值得同时检查化学组成和响应时相。 | 研究中的一些病原菌也含相关线索，不能得到普适的“有益—有害”标尺。其主要多胺并未被当前面板直接覆盖；细胞名称重合不能确立同一机制。 |
| Lin et al., 2023, *Functional imaging and quantification of multineuronal olfactory responses in C. elegans*, Science Advances. [作者提供全文](https://zhenlab.com/wp-content/uploads/2023/09/Lin-et-al-2023_merged.pdf)，[DOI](https://doi.org/10.1126/sciadv.ade1249) | 对 23 种纯气味及多个浓度作群体成像。浓度改变响应幅度，也改变神经元招募。因此，需要比较整体刺激强度与特定组成两种解释。 | 纯气味的浓度效应不能直接定量迁移到菌液；单位化后的配置变化也不自动成为“刺激身份轴”。 |
| Han et al., 2021, *A metabolomics pipeline for the mechanistic interrogation of the gut microbiome*, Nature. [原文](https://www.nature.com/articles/s41586-021-03707-9) | 178 株代谢图谱中，共同培养基下的 158 株可参照培养基讨论产生／消耗模式；由全谱模式提出生理假说，再用培养和遗传实验检验。可借鉴“广泛化学模式→具体状态假说”的证据链。 | 其氮同化结论不能移植给当前四项。未发现本地数据与该文数据集的来源映射，不能当成我们样本的外部注释。 |
| Meisel et al., 2014, *Chemosensation of Bacterial Secondary Metabolites Modulates Neuroendocrine Signaling and Behavior of C. elegans*, Cell. [全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC4194030/)，[DOI](https://doi.org/10.1016/j.cell.2014.09.011) | 活性分离发现具体细菌代谢线索；PCN 有 ASJ 即时钙响应证据，PCN 和 pyochelin 都有 daf-7 转录证据。启发是化学线索可以标记微生物状态，且功能特异性可能细于“大类／通路”。 | 不能把转录结果等同即时钙响应，也不能给 ASJ 或当前 score 固定的危险含义。 |
| Khan et al., 2022, *Context-dependent reversal of odorant preference is driven by inversion of the response in a single sensory neuron type*, PLOS Biology. [全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC9232122/)，[DOI](https://doi.org/10.1371/journal.pbio.3001677) | 持续气味背景可改变 hexanol 引起的 AWC 响应和趋避方向。混合物背景本身可以决定感知效果。 | 不能把各纯分子的文献效应简单相加，也不能给 AWC 固定的“吸引”标签。 |
| Wieder et al., 2021, *Pathway analysis in metabolomics: Recommendations for the use of over-representation analysis*, PLOS Computational Biology. [原文](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1009105) | 在真实数据上系统改变背景集、注释和数据库，富集结果明显变化。支持先核对身份，再使用实际测量覆盖作为背景。 | 对四项跑一次通路富集不能回答 score 的功能意义；数据库中一条通路的名称不等于本实验检测到该通路活动。 |

据这些文献提出的工作假说是：**线虫群体感觉响应可能随细菌培养后上清的一种共同化学组成状态而变化；四项 score 是该状态的统计标记。**其中，“氨基酸及胺类相关组成”是值得优先审阅的候选，尚无资格成为结果名称。

当前 162 项中有 N-Acetylputrescine、Gamma-Aminobutyric acid、4-Acetamidobutanoic acid、5-Aminopentanoic acid、Histamine、Phenylethylamine，以及多种游离氨基酸。未找到 putrescine、cadaverine、spermidine、spermine 的同名测量。N-Acetylputrescine 不能替代 putrescine 或总多胺；这些候选也不自动组成同一通路。

**3. 建议的分析顺序与判断条件**

**第一步：人工确认测量对象和可解释范围。**

先由研究者核对四项身份、标准品／鉴定等级、校准、检出限处理及 QC；有原始峰形和进样顺序时，检查共同漂移、峰积分与基质效应。保留未解决的注释，不凭数据库名字自动升级为已确认分子。本地已有文件明确为同培养条件、独立培养批次的 spent-medium 参考谱；精确培养基、reference 的生物学身份、实际神经刺激 aliquot 的稀释和浓度、OD、pH 尚未确认。

因此，本方案首先解释菌株参考化学谱与神经响应的关系。若没有同次培养、实际刺激液的化学测量，不能直接估计神经元接收的配体剂量。A050、A250、A306、ref12 等已有数值 reference 也不能未经实验记录确认就作为无菌培养基。

人工审阅先看测量与化学信息，再看新产生的化学—神经关联。记录为什么接受或拒绝一个解释，连同反例保留；不以删除不吻合菌株或修改阈值来获得清晰故事。

**第二步：固定 score，获得全部菌株的非成员化学特征。**

冻结四项、权重、现有标准化参数、106 株范围和神经表示。以全部剩余 158 项作为起点，再排除与四项同一测量 family 的重复注释，避免自包含。这里 family 仅是 Mass-column 测量分组，不是生物学家族。

制作一张供人工审阅的完整对齐表／图：106 株按 score 排序，同时列出四项 log₂ 浓度及标准化贡献、非成员谱、菌属和可得的批次信息。保存所有非成员与 score 的连续关联及散点，不先切成高低两组，也不只展示最相关的几项。初始关联可统一用 Spearman ρ，避免不同尺度影响排序；该排序属于探索，不把最前几项的普通 p 值当作预先指定假说的检验。

为比较广泛共丰度与特定组成，预设一个简单参照 B：先在每个非成员 family 内平均 log₂ 浓度，每个 family 减去自身跨菌株中位数，再对全部这些 family 取中位数。B 表示所测面板中典型的相对丰度偏移，不是总浓度、总氮、营养量或实际刺激剂量。它避免让天然高浓度化合物仅因单位尺度主导参照；不再按每项 SD 放大小变幅分子。若用于留出预测，其中心值等参数必须只从训练样本确定。

首先看未经调整的全谱特征，再检查控制 B 后哪些特征仍存在。可统一采用秩残差相关：将 score 和目标分子的秩分别对 B 的秩作线性回归，再计算两组残差的相关。对单个非成员作这一检查时，B 应排除该分子所在 family，以减轻自身包含造成的关系。调整后的结果只回答特定参照下的关联，不作为因果分解，也不要求它必然优于原始关联。同时记录 score 与 B 的重合程度及调整后剩余变异；若近乎共线，应判断为现有数据无法区分两种解释，不能据剩余关联消失否定特定组成解释。

| 候选解释 | 需要看到的全局证据 | 哪些结果会削弱它 |
|---|---|---|
| 广泛共丰度变化，可能伴随有效刺激强度变化 | 多种不同化学类别广泛同向；score 与 B 一致；神经未单位化响应幅度或响应神经元数也随之变化 | 仅少数化学关系明确的非成员呈稳定变化，且在 B 之外仍保留特征。即便如此，也不能完全排除未测强效配体的剂量作用 |
| 特定氨基酸／胺类相关组成 | 多个非成员提供方向一致、有化学依据的模式；与广泛丰度参照可区分；有事先写明的支持和反对证据 | 支持仅来自四项本身、单一相关分子、某一大属或色谱区段；或实际变化不符合所提化学解释 |
| 底物残留或培养后净积累状态，仅在有效培养基参照存在时考虑 | 同配方、同测量条件的培养基对照，支持多个明确底物／产物的差异 | reference 身份无法确认，或只有终点丰度。此时只报告终点组成，不使用“消耗效率”“分泌能力”“代谢通量” |

氨基酸、含氮衍生物、胆碱相关物、有机酸和维生素相关物可作为人工阅读全谱的分组，不直接当作已确立的功能集合。若观察到“某些胺类升高、某些游离氨基酸降低”，应按具体分子命名这个组成对比；只有反应关系及实验参照充分时，才进一步讨论代谢加工。若需概括成一个新指标，成员和正负方向由化学依据先固定，采用透明等权式，不再根据神经拟合优化权重。没有可辩护的定义时，保留分子特征，不强行造第二个 score。

**第三步：把神经投影还原为有时相的响应模式。**

保持同一批 106 株和全部 13 类神经元，审阅实测时程、未单位化 signed coefficient、向量长度和既定规则下的响应神经元数，再与单位化配置对照。响应数受现有 SNR 门限影响，不能当成独立的生理测量；“未响应”与缺测必须区分。按既有刺激加入／移除时刻查看预先固定的时间窗，不搜索最显著的窗。

当前全数据线性方向中，ADF 为正、ASH 为正、AWCON 为负；这些符号来自各自模板的 signed coefficient。先核对模板方向和原始时程，才能解释为加入、移除、兴奋或抑制。特别是，文献中的“AWC 在气味移除时响应”里的 OFF 是刺激时相；本项目 AWCON / AWCOFF 是 AWC 亚型名称，两者不能混淆。

多胺文献提供具体预测：关注 ADF 的加入响应及 AWC 的移除响应是否共同随相关化学特征改变。当前 ADF 与 AWCON 的拟合符号并不直接证明这种模式，需要接受原始时程可能不支持它的结果。ASH 等其他神经元的明显变化也需要解释，不能因其不在候选故事里就省略。

这一步的目标是把 p 的变化描述成“哪些细胞、什么时相、相对配置还是整体强度发生变化”。若数据支持，组成特征和这种感觉模式可以共同构成一个功能假说。没有行为或独立生理表型时，不能进一步把 p 命名为营养价值、趋避效价或致病性。

**第四步：补充有限、直接的稳健性检查。**

- 全部结果同时保留每株等权与每菌属等权的汇总；逐次去掉一个菌属，检查主要化学特征和神经方向是否被单一属决定。这是全局敏感性检查，不转向挑选局部属，也不要求 29 属都单独显著。
- 对四项逐项剔除，使用原有标准化后将剩余成员等权平均，仅检查 score 排序、化学解释与神经方向的依赖性；不挑表现最好的版本替换原 score。原始 log₂ 浓度和 z 值同时看，重点审阅低变幅成员和 QC 边缘成员。
- 复核并复用已有留一菌属验证。现有协议已将化学标准化、聚类、选组和线性拟合放在训练折；不因方案更新就重跑更多模型。它验证的是每折重新选组的统一学习流程，不能当作事后固定四项公式的独立验证，也不验证本次新提出的化学解释。已有结果中 28/29 个留一属折选择同样四项，另一个折选择不同成员。固定神经表示和全局 QC 的限制仍需披露。
- 如随后需要比较“已明确命名的化学组成指标”与原 score 的神经预测能力，只作预先确定的少量比较；所有学习步骤放在训练折。不根据比较结果反复调整化学集合。模型选择应包含在外层验证内，依据是 [Varma & Simon, 2006](https://doi.org/10.1186/1471-2105-7-91)。

非成员证据避免了 score 与自身成员相关的自包含论证，但仍来自同一批菌株和测量，不是独立验证。现在冻结 score，也不能消除过去按神经拟合选组和反复探索带来的选择。既有 106 株上再划一次 holdout 不能恢复一个从未被看过的外部样本集。此方案产生的生物学解释应明确称为探索性假说；不把重叠 CV 折当独立重复计算普通置信区间。

**4. 人工判断如何决定 poster 的最后一句话**

建议人工审阅留下四列记录：候选解释、预期证据、实际支持、反例／未测条件。研究者决定哪些化学关系成立、哪些测量可信、哪个解释能够承受反例；分析程序负责完整展示证据。人工参与提高可审查性，并不能替代对偏差和测量限制的处理。

| 审阅后的证据状况 | 可采用的表达范围 |
|---|---|
| 非成员化学特征明确，且对应可重复描述的神经时相／配置变化 | 某种具体化学组成梯度与某种群体感觉响应模式相关；以该组成状态作为刺激属性假说 |
| 主要支持广泛共丰度，神经幅度／招募也一致变化 | score 可能反映所测面板的共同丰度及有效刺激强度；仍需实际剂量对照来确认 |
| 有可靠培养基参照，多个分子支持残留／净积累模式 | 可将终点化学状态具体化为哪些底物或代谢物的残留／净积累；不越级称通量 |
| 化学支持分散、依赖少数点或原始时程不一致 | 保留经验性的 chemical score，不赋予明确功能名称；把候选机制留在讨论中 |

poster 最小展示可由三个互补部分构成：一个明确命名的非成员化学特征；对应的实测神经响应模式；已有的全菌属留出检验。图注需明确，前两者是当前数据上的解释性证据，后者验证既定 score 学习流程，不是对新功能解释的独立验证。完整 106 株×化学谱和所有神经时程用于支持材料。主图不再重复多个拟合投影，也不靠挑选单个菌属来显示漂亮关系。所有分子／例子的选择规则写入图注，图内文字使用英文。

在获得新证据之前，可使用的工作标题为 **“A chemical composition gradient associated with sensory population responses”**。只有前述审阅支持时，才把 chemical composition 替换成具体的组成或刺激属性；该标题本身不是本轮新分析得出的结论。

若以后要将候选状态升级为因果功能解释，最小后续实验应由这里形成的具体预测决定。例如，在固定上清背景与 pH／渗透压条件下改变候选成分，观察预先指定的神经时相；要谈吸引、食物价值或危害，则另需相应行为或生理测量。这不是当前 poster 分析的自动后续步骤。

**5. 后续实现所需的现有输入**

- [106 株化学 log₂ 数据](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables/fresh_chemical_log2.csv)与[注释／QC](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables/fresh_feature_metadata.csv)。
- [四项成员](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/global_score_20261012/full_members.csv)、[化学标准化参数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/global_score_20261012/full_chemical_parameters.csv)、[神经线性参数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/global_score_20261012/full_neural_parameters.csv)。
- [当前分数与投影表](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/global_score_scatter_20261012/strain_scatter_data.csv)、[已有总体验证](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/global_score_20261012/overall_comparison.csv)。
- [测量来源与边界记录](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/analysis/explorations/population/population_first_20260930/logs/alignment_methods.md)、[原始 LC–MS 表](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/data/metabolism_raw_data.xlsx)。

当前建议优先实施的范围是四项人工测量审阅和全局非成员化学特征检查。随后是否成立一个值得与神经时程对照的具体假说，由这些证据和研究者判断决定；本提案没有预设必须得到正面功能结论。
