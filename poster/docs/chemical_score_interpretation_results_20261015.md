# 固定 chemical score 的解释分析：结果与数据限制

2026-10-15。依据研究者授权执行四步方案中的可计算部分。**出现了可描述的非成员组成差异与神经响应配置，但尚不足以给 score 赋予“多胺”“营养”或确定的刺激功能名称。**研究者已确认无法取得进一步的鉴定、校准、峰形或进样记录，不再安排人工核实。以下按现有报告注释开展探索性解释，这些资料缺失作为数据限制保留。

全部 106 株、29 属保留。现有四项及其全数据均值、样本 SD、等权公式固定；不重新选组、不优化新指标、不重拟合神经模板、不重跑预测模型。新增结果未替换 poster 主图或原始分析。

## 1. 测量数值已核对，额外鉴定和校准资料无法取得

直接读取原始浓度工作簿的 `all` sheet，与缓存的 106×162 log₂ 浓度逐项核对；重新计算 39 个 QC 的 RSD，与保存元数据一致。浓度沿用报告标注 ng/mL；数值重建不等于确认其绝对定量或分子身份。

| 成员 | 全部菌株范围（ng/mL） | 95%/5%分位比 | 菌株间 CV | QC RSD |
|---|---:|---:|---:|---:|
| Arginine | 85.79–47,602.05 | 117.24 | 47.48% | 7.20% |
| Nicotinuric acid | 500.59–806.34 | 1.30 | 8.62% | 8.17% |
| Trimethyllysine | 10,961.44–82,092.21 | 5.22 | 39.35% | 11.73% |
| O-Phosphoethanolamine | 341.66–22,109.48 | 9.75 | 87.78% | 28.38% |

Nicotinuric acid 的样本 log₂ SD 为 0.1240，QC log₂ SD 为 0.1140。这里比较的是同尺度量，但 QC 浓度、基质与误差结构不一定等同各菌株样本；**不能直接作方差相减、可靠性校正或断言其变化全是噪声**。它仍按原定义占四分之一，其可靠性限制通过已有成员剔除检查和图注披露。O-Phosphoethanolamine 的 QC RSD 接近原 30% 截止，同样保留为测量限制。

四项均为 Amide、RT 9.11–9.60（字段未注明单位）。QC 中 Arginine 与 Nicotinuric acid 的 Spearman ρ=0.621，而 Arginine 与 O-Phosphoethanolamine 为 −0.551，未呈现四项统一同向的简单 QC 模式；这不能排除其他技术因素。QC 编号图中，O-Phosphoethanolamine 随编号整体升高，Arginine 整体下降，但缺少进样记录，无法判断这些变化是否对应时间漂移。QC 编号不能未经记录确认就当作进样顺序，当前不据此诊断时间漂移。

可用工作簿有名称、数据库 ID、Mass、RT 和浓度，未提供足以确认标准品/鉴定等级、校准与 LOD/LOQ、原始峰及进样顺序的记录。现有输入也未确认化学批次、实际神经刺激 aliquot 的剂量、pH/OD 或有效无菌培养基参照；现有 `dates` 是神经采集日期，不冒充化学批次。研究者确认上述额外测量资料无法取得，因此关闭人工测量核实待办，按现有报告注释继续解释。原始执行表中的 pending 保留为执行当时的记录；当前处置见 measurement_review_disposition.json。关闭待办不等于补充完成分子身份或绝对定量验证。

## 2. 非成员化学谱：广泛共丰度与具体组成差异并存

162 项去掉四项后有 158 项；再排除与 Trimethyllysine 共用 `189 / 84 | Amide` family 的 **N-Alpha-acetyllysine**，最终为 **157 项、145 个测量 family**。该 family 分组并非确认的独立分子或生物学家族。

B 按方案计算：family 内 log₂ 浓度均值 → 减各 family 跨菌株中位数 → 跨 family 中位数，不除以 SD。全体非成员与 score 的相关中，113/157 为正；score–B 的 ρ 为 **0.593（每株等权）/0.550（每属等权）**。这支持广泛共丰度成分，但调整 B 后仍保留 64.8%/69.8% 的 score 秩变异，并非近乎共线。

以下展示按原始每株相关选出的三个最强正向与三个最强负向非成员，仅用作**事后描述性例子**；完整 157 项、两种权重、调整前后结果全部保存。每个目标的调整 B 都排除其整个 family。

| feature | Raw: strain | Adjusted: strain | Raw: genus | Adjusted: genus |
| --- | --- | --- | --- | --- |
| Glucaric acid | 0.721 | 0.527 | 0.669 | 0.475 |
| Glycerol 3-phosphate | 0.610 | 0.433 | 0.490 | 0.319 |
| Pantothenic acid(VB5) | 0.608 | 0.351 | 0.633 | 0.446 |
| 2-Hydroxycaproic acid | -0.463 | -0.412 | -0.306 | -0.341 |
| p-Hydroxymandelic acid | -0.463 | -0.415 | -0.354 | -0.350 |
| Phenyllactic acid | -0.457 | -0.419 | -0.348 | -0.350 |

正向例子跨越不同化学类别，不能凭相关把它们归为同一条代谢通路。负向三个例子均可按分子名称描述为羟基酸相关组成，但也不能外推为“全部羟基酸下降”：3-Hydroxybutyric acid 的原始相关为正（ρ=0.476），2-Hydroxybutyric acid 接近零（ρ=−0.072）。

这些例子存在技术共变的审阅理由：Glucaric acid、Glycerol 3-phosphate 的 Amide RT 分别为 9.00、9.07，靠近 score 四项；三个负向例子的 C18 RT 则为 4.21–4.24。Pantothenic acid 的 RT 为 Amide 4.05，另有 Lumichrome（C18 5.52，ρ=0.532，调整后 0.327）等跨区段关联，因此不能把全部结果归结为单一区段；同样不能据此排除共洗脱、积分或基质影响。

执行前列出的 N-Acetylputrescine、Gamma-Aminobutyric acid、4-Acetamidobutanoic acid、5-Aminopentanoic acid、Histamine、Phenylethylamine **未形成一致的特定胺类模式**。例如 N-Acetylputrescine 调整后 ρ 仅 0.070/0.048；Gamma-Aminobutyric acid 原始 ρ 从每株 0.084 变为每属 −0.405；5-Aminopentanoic acid 从 0.198 变为 −0.105。没有据这些结果创建第二个 score，也不能把测到的衍生物当作未测多胺的替代定量。

## 3. 神经响应：能看到配置和特定时相，未见一致的整体增强

从已审阅 animal-mean ΔF/F₀ 独立重建 112 个 strain×date 条件的 13×40 点均值，与当前模板输入逐点吻合。日期内动物等权，再对同一菌株的可用日期等权。49 个真实动物参与这些记录，多株可能共享动物；106 株不等同独立动物重复。本次不计算忽略这种依赖的普通 p 值或置信区间。

保存了 −5 至 39 s 的完整实测均值、未单位化系数、单位化系数和既有门限招募状态。所有菌株最终均有 13 个可用坐标；单个日期的缺测仍保留在来源与覆盖记录中。每株有 3–12 类神经元至少一个日期通过既有 SNR≥0.5、n≥2 门限。

score 与整体量的秩相关如下（每株/每属等权）：

- 筛选后系数向量长度：0.021 / −0.141。
- 筛选前系数向量长度：0.009 / −0.142。
- 实测群体时程 RMS，0–40 s：−0.018 / −0.200。
- 门限定义的响应神经元数：0.079 / 0.048。

因此，没有看到 score 越高、整体幅度或招募就一致增大的单调模式。**近零的秩相关不排除非线性强度效应、少数强响应菌株或未测强效配体的剂量差异**；完整散点保留这些情况。

所有窗口在查看结果前固定为 0–5、5–10、10–15、15–20、20–25 s，刺激为 [0,10) s。加入变化为 [0,5) 减 [−5,0)，移除变化为 [10,15) 减 [5,10)。以下为部分可读模式，完整 13 神经元全部保留：

| feature | genus_equal | strain_equal |
| --- | --- | --- |
| window_05_10__ADF | 0.379 | 0.331 |
| window_05_10__ASH | 0.256 | 0.417 |
| window_10_15__ASJ | -0.405 | -0.317 |
| window_10_15__ASI | -0.215 | -0.360 |
| removal__AWA | -0.476 | -0.323 |
| removal__AWCON | -0.128 | 0.099 |

高 score 对应 ADF/ASH 在刺激后半段更高的实测平均 ΔF/F₀，同时 ASI/ASJ 的移除后水平较低；AWA 的移除前后差值更负。这些都是连续关联，不能保证每株都具有同一反应方向。正相关也不直接等同“被激活”，负相关不直接等同“受到抑制”，应结合各株基线及原始曲线。

尤其不能把 AWCON 拟合系数为负解释为“AWC 移除响应增强”：AWCON 模板在 5–10 与 10–15 s 的均值分别为 1.806、1.809，几乎相同；实测移除差值的相关为 **0.099/−0.128**，随权重改变符号。AWCOFF 的对应相关也弱（−0.069/−0.008）。方案提出的 ADF 加入与 AWC 移除组合未获得完整支持。

## 4. 属与成员影响：整体方向稳定不等于每个时相稳定

29 次逐属剔除使用冻结的原 score 与 B 中心，重新计算描述性关联及单位化神经 OLS 方向；四次成员剔除仅平均剩余三个原 z 值。没有按效果选新版本。

- 逐属剔除后的神经方向与同权重完整方向的余弦相似度：每株 0.946–1.000、每属 0.969–1.000。最小每株值出现在剔除 Limosilactobacillus 时。
- 每株与每属完整方向之间的余弦为 0.940；方向有共同结构，仍存在菌属权重影响。
- 逐成员剔除后的方向余弦：每株 0.997–0.998、每属 0.992–0.998。剔除 Nicotinuric acid 对排序影响最大，与原 score 的秩相关为 0.900/0.884；这不意味着其测量可靠性可以忽略。
- 上述六个事后化学例子的原始与调整关联，在 29 次逐属剔除、四次逐成员剔除及两种权重下均保持原方向；完整变化范围在 influence_summary 表中。方向保留不构成独立验证，也不消除多个属共同构成关联的可能。
- **ADF 最初加入窗口有明确属依赖**：去掉 Bacteroides 后，每株等权 ρ 从 0.252 降至 −0.022；但预先固定的刺激后半段 5–10 s 关联在逐属剔除时仍为正（每株 0.168–0.379，每属 0.317–0.423）。没有用后者替换前者，而是同时披露。
- ASH 的最初加入关联从每株 0.362 降至每属 0.058；5–10 s 关联仍为 0.417/0.256。ASH 的时相也不能只用一个总系数概括。

## 5. 复用已有预测验证

重新核对保存的训练/测试名单及逐株预测汇总，未训练新模型。留一菌属预测的平方误差改善仍为 **5.06%（每株）/5.03%（每属）**；在可比较的 90 株中，菌属身份之上加入 score 仍未改善预测。28/29 留一属折选择相同四项，例外是留出 Limosilactobacillus。

这些结果验证的是此前每折重新选组的学习流程；不独立验证事后固定公式，也不验证本次组成与神经时相解释。完整神经表示、全局 QC 和过去按神经选组的历史仍构成限制。未增加 holdout、bootstrap 或模型搜索。

## 6. 对 poster 表达的建议范围

目前可以条件性地写成：

> 在全部 106 株中，固定 chemical score 伴随一组非成员化学组成差异，并与包括 ADF、ASH、ASI、ASJ 在内的感觉群体响应配置及部分预定时相相关。尚未建立特定多胺机制、统一刺激强度或行为效价解释。

进一步具体化时，可逐一写出 Glucaric acid / Glycerol 3-phosphate 等升高与某些命名羟基酸降低的组成对比；这些例子必须标明事后选择，以及依赖报告注释、缺少进一步测量验证的限制。当前不宜把它们压缩成已验证的生理功能标签，也不应把 ADF 的晚期响应概括为稳健的最初加入响应。底物消耗、分泌或通量解释因有效培养基参照未确认而保留。

研究者审阅表按“候选解释、预期证据、实际支持、反例/未测条件”保存，判断列未代填。此处是本次探索的证据汇总，功能解释仍供讨论；人工测量核实已按研究者要求关闭，缺失资料不会作为继续作图的前置条件。

## 结果入口与复现

- [完整交互审阅页](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_score_interpretation_20261015/review.html)：157 项全部原始/调整散点、106 株×13 神经元实测曲线、完整关联表和支持图。
- [结果目录](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_score_interpretation_20261015/)：按 score 排序的四项浓度/z/贡献、全部非成员谱、属和采集日期；完整影响检查；执行参数与哈希。
- [现有 Notebook 的新增独立段落](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/notebooks/03_global_chemical_neural.ipynb)：只运行新增十个单元即可审阅，无需执行旧分析。
- [计算函数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/src/poster_analysis/score_interpretation.py)与[审阅页/绘图函数](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/src/poster_analysis/score_interpretation_display.py)。`run_analysis(root, new_output_directory)` 可重现计算，拒绝覆盖已有 tables。
- [人工判断记录](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_score_interpretation_20261015/tables/interpretation_review.csv)、[成员测量审阅](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/chemical_score_interpretation_20261015/tables/member_measurement_audit.csv)。

计算定义：每株结果为 Spearman；每属结果使用逆属内株数权重、加权经验分布中位秩及加权相关/残差回归。所有统计均为描述量。显式保存常数指标的相关为 NaN，不把不可定义相关记作零。完整 source hash 与输出 hash 见 manifest.json。

验证：21 项新增及相关检查通过；现有 Notebook 仅新增 10 个单元执行成功，原 32 个单元内容完全保留。交互页核对 157 个化合物选项、106 个菌株选项、每项 212 个原始/调整散点及 13 个神经曲线面板，未出现无效曲线路径。所有输入文件哈希保持不变。

补充（2026-10-16）：此前的六分子组成描述仅指全体 106 株；在 Figure 4 两个属内子样本中并不完整保留。见[子样本核对](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/chemical_score_subsample_interpretation_20261016.md)，其中区分固定全局 score 的属内切片与图中各自的属内 score。

随机子抽样补充（2026-10-16）：研究者澄清关注随机抽取部分菌株。固定全局 score 后，随机抽取 27 株时六方向同时保留率为 99.54%，调整 B 后为 94.96%；53 或 80 株时各 5,000 次抽样均保留。见[随机子样本分析](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/chemical_score_random_subsamples_20261016.md)。此结果与单个属内关系改变并不矛盾。
