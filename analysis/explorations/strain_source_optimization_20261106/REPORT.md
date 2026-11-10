# 单菌来源识别：方法与特征优化

2026-11-06 · 同一数据上的探索性改进

嵌套选型把106来源任务的新动物Top-1从35.7%提高到42.4%，增加6.7个百分点；Top-5从63.5%提高到69.2%。提升出现在9个日期中的8个，但跨日期识别没有改善。当前增益支持现有日期条件下的新动物读出，尚不支持稳定的跨日期来源指纹。

范围：106 个已知来源、49 只动物、9 个记录日期、607 条动物×来源响应。每条响应已平均动物内的重复刺激；这里评估的是新动物的来源识别，不是一次刺激的识别率。所有结果使用此前保存的响应，不修改原始数据。

## 1. 用训练动物选方法，再测试完整留出的动物

外层共49折，每次整只动物的全部来源和神经元记录都留出。其余动物在每个日期内分成3组做内层验证，只用内层结果选择时间特征、分类器和参数；最后在全部外层训练动物上重拟合。所有折的候选库都是106个来源。主指标先对同一来源的日期等权平均，再对来源等权平均；均匀猜测的Top-1为0.94%。

| 比较 | Top-1 | Top-5 | 限当天候选 Top-1 |
| --- | --- | --- | --- |
| 原基线：5 s 时间分段＋自动收缩 LDA | 35.7% | 63.5% | 54.8% |
| 主方法：全部63个候选内选 | 42.4% | 69.2% | 58.1% |
| 诊断：只在时间分段中内选 | 43.1% | 68.8% | 58.1% |
| 诊断：只在学习时间基中内选 | 38.4% | 68.9% | 57.7% |
| 诊断：只在均值填补模型中内选 | 38.9% | 68.4% | 55.1% |
| 诊断：只在观测坐标模型中内选 | 42.4% | 69.2% | 58.1% |

主结果为42.4%，没有采用诊断子网格中较高的43.1%替代它。限定当天候选后的Top-1也从54.8%升到58.1%，提示当天来源之间的区分有所改善；但这并不消除日期和来源面板的耦合。

四个受限候选集是提前指定的诊断，主结果始终是“全部63个候选内选”。Top-5表示真来源进入前五候选，不是精确识别。限定当天候选改变了问题，不能把它解释为已去除日期影响。由于本队列此前已经探索过，这仍然是探索性方法改进，嵌套验证不能替代独立新实验。

![01_nested_comparison](figures/01_nested_comparison.png)

Global leave-one-animal-out evaluation: 607 records, 49 animals and 106 candidate sources. The primary procedure selects among 63 candidates using threefold animal-grouped validation entirely inside each training fold. The four restricted selectors were predefined diagnostics. Sources are equally weighted, with dates equal within source. Uniform Top-1 chance is 0.94%; Top-5 is a candidate-list hit rate. This cohort has been explored before and is not an independent confirmation set.

## 2. 哪些时间信息和缺失处理值得保留

候选特征包括每神经元4、8、20个时间段，以及仅由训练数据学习的2、3、5个时间基；另检验5 s时间段除以单条响应整体RMS。时间基来自训练来源×日期的动物均值，来源等权、日期在来源内等权，不用测试标签作门控。归一化只检验整体强弱的影响，并未验证浓度不变性。

分类器比较自动／0.5／0.9收缩的LDA，以及三档正则化的岭分类器。对LDA还增加观测坐标评分：测试时只取真正测到的神经元所对应的类均值和共享协方差，比较所有来源。训练阶段依然使用训练均值填补，所以它没有消除训练缺失造成的协方差偏差。所有标准化和填补参数都在对应训练折内拟合。

49个外层折全部选中了观测坐标LDA，其中39折选择“5 s时间段／整体RMS＋自动收缩”，7折选择未做RMS归一化的5 s时间段，2折选择归一化5 s时间段＋0.5收缩，1折选择3个学习时间基。固定自动收缩LDA时，5 s时间段做RMS归一化后为39.8%，原始5 s为35.7%；2 s分段为33.9%，没有因时间维度更细而自动变好。3个时间基仅39维，固定LDA达到35.6%，接近104维的原基线，但本轮没有超过主选型程序。受限的均值填补选型为38.9%，观测坐标选型为42.4%；这是两个完整选型程序的比较，不能把全部差值归为单一处理步骤的因果作用。

| 内层选中的组合 | 特征维数 | 49个外层折中的次数 |
| --- | --- | --- |
| bins5_unit__observed_auto | 104 | 39 |
| bins5__observed_auto | 104 | 7 |
| bins5_unit__observed_0.5 | 104 | 2 |
| basis3__observed_auto | 39 | 1 |

![02_fixed_features](figures/02_fixed_features.png)

All seven representations use the same fixed auto-shrinkage LDA and the same 49 outer animal holdouts. Time bases are refitted using training animals only. These are descriptive feature comparisons, not an independently selected best-model estimate. Unit normalization removes overall observed response RMS; it does not establish concentration invariance.

固定特征图统一使用自动收缩LDA，用于理解时间表示的影响；不能再挑图中最高点作为未经选择偏差影响的最佳模型性能。主方法的外层成绩评价的是完整的选型程序，而不是一个在所有动物上永远固定不变的参数组合。

## 3. 提升是否均匀，哪些来源仍会混淆

106个来源中，46个召回率提高、17个降低、43个不变；零召回来源由21个减少到10个。49只动物中24只平均命中提高、11只降低、14只不变。9个日期中只有20260520下降2.6个百分点，其余提高3.1–11.5个百分点。改善并不均匀：A241由25%升到75%，A290由0%升到50%；A296则由85.7%降到42.9%。这些分别只有4、6、7只动物，仍需谨慎解释。当前最强双向混淆包括A236／A238（两方向均50%）和A237／A241（75%／25%）。

| 日期 | 原基线 | 嵌套选型 | 差值 |
| --- | --- | --- | --- |
| 20260311 | 28.8% | 32.7% | +3.8 pp |
| 20260313 | 63.5% | 67.3% | +3.8 pp |
| 20260331 | 30.8% | 40.0% | +9.2 pp |
| 20260410 | 23.1% | 34.6% | +11.5 pp |
| 20260414 | 40.0% | 43.1% | +3.1 pp |
| 20260429 | 37.4% | 46.2% | +8.8 pp |
| 20260520 | 39.0% | 36.4% | -2.6 pp |
| 20260601 | 30.6% | 40.3% | +9.7 pp |
| 20260609 | 27.3% | 36.4% | +9.1 pp |

![03_paired_dates](figures/03_paired_dates.png)

Source-equal recall within each recording date, from the identical outer animal holdouts. All 106 sources remain candidates. Dates contain different source panels and reuse some sources; these nine points are descriptive strata, not independent estimates of a common batch effect. No confidence interval is inferred from overlapping training folds.

日期之间的来源面板不同，不能把每个日期的差异都归因为技术批次。每个来源只有4–14只动物，本轮零召回或高召回都不能直接解释为普遍不可识别或稳定成功。逐株表保留所有并列的最大错误去向。

![06_remaining_confusions](figures/06_remaining_confusions.png)

The 12 source pairs with the largest mean of the two directed error rates under the primary nested procedure; ties in pair selection are ordered by source IDs. A/B follow the displayed left/right IDs. Each source has 4–14 animal records. This selected view does not establish biological equivalence; full 106-source confusion matrices and all tied leading errors are supplied.

## 4. 跨日期和神经元缺失下是否仍然有效

六来源任务中，嵌套选型的整动物留出为57.8%，低于原基线60.1%；整日期留出为17.2%，也低于原基线22.0%，接近六候选均匀猜测的16.7%。所以本轮优化并没有解决跨日期迁移，不能因为106来源总分上升就把方法用于另一日期的稳定识别。

| 留出方式 | 原基线 Top-1 | 嵌套选型 Top-1 |
| --- | --- | --- |
| 整只动物 | 60.1% | 57.8% |
| 整记录日期 | 22.0% | 17.2% |

这项检查只有6个跨日期重复来源、69条响应、5个日期，全部来源为Bacteroides。每个外层动物／日期折都重新内选，内层仍按动物分组；只有两个日期／来源的设计不足以在内层稳定调出真正跨日期最优模型。留出日期同时减少训练量。上一轮已另做相同训练量的日期对照，本轮没有把这两个问题混为一谈。

![04_date_transfer](figures/04_date_transfer.png)

The six cross-date sources only: 69 records, six candidates and five recording dates. All six sources are Bacteroides. Each outer animal/date fold independently repeats training-only candidate selection; inner validation remains animal-grouped, not date-grouped. Date holdout also reduces training counts. This is a separate six-source task, not a transfer estimate for the full 106-source library.

增益同时出现在原本完整和不完整的测试记录中：完整记录为44.1%→50.5%，不完整记录为30.0%→38.0%。控制删除2个神经元时为36.9%→40.5%，删除4个时为28.6%→33.5%。在相同缺失输入下新方法的绝对命中率仍较高，但两方法都会随缺失增加而明显退化；新方法从完整到删除4个神经元的降幅并未更小，因此不能说它对缺失已不敏感。完整记录的Top-5也没有提高（70.7%→70.2%），不能把Top-1增益泛化到所有指标。

| 原始测试记录 | 记录数 | 涉及来源数 | 原基线 Top-1 | 嵌套选型 Top-1 |
| --- | --- | --- | --- | --- |
| 13神经元完整 | 210 | 93 | 44.1% | 50.5% |
| 神经元不完整 | 397 | 106 | 30.0% | 38.0% |

上述自然缺失分组的来源构成不同，不能把两组差值解释为缺失的因果效应。控制删除检查则固定同一批210条完整测试记录，随机删去2或4个神经元，每条记录各20次，两方法使用相同删除模式，且不重拟合或重新选参数。随机删除仍不能代表真实缺失的全部机制。

| 随机删除神经元数 | 原基线 Top-1 | 嵌套选型 Top-1 |
| --- | --- | --- |
| 0 | 44.1% | 50.5% |
| 2 | 36.9% | 40.5% |
| 4 | 28.6% | 33.5% |

![05_controlled_missingness](figures/05_controlled_missingness.png)

The same 210 originally complete outer-test records from 93 evaluated sources, with all 106 sources remaining candidates, and 0, 2 or 4 of 13 neurons removed. For each record and nonzero removal count, 20 random masks are shared by both methods; models and selections are not refitted. Dates are equal within source and sources equal within this complete-record cohort. Random deletion is independent of source and does not reproduce all mechanisms of natural missingness. Repeated masks are not independent animals.

## 5. 当前可采用的结论与核验

当前优先保留5 s时间信息、单条响应整体RMS归一化和观测坐标LDA，作为现有日期条件下的简洁候选方案；用训练动物内选参数的完整程序给出性能估计。42.4%属于每折重新内选的程序，不是39折最常出现的固定组合在独立数据上的已验证性能。学习时间基可在需要压缩维度时保留为备选；这批数据不支持继续单纯增加时间维数即可解决识别问题。跨日期性能没有改善，应保留这一限制，不能把本轮方法称为可迁移的菌株指纹。

本轮聚焦单动物识别，没有把旧的固定训练量、多动物平均曲线与新的单动物留出分数直接相接。也没有验证未知来源拒识、混合物、浓度迁移或跨培养批次的稳定性。分类分数没有做概率校准。共享训练动物的交叉验证折和重复随机删除不能视作独立重复实验，因此不提供据此计算的显著性或置信区间。

核验通过：84个外层折、336个内外层划分、5,292个内层候选结果和420个选择记录。旧5 s基线在106来源任务和6来源动物／日期任务中均逐条重现；已独立重算选型、预测排名和汇总指标。时间基以独立协方差特征分解核验，控制删除的零删除结果与原始外层预测一致。输入和分析代码哈希核验通过，另有5项科学约束测试。

## 文件

- [逐株对比 CSV](strain_summary.csv)
- [完整报告文字](REPORT.md)
- [冻结方案](PROTOCOL.md)
- [全部选型记录](selected_candidates.csv)
- [内层63候选分数](inner_candidate_metrics.csv)
- [内外层划分审计](split_audit.csv)
- [外层预测](predictions.parquet)
- [新方法完整混淆矩阵](confusion_nested_all.csv)
- [核验记录](verification.json)
- [运行代码](run_optimization.py)
- [Notebook可调用函数](../../../poster/src/poster_analysis/strain_identification_optimization.py)
- [上一轮完整分析](../strain_source_decoding_20261106/report.html)