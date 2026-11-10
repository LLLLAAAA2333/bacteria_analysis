# 新动物的单菌来源识别

2026-11-06 · 现有数据的探索性验证

现有数据中可以读出单菌培养产物的来源信息。保留时程的模型表现较好，增加测试动物数也能提高识别率；但跨日期迁移明显变差。单靠神经元缺失模式未获得有效识别，完整记录子集也保留了来源信息。这些结果支持当前条件下的来源识别，尚未建立跨培养批次的稳定菌株指纹。

数据范围：106株、49只动物、9个日期、607个动物×刺激记录。动物身份为日期与 worm_key 的组合。100株只有一个记录日期，6株有两个日期；607条记录中210条具备完整13类神经元。这里的“单动物”输入已在动物内平均已有 trial，不能解释为一次刺激测量的识别率。

## 1. 新动物识别：时程信息增加了可读出的来源信息

逐只动物全局留出，共49折；一只动物的所有菌株与所有神经元记录同时进入测试集。每折的106个候选菌株都在训练中。时间模板、缺失填补、尺度和分类器只由训练动物决定。主要指标先在每株内等权平均日期，再对菌株等权平均。全库均匀猜测的 Top-1 为0.94%，Top-5为4.72%。

| 方法 | Top-1 | Top-5 | 限定当天候选后的 Top-1 |
| --- | --- | --- | --- |
| 幅度：观测坐标最近质心 | 23.5% | 49.1% | 44.9% |
| 幅度：收缩 LDA | 23.0% | 54.6% | 46.8% |
| 幅度：逻辑回归 | 22.7% | 53.1% | 46.3% |
| 幅度：RBF SVM | 20.1% | 48.2% | 43.3% |
| 幅度：随机森林 | 18.8% | 46.0% | 44.9% |
| 单位幅度向量：最近质心 | 22.8% | 56.8% | 47.4% |
| 单位幅度向量：收缩 LDA | 24.1% | 55.8% | 47.8% |
| 8个时间段：收缩 LDA | 35.7% | 63.5% | 54.8% |
| 8个时间段：逻辑回归 | 29.8% | 62.9% | 53.2% |
| 仅观测神经元 RMS：最近质心 | 1.5% | 12.6% | 17.8% |
| 仅 ASH/ASJ：收缩 LDA | 6.6% | 24.6% | 26.2% |
| 仅缺失模式：逻辑回归 | 0.6% | 3.8% | 7.0% |
| 仅缺失模式：随机森林 | 1.4% | 6.8% | 7.4% |
| 幅度＋缺失指示：逻辑回归 | 16.0% | 38.3% | 45.0% |
| 仅知道记录日期 | 8.0% | 40.2% | 8.0% |

预设主要模型为13维幅度收缩LDA：Top-1为23.0%，Top-5为54.6%。8个5秒时间段的LDA达到35.7%和63.6%，是本轮比较中的最高Top-1；同一数据上的方法比较仍属探索，不能把最高值当作独立确认的最优性能。只看总体RMS为1.5%，单位向量LDA为24.1%，说明当前读出不能仅归结为总体强弱。单位归一化并未验证浓度不变性。

![01_single_animal_methods](figures/01_single_animal_methods.png)

Global leave-one-animal-out classification of 106 known culture sources (49 animals; 607 animal–source records). The first five classifiers use 13 training-template amplitudes; the last two use eight 5-s bins per neuron. Dates are weighted equally within source and sources equally. Top-5 is a candidate-list hit rate, not exact identification. These exploratory comparisons use the same cohort; the observed best method is not independently selected or confirmed.

## 2. 更多测试动物有帮助，但必须保持训练量和评估菌株不变

另做60次整动物划分，每个日期固定2只训练动物，共18只；其余动物作为测试池。对同一菌株、同一日期的不同测试动物，穷举1–5只的组合并平均响应。候选库始终是106株。全106株只支持公平比较1只与2只测试动物；更高动物数分别在固定80、48、23株子集中比较。

| 固定评估菌株数 | 测试动物数 | 幅度 LDA | 时程 LDA |
| --- | --- | --- | --- |
| 106 | 1 → 2 | 15.7% → 22.0% | 19.2% → 25.8% |
| 80 | 1 → 2 → 3 | 14.1% → 18.4% → 21.0% | 16.5% → 20.8% → 23.4% |
| 48 | 1 → 2 → 3 → 4 | 11.4% → 15.0% → 16.8% → 18.6% | 15.5% → 20.4% → 23.6% → 25.6% |
| 23 | 1 → 2 → 3 → 4 → 5 | 11.4% → 14.9% → 16.6% → 17.7% → 18.8% | 17.7% → 23.1% → 26.6% → 28.6% → 30.1% |

全106株中，幅度LDA从15.7%升至22.0%，时程LDA从19.2%升至25.8%。不能把这里的数值直接接到上一节35.7%后面：上一节每折使用48只训练动物，本节固定18只。图中范围是60次划分的10%–90%分位数，不是置信区间。组合与划分重复使用动物，不构成独立重复实验。

![02_animal_number](figures/02_animal_number.png)

Fixed training budget: two animals per date (18 total), 60 whole-animal splits, and a 106-source candidate library throughout. Each panel keeps its evaluated source–date conditions fixed across test animal counts; panels differ in eligible cohorts and must not be joined. Responses from distinct held-out animals receiving the same source on the same date are averaged. Lines are split means; bands are 10th–90th split percentiles, not confidence intervals. Combinations and splits reuse animals. These models have less training data than Figure 01.

## 3. 混淆集中在哪些菌株，而且依赖响应表示

幅度LDA有41株在本次动物留出中召回率为0，23株达到至少50%；时程LDA相应为21株和37株。每株只有4–14只动物，不能把零召回解释为绝对不可识别，也不能把少数样本上的高召回解释为稳定成功。

| 表示 | 菌株 A | 菌株 B | A 误判为 B | B 误判为 A |
| --- | --- | --- | --- | --- |
| 幅度：收缩 LDA | A065 | A240 | 60.0% | 75.0% |
| 幅度：收缩 LDA | A237 | A305 | 50.0% | 40.0% |
| 幅度：收缩 LDA | A178 | A231 | 50.0% | 25.0% |
| 幅度：收缩 LDA | A148 | A253 | 25.0% | 40.0% |
| 幅度：收缩 LDA | A080 | A285 | 20.0% | 40.0% |
| 8个时间段：收缩 LDA | A264 | A294 | 42.9% | 40.0% |
| 8个时间段：收缩 LDA | A237 | A241 | 25.0% | 50.0% |
| 8个时间段：收缩 LDA | A187 | A200 | 33.3% | 40.0% |
| 8个时间段：收缩 LDA | A079 | A226 | 20.0% | 50.0% |
| 8个时间段：收缩 LDA | A110 | A113 | 20.0% | 40.0% |

例如A065与A240在幅度LDA中分别有60%与75%的测试响应被误认成对方；保留时程后降至20%与25%。因此，“容易混淆的菌株”不是一个与表示无关的固定名单。下面图按双向错误率均值分别选出各表示最强的12对；完整106株逐株结果和全部混淆矩阵同时保留。

![03_confusion_pairs](figures/03_confusion_pairs.png)

The 12 source pairs with the largest mean of the two directed confusion rates, selected separately for each LDA representation from global animal holdouts. A and B follow the displayed left/right source IDs. Rates weight dates equally within source; exact score ties are fractional. Each source has only 4–14 animal records, so large rates can be driven by few errors. This selected view does not define stable biological equivalence groups; full matrices and per-source coverage are supplied.

## 4. 日期迁移是目前最明显的限制，训练量匹配后仍然存在

仅知道记录日期，在当天11–13个候选中均匀猜测，就能在106株任务上得到8.04%的平均命中。限制到当天候选后，幅度LDA为46.8%、时程LDA为54.8%，高于对应8.04%的猜测率。这说明同一天内仍有来源信息；这种条件排序改变了任务，不能称为已消除批次影响，也不能将8.04%直接从全库准确率中扣除。

真正跨日期只能用6株Bacteroides，共69条动物×刺激记录。在相同六候选任务中，幅度LDA由留出动物的59.1%降至留出日期的26.2%；时程LDA由60.1%降至22.0%。这个比较也减少了训练样本，因此追加了训练量匹配的敏感性检查。

匹配对照为每个候选菌株固定3条分类器训练记录，并在两种参考条件下测试完全相同的留出动物。对当天出现的来源，训练参考分别来自当天的3只校准动物或另一日期；其余候选参考一致。两侧使用相同的、排除整个测试日期学习的时间模板。60次参考抽取得到：

| 表示 | 同日期参考 | 另一日期参考 |
| --- | --- | --- |
| 幅度最近质心 | 57.1% | 25.7% |
| 幅度 LDA | 54.6% | 26.4% |
| 时程 LDA | 60.9% | 24.3% |

相同训练量下的下降仍然很大，不能仅用“跨日期时训练数据更少”解释。但日期同时关联培养产物状态、动物状态、刺激安排和技术条件，现有记录不能区分它们各自的贡献。六株全部来自同一菌属，也不能代表全部106株；记录日期不等于已经确认的独立培养批次。

![08_date_matched](figures/08_date_matched.png)

Post hoc matched-count sensitivity check: exactly three classifier-training records per candidate source, identical test animals, and a six-source library in both conditions. For sources present on the test date, references come from three calibration animals on that date or three animals from the other recorded date; the remaining candidates have identical references. Temporal templates are learned without the entire test date and held fixed between conditions. Bars are means over 60 reference selections; whiskers are 10th–90th split percentiles, not confidence intervals. Dotted line: 1/6 chance. All six sources are Bacteroides. The comparison controls classifier training count, but cannot distinguish technical date effects from other date-associated changes.

## 5. 缺失模式没有成为有效的来源标签，但缺失仍会影响测量

只用13个神经元的有／无记录指示，逻辑回归为0.65%、随机森林为1.35%，接近全库0.94%的均匀猜测水平。显式加入缺失指示后，幅度逻辑回归从22.7%降至16.0%，本轮没有获益。ASH与ASJ在全部607条记录中都存在，仅用这两个神经元的LDA为6.6%；它同时减少了信息维度，不能单独估计缺失的因果影响。

![04_date_and_missingness](figures/04_date_and_missingness.png)

The same global animal-holdout predictions ranked among all 106 sources (left), or restricted to 11–13 sources observed in the known test date in training (right). Dotted lines are the relevant uniform guessing rates. Date-only prediction knows the recording date, not the response. Missingness uses only 13 observed/not-observed indicators. The ASH/ASJ control has no missing channels but only two neurons, so it cannot isolate a causal missing-data effect. Conditioning on date changes the classification task; it is not batch correction.

另在至少有3条完整13神经元记录的51株中，只用完整记录训练和测试，共159条记录。幅度LDA为25.8%，时程LDA为32.7%，无需用缺失填补构造这些输入，也仍然存在来源信息。该子集经过覆盖率筛选、候选数也变少，不能将其与全106株的差异归因于“消除缺失”本身。

![07_complete_case](figures/07_complete_case.png)

Selected sources with at least three complete 13-neuron animal records (51 sources; 159 records). Classifiers train and test only on these complete records under global animal holdout; temporal templates use only outer-training animals. No feature imputation is needed for this cohort. Dotted line: 1/51 chance. This selected, smaller library is not directly comparable to the full 106-source task. Temporal models are post hoc sensitivity checks.

日期本身也可被预测：九日期分类中，幅度逻辑回归为29.2%，缺失模式为14.4%，均匀猜测为11.1%。由于日期与菌株面板耦合，这不能证明29.2%全部是技术批次信号。

## 6. 结果边界与核验

本轮验证的是已知候选库、现有培养与测量条件下的新动物识别。没有进行混合解码、浓度迁移、未知来源拒识或人体样本验证。模型超参数固定，未按外层测试结果调参；时间段模型的跨日期／完整记录检查，以及训练量匹配日期检查，是看到初步结果后追加的探索性检查，另有记录。当前数据和分析方向此前已被探索，因此即使训练／测试实现分离，也不是全新确认队列。

核验通过：165个主分析划分、600个日期匹配划分均检查了动物隔离；87,360个测试组合检查了同来源、同日期和不同动物；保存的预测与汇总指标独立重算；训练模板用独立特征分解重建，最近质心分数用直接距离重建，最大差异均小于3×10⁻¹⁴。输入哈希保持一致，未执行原Notebook或修改原始数据。6项科学约束测试通过。

## 完整结果与复现

- [完整幅度混淆矩阵](figures/full_confusion_amplitude_lda.png)
- [完整时程混淆矩阵](figures/full_confusion_timebins_lda.png)
- [原始六菌跨日期比较](figures/05_date_transfer.png)
- [日期预测图](figures/06_date_prediction.png)
- [逐株召回率和全部并列主要混淆](strain_summary.csv)
- [全部模型指标](metrics_single.csv)
- [动物数曲线及划分范围](animal_number_summary.csv)
- [日期匹配结果](date_matched_summary.csv)
- [逐日期指标](metrics_by_date.csv)
- [分析方案](PROTOCOL.md)
- [时程追加检查](TIME_FEATURE_CHECK.md)
- [日期匹配追加检查](DATE_MATCHED_CHECK.md)
- [主分析核验](verification.json)
- [追加检查核验](sensitivity_verification.json)

复用函数位于 `poster/src/poster_analysis/strain_identification.py`，可由现有Notebook调用：

```python
from pathlib import Path
import sys
repo_root = Path('/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis')
sys.path.insert(0, str(repo_root / 'poster/src'))
from poster_analysis.strain_identification import load_inputs, animal_splits, fit_templates, make_features
raw, metadata, input_hashes = load_inputs(repo_root)
animal, train, test = next(animal_splits(metadata))
templates, audit = fit_templates(raw, metadata, train)
training_features = make_features(raw[train], templates)
test_features = make_features(raw[test], templates)
```

完整重算：依次运行本目录的 `run_analysis.py`、`run_time_checks.py`、`run_date_matched.py`；然后运行 `verify_results.py`、`verify_sensitivity.py`、`render_results.py`、`build_report.py`。使用仓库 `.pixi/envs/default/bin/python`。运行会重写本目录对应派生输出。
