# 固定 PLS 坐标的子集检查

2026-10-27。本次只读取 Figure 4 已保存的 106 株菌坐标及来源元数据，生成请求的散点图。没有重新拟合 PLS、回归、标准化参数或神经模板，没有执行 Notebook，也没有改动正式 poster 图。

## 固定权重应用到子集会发生什么

这里的“两组权重”是一个 PLS 成分的两条方向：149 个化学 family 权重 `w` 和 13 个神经元权重 `v`。神经端先将每株 amplitude 向量除以其自身 L2 范数，再减去保存的全队列均值。化学端使用保存的 log₂ 浓度均值、标准差和 family 中心。

同时固定权重、均值、标准差、family 定义及神经单位化规则后，子集投影就是从全图中选出对应的点，点的位置不变。仅固定权重、却在子集内重新标准化，会改变坐标定义，不能直接比较。

全部样本参与过方向学习，因此这些图及其相关系数属于样本内描述。冻结参数不会使原训练样本变成独立验证样本。PLS 的监督降维性质见 [scikit-learn cross decomposition](https://scikit-learn.org/stable/modules/cross_decomposition.html)。

## 本次子集规则与输出

规则使用编号和已记录元数据，不按相关强弱、残差或散点外观挑选子集。

| 展示 | 文件 | 规则 |
| --- | --- | --- |
| 全部点按菌属着色 | `all_by_genus.png/pdf/svg` | 29 个菌属全部保留；图例列出株数 |
| 全部点按 Axxx 着色 | `all_by_id.png/pdf/svg` | cividis 映射编号数字；只表示标识符，不表示生物量或生物学距离 |
| 编号段子集 | `id_block_panels.png/pdf/svg` | 全部非空的 100 编号段，株数为 42、21、41、2；编号段不是生物学分组 |
| 各菌属散点图 | `genus_panels.png/pdf/svg` | 29 属全部展示，按株数降序，平局按名称；包括单株属 |
| 日期来源子集 | `date_membership_panels.png/pdf/svg` | 全部 9 个记录日期；属于来源检查，不是日期特异响应图 |
| 交互检查 | `scatter_explorer.html` | 离线 HTML；筛选子集、切换着色、悬停读标签、搜索 Axxx、选择显示文字 |

各分面均沿用原坐标范围和原全队列校准虚线，灰点表示全队列背景。各图中的菌属颜色一致。29 类颜色在静态图上难以逐一辨认，可通过交互悬停或单属筛选核对。全部图为探索检查资源。

**日期图的边界：**100 株只在一个日期测量，6 株在两个日期测量，因此有 112 个日期成员关系，但只有 106 个独立编号。多日期菌株在不同面板中重复显示同一个保存坐标；该坐标已经聚合多个日期的响应。这些面板不能用来估计日期特异效应或证明独立批次重复。日期与菌属构成也有混杂，例如 2026-06-01 组全部为 Bacteroides。

## 描述统计的含义

`subset_metrics.csv` 完整列出全部样本、4 个编号段、29 个菌属和 9 个日期来源组。每行分别报告：

- `pearson_r` 与 `pearson_r_squared`：固定坐标的子集内描述性相关；r 保留正负方向，r² 不保留方向。`n<3` 或坐标无变化时不报告。两个点的相关虽可计算，但会机械地等于 ±1，因此不展示。这是展示规则，不是通用统计样本量门槛。
- `fixed_line_r2`：原全队列校准线在该子集上的 `1 − SSE/SST`，其中 `SST = Σ(y − 子集平均 y)²`。该值可以为负，表示原线的平方误差大于该子集均值基线；它与 `r²` 不等价，也不是留出预测解释率。`SST=0` 时为空。
- `rmse`：原线的投影误差，单位为无量纲神经配置 score。

| 子集 | n | Pearson r | 原线 R² |
| --- | ---: | ---: | ---: |
| 全部菌株 | 106 | 0.642 | 0.413 |
| A001–A100 | 42 | 0.381 | 0.101 |
| A101–A200 | 21 | 0.434 | 0.169 |
| A201–A300 | 41 | 0.649 | 0.278 |
| A301–A400 | 2 | 不展示 | 0.274 |
| Bacteroides | 29 | 0.035 | −1.291 |
| Bifidobacterium | 11 | 0.528 | 0.278 |

表中两属是按株数最多列出，不是按相关性筛选。全部菌属的结果见 CSV。29 属中 16 属只有一株，1 属只有两株；其余属也仅 3–29 株。本次不为这些事后子集提供普通 Pearson p 值、显著性星号或独立同分布假设下的置信区间。整体相关不保证各菌属内存在相同关系；低组内变异、组间位置差异和小样本都可能改变子集指标。

## 统计上如何设计后续验证

1. **先确定要验证的问题。**“这些固定轴在当前各组中的分布如何”可由本次描述图回答；“能否推广到已见菌属的新菌株”“能否推广到新菌属”“能否推广到新动物/日期”需要不同的留出设计。不能用任意编号段代表生物学独立性。
2. **验证这对已冻结的方向，优先使用全新来源的独立数据。**完整冻结所有变换与校准，直接投影新菌株，再按预先规定的子集报告结果。已有 106 株的任意子集都参与过该对方向的学习，不能重新命名为测试集。
3. **若用现有数据评估学习方法，则每个训练折重新学习。**化学中心/尺度、PLS 两端方向和校准系数只使用训练数据。若还要选择特征、成分数或参数，在外层训练数据内部选择。神经模板若由本队列学习，整条流程的验证还应采用外部模板或训练折模板。训练/测试分离原则见 [scikit-learn data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)。
4. **按真实来源处理依赖。**49 只动物分别贡献了 11–13 株菌的记录，随机拆分菌株会共享动物；一株的多个日期也应一起处理。已见菌属问题要让目标菌属在训练集中有代表，同时隔离动物来源；新菌属问题要整属留出，并检查共享动物。若主张跨批次推广，还需要日期分离。将菌株与其全部日期保持在同一来源连通组时，本数据只有 5 组，组大小为 56、13、13、13、11，验证精度和构成平衡受到限制。分组验证原则见 [scikit-learn grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)。
5. **区分共同坐标与交叉验证坐标。**同一对冻结轴下的点可以直接比较；各训练折重新学到的潜变量方向、中心和尺度不同，不能拼接折外 x/y 后计算一个整体相关，符号对齐也不足以解决问题。应逐折报告关联；如需汇总预测误差，先定义共同的神经终点与训练折基线。
6. **正式推断需覆盖整个学习与筛选过程。**若要检验“存在超过随机配对的化学—神经关系”，在符合实际来源交换性约束的置换中重跑相关拟合/选择步骤，而非将已经在同一数据上优化的两个分数当作预先固定的普通变量。若检验多个菌属或多个子集，事先定义检验族并控制多重比较；事后发现可由独立数据确认。区间估计也应反映共享动物/日期和方向学习的不确定性。PLS 置换检验并非自动有效，方法细节可参见 [Danyluik et al., Evaluating permutation-based inference for PLS](https://pmc.ncbi.nlm.nih.gov/articles/PMC12319778/)。

上述验证是设计建议，本次没有自动开展新的拟合、置换或显著性检验。若来源分离后数据不足，应如实报告覆盖不足；不存在适用于所有 PLS 子集的统一最小株数。

## 复现与图注

运行 `explore_saved_pls.py` 可重建图、交互页和表。绘图函数位于 `poster/src/poster_analysis/pls_subset_display.py`，可直接从现有 Notebook 调用；本次未改动 Notebook。`manifest.json` 记录输入哈希、子集规则和验证结果。

核验：全部保存坐标精确一致，所有可计算子集的固定原线 R² 与 sklearn 独立核对一致；五类静态图已经视觉检查。交互页通过了控件和数据筛选的 JavaScript 逻辑检查，但本地 HTML 的实际浏览器渲染验收受到浏览器 URL 策略限制，尚未完成。

English caption for the static inspection figures:

> Frozen chemical composition and neural configuration scores for 106 strains. Both PLS directions, chemical transformations, neural unit normalization and reference center, calibration line, and axis limits are retained from the full-cohort Figure 4 fit. Colors denote genus or strain identifier as indicated. Subset panels highlight every nonempty identifier block, every genus, or every recorded date membership without selection by association strength. Grey points provide full-cohort context. Date membership panels retain aggregated strain coordinates: six strains contribute to two panels, so these are not independent date-specific responses. Associations and fixed-line errors are descriptive within-cohort quantities, not held-out validation or causal evidence. Identifier colors do not encode a biological measurement.
