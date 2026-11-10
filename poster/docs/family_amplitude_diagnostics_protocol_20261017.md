# 各固定 chemical family 与 amplitude：平均抵消诊断

研究者于 2026-10-17 授权：逐 family 检查与 amplitude 的关系，判断等权 global 平均是否抵消不同 family 的关系，不根据神经数据筛选分子。

- 沿用全部 106 株、162 个 QC 合格 log2 浓度注释和 149 个 `Mass × column` 测量 family；不是生化 Class。138 个 family 为单注释、9 个为双注释、2 个为三注释。定义、成员、符号和权重均固定。
- family score 为该 family 内每个注释按化学训练均值和样本 SD（ddof=1）标准化后的等权平均。全数据描述使用全队列化学尺度；留出验证复用现有独立 global score 的训练折化学尺度。各 family score 不另行标准化；global 仍是全部 family score 的等权平均。
- 目标为现有 13 个未分箱 RMS=1 模板的 SNR 筛选后有符号 amplitude，保持 ΔF/F₀ 单位。全部菌株，包括 Figure 4 显示范围外的点，均参与。神经模板及原始数据不重算、不修改。
- 对每个 family 分别拟合 `a_j = intercept_j + slope_j × family_score`，另以相同方法重建既有 global 对照；不把全部 family 放进一个多变量模型，不择优选分子、不优化 global 权重、不选择神经投影。
- 描述表报告全部 family × 13 神经元的有符号斜率、每一 family-score SD 的 amplitude 变化、Pearson r，以及按 13 维原始 amplitude 总方差计算的训练 R²。化学 metadata 决定显示顺序。
- 抵消分解：`c_fj = Cov(family_score_f, a_j)`，`Cov(global_score, a_j) = mean_f(c_fj)`。分别累计正、负贡献，并报告 `abs(sum c_fj) / sum abs(c_fj)`；另报告 13 维 covariance 向量的合成长度与各向量长度之和的比值。它们是描述性几何量，不是被损失的 R² 或可恢复的预测能力。
- 同时分解 global score 自身方差为 family 方差项及交叉 covariance 项，区分化学 family 的反向变化与神经关联方向的相抵。不同 family 的相关性意味着各 family R² 不能相加。
- 每个 family 和 global 均复用相同 106 个留一菌株折和 29 个留一属折，逐折训练化学尺度和神经回归；所有 family 都保留。以训练 amplitude 均值为基线，计算 `1 − test SSE_model / test SSE_mean`，汇总株等权及属等权结果。负数表示预测更差。全 13 神经元使用原始幅度单位，不给每个神经元等方差权重。
- 这是全 family 探索诊断。训练相关和正负混合也可能来自噪声、属间差异或相关的化学特征；不把 149 次检查中的最优结果当作经过选择校正的独立发现，不计算朴素重叠折置信区间或未经校正的显著性。
- 保存全部 family metadata、回归参数、留出预测、逐神经元表现和图数据。结果及检查图独立于现有 Figure 4，现有 score 与 Figure 4 不改动。
