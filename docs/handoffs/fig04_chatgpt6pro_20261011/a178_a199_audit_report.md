# A178 / A199：AWA 零值、筛选与单位化核对

2026-10-11。研究者已批准原草案 Revision 1 的两株核对，要求不重新拟合。本核对已完成，来源查清即停止。原 proposed_plan.md 保留讨论时原文，新的授权和执行状态另存于 discussion_state.json。

**A199 的 AWA 精确零值来自 SNR 筛选置零。它有足够动物数据，且置零前的现有模板投影系数已经接近零。两株 AWA 差异在置零和单位化之前就存在于保存的系数中；本例中删除未通过筛选坐标引起的分母变化很小。**

## 使用的是哪一版数据

使用当前 Figure 4 的 `responses_unbinned` 表示：0–40 s、40 个 1-s 采样点，SNR 阈值 0.5，至少 2 只动物。与 `local_states_unbinned` 保存的输入哈希及全部两株 unit 坐标对齐，没有使用历史 5-bin 结果。

这里“置零前系数”专指 `condition_metrics.csv` 的 `raw_coefficient`：在现有主分析模板上、尚未将该条件系数置零的投影值。模板本身以前已用通过筛选的条件拟合。因此本核对分离的是**固定模板下的系数置零和 L2 单位化**，没有估计完全取消筛选、重新训练模板的结果。系数是模板方向的有符号幅度，模板 RMS=1，单位继承 ΔF/F0；unit 坐标无量纲。

## AWA 零值从哪里来

| 项目 | A178 | A199 |
|---|---:|---:|
| 保存的 chemical score | 0.709657 | 0.688053 |
| 唯一记录 block | 2026-03-13 | 2026-06-09 |
| AWA 可用动物数 | 4 | 5 |
| AWA individual SNR | 2.313941 | 0 |
| 状态 | retained | below_snr |
| 置零前 AWA 系数 | 0.380452 | −0.001725 |
| 筛选后 AWA 系数 | 0.380452 | 0 |
| 当前 Figure 4 的 unit_AWA | 0.522857 | 0 |

A199 不属于 missing、limited_n 或 observed_zero。它满足动物数条件，但未通过 SNR 门槛；其均值曲线 RMS 为 0.025644，并非恒等于零。A178 对应均值曲线 RMS 为 0.382124。A199 的小投影系数不能据此解释成微弱抑制，更不能把筛选后的零解释成已证明生理无响应。

门槛使用跨动物曲线的信号与散布，而非表中的 `baseline_snr`：

\[
P=\mathrm{mean}_t(\mu_t^2),\quad
V=\mathrm{mean}_t(s_t^2),\quad
C=P-V/n,\quad
\mathrm{SNR}=\sqrt{\max(C,0)/V}.
\]

A199 AWA 的保存值为 P=0.000657608、V=0.004377646、n=5，所以 V/n=0.000875529，C=−0.000217922。C 的负值被保留在表中，但计算 SNR 时取 max(C,0)，得到 SNR=0，低于 0.5，继而将系数置零。其 baseline_snr=0.735454 只是辅助量，不参与该决策。SNR 门槛是探索性可靠性规则，不是显著性检验。

两株各只有一个保存 block，因此这里没有多日期平均抵消、也没有缺失值填零。筛选、聚合和绘图之间的记录逐项一致。

## 单位化与其他坐标被筛除的影响

原有定义为 \(u_j=b_j/\sqrt{\sum_{k=1}^{13}b_k^2}\)。本次只对保存的两组 13 维系数做该算术核对。

| 项目 | A178 | A199 |
|---|---:|---:|
| 置零前 13 维 L2 范数 | 0.731063 | 0.848431 |
| 置零后 13 维 L2 范数 | 0.727641 | 0.840961 |
| 保留 / 置零坐标数 | 7 / 6 | 3 / 10 |
| 分母缩小使保留坐标增加的比例 | 0.4703% | 0.8883% |
| 置零前系数各自单位化：AWA | 0.520410 | −0.002033 |
| 筛选后系数各自单位化：AWA | 0.522857 | 0 |
| 置零前系数各自单位化：ASH | 0.686766 | 0.965779 |
| 筛选后系数各自单位化：ASH | 0.689996 | 0.974358 |

这两个单位化版本保持同一组现有模板。A178 AWA 本身通过筛选，0.520410→0.522857 完全来自其他坐标置零后分母略减小。A199 AWA 的 −0.002033→0 来自其自身置零；单位化不会将有限的非零系数变成精确零，也不会让已为零的分子恢复。

A199 保留的坐标为 ASH、ASER、AWCOFF。虽然 10 个坐标被置零，但它们只占置零前系数平方和的 1.7532%，所以其整体分母变化不大。A178 对应移除的平方和比例为 0.9340%。

ASH 两株都通过筛选：A178 的系数为 0.502069，A199 为 0.819397，分别对应 SNR=2.431722、2.286080。A199 的 ASH 在置零前已占系数平方和的 93.2730%，置零后为 94.9374%。因此它接近 1 的 unit_ASH 主要表达现有向量朝向 ASH，并不是筛选突然制造的主导方向，也不表示绝对响应等于 0.974 ΔF/F0。

## 对这两点能作出的判断

1. 精确零值的处理来源已经确定：A199 AWA 未通过跨动物 SNR 筛选，被明确置零。
2. 在固定现有模板的范围内，较大的 AWA 差异已存在于保存的置零前系数中，不能主要归因于单位化或硬置零。
3. 两株 score 接近但神经配置不同，是这两条记录的事实；不足以凭两点否定条件均值线性，也不能据此选择 family 多元模型。
4. 两株记录日期不同且各只有一个 block，本核对不能分离菌株差异与日期、批次等因素。没有重看单只动物曲线，不能判断 A199 的均值较弱具体来自怎样的个体轨迹或实验因素。

## 检查范围与可追溯文件

对齐了 26 条 strain×neuron 记录的动物数、SNR、状态、置零前后系数、strain 聚合表与筛选状态表；复算保存字段之间的 SNR 算术和 26 个 Figure 4 单位坐标，最大绝对偏差为 9.72×10⁻¹⁷。所用表和相关代码与既有 manifest 哈希一致，核对前后来源文件哈希未变。没有拟合、重新选组、修改原始数据或运行 notebook。

- [可重复执行的只读核对脚本](audit_a178_a199.py)
- [26 行逐坐标核对表](a178_a199_coordinate_audit.csv)
- [完整数值、验证结果及来源 SHA-256](a178_a199_audit_results.json)
- 原始保存表：[A178 AWA](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/responses_unbinned/tables/condition_metrics.csv:798)、[A199 AWA](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/responses_unbinned/tables/condition_metrics.csv:876)
- 实现依据：[SNR 定义与筛选](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/src/poster_analysis/preparation.py:94)、[明确置零](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/src/poster_analysis/preparation.py:157)、[单位化](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/src/poster_analysis/local_states.py:42)

执行记录沿用 codex-with-chatgpt 工作流。项目根目录快照超过该工具大小上限，故 C2C 记录范围限定于本讨论目录；外部来源由上述 JSON 的哈希核对覆盖。没有将此次新增核对结果发送到 ChatGPT，没有把归档记录视为独立复现。
