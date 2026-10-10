# 当前 poster 的输入与计算边界

Notebook 是分析入口，共享模块导入时不拟合或写文件。历史报告只提供审核个体曲线、既定化学输入、固定动物分组和迁移对照，当前神经结果不从历史系数、距离或预测表获取。

```text
reviewed animal-mean 1-s curves
  → 00 / preparation.py → responses_unbinned (40-point fit)
      → 01 / atlas.py → 25-point display only
      → 02 / repeatability.py → independently fitted split/LOAO results
      → 03 / global_comparison.py ← unchanged 380 / 162 chemistry
      → 04 / local_states.py ← unchanged 162 chemistry
```

| 模块 | 职责 |
|---|---|
| preparation.py | 完整个体缓存审核；individual SNR；菌株等权、株内条件等权的未中心化 SVD；RMS=1；全 40 点重建；原始曲线距离与排序；逐阈值导出 |
| atlas.py | 版本/时间/维度/标签检查；有限可用条件等权汇总；385 列热图、完整模板、幅度、方法条 |
| repeatability.py | 每半、每留出折独立拟合；完整重建 cosine；共同支持对照；保存训练模板、系数、SNR 与状态；动物→条件→菌株→神经元等权 MSE |
| global_comparison.py | 化学 RMS、神经 cosine、唯一配对、描述性相关和沿用外属等权的汇总 |
| chemical_axes.py | 只在训练行上计算均值、样本 SD、Pearson 1−r 分组、average linkage、0.5 切割、至少 3 注释与 3 family、family 等权 |
| local_states.py | 对比按训练 r²、全向量按训练 SSE 择优；并列规则和均值回退；观测组均值与完整折内验证 |
| provenance.py / paths.py | 表示版本、坐标及依赖/执行源码/输出指纹检查；显式准备目录，不隐式回退 |

`fit_representation(..., bin_seconds=1)` 是当前分析的显式调用。默认 5 保留历史兼容；独立迁移比较明确使用 1 与 5。返回的 `mean_response` 是正式拟合字段；`mean_bins` 仅兼容旧调用，1 秒模式与其数值相同，新准备文件不保存这个旧字段。

已审核动物曲线包含 40 个完整样本或整条缺失；不改变原始荧光、基线、刺激对齐、平滑和 trial QC。缺失、动物不足、低 SNR 筛选零、实测零及不可识别模板状态分开保存。

模板最大绝对值采样点为正，精确并列取最早索引。比较用的符号对齐另外记录，不覆盖正式方向。系数是投影 / 40，模板 RMS=1；时间长度变化不额外缩放幅度。筛选零和实测零可有已知零重建，即使模板不可识别；其他不可识别预测保持缺失。

行排序采用完整 40 点未筛选条件均值、原覆盖规则和至少四类共同神经元的 cosine 距离；完整距离用 average linkage，缺失距离不插补。主热图整数像素中心对应 t=0…24，刺激结束置于 10 秒样本的左边界，即各区域 start+9.5；区域边界刻度 0/10/25，间隔为 5 列。

Split-half 使用历史实际种子 20261001 的 100 组整动物分配；每组与保存表逐一核对。两半模板不同，因此比较完整 neuron×40 重建。共同支持对照对所有方法限制相同神经元及有效拆分；先逐株/唯一菌株对平均后进入分布。

LOAO 从全部条件/神经元移除整动物。留出目标不用训练模板重新估幅，不置零。三个预测的共同评分范围保留明确不足覆盖与不可识别原因；先聚合 MSE，再开方。新旧旧八箱目标与新40点目标不能直接作为配对方法比较，配对比较见保留的 binning 文件。

两种化学表示维持各自既定处理，共用同一新神经系数和单位向量。配对共享菌株，仅报告描述性 Pearson/Spearman。hexbin 及直方图仍是合理的显示分箱。

局部三任务每折重算全部化学选择。神经表示及全局化学 QC 固定，属于内部预测检查；全数据投影和组差异是描述性的。历史 HMDS 和七神经元样本对若显示，整图明确标为历史，不能作为当前神经结果。

生成目录不进 Git。完整执行副本、记录及迁移前快照保留在 reports；输出 PNG/SVG/PDF 及绘图数据在 poster。输入清单用 `purpose` 区分当前输入、当前派生、迁移对照和历史图。
