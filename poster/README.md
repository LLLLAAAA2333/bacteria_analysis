# Poster 工作区

当前版采用 `unbinned_1s_template`：直接拟合审核过的 40 个 1-s 个体平均 ΔF/F₀ 点（0–39 s）。Figure 1 热图只展示前 25 点，维持原图尺寸、106 株 × 13 类布局及颜色尺度；每类 25 列、区域间隔 5 列，总计 385 列。

先在项目根目录运行：

```bash
pixi run test
pixi run python poster/scripts/execute_notebooks.py
pixi run python poster/scripts/export_migration_summary.py
```

默认执行顺序是 00 → 01 → 02 → 03 → 04，每册使用干净 kernel。源码 Notebook 无输出，已执行副本在 `reports/notebooks/poster/`，执行指纹与耗时在 `reports/poster/notebook_execution.json`。

| 入口 | 计算与输出 |
|---|---|
| 00_preparation | 从个体均值重新计算完整曲线 SNR、加权未中心化 rank-1 模板、系数、重建、原始曲线排序及逐阈值重拟合 |
| 01_response_atlas | 读取统一准备入口，完整重建后裁剪 25 点，导出主图、方法条及支持图 |
| 02_repeatability | 重算 100 组整动物拆分及 LOAO；两半独立拟合，LOAO 目标为未置零的真实 40 点曲线 |
| 03_global_chemical_neural | 原 380 项 log2FC 主图和 162 项浓度支持版共用新 13 维系数与神经距离；化学定义保持不变 |
| 04_local_chemical_states | 三个固定目标重新择优，并在每个留一菌株/记录菌种折内重新标准化、分组、选择与拟合 |

派生输入分别在 `data/prepared/responses_unbinned/`、`repeatability_unbinned/`、`local_states_unbinned/`，各有表示版本、时间坐标、参数、输入/执行源码/输出 SHA-256 及运行时间。读取入口拒绝旧八箱结果、缺失或变动文件，不回退历史神经缓存。

主阈值 0.5、至少两只训练动物、RMS=1、菌株与条件等权以及缺失语义保持原定义。历史 observations 八箱仅审核输入；历史未分箱/分箱共同目标比较保留。100 组保存拆分的实际种子为 20261001，默认函数种子 20261002；新运行按实际种子逐组核对。

局部验证固定神经表示及全局化学 QC，是内部化学预测检查。全数据选择与投影是描述性的，不能宣称完全嵌套或因果验证。旧结果快照保存在 `reports/poster/migration_unbinned_20261010/`，不会覆盖历史报告。

[图目录](docs/figure_catalogue.md) · [英文图注](docs/captions.md) · [架构与科学约定](docs/architecture.md) · [本地输入清单](docs/local_inputs.csv) · [计算指南](poster_computation_guide.html)。新旧结果变化表与说明在 `tables/migration_*.csv` 和 `tables/migration_report.md`。
