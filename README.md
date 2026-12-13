# Bacterial stimuli: neural responses and chemical composition

106 株海报的 Notebook 入口见 [poster/README.md](poster/README.md)。145 株版的计算与绘图脚本在 [output/poster_figures_145strains_20261204/](output/poster_figures_145strains_20261204/)，解压迁移包后可在同目录查看说明、图表和新旧版对照。

## 换电脑

新电脑上先克隆 `analysis` 分支，再将迁移包的内容直接解压到仓库根目录。解压后，`data/`、`reports/`、`output/` 应与 `pixi.toml` 同级。压缩包与 Git 文件互补，包内 `output/transfers/20261213/manifest.json` 记录对应的提交和每份本地文件的 SHA-256。

```bash
git clone --branch analysis --single-branch https://github.com/LLLLAAAA2333/bacteria_analysis.git
cd bacteria_analysis
unzip ../bacteria_analysis_results_20261213.zip
pixi install --locked
```

以上命令假设 ZIP 放在克隆目录旁。也可用图形工具解压并合并同名文件夹。当前 Pixi 锁文件支持 Apple Silicon macOS 和 64 位 Windows。重建 12 月的化学与物种报告另需本机 Kami 模板和字体，阅读已有报告无需安装。

## 目录

| 路径 | 内容 | Git |
|---|---|---|
| `notebooks/` | 测量检查、重复性、化学–神经探索的三本分析入口 | 代码与叙述 |
| `src/bacteria_analysis/` | 分析 notebook 共用的计算和绘图模块 | 提交 |
| `poster/notebooks/`、`poster/src/` | 当前 poster 的叙述、计算和绘图实现 | 提交 |
| `analysis/explorations/` | 历史探索和近期脚本，含完整报告正文的 `chemical_species_results_20261202/build_review.py` 随迁移包保存 | 源码和协议 |
| `tests/analysis/`、`tests/poster/` | 两组测试，统一运行 | 提交 |
| `docs/handoffs/` | 交接记录，12 月选图讨论与咨询原文随迁移包保存 | 部分提交 |
| `reports/<主题>/` | 历史计算结果、缓存、运行参数与核对记录 | 仅本地 |
| `reports/notebooks/` | 已执行 notebook 副本，包含完整输出 | 仅本地 |
| `poster/figures/`、`poster/tables/`、`poster/data/` | 当前导出图表和 preparation 结果 | 仅本地 |
| `archive/notebooks/` | 旧 notebook 与脚本备份 | 仅本地 |
| `data/`、`output/`、`tmp/` | 原始输入、其它生成结果和临时文件 | 仅提交 145 株海报的两个脚本 |

历史探索与本地结果都按 `population`、`representation`、`chemical_neural`、`genus`、`local_states`、`examples` 分组，名称与路径映射见 [探索目录](analysis/explorations/README.md) 和 [catalogue.csv](analysis/explorations/catalogue.csv)。历史脚本保留当时的路径与源码指纹，属于方法记录；当前维护入口是 `notebooks/`、`src/` 和 `poster/`。

## 运行

环境由 `pixi.toml`、`pixi.lock` 定义。从仓库根目录运行：

```bash
pixi run lab                 # 打开 notebook
pixi run test                # 发现所有测试，包含需要额外安装 XGBoost 的测试
pixi run clean-notebooks     # 先保存本地已执行副本，再清除源码 notebook 输出
```

默认环境不含 XGBoost，直接运行 `pixi run test` 会在导入该测试模块时报错。完整测试可按 [XGBoost 环境说明](analysis/explorations/xgboost_amino_20261029/ENVIRONMENT.md) 的前两条命令创建独立环境，再在 macOS 仓库根目录运行 `PYTHONPATH=src .pixi/xgboost-amino-20261029/bin/python -m unittest discover -s tests -t . -v`。

`poster/scripts/execute_notebooks.py` 将成功运行的 notebook 写入 `reports/notebooks/poster/`，源码 notebook 不写入执行输出。手动运行 Jupyter 后，提交前执行 `pixi run clean-notebooks`。

Git 不保存图、PDF、派生数据或模型缓存。新 checkout 需要另外复制原始数据或已审核缓存；poster 的本地输入清单及 SHA-256 见 [local_inputs.csv](poster/docs/local_inputs.csv)。运行 `00_preparation` 可从这些缓存准备图 1 输入，它不包含原始荧光预处理或所有历史模型搜索。

完整目录说明见 [repository_layout.md](docs/repository_layout.md)。忽略规则不会删除文件；本地科学结果应另行备份。
