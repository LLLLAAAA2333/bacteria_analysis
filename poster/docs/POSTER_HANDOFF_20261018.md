# USTC A0 海报交接文档

更新日期：2026-10-18。交接对象：继续修改海报的研究者或助手。

当前工作是整理现有结果的版面、图注和公式。最新交付版为 **v7**，调整了 Figure 3 神经距离热图的颜色映射。作者名单沿用 v6，Figure 4 保留 v5 的相关系数图。它是可继续编辑的排版稿，尚未作为最终印刷稿确认。

## v7 神经距离热图色标

最新文件：[可编辑 PPTX](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/templates/USTC_A0_poster_Figures_organized_v7_20261018_vectors.pptx)；[整页 PNG 预览](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/previews/USTC_A0_poster_Figures_organized_v7_20261018.png)。PPTX SHA-256：`5494b65c72653ee214520841f7723615569fcc7aaccaa91f28ba159b15158809`。

按研究者要求缩小大片近距离蓝色区域的视觉覆盖，仅将 neural distance heatmap 的线性色标改为 `PowerNorm(gamma=0.5, vmin=0, vmax=2, clip=False)`，继续使用 `RdBu_r`。约 95.65% 的唯一菌株对距离小于 1；平方根颜色映射展开低值差异，白色中点对应距离 0.5，没有另设“close”分类阈值。色条刻度仍表示原始 `1 − cosine` 距离。图注新增 “Neural heatmap: square-root color scale.”，化学热图和距离关系图沿用原色标。

绘图直接读取已保存的 `fig03_neural_distance.csv`，按既有 `figure_row_order.csv` 排序。106×106 个数值与顺序已核对，未重新计算距离、拟合或截断数据。入口为 [render_heatmap.py](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v7/render_heatmap.py)，先运行此脚本，再按 `build.mjs → patch.py → embed_vectors.py → finalize.mjs → render.mjs` 导出。已检查整页中的色条、标签及图注；[热图核对记录](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v7/heatmap_checks.json) 与 [修订核对记录](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v7/revision_checks.json) 保留参数和验证结果。

## v6 通讯作者确认

最新文件：[可编辑 PPTX](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/templates/USTC_A0_poster_Figures_organized_v6_20261018_vectors.pptx)；[整页 PNG 预览](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/previews/USTC_A0_poster_Figures_organized_v6_20261018.png)。作者顺序为 `Jinghao Wang†, Hanqing Zhao†, Shu Zhu*, Quan Wen*, Tianqi Xu*`。† 表示共同一作，* 表示通讯作者，脚注已解释。Shu Zhu 位于 Quan Wen 前，Tianqi Xu 保留末位，署名待确认项已解决。

继续编辑使用 [v6/build.mjs](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v6/build.mjs) 和 [v6/authors.json](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v6/authors.json)，构建顺序与 v5 相同。[检查记录](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v6/revision_checks.json) 确认此次仅作者行发生变化，其余页面对象、图像和图表 XML 与 v5 一致。PPTX SHA-256：`4b3d664f0ebd1d63d9212f814acaa73deae76b2618a3c581db8409b88d370426`。

## v5 相关系数图与共同一作

最新文件：[可编辑 PPTX](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/templates/USTC_A0_poster_Figures_organized_v5_20261018_vectors.pptx)；[整页 PNG 预览](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/previews/USTC_A0_poster_Figures_organized_v5_20261018.png)。PPTX SHA-256：`13b4eea14dfc7ac477e02e8a846707cf40ba24e19268b5bb35f5022cb4764fe0`。

Figure 4C 是原生可编辑的横向条形图，显示此前六个化学测量组与固定 chemical score 的 Pearson 相关。数据直接取自 `chemical_direction_examples.csv` 的 `structure_loading`，与固定参数表核对一致。选择规则仍是 149 组中最负、最正的各三组，每个展示组都只有一个注释名称。相关系数不等于 PLS 权重，也不构成独立验证。嵌入工作簿保留六位小数，标签显示两位；完整精度数据保留在 [correlations.json](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v5/correlations.json)。本轮没有重新计算相关或拟合模型。

v5 当时的作者行为 `Jinghao Wang†, Hanqing Zhao†, Quan Wen*, Tianqi Xu*`，符号使用上标。新增脚注说明 † 为同等贡献并共享第一作者身份，* 为通讯作者。当时尚未确认的 Shu Zhu 通讯署名及位置已在 v6 中完成，后续以 v6 名单为准。

代码入口为 [v5/build.mjs](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v5/build.mjs)，作者名单为 [authors.json](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v5/authors.json)，作者上标与脚注由 [patch.py](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v5/patch.py) 写入。执行顺序为 `build.mjs → patch.py → embed_vectors.py → finalize.mjs → render.mjs`。后续修改另建版本，更换输出与验证路径。

[交付验证](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v5/validation-vectors.json) 和 [数据与作者标记核对](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v5/revision_checks.json) 已通过，包括图表缓存与嵌入工作簿一致性。已检查最终整页预览；Keynote 原生编辑尚未核对。

以下保留 v4 和 v3 的修订与来源记录。

## v4 注释与公式修订

最新文件：[可编辑 PPTX](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/templates/USTC_A0_poster_Figures_organized_v4_20261018_vectors.pptx)；[整页 PNG 预览](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/previews/USTC_A0_poster_Figures_organized_v4_20261018.png)。PPTX SHA-256：`61cc29383a41d646bd251c734d23d6292a0433b1b98c8808b5859d43775d69fa`。

图注用简短英文解释比较对象、距离、坐标和颜色。Figure 2 只保留 `μ̂(t) = a h(t)`，在旁边定义符号；菌株和神经元下标省略，公式适用于每个菌株与神经元类别的组合。每类神经元共用时间曲线，幅度可正可负。RMS 归一化及完整索引写法保留在演讲者备注。单例图的标题改为 “Shared time course”，曲线与保存的 A300–AWCON 数据核对一致。

Figure 4 的两条投影公式从海报移至方法说明，图注直接解释化学得分和去除整体幅度后的相对神经响应，并保留样本内拟合限制。热图注释说明红蓝对应高于或低于各神经元的队列均值，所有行共用色标，各列的 score 跨度不同。原有完整坐标定义仍在 [figure4_pls_coordinates_20261018.md](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/figure4_pls_coordinates_20261018.md)。

编辑入口为 [v4/build.mjs](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v4/build.mjs)，公式及单例标签为 [v4/render_assets.py](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v4/render_assets.py)。构建顺序为 `render_assets.py → build.mjs → patch.py → embed_vectors.py → finalize.mjs → render.mjs`；当前 `render.mjs` 从已验证的 v4 交付文件导出预览。绘图使用项目 Python；`patch.py` 和 `embed_vectors.py` 使用捆绑 Python，其中有 lxml。后续修订应另建版本并更换最终文件名，finalizer 不覆盖已有交付文件。

[结构及版面检查](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v4/validation-vectors.json) 通过，未报告警告。[修订核对记录](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v4/revision_checks.json) 确认页眉、Abstract、Methods 与 v3 一致，保留的图像素材逐字节一致，源文件未变。没有运行 Notebook、重新拟合或重新分箱。已检查整页渲染；Keynote 原生显示和打印效果仍待核对。本机未找到 humanizer skill，本轮用已安装的 write skill 完成文字改写，并采用 taste skill 中适用的版面审查规则。

**以下为 v3 的来源、空间分配与计算记录。继续编辑时以以上 v4 文件为入口；科学输入和解释边界仍按下文。**

## 当前使用哪些文件

| 用途 | 文件 |
| --- | --- |
| 最新可编辑海报 | [USTC_A0_poster_Figures_organized_v3_20261018_vectors.pptx](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/templates/USTC_A0_poster_Figures_organized_v3_20261018_vectors.pptx) |
| 与 v3 对应的整页预览 | [USTC_A0_poster_Figures_organized_v3_20261018.png](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/previews/USTC_A0_poster_Figures_organized_v3_20261018.png) |
| 用户亲自修改的底稿，继续保留 | [USTC_A0_poster_Keynote_editable.pptx](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/templates/USTC_A0_poster_Keynote_editable.pptx) |
| 当前结果与计算说明 | [poster_computation_guide_figure1_to_4_20261018_offline.html](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/poster_computation_guide_figure1_to_4_20261018_offline.html) |
| Figure 4 坐标、颜色及证据范围 | [figure4_pls_coordinates_20261018.md](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/docs/figure4_pls_coordinates_20261018.md) |
| 早期装置图来源 | [poster0828_v2.pdf](/Users/llllaaaa/Downloads/poster0828_v2.pdf) |
| 原始 abstract | [CaChe2026_Abstract.docx](/Users/llllaaaa/Downloads/CaChe2026_Abstract.docx) |

用户此前提供的 HTML 路径末尾有 `.html6`，实际文件名以 `.html` 结尾。目录中的 v1、v2，以及旧 `.key` 文件均不是最新 v3。用户有时看不到对话内嵌图片，交付时应同时提供 PPTX 和可直接打开的 PNG 文件链接。

v3 文件 SHA-256：`b7fa6ec05b3cb8d4b87030ec404d7ecd6ab0ae1be78bde3380581280a125f6e5`。用户底稿 SHA-256：`54eca1922239fc20558509fbd5e6ff61ad6dd6a6be4a976c00dcd91a8c8b1e8d`。这些值用于识别本次交接版本，后续用户保存文件后可能变化。

## 已确认的排版要求

采用 A0 竖版、简单两列，以结构清楚和空间分配为先。每个 block 可以按内容调整宽度，不要求所有块等宽等高。沿用科大蓝 `#004D95`，结果区边框约 0.75 mm，即 2.13 pt。

保留用户底稿中的校徽、中英文校名、2026 会议标识、题目和作者。Abstract 沿用现有内容；Methods 尽量使用旧 PDF 的装置图，并保留 **Bacteria → Culture supernatant → LC–MS** 流程和独立培养批次说明。生命科学与医学部部徽外圈文字修复已暂停，不要自行恢复该任务。

图中文字和图注用英文，简短、准确且能在海报上读清。Figure 4 的物质名称需要突出。公式应排成数学字形，不能把未渲染的 LaTeX 源码直接放入海报。

**Figure 1 放 profiles 与 repeatability，Figure 2 放 reconstruction。** 这是用户最新明确的顺序。HTML 的历史章节编号、旧脚本名称和素材文件名可能仍反映旧顺序，不能据此交换 Figure 1 与 Figure 2。

## v3 的实际空间分配

页面继承底稿尺寸，约 840.98 × 1188.99 mm，接近标准 A0 的 841 × 1189 mm。下表坐标以页面左上角为原点，单位均为 mm；结果区列间距和块间距为 15 mm。

| 部分 | 内容 | x | y | 宽 | 高 |
| --- | --- | ---: | ---: | ---: | ---: |
| Figure 1 | Response profiles and repeatability | 25 | 399 | 395 | 375 |
| Figure 2 | Response reconstruction | 25 | 789 | 395 | 375 |
| Figure 3 | Chemical and neural distances | 435 | 399 | 381 | 300 |
| Figure 4 | Chemical composition and neural responses | 435 | 714 | 381 | 450 |

页眉、Abstract 和 Methods 保留底稿对象，位于结果区上方。新增结果区标题约 25.5 pt，图注约 24.1 pt，Figure 4 两端物质名称约 26.1 pt，原生文本使用 Arial。这些字号只指 PPT 文本对象，图片内部文字仍由各图文件决定。

Figure 1 上方是响应 atlas，下方是重复性分布图与说明。Figure 2 从上至下为 A300–AWCON 单例、重建公式、13 类神经元模板与幅度矩阵、简短方法注释。Figure 3 放两个距离矩阵和距离关系图。Figure 4 放散点及分箱热图、两端物质名称、坐标公式和简短解释。

为了放入用户新增的 Figure 2 总览图，v3 移除了 Figure 1 中重复的 cross-half similarity 矩阵，保留重复性分布图；同时移除了空的 Conclusions/limitations 占位块。**这是本次排版的空间取舍，用户尚未确认这些删减。** 当前没有独立的结论、参考文献、致谢或联系方式块，之后若需要，应重新分配空间，不要自行撰写研究结论。

## 各图的来源和解释边界

### Figure 1 保留响应形状和重复性的对应关系

Atlas 为 106 株 × 13 类神经元的模板重建响应，单位为 ΔF/F₀。拟合使用 0–39 s 的 40 点窗口，atlas 展示 0–24 s，刺激结束点为 10 s。灰色表示缺失；SNR 筛选得到的零值不能解释为生理上完全没有响应。

重复性来自 100 次 whole-animal splits，两半各自重新执行 SNR 筛选、模板及幅度拟合。Cosine 使用完整 40 点曲线，要求至少 4 类共同神经元。先对有效 splits 求均值，再让每个同株或唯一异株比较进入分布一次：106 个同株值、5,396 个有效异株值，另有 169 个未定义值。Splits 和菌株对存在重叠，因此分布用于描述，不能当作独立生物学重复做普通推断。

### Figure 2 包含用户最后补充的完整模板与幅度图

每类神经元使用一个加权、未中心化的 rank-one 时间模板，RMS 归一化为 1，方向沿用原有确定规则。重建写为 `μ̂_kc(t) = a_kc h_c(t)`；signed amplitude 是投影系数，保留 ΔF/F₀ 单位。模板拟合条件为 SNR ≥ 0.5、至少 2 只动物、0–39 s 窗口。

A300–AWCON 单例包含 7 只动物，幅度约 1.86。它按强响应选择，图注已说明选择规则，不应改称随机样本或未经说明的代表性样本。

用户补充图采用 HTML 内嵌的高清原图，保存在 [template_amplitudes.png](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v3/template_amplitudes.png)，分辨率为 4084 × 2374。图中包含 13 类神经元模板曲线及固定菌株顺序的 signed amplitude 矩阵。后续优先使用这份原图，避免用聊天截图替代。完整矩阵虽信息较密，但属于用户明确要求保留的内容。

v3 只显示重建公式和 RMS 约束；v2 中另外一条 amplitude 投影公式未放入 v3，源文件仍保留。

### Figure 3 的化学输入与 Figure 4 不同

Figure 3 使用全部 5,565 个唯一菌株对。神经距离为 13 维 signed amplitude 向量的 `1 − cosine`；化学距离为 380 项 reference-based log₂FC 注释之间的 RMS 差异，保留原先缺失浓度填零、加 1 和参考处理。

现有图中 Pearson r = 0.258、Spearman ρ = 0.210，均为描述值。菌株对共享菌株，不能追加普通独立样本相关检验的 p 值。这里的 380 项 log₂FC 表示不能与 Figure 4 的 162 项标准化 log₂ concentration 混写。

### Figure 4 使用固定 PLS 坐标

当前 score 为 `pls_chemical_score_v1_unit_full_cohort_20261018`。输入为已有 162 项完整、正值且通过 QC 的浓度注释，经 log₂、保存的全队列均值和标准差标准化、149 个 Mass×column measurement families 内平均、中心化后，沿固定权重投影。Measurement family 是测量分组，不等同于生化通路；此表示未新增伪计数。

神经侧先把每株 13 维 signed amplitude 向量按自身 L2 范数单位化，再减去全队列 unit-response 均值并投影。A 图两轴均无量纲。两个方向都由当前 106 株配对数据学习，因此 **R² = 0.41 是一维投影的样本内拟合优度**，不能写成完整 13 维神经响应的留出预测解释率。虚线沿用保存的标量校准，没有重新拟合。

B 图沿同一个固定 score 分成 10 个等样本量箱，每箱 10–11 株。颜色为箱内原始 amplitude 均值减去该神经元全队列均值，单位仍为 ΔF/F₀；13 类神经元共用约 ±0.945 的零中心色标，没有逐行 z-score。各列宽度相同，但 score 跨度不同。红蓝表示高于或低于该神经元的队列均值，不能直接标成兴奋或抑制。

两端名称使用原有 loading 的极端示例，所有 149 个 families 仍参与 score：

| Lower score | Higher score |
| --- | --- |
| p-Hydroxymandelic acid | Glucaric acid |
| Phenyllactic acid | Vitamin B1 |
| 2-Hydroxycaproic acid | 1-Methylhistidine |

这些名称用于说明指标组成，不能当作独立验证、专属 biomarker 或因果机制。已有普通菌属留出相关 ρ 范围为 −0.244 到 0.455；来源清理后的 PLS 因原有最小训练样本数规则未拟合。旧版 independent global score 的结果属于另一套分析，不能填入当前 Figure 4。

## 编辑入口与素材

当前交付是 **可由 Keynote 打开的 PPTX**，没有导出新的原生 `.key`。文本、边框、流程和各图可以分别移动、调整尺寸或替换。大部分科学图仍为图片，不能在 Keynote 中直接修改其中每个坐标轴或数据点。Figure 4 已嵌入 SVG，并附 PNG 兼容版本；SVG 中的热图也包含栅格部分。

公式采用 Matplotlib MathText 将 TeX 语法排成 SVG 字形路径，再附 PNG 兼容版本。它们可缩放，但不是 Keynote 原生可编辑公式。要修改公式内容，应改渲染脚本中的数学表达式，再生成并替换素材。

| 修改内容 | 入口 |
| --- | --- |
| block 坐标、图注、字号、各图位置、演讲者备注 | [v3/build.mjs](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v3/build.mjs) |
| 原样恢复用户页眉、Abstract、Methods 对象，修正文本行距 | [v3/patch.py](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v3/patch.py) |
| 嵌入公式与 Figure 4 SVG，保留 PNG fallback | [v3/embed_vectors.py](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v3/embed_vectors.py) |
| 导入候选 PPTX 并输出预览 | [v3/render.mjs](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v3/render.mjs) |
| 验证并导出交付版本 | [v3/finalize.mjs](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v3/finalize.mjs) |
| Figure 4 放大字号、公式 SVG 的原始绘图脚本 | [v2/render_assets.py](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v2/render_assets.py) |
| Figure 1 atlas、重复性图及 Figure 3 拆分图 | [.figure-layout-build](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-build) |
| Figure 2 单例图 | [fig01_method_strip.png](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/main/fig01_method_strip.png) |
| Figure 4 已保存的绘图数据 | [figure4_pls_20261018](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/figure4_pls_20261018) |
| Figure 4 固定变换与权重 | [fixed_pls_chemical_score_20261018](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/data/prepared/fixed_pls_chemical_score_20261018) |

继续用代码修改时，另建版本目录并修改脚本中写死的输入、输出和验证记录路径，保留 v3 及用户底稿。处理顺序为 `build.mjs → patch.py → embed_vectors.py → render.mjs → finalize.mjs`。`finalize.mjs` 不覆盖已有交付文件或验证记录，新版本需要新的文件名和 receipt 路径。

`patch.py` 会读取当时磁盘上的用户底稿，`build.mjs` 则从保存的 `top-only.pptx` 开始。若用户又改了底稿，应先检查两者是否一致，尤其是页眉及 Methods 的位置。`embed_vectors.py` 按 PNG 字节的 SHA-256 匹配图片；导出工具可能丢失图片名称，不能只靠对象名称判断 SVG 已嵌入。

Node 使用 [捆绑运行时](/Users/llllaaaa/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node)，模块来自 [捆绑 node_modules](/Users/llllaaaa/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules)。Figure 4 绘图使用 [项目 Python](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/.pixi/envs/default/bin/python)。`finalize.mjs` 已设置所需的 `RUNTIME_NODE_MODULES`；Python patch 脚本需从仓库根目录运行。更换机器时要调整这些绝对路径。

## 已验证内容与后续待核对事项

[v3 验证记录](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v3/validation-vectors.json) 显示 PPTX 包结构、页面几何、字体策略及重新导入检查通过，没有报告警告。[素材检查记录](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/.figure-layout-v2/asset_checks.json) 记录 Figure 4 的 106 个散点、130 个热图值及输入文件未变，`refit=false`。本轮排版没有重新拟合、分箱或运行完整 Notebook。

原生 Keynote 打开后的字体替换、公式兼容显示和最终打印效果尚未核对。继续修改时，优先检查 Figure 1 与新增 Figure 2 图片内部的小字在实际尺寸下是否够清楚，以及用户是否接受取消重复矩阵和结论占位块的空间安排。Figure 4 的物质名称已加大，但最终字号仍需结合打印阅读距离判断。

后续分析与研究结论由研究者决定，遵循仓库 [AGENTS.md](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/AGENTS.md)。当前授权范围是海报组织、图注、公式和文件编辑；不要因修改排版而自动重跑数据、修改原始数据或推进新的模型分析。
