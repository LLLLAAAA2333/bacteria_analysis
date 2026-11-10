"""Reader-facing text and source choices for the 2026-11-06 result collection."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/all_results_20261106'
OLD=ROOT/'reports/figure_guide_20261027'


def create():
    chapters=[]
    for fn in ['neural_chapters.json','chemical_chapters.json']:
        chapters += json.loads((OLD/fn).read_text())['chapters']
    limits=[
        '当前表示使用0–39 s的40个1-s点，图谱显示0–24 s。SNR≥0.5且至少两只动物的条件进入模板估计；低于门槛的观测可显示为筛选零，缺测另有标记。筛选零不能解释为生理无响应。A113的未筛选均值与动物间SD图保留了这种区别。',
        '100次拆分共享动物，菌株对也共享菌株，所以分布和均值是描述统计。169个异株配对不可计算，不能当作零相似度；可计算配对为5,396个。留一动物误差支持当前菌株和记录条件中的重复性，不等于对新培养批次的验证。',
        '380项log2FC距离和162项浓度距离的定义不同，均不能称为刺激当时的完整化学组成。菌株对不是独立重复；菌属、培养条件和记录来源可能共同影响整体关系。历史近邻例子是按当时规则筛选的说明性比较，不是确认性检验。',
        '四注释得分由神经目标参与选组，纯化学等权得分不使用神经选组；两者必须分别命名。四项学习流程的留一属平方误差降低为5.06%，但在已有属均值上加同一得分没有额外收益。固定神经模板和全局化学QC限制了这些内部验证的范围。',
        '来源分离且训练折重学模板时，留出相关为0.187–0.743；3/5折的训练校准线R²小于零，分母为该测试折均值的平方偏差。正相关与数值预测准确度应分别阅读。全队列投影R²=0.413只描述一维投影拟合，不能说解释了41.3%的完整13维响应。',
        '这两条局部轴分别在各自菌属中选组和拟合，正向投影斜率由学习方向产生。化学留出检查重做化学处理和选择，但固定神经表示及全局QC。局部结果不能当作全局PLS在各属内独立成立的证据，也不能把各自坐标当作同一个化学变量。',
        '模型比较必须保持预测方向、目标尺度、留出单位和基线一致。化学预测原始神经幅度与神经预测化学相对指数是两个任务；全样本训练关联、普通留一属及排除共享动物后的检验也分别保留。额外参数的收益不代表单个family的因果作用。',
    ]
    for c,lim in zip(chapters,limits):c['paragraphs'].append(lim)
    chapters[4]['claim']='PLS把化学与神经响应的共同变化组织成一对坐标。五个来源留出组都保留正相关，但校准误差并不一致；这支持当前队列中的关联结构，同时限定了其数值预测范围。'
    chapters[4]['paragraphs'][1]='来源验证在每个训练折内重新学习化学标准化、时间模板、两端方向和校准线，训练与测试不共享记录日期或动物。不同折的坐标由不同方向定义，应逐折看关联和误差，不能拼接潜变量后计算一个总体相关；这仍是经过前期探索的同一队列中的内部验证。'
    chapters += [
      dict(id='focused-decoding',title='共同轴与具体化学读数',claim='全局PLS的协变主要位于菌属之间，具体化学读数则提出更细的问题。来源留出结果显示糖类及衍生物相对指数有一定误差改善；已知菌属后，氨基酸/肽类相对指数也保留增量信息。',paragraphs=[
        '固定全队列坐标的总体相关为0.642，属内中心化后为0.207；属间中心位置贡献91.39%的x–y协变。这个比例分解的是协变，既不是神经方差解释率，也不是菌属的因果贡献。联合去除菌属与来源截距后的剩余相关为0.146。',
        '四个主终点和四种表示的全部比较中，糖类及衍生物相对指数以未筛选幅度得到16.17%的平方误差降低（106株，训练均值基线）。已知菌属后的氨基酸/肽类相对指数以筛选幅度得到16.16%的降低（52株、9属，训练属均值基线）。它们是候选比较后收益最大的展示组合，完整负结果一并保留。',
        '相对指数是某类family的平均log2报告浓度减去149个family的总体平均，不是摩尔占比或总浓度。糖类读数只包含7个测量family，合并预测相关为0.122；氨基酸模型的相关为0.514，其中包含属截距信息。误差降低不能替代个体菌株排序能力，两项结果也不对应完整化学谱恢复。'],evidence=['analysis/explorations/neural_chemical_followup_20261029/REPORT.md'],plates=[]),
      dict(id='conditional-information',title='ADF与两个氨基酸读数',claim='1-甲基组氨酸与瓜氨酸的预测关系共享一部分反向化学变化。控制伙伴成分后，ADF对1-甲基组氨酸仍有较清楚的额外预测信息，对瓜氨酸的增量较小且依赖菌属。',paragraphs=[
        '在52株、9属的已见菌属来源留出评价中，13神经元联合预测相对1-甲基组氨酸、瓜氨酸和精氨酸的平方误差改善分别为42.31%、14.85%和8.05%，基线均为训练属均值。去掉ADF后，前两者分别为4.30%和−0.69%；这些候选及重点神经元来自同一队列的探索，消融结果不能独立验证候选选择。',
        '测试时提供真实伙伴成分，比较“菌属＋伙伴”与再加入ADF的模型，1-甲基组氨酸的额外平方误差改善为9.40%，瓜氨酸为1.01%。分母是伙伴基线的预测误差，不能直接与42.31%或14.85%相减。提供测试伙伴读数使这成为条件信息检验，而非仅凭神经响应完成的化学解码。',
        '反向预测ADF时，两成分联合相对训练属均值的改善为22.36%，仅1-甲基组氨酸为21.39%，仅瓜氨酸为15.67%。加入瓜氨酸相对单项模型只再降低1.24%的误差；两个成分的比值方向已保留较多信息。各属样本少、部分近共线，A189和A300等影响点及所有删除敏感性结果保留在完整图册和原表中。'],evidence=['analysis/explorations/amino_neural_drivers_20261029/REPORT.md','analysis/explorations/adf_two_amino_information_20261029/REPORT.md'],plates=[]),
      dict(id='nonlinear-performance',title='连续误差与高低判别',claim='模型的连续误差、高低排序和固定阈值判别回答不同问题。当前13神经元联合预测两个候选成分时，岭回归的误差最低；ADF单独预测瓜氨酸时，树模型只有小幅且来源不一致的优势。',paragraphs=[
        '所有模型使用同一批52株留出预测评价。1-甲基组氨酸的13神经元RMSE为岭回归0.3335、随机森林0.3944、XGBoost 0.3861；瓜氨酸为0.8653、0.8772、0.8876。单位是相对log2读数。模型输入、基线和划分一致，但各自搜索空间不同，不能据此判定真实生物关系严格线性。',
        'ADF单独预测瓜氨酸的XGBoost RMSE为0.8528，岭回归为0.8621，随机森林为0.8540。XGBoost相对岭回归的株等权平方误差降低2.1%，只有S3来源改善；改为来源等权后反而增加0.6%。这一差异需要与逐来源和逐属图一起读。',
        '高低判别把“高于训练期同属均值”设为正类，阈值不由测试数据挑选。ADF预测瓜氨酸的岭回归AUC为0.885、AP为0.907，高于这次树模型；XGBoost在固定零阈值下的平衡准确率为80.1%。这不矛盾：整体排序、固定阈值和连续幅度误差并不等价；ROC及PR是连续预测的事后评价，不是重新训练的分类器。'],evidence=['analysis/explorations/adf_prediction_performance_20261029/REPORT.md','analysis/explorations/random_forest_amino_20261029/REPORT.md','analysis/explorations/xgboost_amino_20261029/REPORT.md'],plates=[]),
    ]
    history=[]
    rows=[
      ('population','早期群体探索','早期群体分析保留输入核对、单细胞候选、群体组合与化学预测。它们记录了问题如何收敛，也包含被后续解释修订的结果，因此每一组图都保留原日期和报告入口。','这些探索使用当时的特征、窗口、筛选规则和来源划分。图中数值可以作为该版本的计算记录，但不应与当前未分箱模板结果直接合并；旧报告中的主图或附图称呼只表示当时排版。','总体轴、单细胞及化学预测分别检验不同问题。应同时查看反例、留出对照和完整覆盖，不能只把成功候选当作当前结论。原始数据未在本次重新处理，历史结果也未被重估。'),
      ('representation','响应表示与时间结构','响应表示经历了窗口、分箱和SNR定义的比较。历史图同时保留共享时程模型、独立时程模型和未压缩响应，使读者可以区分幅度变化与模板未捕捉的时间结构。','trial级SNR、动物平均曲线SNR和当前1-s模板的输入单位不同。筛选后为零、没有记录和缺少可评分留出预测应分别处理；各版保留量、重建误差和距离矩阵不宜脱离定义比较。','早期响应结构分析支持细胞分别改变幅度带来额外跨动物信息，放开时程的平均收益较小且细胞间不同。这里的验证针对已有菌株和记录条件，不能直接外推到新菌株、新培养或新的刺激方案。'),
      ('chemical_neural','化学对应与近邻背景','化学近邻、配对背景和共变模式保留了总体距离之外的局部关系。历史结果包含候选复现不足、简化输入和非线性对照，完整收录这些结果可以判断哪些解释只在特定选择下成立。','不同阶段采用参考倍数变化或直接报告浓度，标准化与候选定义并不相同。不能把旧的分母分组、后来重新定义的化学family以及局部候选直接视为同一个变量；各目录的协议和结果表给出当时定义。','化学相近的菌株也可能有不同的神经时程；这说明测量到的化学距离不能完全决定神经距离。它既不定位缺失的具体分子，也不证明直接受体作用，图中候选仍需按原选择规则阅读。'),
      ('genus','菌属内外与独立模式','菌属内外距离和两种模态分别定义的模式提供了群体结构背景。两边分析不互相筛选，减少了展示选择的相互影响，但这种分析独立性不等于独立实验或外部验证。','属内与属间距离的比较保留单株属在外属参照中的位置。神经与化学横轴单位不同，分位范围是配对距离分布而非置信区间；多个菌株对共享菌株，不能把它们当作独立重复。','化学模块按当时的属均值标准化与聚类规则形成，神经模式单独中心化和排序。这里的历史结构为局部分析提供背景；后来的神经表示更新与PLS全局轴仍需查阅各自版本的输入与坐标定义。'),
      ('local_states','局部状态与可靠性','局部模型保留了未成功的第一神经方向解释，以及后来固定ADF与ASH对比的结果。两者检验的目标不同，不能把目标更换后的改善当作同一模型的独立复现。','Bacteroides的第一与第二神经方向方差接近，删样本时单轴可旋转，而二维平面相对稳定。子空间删除敏感性与跨动物重复性是两个问题：相对全数据平面稳定，并不能自动证明新动物的响应落在同一位置。','Bacteroides的固定ADF与ASH对比，以及Bifidobacterium的全神经配置目标，都保留完整神经背景和原化学选择。历史预测百分比只对应该版表示和基线；后来的1-s重拟合结果在当前图册中单独呈现。'),
      ('examples','菌株实例与展示版本','实例分析把总体距离展开到菌株、神经元和时间窗。所有保存的候选、反例和展示版本保留在此，便于核对局部故事依赖的样本和时间窗口，而不把某一示例当作整体规律。','这些例子按当时明确的化学近邻或展示规则选取，部分在查看既有响应后决定。曲线比较应同时看动物数、窗口和纵轴范围；个别神经元上的方向一致不意味着完整群体差向量同样稳定。','有些历史目录只剩图、表和生成记录，未找到可迁移的分析源码。这些输出仍可查看，但本册不会据图补写缺失的方法；完整清单保留文件路径，读者可回到相应记录核对可追溯程度。'),
      ('notebooks','Notebook输出与嵌入检查','Notebook中已经保存的图和文本输出也是现有分析记录。本册按文件与单元格提取这些输出，保留与独立导出图不完全相同的版本，补齐仅存在于交互检查中的结果。','这里只读取已保存的输出，没有运行单元格。相同像素的图与已有导出共享索引；不同渲染或不同参数的输出继续保留，因此Notebook页数不代表独立统计检验数量。每幅图可回查其单元格上下文。','早期HMDS和化学分块文件也列入索引。部分目录只有表格、模型或交互HTML，没有静态图；这些文件提供直接入口，未为了填充图册而重新拟合或编造可视化。当前源码与已执行副本不一致时，两份已保存输出均保留来源。'),
    ]
    for ident,title,claim,p1,p2 in rows:history.append(dict(id=ident,title=title,claim=claim,paragraphs=[p1,p2]))
    summary=dict(claim='现有结果从响应图谱和跨动物重复性，推进到化学距离、共同轴、局部状态和具体成分预测。解释时需要同时保留目标尺度、来源划分与评价基线：全局关联、属内增量和预测误差不是同一个量。本册按研究问题组织结果，并提供全部保存图表的来源索引。',takeaways=[
      '当前图谱覆盖106株、13类神经元；跨动物同株平均相似度为0.818。',
      'PLS来源留出相关均为正，但3/5折的测试均值基线R²为负。',
      '具体化学读数有探索性预测信息，候选选择与评价仍来自同一队列。',
      '历史表示、未改善结果及全部原始导出入口一并保留，不能混用各版指标。'])
    selected=[
      ('fig01_response_atlas.png','Reconstructed responses for 106 strains and 13 neuron classes. Fitting uses 0–39 s; display uses 0–24 s. Gray denotes missing values; screened zeros do not establish physiological absence.'),
      ('fig02_repeatability.png','Cross-animal cosine similarities after separate refitting in each half. Means are 0.8178 within strain and 0.4418 between strains. Splits overlap and strain pairs are dependent.'),
      ('fig03_global_chemical_neural.png','Pairwise chemical and neural distances under the saved 380-feature log2FC definition. Pairs share strains; these are descriptive associations, not independent replicates.'),
      ('fig04_independent_global_score_validation.png','Neural-independent chemical score under the saved internal validation. Amplitude and unit configuration use different target scales; gains refer to their respective training-mean baselines.'),
      ('source_refit_scatter.png','Five source-held-out PLS fits with training-only temporal templates and transformations. Every panel has its own learned coordinates; latent scores are not pooled across folds.'),
      ('fig04_independent_within_genus.png','Separately selected local chemical scores in Bacteroides and Bifidobacterium. Directions are fitted on the displayed data; shared limits do not make their coordinates identical.'),
      ('neuron_model_comparison.png','Chemical predictors of neural amplitudes compared using the saved held-out designs. Read each target and source-purging condition separately; neuron contributions need not be uniform.'),
      ('selected_chemical_readouts.png','The best primary endpoint/representation combination within each prespecified task. Gains use different baselines and were selected for display after comparison; all other results remain in the atlas.'),
      ('conditional_adf_information.png','Extra held-out error reduction from adding ADF to a genus-plus-partner model. The true partner chemical is available at test time. Source estimates share training data and are not independent replicates.'),
      ('model_error_comparison.png','Ridge, random forest and XGBoost evaluated on the same 52 held-out strains. Lower RMSE is better. Genus means provide the baseline; chemical panels use different scales.'),
    ]
    for c,(name,caption) in zip(chapters,selected):c['selected_name']=name;c['selected_caption']=caption
    # Integrate evidence-supported AGY review suggestions. Scope-confused or
    # hypothetical findings are documented separately, not silently accepted.
    chapters[3]['paragraphs'][-1]='四注释得分由神经目标参与选组，纯化学等权得分不使用神经选组；两者必须分别命名。四项学习流程在单位配置目标下的留一属平方误差改善为5.06%（株等权；属等权5.03%）。在有训练同属伙伴的90株配对子集中，于属均值基线上加入该得分反而增加1.15%的平方误差；神经模板与全局化学QC在这些内部验证中固定。'
    chapters[4]['paragraphs'][-1]=chapters[4]['paragraphs'][-1].replace('分母为该测试折均值的平方偏差','分母为测试折观测值围绕其均值的总离差平方和，分子为训练校准线在测试折上的平方误差和')
    chapters[3]['selected_caption']='Historical neural-independent chemical score (17 October 2026), under saved internal validation. Amplitude and unit configuration use different targets; squared-error reductions use their respective training-mean baselines.'
    chapters[4]['selected_caption']='Five source-held-out PLS fits with training-only templates, transformations and dashed calibration lines. Blue and orange denote training and held-out projections. Each fold has its own coordinates and axis ranges; latent scores are not pooled.'
    chapters[5]['selected_caption']='Separately selected local scores in Bacteroides (ADF minus ASH objective) and Bifidobacterium (13-coordinate SSE). Directions are fitted on displayed data; shared limits do not imply identical chemical variables or coordinates.'
    chapters[7]['claim']='全队列固定PLS坐标的协变主要位于菌属之间；具体化学读数则通过来源留出检验。糖类及衍生物相对指数有一定误差改善，但个体排序相关较弱；已知菌属后，氨基酸/肽类相对指数也保留探索性的增量信息。'
    chapters[7]['selected_caption']='Selected endpoint and representation combinations after comparing fixed candidates. Held-out squared-error reductions use the training mean for carbohydrates and the training genus mean for amino acids. Pooled correlations are 0.122 and 0.514; the latter includes genus intercepts.'
    chapters[8]['paragraphs'][-1]=chapters[8]['paragraphs'][-1].replace('加入瓜氨酸相对单项模型只再降低1.24%的误差','加入瓜氨酸相对1-甲基组氨酸单项模型的剩余误差只再降低1.24%（相对原基线净增加0.97个百分点）')
    chapters[9]['selected_caption']='Ridge, random forest and XGBoost on the same 52 held-out strains from 9 genera. Lower RMSE is better. Training genus means provide the baseline; chemical panels use different horizontal scales.'
    chapters[6]['plates']=[p for p in chapters[6]['plates'] if p['figures']]
    for p in chapters[6]['plates']:
        if p['id']=='c7-01':p['finding']+='这个长度比不是R²损失比例，各family的解释率不能相加。'
    def punctuation(x):
        if isinstance(x,dict):return {k:punctuation(v) if k not in {'path','id','evidence','aliases'} else v for k,v in x.items()}
        if isinstance(x,list):return [punctuation(v) for v in x]
        return x.replace('—','与') if isinstance(x,str) else x
    chapters=punctuation(chapters)
    result=dict(summary=summary,chapters=chapters,history=history)
    (OUT/'editorial.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    # Split review snapshots to stay below the AGY per-file limit.
    for i,(start,end) in enumerate([(0,4),(4,7),(7,10)],1):
        path=OUT/'review'/f'draft_{i}.json'
        if not path.exists():path.write_text(json.dumps(dict(summary=summary if i==1 else None,chapters=chapters[start:end]),ensure_ascii=False,indent=2)+'\n')
    if not (OUT/'review/draft_history.json').exists():(OUT/'review/draft_history.json').write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n')
    print('Wrote 10 current chapters, 7 historical sections and three review snapshots.')


if __name__=='__main__':create()
