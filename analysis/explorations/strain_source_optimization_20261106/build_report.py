"""Show frozen prediction outcomes first; keep metric comparisons as technical detail."""
from pathlib import Path
import json

import pandas as pd

OUT = Path(__file__).resolve().parent


def run():
    assert json.loads((OUT / 'verification.json').read_text())['status'] == 'PASS'
    summary = json.loads((OUT / 'result_summary.json').read_text())
    interpretation = json.loads((OUT / 'interpretation.json').read_text())
    metrics = pd.read_csv(OUT / 'metrics.csv').set_index(['scheme', 'model'])
    sources = pd.read_csv(OUT / 'strain_summary.csv')
    selection = pd.read_csv(OUT / 'selection_frequency.csv')
    dates = pd.read_csv(OUT / 'paired_date_metrics.csv', dtype={'date': str})
    missing = pd.read_csv(OUT / 'natural_missingness_metrics.csv')
    dropout = pd.read_csv(OUT / 'dropout_metrics.csv')
    checks = json.loads((OUT / 'verification.json').read_text())
    facts = json.loads((OUT / 'readable_facts.json').read_text())
    captions = json.loads((OUT / 'figures/readable_captions.json').read_text())
    interpretation['lead'] = ('给模型一条线虫的神经响应，让它在106株已知菌株中选出刺激来源。对同一批607条测试响应，'
        '旧方法认对213条，新方法认对252条：纠正70条旧错误，同时新增31条错误。'
        '下面直接查看实际预测，判断提升发生在哪里、还会错成谁，以及换日期后能否继续识别。')
    interpretation['takeaways'] = ['同样607条测试响应：旧方法认对213条，新方法认对252条。',
        '纠正70条旧错误，新增31条错误；324条仍然认错。',
        '每株等权的识别率由35.7%升至42.4%，提升并不均匀。',
        '六菌株检查中，新方法换动物认对40/69条，换日期仅11/69条。',
        '可进一步比较trial训练；2,696次trial仍来自49只动物，尚未运行该模型。']
    blocks = []
    def p(value): blocks.append(('p', value))
    def heading(identifier, value): blocks.append(('h2', (identifier, value)))
    def table(value): blocks.append(('table', value))
    def figure(value): blocks.append(('figure', value))
    def subheading(value): blocks.append(('h3', value))

    p(interpretation['lead'])
    p('数据范围：106株已知菌株、49只动物、9个记录日期。一次测试指“一只动物对一个菌株的平均响应”，'
      '已先平均该动物内的重复刺激。因此607条响应不等于607只独立动物，也不是607次单次刺激。'
      '图中Previous表示旧方法，Updated表示新方法；除专门注明的六菌株检查外，候选始终为106株。')
    heading('trial-unit', '用trial训练，仍可按整只动物测试')
    p('我倾向于比较trial作为模型输入的方案。当前先把同一动物、同一菌株的重复响应平均，得到607条输入；'
      '已有记录实际保留2,696次trial，每组1至8次、中位数4次，均来自同一批49只动物。'
      '改用trial可以保留重复间变化，但增加的是观测条数，没有增加独立动物数，也不能保证识别更好。')
    p('这里要分清三个单位：模型一次读入什么、训练和测试怎样分开、结果能推广到谁。'
      '如果问题仍是“新动物的一次响应能否识别菌株”，可以每次读入一个trial，同时把测试动物的所有trial、所有菌株响应整组留出。'
      '这两个选择并不冲突：输入用trial，防止动物信息跨训练和测试则用animal ID分组。')
    table(pd.DataFrame([
        {'想回答的问题': '一只新动物的单次刺激能否识别', '模型输入': '单个trial', '训练／测试边界': '整只动物的全部trial一起留出'},
        {'想回答的问题': '已标定的同一只动物，下次还能否识别', '模型输入': '单个trial', '训练／测试边界': '可同动物，按后续刺激或时间区块留出'},
        {'想回答的问题': '换一个记录日期还能否识别', '模型输入': '单个trial或预先规定的平均', '训练／测试边界': '整个日期的全部动物一起留出'}]))
    p('同一动物的trial随机分到训练和测试两边，可以用于研究已见动物内的重复识别，但不能据此声称能识别新动物。'
      '同一动物共享的状态或记录特征可能使分数偏乐观；重复刺激还可能有顺序关联，因此“下一次刺激”的问题更适合按时间或刺激区块检查。'
      '分组验证原则来自scikit-learn交叉验证文档；重复观测不等于独立重复的统计问题见Lazic（2010）。')
    p('trial训练有机会让模型看到单次响应的波动，而提前平均会把这些变化合并；另一方面，平均也能降低噪声，'
      '所以目前只能提出候选，不能预告trial一定胜出。公平比较应固定留出的动物、候选菌库、特征和测试输入，'
      '让trial训练与平均响应训练都预测同一批留出的单trial；原来的“平均训练、平均测试”成绩单独保留。')
    p('实际构造trial时，可用日期、动物编号和segment_index对齐同一次刺激的神经元，再形成神经元×时间输入；'
      '缺失神经元照实保留，不能把不同刺激的神经元任意拼成一次响应。训练中还应控制每株、每只动物的贡献，'
      '避免trial更多的动物自动占更大权重。调参数、填补和特征学习同样只能使用训练动物。')
    p('若采用trial方案，最直接的输出是“真实菌株×预测菌株”的单trial混淆矩阵，以及每只留出动物的trial答对答错图；'
      '汇总时同时保留每株、每动物的结果，不能把2,696次trial当作2,696个独立动物来缩小不确定性。'
      '本节是方法判断，trial模型尚未运行；下文所有已完成的数值仍来自动物平均响应。')
    heading('outcomes', '实际结果：多认对了39条，仍有355条认错')
    p('每次测试都把一整只动物留出，模型学习时看不到这只动物的任何响应。'
      '旧方法和新方法回答完全相同的607道“这来自哪株菌”的问题；新方法净增加39条正确预测，'
      '但252条正确仍少于355条错误，当前识别效果还有明显限制。')
    p('读图：纵向是旧方法答对还是答错，横向是新方法答对还是答错。每格数字是实际响应条数。'
      '左下角70条代表纠正旧错误，右上角31条代表新增错误；右下角324条则说明两种方法都没认对。'
      '对比这些变化，比只看总分上升更能看清改进的代价。')
    figure('readable_01_changed_decisions')
    p('这些图先直接数次数：213/607为35.1%，252/607为41.5%。科学比较仍沿用每株等权的主指标，'
      '即35.7%和42.4%。因为不同菌株的测试次数不相同，两种算法略有差别；本次只改展示，'
      '没有重新训练模型，也没有替换原来的评分标准。')
    heading('confusion', '混淆矩阵：真实是哪株，模型错认成哪株')
    p('混淆矩阵把预测答案按菌株排列。纵轴True source是真实刺激来源，横轴Predicted source是模型给出的答案。'
      '沿着一行看，就能找到同一菌株被认成了哪些来源；落在同名行列交点、也就是带框对角线上的数字，才是认对的次数。')
    p('为了把每个格子看清，这里完整展示最早记录日期2026-03-11的13株、52条测试响应，每株4只动物。'
      '选择规则只按日期先后，不按效果挑选。模型仍在106株中作答；其余93株的错误答案全部归到Other列，'
      '没有把图外错误删掉。颜色越深，次数越多；空格是0次。')
    figure('readable_02_confusion_updated')
    p('例如，找到A237这一行：A241列的3表示4条A237响应中有3条被错认成A241；'
      'Other列的1对应另1条被认成A093；对角线为空，说明本次4条都没认对。'
      'A236与A238也各有2/4条被认成对方。图中可以直接读出错误方向，而不只是知道分数偏低。')
    p('下面是旧方法对同一批响应的答案，行列顺序与颜色刻度完全相同。这个日期认对的条数由15/52变为17/52。'
      '只比较这一天不能代表全部106株；它用于示范读图。后面的完整逐株结果保留所有日期和所有测试响应。')
    figure('readable_03_confusion_previous')
    heading('examples', '同一只动物的答案，究竟改对了还是改错了')
    p('下面直接列出模型输出的菌株编号，每行是一只测试动物，每列是一种方法。蓝色表示答案与真实来源一致，'
      '浅橙色表示认错；格子里的编号就是实际答案，不是分数或概率。两个例子分别展示改善和退步，'
      '不把它们当作全部菌株的代表。')
    p('选择规则：取本次逐株识别率提升最大和下降最大的来源；提升并列时取编号较小者，因此展示A241与A296，'
      '并保留两株全部测试动物。A241由1/4条认对变成3/4条；A296由6/7条认对变成3/7条，'
      '同一次方法更新对不同菌株可以产生相反影响。')
    figure('readable_04_actual_examples')
    p('A241的w1和w4从错误答案改成A241，w2仍被认成A237。A296的w1至w4则从正确答案变成A290或A302，'
      '虽然w7被纠正，仍不足以抵消这4条新增错误。每株只有少量动物，这些是本轮测试事实，'
      '还不足以断言某株菌始终容易识别或某两株在生物学上等价。')
    heading('date-matrices', '换一只动物，与换一个记录日期，效果差多少')
    p('这一对矩阵回答另外一个问题：同样的菌株，如果整个测试日期都没有参加训练，模型还认得出来吗？'
      '只能用跨日期重复测量的6株来检查，共69条响应、30只动物、5个日期。这里候选只有6株，'
      '所以不能把这些分数与106株任务直接比较。')
    p('读图方式与前面相同，六个候选全部显示，两张图共用0到14次的颜色刻度。'
      'New animal表示只留出测试动物，训练中还可能包含同日期其他动物；New recording date表示'
      '把测试日期的全部动物都留出。新方法分别认对40/69条和11/69条，换日期后大量答案离开正确的对角线。')
    figure('readable_05_six_animal')
    figure('readable_06_six_date')
    p('六株均属Bacteroides，每株仅在两个日期出现。留出整个日期也减少了训练参考数据，因此下降不能全归因于日期本身。'
      '上一轮固定训练量的对照也曾出现跨日期下降，本次没有重做。记录日期不等同于已确认的独立培养批次，'
      '结果也不能据此判定是哪种实验因素造成变化。')
    heading('all-responses', '106株全部展开：每个色格都是一次实际测试')
    p('下面四张连续图按菌株编号列出全部106株，607条响应各出现一次。每行是一个菌株；'
      '左侧“旧正确数/测试数 → 新正确数/测试数”给出实际次数；每个色格对应同一条响应在新旧两种方法下的结果。'
      '它们是完整检查图，用来逐株查看提升是否集中在少数来源。')
    p('读颜色：深蓝色为两种方法都认对，青色为新方法纠正的旧错误，橙色为新方法新增的错误，灰色为两种方法都认错。'
      '白色只是没有更多测试记录，不表示失败。每行内部按日期、动物编号排序；不同菌株的同一列不代表同一只动物。')
    for filename in facts['atlas_files']:
        figure(filename)
    p('按每株等权的识别率比较，46株提高、17株下降、43株不变；一次也没认对的来源由21株减少到10株。'
      '按动物分别看，24只提高、11只下降、14只不变。整体增益与部分来源退步同时存在，'
      '因此需要把青色和橙色一起看，不能只挑改善最大的菌株。')

    heading('primary', '技术说明：如何评分、选方法和提取特征')
    p('Top-1指模型首选答案是否正确；Top-5指真实来源是否进入前五候选，不代表已经精确认出。'
      '主评分先算每个来源在各日期的认对比例，在来源内对日期等权，再对全部来源等权。'
      '这样不会让测试次数较多的菌株主导总分，也解释了为什么它与前面直接数次数的比例不同。')
    p('外层共49折，每次整只动物的全部来源和神经元记录都留出。其余动物在每个日期内分成3组做内层验证，'
      '只用内层结果选择时间特征、分类器和参数；最后在全部外层训练动物上重拟合。所有折的候选库都是106个来源。'
      '主指标先对同一来源的日期等权平均，再对来源等权平均；均匀猜测的Top-1为0.94%。')
    labels = {'fixed_bins5': '原基线：5 s 时间分段＋自动收缩 LDA', 'nested_all': '主方法：全部63个候选内选',
              'nested_binned': '诊断：只在时间分段中内选', 'nested_lowrank': '诊断：只在学习时间基中内选',
              'nested_meanfill': '诊断：只在均值填补模型中内选', 'nested_observed': '诊断：只在观测坐标模型中内选'}
    table(pd.DataFrame([{'比较': label, 'Top-1': f'{metrics.loc[("animal", name), "correct"]:.1%}',
        'Top-5': f'{metrics.loc[("animal", name), "top5"]:.1%}',
        '限当天候选 Top-1': f'{metrics.loc[("animal", name), "within_date_correct"]:.1%}'} for name, label in labels.items()]))
    p(interpretation['primary'])
    p('四个受限候选集是提前指定的诊断，主结果始终是“全部63个候选内选”。Top-5表示真来源进入前五候选，'
      '不是精确识别。限定当天候选改变了问题，不能把它解释为已去除日期影响。由于本队列此前已经探索过，'
      '这仍然是探索性方法改进，嵌套验证不能替代独立新实验。')
    subheading('时间特征与缺失处理')
    p('时间分段就是把每个神经元40秒的响应切成若干段，保留各段的平均响应。时间基则用少量由训练数据学习的曲线形状来概括响应。'
      '整体RMS归一化是用单条响应的整体强度作缩放，减少绝对强弱的影响。LDA根据各菌株的平均特征和共同变化范围进行分类，'
      '收缩用于稳定协方差估计；岭分类器则使用正则化约束分类权重。')
    p('候选特征包括每神经元4、8、20个时间段，以及仅由训练数据学习的2、3、5个时间基；另检验5 s时间段除以单条响应整体RMS。'
      '时间基来自训练来源×日期的动物均值，来源等权、日期在来源内等权，不用测试标签作门控。归一化只检验整体强弱的影响，并未验证浓度不变性。')
    p('分类器比较自动／0.5／0.9收缩的LDA，以及三档正则化的岭分类器。对LDA还增加观测坐标评分：'
      '测试时只取真正测到的神经元所对应的类均值和共享协方差，比较所有来源。训练阶段依然使用训练均值填补，'
      '所以它没有消除训练缺失造成的协方差偏差。所有标准化和填补参数都在对应训练折内拟合。')
    p(interpretation['features'])
    shown = selection[['candidate', 'n_features', 'n_outer_folds']].rename(columns={
        'candidate': '内层选中的组合', 'n_features': '特征维数', 'n_outer_folds': '49个外层折中的次数'})
    table(shown)
    fixed = [('fixed_bins10', '10秒分段'), ('fixed_bins5', '5秒分段'), ('fixed_bins2', '2秒分段'),
             ('fixed_bins5_unit', '5秒分段＋整体强度归一化'), ('fixed_basis2', '2个训练时间基'),
             ('fixed_basis3', '3个训练时间基'), ('fixed_basis5', '5个训练时间基')]
    table(pd.DataFrame([{'固定时间特征': label, 'Top-1': f'{metrics.loc[("animal", name), "correct"]:.1%}'}
                        for name, label in fixed]))
    p('上表统一使用自动收缩LDA，用于理解时间表示的影响；不能再挑表中最高值作为未经选择偏差影响的最佳模型性能。'
      '主方法的外层成绩评价的是完整的选型程序，而不是一个在所有动物上永远固定不变的参数组合。')
    heading('paired', '技术说明：逐日期检查与菌株间差异')
    paired = interpretation['paired'].split('。', 2)
    p('。'.join(paired[:2]) + '。')
    p(paired[2])
    d = dates.copy()
    d.columns = ['日期', '原基线', '嵌套选型', '差值']
    for column in ('原基线', '嵌套选型'): d[column] = d[column].map(lambda v: f'{v:.1%}')
    d['差值'] = dates.difference.map(lambda v: f'{v * 100:+.1f} pp')
    table(d)
    p('上表差值以百分点（pp）表示。日期之间的来源面板不同，不能把每个日期的差异都归因为技术批次。每个来源只有4–14只动物，'
      '本轮零召回或高召回都不能直接解释为普遍不可识别或稳定成功。逐株表保留所有并列的最大错误去向。')
    heading('transfer', '技术说明：跨日期与缺失检查的完整数值')
    p(interpretation['transfer'])
    table(pd.DataFrame([{'留出方式': label,
        '原基线 Top-1': f'{metrics.loc[(scheme, "fixed_bins5"), "correct"]:.1%}',
        '嵌套选型 Top-1': f'{metrics.loc[(scheme, "nested_all"), "correct"]:.1%}'}
        for scheme, label in [('six_strains_animal', '整只动物'), ('six_strains_date', '整记录日期')]]))
    p('这项检查只有6个跨日期重复来源、69条响应、5个日期，全部来源为Bacteroides。每个外层动物／日期折都重新内选，'
      '内层仍按动物分组；只有两个日期／来源的设计不足以在内层稳定调出真正跨日期最优模型。'
      '留出日期同时减少训练量。上一轮已另做相同训练量的日期对照，本轮没有把这两个问题混为一谈。')
    p(interpretation['missing'])
    rows = []
    for coverage in ['Complete (13 neurons)', 'Incomplete (<13 neurons)']:
        subset = missing[missing.coverage.eq(coverage)].set_index('model')
        rows.append({'原始测试记录': '13神经元完整' if coverage.startswith('Complete') else '神经元不完整',
            '记录数': int(subset.iloc[0].n_predictions), '涉及来源数': int(subset.iloc[0].n_strains),
            '原基线 Top-1': f'{subset.loc["fixed_bins5", "correct"]:.1%}',
            '嵌套选型 Top-1': f'{subset.loc["nested_all", "correct"]:.1%}'})
    table(pd.DataFrame(rows))
    p('上述自然缺失分组的来源构成不同，不能把两组差值解释为缺失的因果效应。控制删除检查则固定同一批210条完整测试记录，'
      '随机删去2或4个神经元，每条记录各20次，两方法使用相同删除模式，且不重拟合或重新选参数。随机删除仍不能代表真实缺失的全部机制。')
    table(pd.DataFrame([{'随机删除神经元数': count,
        **{label: f'{dropout.loc[dropout.dropped.eq(count) & dropout.model.eq(name), "correct"].iloc[0]:.1%}'
           for name, label in [('fixed_bins5', '原基线 Top-1'), ('nested_all', '嵌套选型 Top-1')]}}
        for count in (0, 2, 4)]))
    heading('boundaries', '当前结论的边界与核验')
    p(interpretation['recommendation'])
    p('本轮聚焦单动物识别，没有把旧的固定训练量、多动物平均曲线与新的单动物留出分数直接相接。'
      '也没有验证未知来源拒识、混合物、浓度迁移或跨培养批次的稳定性。分类分数没有做概率校准。'
      '共享训练动物的交叉验证折和重复随机删除不能视作独立重复实验，因此不提供据此计算的显著性或置信区间。')
    p(f'核验通过：{checks["outer_folds"]}个外层折、{checks["split_audits"]}个内外层划分、'
      f'{checks["inner_candidate_results"]:,}个内层候选结果和{checks["inner_selections"]}个选择记录。'
      '旧5 s基线在106来源任务和6来源动物／日期任务中均逐条重现；已独立重算选型、预测排名和汇总指标。'
      '时间基以独立协方差特征分解核验，控制删除的零删除结果与原始外层预测一致。输入和分析代码哈希核验通过，另有5项科学约束测试。')
    p('本次展示直接读取已保存的预测结果，把607条响应逐条配对，重新核对混淆矩阵的行和、正确对角线和完整逐株图的覆盖。'
      '图中的次数没有改写原来的每株等权指标；全部原始数据、模型代码和预测文件保持不变。本次没有重新拟合模型。')

    from render_kami import render
    render(blocks, sources, captions, interpretation, summary)


if __name__ == '__main__':
    run()
