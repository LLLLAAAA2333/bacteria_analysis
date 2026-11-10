"""Fill the installed Kami template with the checked, continuous-reading report."""
from pathlib import Path
import base64
import hashlib
import html
import json
import os
import subprocess
import sys

import pandas as pd
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT / 'poster/src'))
from poster_analysis import strain_trial_methods as tm

task_codex_root = Path(os.environ.get('CODEX_HOME', str(Path.home()/'.codex')))
RUNTIME = str(task_codex_root/'runtimes/learn-visually/bin/python')
BUILDER = str(task_codex_root/'skills/learn-visually/scripts/build_lesson.py')
KAMI = str(task_codex_root/'skills/kami/scripts/build.py')
TITLE = '单条 trial 能认出菌株吗'
FEATURE_CN = {'amplitude': 'Amplitude', 'bins5': '5秒分段', 'full': '全部时间点'}


def table(frame, classes='kami-table'):
    return '<div class="table-wrap">' + frame.to_html(index=False, border=0, escape=True, classes=classes) + '</div>'


def assemble():
    data = json.loads((OUT / 'report_data.json').read_text())
    interpretation = json.loads((OUT / 'interpretation.json').read_text())
    manifest = json.loads((OUT / 'manifest.json').read_text())
    checks = json.loads((OUT / 'verification.json').read_text())
    assert manifest['status'] == 'completed' and checks['status'] == 'PASS'
    metrics = pd.read_csv(OUT / 'metrics.csv').set_index('model')
    sources = pd.read_csv(OUT / 'report_source_outcomes.csv')
    examples = pd.read_csv(OUT / 'report_actual_examples.csv')
    selection = pd.read_json(OUT / 'selected_candidates.json')
    warning_table = pd.read_csv(OUT / 'warnings.csv')
    grid = json.loads((OUT / 'candidate_grid.json').read_text())
    captions = data['captions']
    blocks = []
    def h(title): blocks.append(('h', title))
    def p(value): blocks.append(('p', value))
    def fig(name): blocks.append(('fig', name))
    def tab(value, cls='kami-table'): blocks.append(('table', (value, cls)))

    h('模型这次要回答什么')
    p('给模型一只未参与训练的动物所产生的一条trial响应，让它从106个已知菌株来源中选一个答案。一次trial是一次实际刺激，包含同时记录到的神经元随时间变化的响应；模型不知道这条响应的菌株标签，也不接收日期或动物编号作为输入。')
    p('共有2,696条trial、49只动物、106个菌株来源，分布在9个记录日期。一个动物与一个菌株的组合有1至8条trial，中位数为4条；每条实际观测到6至13类神经元，可用的左右侧已在上游平均。测试时整只动物一起拿走：该动物的所有菌株、所有trial都不进入训练，也不参与调参数。')
    p('因此，trial是模型每次接收的输入单位，动物是检验能否推广的隔离单位。把输入改成trial并没有把49只独立动物变成2,696只动物。本报告的混淆矩阵和答对数量按真实trial计数；主要识别率另外给动物、日期和菌株等权，避免重复次数较多的一组占据更大权重。')
    tab(pd.DataFrame([
        ['Amplitude',13,'每个神经元用一个带符号幅度描述；时间模板只从训练动物学习。'],
        ['5秒分段',104,'13类神经元，每类保留8段响应均值；未观测坐标为空。'],
        ['全部时间点',520,'13类神经元，每类保留0至39秒的40个逐秒值；未观测坐标为空。']], columns=['输入','特征数','保留的内容']))
    p('三种输入来自完全相同的trial，也使用完全相同的训练、测试动物。Amplitude沿用项目的模板投影定义，不是峰值、绝对值或40秒均值；正负号表示与模板同向或反向。三种输入均保留响应大小，不做逐trial的幅度归一化。下图横轴是秒数，纵轴是荧光相对基线的变化；蓝线为逐秒响应，棕色阶梯为5秒均值，绿色虚线为幅度与模板的重建。')
    fig('representation_example')
    p(f'下面逐条列出按日期、动物编号、刺激段编号排序的前12次测试，全部来自动物{examples.animal_id.iloc[0]}。各输入列中的算法仅在其训练动物内部选择；“联合选择”允许同时选择输入与算法。“对／错”直接比较该格答案与真实来源。这里按时间顺序展示，未挑选效果较好的示例。')
    actual = pd.DataFrame({'刺激段':examples.segment_index, '真实来源':examples.sample_id})
    for feature in tm.FEATURES:
        key = f'select_{feature}'
        actual[FEATURE_CN[feature]] = [f'{a}（{"对" if c else "错"}）' for a,c in zip(examples[key],examples[key+'_correct'])]
    actual['联合选择'] = [f'{a}（{"对" if c else "错"}）' for a,c in zip(examples.all_methods,examples.all_methods_correct)]
    tab(actual, 'kami-table compact answer-table')
    good, bad = data['first_examples']['correct'], data['first_examples']['incorrect']
    p(f'为说明一次答对与答错的含义，联合选择中按时间顺序最早答对的一条是{good["date"]}、{good["worm_key"]}、刺激段{good["segment_index"]}：真实为{good["sample_id"]}，答案也是{good["predicted"]}。最早答错的一条是{bad["date"]}、{bad["worm_key"]}、刺激段{bad["segment_index"]}：真实为{bad["sample_id"]}，模型却答成{bad["predicted"]}。这两个示例按答题状态分别取最早记录，不代表总体比例。')

    h('换一种输入，哪些答案真的变了')
    p(interpretation['feature_claim'])
    p('为了比较输入而不把算法预先固定在某一家，Amplitude、5秒分段和全部时间点各自在训练动物中选择自己的算法与参数。然后对同一只被留出的动物作答。联合选择进一步让训练数据决定用哪一种输入。下表的测试数量完全相同，任何一列都没有挑选较容易的动物或菌株。')
    score_rows = []
    for model, name in [(f'select_{f}', FEATURE_CN[f]) for f in tm.FEATURES] + [('all_methods','联合选择输入与算法')]:
        r=metrics.loc[model]
        score_rows.append([name,f'{int(r.n_correct):,} / 2,696',f'{r.micro_accuracy:.1%}',f'{r.correct:.1%}',f'{r.top5:.1%}'])
    tab(pd.DataFrame(score_rows,columns=['程序','答对trial数','按trial直接计分','等权识别率','等权Top-5']))
    p('等权识别率的算法是：先算每只动物接受某菌株时有多少比例的trial答对，再平均同一天的动物，接着对同一菌株的日期平均，最后让106个菌株各占相同权重。因此它不必等于“答对trial数除以2,696”。Top-5表示唯一真实菌株是否进入五个备选答案，不能解释为从混合样本中找出了五种细菌。')
    fig('paired_trial_changes')
    p(interpretation['paired_claim'])
    p('上图每个数字都来自同一批trial的成对比较。行表示更换输入之前答对还是答错，列表示更换之后的结果；右上角是纠正的错误，左下角是新产生的错误。对角线则是两次都对或两次都错。它能说明净改善背后是否也有退步，不把不同方法各自的总分当成同一组答案。')

    h('混淆矩阵：真实菌株被认成了谁')
    p('为了让每个来源编号与计数都能读清，这里展示时间最早的完整记录日：20260311的13个菌株、4只动物、253条trial。选择规则是最早日期，并非最高成绩。三幅图都显示同一组测试响应，模型作答时的候选库仍然包含全部106个菌株。')
    p('每行是实际给予的菌株，每列是模型回答的菌株。格中的数字是trial条数，颜色表示这一行中有多少比例落入该格；绿色边框圈出正确答案的位置。Other收纳被答成这13个菌株以外来源的所有情况，空白格表示零条。行名后的n是该菌株在这一天的测试trial总数。')
    for feature, panel in zip(tm.FEATURES, data['panels']):
        fig(panel['figure'])
        p(f'{FEATURE_CN[feature]}在这个日期的253条trial中答对{panel["correct"]}条，另有{panel["other"]}条被答成图外来源。这个局部面板以外还有{panel["omitted_trials"]:,}条trial，其中{panel["omitted_errors"]:,}条答错；这些记录没有从总体评分或后面的完整逐株表中删除。局部矩阵用来查看错误方向，不代表所有日期的表现。')
    p('某两个菌株互相被认错，只能说明这套特征与模型在当前数据中难以区分它们。它既可能来自相似响应，也可能受动物差异、观测缺失、测量噪声或实验条件影响；不能把混淆直接当成两者生物学等价，或据此判断它们在混合物中必然无法区分。')

    h('16类方法在三种输入下的完整对照')
    p(interpretation['method_claim'])
    p('下面每行是一类分类方法，三列分别是Amplitude、5秒分段和全部时间点。每根横条都对应2,696条测试trial：绿色为答对，浅棕色为答错，条末数字是答对条数。相同方法在三种输入下使用相同的参数候选；每次测试前，仅在训练动物内部选择该方法的参数。')
    fig('method_correct_counts')
    p('随后给出按动物、日期和菌株等权的完整数值，单元格依次是“只猜一个答案的识别率／真实菌株进入前五名的比例”。这些分数与上图的原始条数计分方式不同。表中最高的一格只是这批外层测试的事后比较；若看完这个表再选该格，不能把同一个分数当成独立验证后的最终性能。')
    rows=[]
    for family, labels in tm.FAMILIES.items():
        row=[labels[0]]
        for feature in tm.FEATURES:
            m=metrics.loc[f'{family}__{feature}'];row.append(f'{m.correct:.1%} / {m.top5:.1%}')
        rows.append(row)
    tab(pd.DataFrame(rows,columns=['方法','Amplitude','5秒分段','全部时间点']), 'kami-table compact')
    p('这16类覆盖了线性判别与回归式分类、线性和非线性支持向量机、邻近样本方法、概率模型、树与集成树、小型神经网络。它们代表常见的不同建模思路，但没有穷尽全部机器学习方法，也没有为每一家搜索所有特征工程与参数。因此结果描述本次设定下的表现，不能当作某一算法家族的能力上限。')

    h('每个菌株和每个记录日的实际结果')
    p('下表保留全部106个菌株来源，按来源编号排序。动物数是该菌株参与测试的独立动物数量，trial数是所有输入共享的计数分母；四列答对数分别来自三种固定输入的训练内选型，以及允许输入和算法一起选择的程序。这里直接给出整数，便于看清一个高比例背后究竟有多少观测。')
    p('错误去向列对应联合选择，按错误条数从多到少展示前两个来源；并列时按来源编号排序。“其余”给出未逐一列出的错误总条数，因此每行的错误都被计入。这些是单条trial的结果，不是先在同一动物内多数投票，也不是把多只动物平均后再作答。')
    p(interpretation['source_claim'])
    rows=[]
    for r in sources.itertuples():
        errors=r.leading_errors + (f'；其余 {r.other_errors}' if r.other_errors else '')
        rows.append([r.sample_id,r.animals,r.trials,int(r.select_amplitude),int(r.select_bins5),int(r.select_full),int(r.all_methods),errors])
    tab(pd.DataFrame(rows,columns=['来源','动物','trial','Amp对','5s对','全点对','联合对','联合选择的错误去向']), 'kami-table compact source-table')
    p('下面按记录日期展开同一批预测。日期只是分组显示条件，没有作为模型输入；但不同日期包含的来源组成、观测条件和缺失神经元可能不同，所以读出日期相关特征仍可能间接帮助分类。这里测试的是同一记录日仍有其他动物参与训练时的新动物识别，不是把整个日期留出后的跨日识别。')
    day=pd.read_csv(OUT/'report_date_outcomes.csv',dtype={'date':str}).set_index(['date','model'])
    rows=[]
    for date in sorted(day.index.get_level_values('date').unique()):
        rows.append([date]+[f'{int(day.loc[(date,m),"correct"])} / {int(day.loc[(date,m),"trials"])}' for m in [f'select_{f}' for f in tm.FEATURES]+['all_methods']])
    tab(pd.DataFrame(rows,columns=['日期','Amplitude','5秒分段','全部时间点','联合选择']), 'kami-table compact')

    h('参数怎样选择，结果有哪些技术边界')
    p('外层轮流拿走49只动物中的一只。剩余48只动物内部再分成三组，所有trial随动物移动，并按日期平衡分组。每个候选先在内部验证中评分，之后才用全部外层训练动物重新拟合，再对那只从未参与选型的动物作答。三种输入与所有算法共享这些完全相同的内外层划分。')
    p('Amplitude需要从数据学习时间模板，所以每一次内层和外层拟合都重新学习模板。拟合模板前先在训练动物内部平均重复trial，再按既有的SNR至少0.5、每个条件至少两只动物的规则学习每个神经元的形状。分类器仍然接收单条trial。5秒分段与全部时间点无需学习时间模板，三种输入的标准化和缺失值填补都只使用训练数据。')
    p('训练时保留全部trial，没有按动物重新加权，因此重复次数多的动物仍贡献更多训练行；等权处理用于内部选型目标和报告的主要评分。观测坐标LDA在测试时只使用实际测到的坐标，其余方法用训练均值填补缺失。这项处理差异属于本次方法定义，不能把它造成的差别全部归因于分类器名称。')
    explain = {
        'observed_lda':'比较来源的平均模式与共同变化，只评分实际测到的坐标。',
        'lda':'同样学习线性判别，测试缺失坐标用训练均值填补。',
        'ridge':'用带惩罚的线性分数，为每个来源打分。',
        'logistic':'用线性组合估计各来源的相对概率。',
        'linear_svm':'用线性分界面分开来源，采用成对分类。',
        'rbf_svm':'允许弯曲的分界面，采用成对分类。',
        'centroid':'找与各来源平均响应最接近的一个。',
        'knn':'查找最相似的训练trial，按距离投票。',
        'naive_bayes':'分别拟合特征分布，按条件独立假设组合证据。',
        'qda':'允许每个来源有不同的协方差，用收缩限制不稳定估计。',
        'tree':'逐步按某个特征的阈值分支，给出来源。',
        'forest':'多棵随机采样的树共同投票。',
        'extra_trees':'进一步随机化分割阈值，让多棵树共同投票。',
        'hist_boost':'连续加入小树，逐步纠正训练误差。',
        'xgboost':'用带正则化的梯度提升树逐步纠错。',
        'mlp':'用一至两层隐藏单元学习非线性的分类分数。'}
    settings=[]
    for family, labels in tm.FAMILIES.items():
        options=[s['params'] for s in grid if s['family']==family and s['feature']=='amplitude']
        settings.append([labels[0],explain[family],'; '.join(', '.join(f'{k}={v}' for k,v in spec.items()) or '无可调候选' for spec in options)])
    tab(pd.DataFrame(settings,columns=['方法','如何给出答案','每种输入相同的参数候选']), 'kami-table compact settings-table')
    p('LDA使用均匀来源先验；支持类别权重的模型使用类别平衡权重，近邻保留标准距离投票。随机森林与Extra Trees各160棵树；直方图提升50轮、XGBoost 60轮，学习率均为0.1。MLP采用lbfgs，最多1,200次迭代；逻辑回归最多1,500次。线性SVM使用SVC线性核，与RBF SVM同为libsvm成对分类，其容差为默认的0.001。')
    p('线性SVM的实现选择来自训练集耗时检查：原LinearSVC的全时间点求解持续数分钟，另一设置达到1,000次迭代仍未收敛；SVC线性核在同一训练子集约0.6秒收敛且无警告。它的损失函数和多分类策略与LinearSVC不同，本报告不把两者说成数值等价。调整发生在读取任何外层成绩之前，保留了停止运行的记录并从头重跑。')
    p(interpretation['warning_claim'])
    if len(warning_table):
        warning_table['family']=warning_table.candidate.map({r['candidate']:r['family'] for r in grid})
        warning_table['feature']=warning_table.candidate.map({r['candidate']:r['feature'] for r in grid})
        summary=warning_table.groupby(['family','feature','stage']).size().rename('警告记录数').reset_index()
        summary['family']=summary.family.map({k:v[0] for k,v in tm.FAMILIES.items()})
        summary['feature']=summary.feature.map(FEATURE_CN)
        summary.columns=['方法','输入','拟合阶段','警告记录数']
        tab(summary,'kami-table compact')
    p('若多个来源的分数在绝对差1e-10内并列，按来源编号从小到大给出唯一答案；内部选型与外层评分使用相同规则。另保存随机打破并列时的期望识别率，用作敏感性检查。模型给出的分数没有统一进行概率校准，不能把不同算法的数值大小直接比较为“信心”。')
    p(interpretation['tie_claim'])
    chosen=pd.read_csv(OUT/'report_global_selections.csv')
    chosen['family']=chosen.family.map({k:v[0] for k,v in tm.FAMILIES.items()})
    chosen['feature']=chosen.feature.map(FEATURE_CN)
    chosen.columns=['联合选择采用的方法','输入','外层轮次数']
    tab(chosen,'kami-table compact')
    p(f'以上选择次数合计49次，每次只根据那一轮的训练动物确定。102个候选设置覆盖16类算法与三种输入；最终保存52组完整测试预测，共{manifest["n_predictions"]:,}条。这里没有独立的新培养批次或确认性测试集，也没有把反复使用的动物、trial或交叉验证轮次当成独立样本计算显著性。')

    h('这些结果对 demix bacteria 意味着什么')
    for text in interpretation['demix_paragraphs']: p(text)
    tab(pd.DataFrame([
        ['已知单菌来源识别','一条trial能否在106个已知标签中选对一个','本次已测；结果见三种输入与16类方法的相同动物测试。'],
        ['未知来源与拒识','样本不在库中时，是否能承认不知道','未测；当前分类器必须在已知标签中选择。'],
        ['混合成分识别','同一份混合物里有哪些来源同时存在','未测；Top-5命中不能替代混合标签验证。'],
        ['混合比例或浓度','各成分占比或绝对浓度是多少','未测；Amplitude系数不是菌株浓度。'],
        ['跨日期与培养批次','换日期或重新培养后能否维持效果','本次整动物留出不能回答；多数来源只有一个记录日。']],
        columns=['问题','需要预测什么','本次证据范围']))
    p('本次结果属于既有数据的探索性比较。49只动物被反复用于不同训练组合；100个菌株只在一个日期出现，每个日期有11至13个来源，因此日期、来源组成与技术背景的影响难以完全拆开。不能仅凭高于106类均匀乱猜的0.94%就断言已经获得可跨批次使用的菌株专属信号。')

    references = [
        '数据：trial_curves.parquet、trial_design.csv与项目既有动物平均响应缓存；分析日期2026-11-07。',
        '方法：scikit-learn官方文档，Nested versus non-nested cross-validation、Classifier comparison、Linear and Quadratic Discriminant Analysis、SVC、Ensemble methods、MLPClassifier；查阅日期2026-11-07。',
        '方法：XGBoost官方Parameter文档；查阅日期2026-11-07。实际运行版本以本报告版本记录为准。',
        '可复核文件：PROTOCOL.md、candidate_grid.json、split_audit.csv、selected_candidates.json、predictions.parquet、source_metrics.csv、warnings.csv、verification.json。',
        '每轮证据：folds内保存内层正确性矩阵、全部候选来源分数、模板、分组成员与拟合警告；原始数据未改写。']
    version=manifest['versions']
    p(f'运行版本：Python {version["python"]}，NumPy {version["numpy"]}，pandas {version["pandas"]}，scikit-learn {version["sklearn"]}，XGBoost {version["xgboost"]}。随机种子为20261107，内层划分和估计器种子按预先固定的外层编号派生；所用数据、代码和协议的哈希保存在manifest.json。')

    chapters=[]
    for kind,value in blocks:
        if kind=='h': chapters.append(dict(title=value,claim='',paragraphs=[]))
        elif kind=='p':
            if not chapters[-1]['claim']: chapters[-1]['claim']=value
            else: chapters[-1]['paragraphs'].append(value)
    for c in chapters:
        assert len(c['claim'])>=40 and len(c['paragraphs'])>=2 and all(len(p)>=60 for p in c['paragraphs']), c['title']
    contract=dict(type='long-doc',lang='cn',brief=dict(
        audience='没有机器学习背景的实验研究者',job='通过真实测试答案比较三种输入与常见算法，判断单菌识别对细菌解混的支持范围',
        template='long-doc',formats=['html','pdf'],length_target='约18至26页，以完整逐株结果和可读性为准',
        narrative='一次预测的含义、实际答案、三种输入的混淆矩阵、完整方法对照、106株结果、解释边界',
        required_facts=interpretation['takeaways'],required_assets=[],
        acceptance_checks=['Kami返回READY','所有三种输入使用相同的49个整动物留出划分',
            '16类方法与三种输入共48个组合完整呈现','混淆矩阵保留图外预测与未展示记录的错误总数',
            '106个来源的实际计数全部可见','HTML与PDF均无链接动作、导航或跳转目标',
            '逐页图像与320至1280像素浏览器版面经过检查','正文中文与科学图英文均清晰可读'],
        preserve=['全部冻结预测与科学代码','数据计数和分组单位','训练内选型与外层事后比较的区别','纯来源分类不等于混合解码'],
        explicit_deviations=['用户要求零文内跳转，省略链接目录与PDF书签导航。',
            '科学图用Matplotlib从已保存预测绘制，使用英文图中文字和图注；不在报告生成时重新拟合分类器。',
            '完整106株结果采用Kami表格连续分页；窄屏只在表格和密集图内横向滚动，不隐藏内容。']),
        content=dict(title=TITLE,author='既有神经响应数据分析',date='2026-11-07',
            subtitle='16类算法、三种输入，逐动物测试。',
            summary=dict(claim=interpretation['lead'],takeaways=interpretation['takeaways']),
            chapters=chapters,references=references))
    (OUT/'content.json').write_text(json.dumps(contract,ensure_ascii=False,indent=2))

    esc=html.escape
    body=['''<style>
      h1,h2,h3,h4,h5,h6 {bookmark-level:none;}
      .source-table,.settings-table {break-inside:auto;table-layout:fixed;}
      .source-table tr,.settings-table tr {break-inside:avoid;}
      .source-table td,.source-table th,.settings-table td,.settings-table th {overflow-wrap:anywhere;}
      table thead {display:table-header-group;}
      .source-table th:nth-child(8),.source-table td:nth-child(8) {width:34%;}
      .settings-table th:first-child,.settings-table td:first-child {width:24%;}
      figure img {display:block;width:100%;height:auto;}
      figcaption {text-align:left;}
      .provenance {overflow-wrap:anywhere;}
      @media print {.chapter {break-before:auto;margin-top:20pt;}.chapter.start-page {break-before:page;}}
      @media screen {.figure-scroll {overflow-x:auto;}.source-table {min-width:780px;}.answer-table {min-width:650px;}.settings-table {min-width:650px;}.kami-table.compact th,.kami-table.compact td {font-size:12px;}}
      @media screen and (max-width:560px) {.figure-scroll img {min-width:640px;}.cover-title {font-size:32px;}.cover {min-height:auto;padding-top:24pt;padding-bottom:24pt;}.cover-meta {margin-top:18pt;}}
      </style>''', '<main class="lesson"><section class="cover"><div><div class="cover-eyebrow">既有神经响应数据分析</div>',
        f'<h1 class="cover-title">{TITLE}</h1><p class="cover-sub">16类算法、三种输入，逐动物测试。</p>',
        '<p class="lead">'+esc(interpretation['lead'])+'</p><ul>',
        *['<li>'+esc(t)+'</li>' for t in interpretation['takeaways']],
        '</ul></div><div class="cover-meta">既有神经响应数据分析<br>2026-11-07</div></section>']
    chapter_open=False
    review=[TITLE,interpretation['lead'],*interpretation['takeaways']]
    for kind,value in blocks:
        if kind=='h':
            if chapter_open: body.append('</section>')
            css='chapter start-page' if value.startswith('混淆矩阵') else 'chapter'
            body.append(f'<section class="{css}"><h1>'+esc(value)+'</h1>')
            chapter_open=True;review.append(value)
        elif kind=='p': body.append('<p>'+esc(value)+'</p>');review.append(value)
        elif kind=='table':
            frame,classes=value;body.append(table(frame,classes));review.append(frame.to_string(index=False))
        elif kind=='fig':
            path=OUT/'figures'/f'{value}.png'
            with Image.open(path) as im: width,height=im.size
            body.append(f'<figure><div class="figure-scroll"><img src="{esc(str(path))}" width="{width}" height="{height}" alt="{esc(captions[value])}"></div><figcaption>{esc(captions[value])}</figcaption></figure>')
            review.append(captions[value])
    body.extend(['<h2>资料与来源</h2><ul>', *['<li class="provenance">'+esc(t)+'</li>' for t in references], '</ul></section></main>'])
    (OUT/'report.body.html').write_text('\n'.join(body))
    (OUT/'explanation_for_review.txt').write_text('\n\n'.join(review))
    return blocks


def render(blocks):
    subprocess.run([RUNTIME,KAMI,'--check-content',str(OUT/'content.json')],check=True)
    subprocess.run([RUNTIME,BUILDER,'--title',TITLE,'--body',str(OUT/'report.body.html'),
                    '--content',str(OUT/'content.json'),'--out',str(OUT/'report.html'),'--force'],check=True)
    document=(OUT/'report.html').read_text(); packed=[]
    for kind,name in blocks:
        if kind!='fig': continue
        path=OUT/'figures'/f'{name}.png';raw=path.read_bytes()
        target=f'src="{html.escape(str(path))}"';assert target in document
        document=document.replace(target,'src="data:image/png;base64,'+base64.b64encode(raw).decode()+'"')
        packed.append(dict(name=name,sha256=hashlib.sha256(raw).hexdigest()))
    assert '<a ' not in document and '<nav' not in document
    (OUT/'report.html').write_text(document)
    manifest=json.loads((OUT/'report.build.json').read_text())
    manifest['image_packaging']=dict(method='Same checked PNG bytes embedded after Kami READY',images=packed)
    manifest['output_sha256']['html']=hashlib.sha256(document.encode()).hexdigest()
    (OUT/'report.build.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':
    blocks=assemble()
    if '--assemble-only' not in sys.argv: render(blocks)
