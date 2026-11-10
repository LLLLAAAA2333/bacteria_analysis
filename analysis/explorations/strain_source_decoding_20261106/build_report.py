"""Build the readable report and searchable source table from checked outputs."""
from pathlib import Path
import html
import json

import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent


def md_table(frame):
    columns=list(frame.columns)
    rows=['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
    rows.extend('| '+' | '.join(map(str,row))+' |' for row in frame.itertuples(index=False,name=None))
    return '\n'.join(rows)


def run():
    checks=[json.loads((OUT/name).read_text()) for name in ('verification.json','sensitivity_verification.json')]
    assert all(c['status']=='PASS' for c in checks)
    metrics=pd.read_csv(OUT/'metrics_single.csv').set_index('model')
    number=pd.read_csv(OUT/'animal_number_summary.csv')
    confusion=pd.read_csv(OUT/'strain_confusions.csv')
    # All equally frequent leading errors are retained in the final user table.
    # The original run's single representative neighbor stays in its archived CSV.
    for model in confusion.model.unique():
        matrix=pd.read_csv(OUT/f'confusion_{model}.csv',index_col=0)
        for idx,row in confusion.loc[confusion.model.eq(model)].iterrows():
            wrong=matrix.loc[row.sample_id].drop(row.sample_id)
            maximum=wrong.max()
            tied=wrong.index[np.isclose(wrong,maximum,rtol=0,atol=1e-12)].tolist() if maximum>1e-12 else []
            confusion.loc[idx,'most_confused_with']=' / '.join(tied) if tied else '—'
            confusion.loc[idx,'n_tied_leading_errors']=len(tied)
    confusion['n_tied_leading_errors']=confusion.n_tied_leading_errors.astype(int)
    confusion.to_csv(OUT/'strain_summary.csv',index=False)
    pairs=pd.read_csv(OUT/'confusion_pairs.csv')
    captions=json.loads((OUT/'figures/captions.json').read_text())
    names={'amplitude_centroid':'幅度：观测坐标最近质心','amplitude_lda':'幅度：收缩 LDA',
        'amplitude_logistic':'幅度：逻辑回归','amplitude_svm':'幅度：RBF SVM',
        'amplitude_forest':'幅度：随机森林','timebins_lda':'8个时间段：收缩 LDA',
        'timebins_logistic':'8个时间段：逻辑回归','unit_lda':'单位幅度向量：收缩 LDA',
        'unit_centroid':'单位幅度向量：最近质心','mask_logistic':'仅缺失模式：逻辑回归',
        'mask_forest':'仅缺失模式：随机森林','amplitude_mask_logistic':'幅度＋缺失指示：逻辑回归',
        'common2_lda':'仅 ASH/ASJ：收缩 LDA','magnitude_centroid':'仅观测神经元 RMS：最近质心',
        'date_only':'仅知道记录日期'}
    order=['amplitude_centroid','amplitude_lda','amplitude_logistic','amplitude_svm','amplitude_forest',
        'unit_centroid','unit_lda','timebins_lda','timebins_logistic','magnitude_centroid','common2_lda',
        'mask_logistic','mask_forest','amplitude_mask_logistic','date_only']
    table=pd.DataFrame({'方法':[names[m] for m in order],
        'Top-1':[f'{metrics.loc[m,"correct"]:.1%}' for m in order],
        'Top-5':[f'{metrics.loc[m,"top5"]:.1%}' for m in order],
        '限定当天候选后的 Top-1':[f'{metrics.loc[m,"within_date_correct"]:.1%}' for m in order]})
    curve_rows=[]
    for cap in (2,3,4,5):
        row={'固定评估菌株数':int(number[number.cohort_max_m.eq(cap)].iloc[0].n_strains),
             '测试动物数':' → '.join(map(str,range(1,cap+1)))}
        for model,label in [('amplitude_lda','幅度 LDA'),('timebins_lda','时程 LDA')]:
            d=number[number.model.eq(model)&number.cohort_max_m.eq(cap)].sort_values('m')
            row[label]=' → '.join(f'{v:.1%}' for v in d.accuracy)
        curve_rows.append(row)
    curve_table=pd.DataFrame(curve_rows)
    pair_tables=[]
    for model in ('amplitude_lda','timebins_lda'):
        d=pairs[pairs.model.eq(model)].nlargest(5,'mean_confusion')
        pair_tables.append(pd.DataFrame({'表示':[names[model]]*len(d),
            '菌株 A':d.strain_a,'菌株 B':d.strain_b,
            'A 误判为 B':[f'{v:.1%}' for v in d.a_to_b],
            'B 误判为 A':[f'{v:.1%}' for v in d.b_to_a]}))
    pair_table=pd.concat(pair_tables,ignore_index=True)
    matched=pd.read_csv(OUT/'date_matched_summary.csv').set_index(['scheme','model'])
    matched_table=pd.DataFrame({'表示':['幅度最近质心','幅度 LDA','时程 LDA'],
        '同日期参考':[f'{matched.loc[("same_date_reference",m),"accuracy"]:.1%}' for m in
                       ('amplitude_centroid','amplitude_lda','timebins_lda')],
        '另一日期参考':[f'{matched.loc[("other_date_reference",m),"accuracy"]:.1%}' for m in
                       ('amplitude_centroid','amplitude_lda','timebins_lda')]})
    # Blocks supply both formats, keeping figures/captions tied to the same text.
    blocks=[]
    def paragraph(text):blocks.append(('p',text))
    def heading(text):blocks.append(('h2',text))
    def tab(frame):blocks.append(('table',frame))
    def figure(name):blocks.append(('figure',name))

    paragraph('现有数据中可以读出单菌培养产物的来源信息。保留时程的模型表现较好，增加测试动物数也能提高识别率；'
        '但跨日期迁移明显变差。单靠神经元缺失模式未获得有效识别，完整记录子集也保留了来源信息。'
        '这些结果支持当前条件下的来源识别，尚未建立跨培养批次的稳定菌株指纹。')
    paragraph('数据范围：106株、49只动物、9个日期、607个动物×刺激记录。动物身份为日期与 worm_key 的组合。'
        '100株只有一个记录日期，6株有两个日期；607条记录中210条具备完整13类神经元。'
        '这里的“单动物”输入已在动物内平均已有 trial，不能解释为一次刺激测量的识别率。')
    heading('1. 新动物识别：时程信息增加了可读出的来源信息')
    paragraph('逐只动物全局留出，共49折；一只动物的所有菌株与所有神经元记录同时进入测试集。每折的106个候选菌株都在训练中。'
        '时间模板、缺失填补、尺度和分类器只由训练动物决定。主要指标先在每株内等权平均日期，再对菌株等权平均。'
        '全库均匀猜测的 Top-1 为0.94%，Top-5为4.72%。')
    tab(table)
    paragraph('预设主要模型为13维幅度收缩LDA：Top-1为23.0%，Top-5为54.6%。8个5秒时间段的LDA达到35.7%和63.6%，'
        '是本轮比较中的最高Top-1；同一数据上的方法比较仍属探索，不能把最高值当作独立确认的最优性能。'
        '只看总体RMS为1.5%，单位向量LDA为24.1%，说明当前读出不能仅归结为总体强弱。单位归一化并未验证浓度不变性。')
    figure('01_single_animal_methods')
    heading('2. 更多测试动物有帮助，但必须保持训练量和评估菌株不变')
    paragraph('另做60次整动物划分，每个日期固定2只训练动物，共18只；其余动物作为测试池。'
        '对同一菌株、同一日期的不同测试动物，穷举1–5只的组合并平均响应。候选库始终是106株。'
        '全106株只支持公平比较1只与2只测试动物；更高动物数分别在固定80、48、23株子集中比较。')
    tab(curve_table)
    paragraph('全106株中，幅度LDA从15.7%升至22.0%，时程LDA从19.2%升至25.8%。'
        '不能把这里的数值直接接到上一节35.7%后面：上一节每折使用48只训练动物，本节固定18只。'
        '图中范围是60次划分的10%–90%分位数，不是置信区间。组合与划分重复使用动物，不构成独立重复实验。')
    figure('02_animal_number')
    heading('3. 混淆集中在哪些菌株，而且依赖响应表示')
    paragraph('幅度LDA有41株在本次动物留出中召回率为0，23株达到至少50%；时程LDA相应为21株和37株。'
        '每株只有4–14只动物，不能把零召回解释为绝对不可识别，也不能把少数样本上的高召回解释为稳定成功。')
    tab(pair_table)
    paragraph('例如A065与A240在幅度LDA中分别有60%与75%的测试响应被误认成对方；保留时程后降至20%与25%。'
        '因此，“容易混淆的菌株”不是一个与表示无关的固定名单。下面图按双向错误率均值分别选出各表示最强的12对；'
        '完整106株逐株结果和全部混淆矩阵同时保留。')
    figure('03_confusion_pairs')
    heading('4. 日期迁移是目前最明显的限制，训练量匹配后仍然存在')
    paragraph('仅知道记录日期，在当天11–13个候选中均匀猜测，就能在106株任务上得到8.04%的平均命中。'
        '限制到当天候选后，幅度LDA为46.8%、时程LDA为54.8%，高于对应8.04%的猜测率。'
        '这说明同一天内仍有来源信息；这种条件排序改变了任务，不能称为已消除批次影响，也不能将8.04%直接从全库准确率中扣除。')
    paragraph('真正跨日期只能用6株Bacteroides，共69条动物×刺激记录。在相同六候选任务中，'
        '幅度LDA由留出动物的59.1%降至留出日期的26.2%；时程LDA由60.1%降至22.0%。'
        '这个比较也减少了训练样本，因此追加了训练量匹配的敏感性检查。')
    paragraph('匹配对照为每个候选菌株固定3条分类器训练记录，并在两种参考条件下测试完全相同的留出动物。'
        '对当天出现的来源，训练参考分别来自当天的3只校准动物或另一日期；其余候选参考一致。'
        '两侧使用相同的、排除整个测试日期学习的时间模板。60次参考抽取得到：')
    tab(matched_table)
    paragraph('相同训练量下的下降仍然很大，不能仅用“跨日期时训练数据更少”解释。'
        '但日期同时关联培养产物状态、动物状态、刺激安排和技术条件，现有记录不能区分它们各自的贡献。'
        '六株全部来自同一菌属，也不能代表全部106株；记录日期不等于已经确认的独立培养批次。')
    figure('08_date_matched')
    heading('5. 缺失模式没有成为有效的来源标签，但缺失仍会影响测量')
    paragraph('只用13个神经元的有／无记录指示，逻辑回归为0.65%、随机森林为1.35%，接近全库0.94%的均匀猜测水平。'
        '显式加入缺失指示后，幅度逻辑回归从22.7%降至16.0%，本轮没有获益。'
        'ASH与ASJ在全部607条记录中都存在，仅用这两个神经元的LDA为6.6%；它同时减少了信息维度，不能单独估计缺失的因果影响。')
    figure('04_date_and_missingness')
    paragraph('另在至少有3条完整13神经元记录的51株中，只用完整记录训练和测试，共159条记录。'
        '幅度LDA为25.8%，时程LDA为32.7%，无需用缺失填补构造这些输入，也仍然存在来源信息。'
        '该子集经过覆盖率筛选、候选数也变少，不能将其与全106株的差异归因于“消除缺失”本身。')
    figure('07_complete_case')
    paragraph('日期本身也可被预测：九日期分类中，幅度逻辑回归为29.2%，缺失模式为14.4%，均匀猜测为11.1%。'
        '由于日期与菌株面板耦合，这不能证明29.2%全部是技术批次信号。')
    heading('6. 结果边界与核验')
    paragraph('本轮验证的是已知候选库、现有培养与测量条件下的新动物识别。没有进行混合解码、浓度迁移、未知来源拒识或人体样本验证。'
        '模型超参数固定，未按外层测试结果调参；时间段模型的跨日期／完整记录检查，以及训练量匹配日期检查，是看到初步结果后追加的探索性检查，另有记录。'
        '当前数据和分析方向此前已被探索，因此即使训练／测试实现分离，也不是全新确认队列。')
    paragraph('核验通过：165个主分析划分、600个日期匹配划分均检查了动物隔离；87,360个测试组合检查了同来源、同日期和不同动物；'
        '保存的预测与汇总指标独立重算；训练模板用独立特征分解重建，最近质心分数用直接距离重建，最大差异均小于3×10⁻¹⁴。'
        '输入哈希保持一致，未执行原Notebook或修改原始数据。6项科学约束测试通过。')

    md=['# 新动物的单菌来源识别','2026-11-06 · 现有数据的探索性验证']
    body=['<header><p class="eyebrow">2026-11-06 · EXISTING-DATA VALIDATION</p><h1>新动物的单菌来源识别</h1></header>']
    for kind,value in blocks:
        if kind=='p':md.append(value);body.append('<p>'+html.escape(value)+'</p>')
        elif kind=='h2':md.append('## '+value);body.append('<h2>'+html.escape(value)+'</h2>')
        elif kind=='table':md.append(md_table(value));body.append('<div class="table-scroll">'+value.to_html(index=False,border=0,escape=True)+'</div>')
        else:
            md.append(f'![{value}](figures/{value}.png)\n\n{captions[value]}')
            body.append(f'<figure><a href="figures/{value}.png"><img src="figures/{value}.png" alt="{html.escape(captions[value])}" loading="lazy"></a><figcaption>{html.escape(captions[value])}</figcaption></figure>')
    resources=[('完整幅度混淆矩阵','figures/full_confusion_amplitude_lda.png'),
        ('完整时程混淆矩阵','figures/full_confusion_timebins_lda.png'),('原始六菌跨日期比较','figures/05_date_transfer.png'),
        ('日期预测图','figures/06_date_prediction.png'),('逐株召回率和全部并列主要混淆','strain_summary.csv'),
        ('全部模型指标','metrics_single.csv'),('动物数曲线及划分范围','animal_number_summary.csv'),
        ('日期匹配结果','date_matched_summary.csv'),('逐日期指标','metrics_by_date.csv'),
        ('分析方案','PROTOCOL.md'),('时程追加检查','TIME_FEATURE_CHECK.md'),('日期匹配追加检查','DATE_MATCHED_CHECK.md'),
        ('主分析核验','verification.json'),('追加检查核验','sensitivity_verification.json')]
    md.append('## 完整结果与复现\n\n'+'\n'.join(f'- [{label}]({url})' for label,url in resources))
    reproduction=f'''from pathlib import Path
import sys
repo_root = Path({str(OUT.parents[2])!r})
sys.path.insert(0, str(repo_root / 'poster/src'))
from poster_analysis.strain_identification import load_inputs, animal_splits, fit_templates, make_features
raw, metadata, input_hashes = load_inputs(repo_root)
animal, train, test = next(animal_splits(metadata))
templates, audit = fit_templates(raw, metadata, train)
training_features = make_features(raw[train], templates)
test_features = make_features(raw[test], templates)'''
    md.append('复用函数位于 `poster/src/poster_analysis/strain_identification.py`，可由现有Notebook调用：\n\n```python\n'+reproduction+'\n```')
    md.append('完整重算：依次运行本目录的 `run_analysis.py`、`run_time_checks.py`、`run_date_matched.py`；'
              '然后运行 `verify_results.py`、`verify_sensitivity.py`、`render_results.py`、`build_report.py`。'
              '使用仓库 `.pixi/envs/default/bin/python`。运行会重写本目录对应派生输出。')
    (OUT/'REPORT.md').write_text('\n\n'.join(md)+'\n')
    body.append('<section id="lookup"><h2>查询全部106株</h2><p>可按菌株编号、菌属或主要混淆对象检索。最高误判比例若有并列，则全部列出；无误判显示“—”。点击表头排序。默认显示预设幅度LDA；可切换到其余方法。</p>')
    body.append('<div class="controls"><label>方法<select id="method">'+''.join(f'<option value="{m}"'+(' selected' if m=='amplitude_lda' else '')+'>'+html.escape(names[m])+'</option>' for m in names if m!='date_only')+'</select></label><label>检索<input id="query" type="search" placeholder="例如 A065 或 Bacteroides"></label></div><p id="count" aria-live="polite"></p>')
    headers=[('sample_id','菌株'),('genus','菌属'),('n_animals','动物数'),('n_dates','日期数'),('recall','召回率'),('most_confused_with','主要误判对象'),('error_to_neighbor','误判比例')]
    body.append('<div class="table-scroll"><table id="sources"><thead><tr>'+''.join(f'<th><button data-key="{k}">{label}</button></th>' for k,label in headers)+'</tr></thead><tbody></tbody></table></div></section>')
    body.append('<h2>文件与核验</h2><ul>'+''.join(f'<li><a href="{url}">{label}</a></li>' for label,url in resources)+'</ul><p><a href="REPORT.md">Markdown报告</a> · <a href="run_analysis.py">运行脚本</a> · <a href="../../../poster/src/poster_analysis/strain_identification.py">Notebook可调用函数</a></p>')
    data=confusion.to_json(orient='records',force_ascii=False).replace('</','<\\/')
    script='''const rows=DATA;let sortKey='recall',ascending=false;
const method=document.querySelector('#method'),query=document.querySelector('#query'),tbody=document.querySelector('#sources tbody');
function render(){const q=query.value.trim().toLowerCase();const chosen=rows.filter(r=>r.model===method.value&&(!q||[r.sample_id,r.genus,r.most_confused_with].join(' ').toLowerCase().includes(q)));
chosen.sort((a,b)=>{const av=a[sortKey],bv=b[sortKey];const cmp=typeof av==='number'?av-bv:String(av).localeCompare(String(bv));return ascending?cmp:-cmp;});tbody.replaceChildren();
for(const r of chosen){const tr=document.createElement('tr');for(const key of ['sample_id','genus','n_animals','n_dates','recall','most_confused_with','error_to_neighbor']){const td=document.createElement('td');td.textContent=['recall','error_to_neighbor'].includes(key)?(100*r[key]).toFixed(1)+'%':r[key];tr.append(td);}tbody.append(tr);}
document.querySelector('#count').textContent=chosen.length+' / 106 株';}
method.addEventListener('change',render);query.addEventListener('input',render);document.querySelectorAll('[data-key]').forEach(b=>b.addEventListener('click',()=>{if(sortKey===b.dataset.key)ascending=!ascending;else{sortKey=b.dataset.key;ascending=true;}render();}));render();'''.replace('DATA',data)
    css='''*{box-sizing:border-box}body{margin:0;color:#24313b;background:#f6f5f1;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;line-height:1.8}main{max-width:1120px;margin:0 auto;padding:48px 42px 80px;background:white}header{border-bottom:2px solid #247b93;padding-bottom:24px;margin-bottom:32px}h1{font-size:34px;line-height:1.35;margin:10px 0}h2{font-size:23px;line-height:1.4;margin:50px 0 18px;color:#184b5b}p{margin:16px 0}.eyebrow{font-size:12px;letter-spacing:.12em;color:#626d74}a{color:#176e87;text-underline-offset:3px}figure{margin:30px 0}img{display:block;width:100%;height:auto}figcaption{font-size:12px;color:#5b646c;line-height:1.6;margin:12px 6px 26px}.table-scroll{overflow:auto;margin:22px 0}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}th,td{padding:10px 12px;text-align:left;border-bottom:1px solid #e1e4e7}th{background:#edf3f5}tr:hover td{background:#f7f9fa}th button{background:none;border:0;font:inherit;color:inherit;font-weight:600;cursor:pointer;padding:0}button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid #247b93;outline-offset:2px}.controls{display:flex;gap:24px;flex-wrap:wrap}.controls label{display:flex;flex-direction:column;gap:8px;font-size:14px}.controls input,.controls select{font:inherit;padding:10px 12px;border:1px solid #aab6be;border-radius:4px;background:white;min-width:260px}#lookup{scroll-margin-top:70px}nav{position:sticky;top:0;background:#fff;border-bottom:1px solid #d7dfe3;padding:10px 0;z-index:2;font-size:14px}nav a{margin-right:22px}@media(max-width:680px){main{padding:24px 18px 50px}h1{font-size:27px}h2{font-size:21px}.controls{display:block}.controls label{margin-bottom:15px}.controls input,.controls select{min-width:0;width:100%}table{font-size:13px}nav a{margin-right:12px}}@media print{body{background:white}main{max-width:none;padding:0}nav,.controls{display:none}figure,table{break-inside:avoid}}'''
    doc='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>新动物的单菌来源识别 · 2026-11-06</title><style>'+css+'</style></head><body><main><nav><a href="#lookup">查询菌株</a><a href="REPORT.md">文字报告</a><a href="strain_summary.csv">下载逐株结果</a></nav>'+''.join(body)+'<footer><p>基于保存的动物级均值曲线。主分析与追加检查均通过数值核验。</p></footer></main><script>'+script+'</script></body></html>'
    doc=doc.replace('<meta charset="utf-8">','<meta charset="utf-8"><link rel="icon" href="data:,">')
    (OUT/'report.html').write_text(doc)
    print('Wrote REPORT.md and report.html with',len(confusion),'searchable method–source rows')


if __name__=='__main__':run()
