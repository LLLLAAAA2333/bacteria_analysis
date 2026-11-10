"""Assemble existing results into real Kami long-doc bodies and contracts."""
from pathlib import Path
import csv
import html
import json
import re
from urllib.parse import quote

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/all_results_20261106'


def esc(x):return html.escape(str(x),quote=True)
def href(path):
    p=Path(path)
    if p.is_absolute():p=p.relative_to(ROOT)
    return str(ROOT/p)
def link(path,label=None):return f'<a href="{href(path)}">{esc(label or Path(path).name)}</a>'


CSS='''
<style>
.source-links {font-size:9pt;overflow-wrap:anywhere;}
.atlas-page {break-before:page;break-after:page;page:atlas-wide;}
.atlas-page.portrait {page:atlas-tall;}
.atlas-title {margin-top:0;overflow-wrap:anywhere;}
.atlas-image {display:block;object-fit:contain;margin:0 auto;}
.atlas-page figcaption {text-align:left;}
.atlas-page .image-note {font-size:9pt;max-width:100%;}
.atlas-page figure {margin:8pt 0;}
.catalogue-controls {margin:14pt 0;}
.catalogue-controls input {width:100%;padding:8pt;border:.5pt solid var(--border);background:var(--ivory);}
.file-results {overflow-wrap:anywhere;}
.file-results td {vertical-align:top;}
.cover-links {margin-top:16pt;}
@page atlas-wide {size:A3 landscape;margin:14mm 16mm;}
@page atlas-tall {size:A3 portrait;margin:14mm 16mm;}
@media print {.screen-only {display:none!important;}.main-figure img{width:100%;max-height:150mm;object-fit:contain;}}
@media screen {.atlas-page {margin:32pt 0;padding-top:14pt;border-top:.5pt solid var(--border);}.atlas-image {width:100%!important;height:auto!important;}.main-figure img {width:100%;height:auto;}.atlas-page .source-links{font-size:14px;}.file-results{font-size:14px;}}
@media screen and (max-width:480px) {.cover-title {font-size:32px;line-height:1.25;}}
</style>
'''


def classify(f,chapters):
    s=f['source'];grp=f['group']
    if f['bucket']=='history':
        topic=s.split('/')[1]
        return ('historical_structure_atlas' if topic in ['population','representation','chemical_neural','genus'] else 'historical_local_atlas'),topic
    if f['bucket']=='notebooks' and '/notebooks/poster/' not in s:return 'historical_local_atlas','notebooks'
    if f.get('chapter'):return 'current_atlas',f['chapter']
    if 'a113_activity' in s or 'fig01' in s or re.search(r'/(00_preparation|01_response_atlas)\.ipynb',s):idx=0
    elif 'fig02' in s or '02_repeatability.ipynb' in s:idx=1
    elif 'fig03' in s:idx=2
    elif any(x in s for x in ['random_forest','xgboost','adf_prediction_performance']):idx=9
    elif any(x in s for x in ['amino_neural_drivers','adf_two_amino_information']):idx=8
    elif any(x in s for x in ['neural_chemical_followup','neural_chemical_prediction']):idx=7
    elif any(x in s for x in ['chemical_amplitude','family_amplitude','family_regression','score_family','score_nonlinear']):idx=6
    elif any(x in s for x in ['bacteroides','bifidobacterium','local_chemical','within_genus','04_local','global_and_local','iqr_effect']):idx=5
    elif any(x in s for x in ['pls','figure4_subset','chemical_neural_correspondence','03_global_chemical','fig04c']):idx=4
    else:idx=3
    return 'current_atlas',chapters[idx]['id']


def figure_title(f):
    name=Path(f['source']).stem
    if f.get('notebook_context'):return f"Saved notebook output · cell {f['notebook_context']['cell']}"
    name=re.sub(r'^(fig\d+[a-z]?|\d+[a-z]?)_','',name)
    text=name.replace('_',' ')
    return text[:1].upper()+text[1:]+(f" · page {f['page']}" if f.get('page') else '')


def sources(c):
    paths=[]
    for p in c.get('evidence',[]):
        q=Path(p);q=q if q.is_absolute() else ROOT/q
        if q.is_file():paths.append(q)
    return '<p class="source-links">来源：'+' · '.join(link(p) for p in paths)+'</p>' if paths else ''


def opener(title,chapters,summary,kind,inv):
    style=CSS.replace('max-height:150mm','max-height:115mm') if kind=='results_overview' else CSS
    b=[style,'<main class="lesson" id="main">',f'<section class="cover"><div><div class="cover-eyebrow">细菌培养液与神经响应</div><h1 class="cover-title">{esc(title)}</h1><p class="cover-sub">按研究问题阅读已有结果，核对每项比较的证据范围。</p></div><div class="cover-meta">研究结果整理<br>2026-11-06</div></section>']
    b += ['<section class="toc"><h2>目录</h2>']
    for i,c in enumerate(chapters,1):b.append(f'<div class="toc-item"><span class="toc-num">{i:02} ·</span><a class="toc-title" href="#{c["id"]}">{esc(c["title"])}</a></div>')
    b += ['<div class="cover-links"><p><a href="results_overview.html">结果总览</a> · <a href="current_atlas.html">当前分析图册</a></p><p><a href="historical_structure_atlas.html">历史探索上卷：群体与结构</a> · <a href="historical_local_atlas.html">历史探索下卷：局部与Notebook</a></p><p>PDF：<a href="results_overview.pdf">总览</a> · <a href="current_atlas.pdf">当前分析</a> · <a href="historical_structure_atlas.pdf">历史上卷</a> · <a href="historical_local_atlas.pdf">历史下卷</a></p><p><a href="file_inventory.csv">全部文件清单</a> · <a href="figure_inventory.csv">逐图索引</a></p></div></section>']
    b += ['<section class="chapter" id="summary"><h1>阅读范围</h1>',f'<p>{esc(summary["claim"])}</p><ul>']
    b += [f'<li>{esc(x)}</li>' for x in summary['takeaways']]
    b += ['</ul><p>本次按保存结果整理，不运行Notebook、重新拟合模型或改动原始数据。图中标题、坐标和数值保留原版本；新增图注使用英文。历史图若含旧的中文标记或已被替换的排版，也保留原样。</p>']
    b += [f'<p>清单登记{len(inv["figures"])}个独立图像或页面条目，以及{len(inv["files"]):,}个文件或Notebook文本输出记录。相同像素合并索引，PNG、PDF和SVG同名导出保留文件入口；不同分析版本不按外观相似合并。</p>']
    for r in inv['files']:
        if r['disposition']=='complete-large-archive-with-preview':
            b.append(f'<p class="source-links">历史逐配对档案（{r["pdf_pages"]}页）：<a href="{esc(r["archive_asset"])}">{esc(Path(r["path"]).parent.name)} · 完整PDF</a>。图册展示首页，全文按原分页保存。</p>')
    if kind=='results_overview':
        b.append('<p>总览每章选一幅能说明该问题的图，按内容选取，不沿用poster主图与附图的等级。当前与历史图册保留全部独立图；表格和模型记录可在HTML检索框或CSV清单中查找。</p>')
        b.append('<section class="screen-only catalogue-controls"><label for="file-query">搜索结果文件、表格列名或图编号</label><input id="file-query" type="search" placeholder="例如：ADF、predictions、SNR、F0020"/><p id="file-status" aria-live="polite"></p><div class="table-wrap"><table class="kami-table file-results"><thead><tr><th>文件</th><th>类型／大小</th><th>图或表</th></tr></thead><tbody id="file-results"></tbody></table></div></section>')
    b.append('</section>')
    return b


def contract(title,chapters,summary,assets,kind,count):
    return dict(type='long-doc',lang='cn',brief=dict(audience='研究者与合作者',job='在完整保存图表的同时辨认目标、基线、验证范围和历史版本',template='long-doc',formats=['html','pdf'],length_target=f'{count}个图页及章节导读；总览约12–16页，以实际内容与可读性为准',narrative='按研究问题组织，先读观察与限定，再查图表和来源',required_facts=summary['takeaways'],required_assets=[],acceptance_checks=['实际图像均加载','正文中文使用嵌入今楷','所有独立图有图册或完整档案入口','原输入哈希不变','解释文本经指定Gemini 3.8 Flash审查'],preserve=['原图与原表不改写','不重新执行统计分析','已有Notebook和未提交改动保持'],explicit_deviations=['完整图册超出long-doc建议篇幅；每个独立图占一页，密集科学图采用局部命名A3横版或竖版页面，正文及封面使用真实Kami A4模板。','两份各1479页的旧逐配对档案保留完整PDF副本与首页预览，不将全文重复排入图册。','历史源码缺失的目录只保留有证据的图表和说明，不补造方法。']),content=dict(title=title,author='研究结果整理',date='2026-11-06',summary=summary,images=assets,chapters=[{k:c[k] for k in ['title','claim','paragraphs']} for c in chapters]))


def build_sources():
    inv=json.loads((OUT/'inventory.json').read_text());ed=json.loads((OUT/'editorial.json').read_text());chapters=ed['chapters']
    # Use the revised explanations attached to unchanged source figures.
    textmap={f['path']:dict(title=f['title'],caption_zh=f['caption'],reading=p['reading'],finding=p['finding']) for c in chapters for p in c['plates'] for f in p['figures']}
    for f in inv['figures']:
        f.update(textmap.get(str(ROOT/f['source']),{}));f['volume'],f['chapter_id']=classify(f,chapters)
    selection={}
    for c in chapters:
        matches=[f for f in inv['figures'] if Path(f['source']).name==c['selected_name']]
        if c['id']=='nonlinear-performance':matches=[f for f in matches if 'xgboost_amino' in f['source']]
        assert matches,c['selected_name'];selection[c['id']]=matches[0]
    titles={'results_overview':'分析结果总览','current_atlas':'当前分析图册','historical_structure_atlas':'历史探索：群体与结构','historical_local_atlas':'历史探索：局部与Notebook'}
    summaries={k:ed['summary'] for k in titles}
    hist_summary=dict(claim='历史探索记录了响应表示、化学背景和局部模型的不同版本。这里按主题保留已有图、失败或不稳定的比较，以及仅存在于Notebook中的输出。每项结果仍以当时的输入、目标、筛选和验证规则为准，不能直接与后来更新的模板或来源分组检验合并。',takeaways=['历史图保留原始数值、坐标和选择规则，版本目录用于追溯。','内部删除敏感性、动物重复性与新来源预测回答不同问题。','不同目标、基线和单位下的百分比不能直接相加或排列高低。','只有保存产物而缺少源码的目录保持记录边界，不补造方法。'])
    for key in ['historical_structure_atlas','historical_local_atlas']:summaries[key]=hist_summary
    for kind in titles:
        cs=ed['history'][:4] if kind=='historical_structure_atlas' else ed['history'][4:] if kind=='historical_local_atlas' else chapters
        body=opener(titles[kind],cs,summaries[kind],kind,inv);assets=[];count=0
        for i,c in enumerate(cs,1):
            body += [f'<section class="chapter" id="{c["id"]}"><div class="chapter-num">{i:02} ·</div><h1>{esc(c["title"])}</h1>',f'<p class="lead">{esc(c["claim"])}</p>']
            body += [f'<p>{esc(x)}</p>' for x in c['paragraphs']]
            body += [sources(c)]
            if kind=='results_overview':
                f=selection[c['id']];assets.append(str(OUT/f['asset']))
                body.append(f'<figure class="main-figure"><img src="{esc(f["asset"])}" alt="{esc(c["selected_caption"])}"/><figcaption>{esc(c["selected_caption"])}</figcaption><p class="source-links">{f["id"]} · {link(f["source"])} · <a href="{f["volume"]}.html#{f["id"]}">完整图册上下文</a></p></figure>')
                body.append('</section>');count+=1;continue
            fs=[f for f in inv['figures'] if f['volume']==kind and f['chapter_id']==c['id']]
            body.append(f'<p>本节保留{len(fs)}个独立图像或页面条目。文件名和版本目录用于回查原始分析；旧图的参数与验证范围按原报告读取。</p></section>')
            for f in fs:
                count+=1;assets.append(str(OUT/f['asset']))
                portrait=f['height']/f['width']>1.02
                maxw,maxh=(265,300) if portrait else (388,209)
                ratio=min(maxw/f['width'],maxh/f['height']);w,h=f['width']*ratio,f['height']*ratio
                body.append(f'<section class="atlas-page {"portrait" if portrait else ""}" id="{f["id"]}"><div class="chapter-num">{f["id"]} · {esc(c["title"])}</div><h2 class="atlas-title">{esc(figure_title(f))}</h2>')
                if f.get('reading'):
                    body.append(f'<p class="image-note">{esc(f["reading"])} {esc(f.get("caption_zh",""))}</p>')
                elif f.get('notebook_context'):
                    ctx=f['notebook_context'];body.append(f'<p class="image-note">已保存的Notebook第{ctx["cell"]}个单元格、第{ctx["output"]}个输出；未重新执行。完整文字与代码上下文见原Notebook。</p>')
                note='Saved scientific output; the original axes, units and selection rules are retained.'
                if f['bucket']=='history':note+=' Historical version; use the corresponding report definitions.'
                if f.get('page'):note+=f' Original PDF page {f["page"]}.'
                body.append(f'<figure><a href="{esc(f["asset"])}"><img class="atlas-image" style="width:{w:.3f}mm;height:{h:.3f}mm" src="{esc(f["asset"])}" alt="{esc(figure_title(f))}" loading="lazy"/></a><figcaption>{note}</figcaption></figure>')
                variants=' · '.join(link(str(Path(f['source']).with_suffix(ext)),ext[1:].upper()) for ext in ['.pdf','.svg'] if (ROOT/Path(f['source']).with_suffix(ext)).is_file()) if Path(f['source']).suffix!='.ipynb' else ''
                body.append(f'<p class="source-links">Source: {link(f["source"],f["source"])}<br><a href="{esc(f["asset"])}">Full-resolution image</a> · {variants} · <a href="#{c["id"]}">Section context</a></p></section>')
        body.append('</main>')
        # Kami builds in an isolated temporary directory. Resolve all local
        # resources against the actual delivery folder before that build.
        def absolute_resource(match):
            key,value=match.group(1),html.unescape(match.group(2))
            if value.startswith(('#','/','http:','https:','data:')):return match.group(0)
            return f'{key}="{esc((OUT/value).resolve())}"'
        markup=re.sub(r'(src|href)="([^"]+)"',absolute_resource,'\n'.join(body))
        (OUT/f'{kind}.body.html').write_text(markup+'\n')
        (OUT/f'{kind}.content.json').write_text(json.dumps(contract(titles[kind],cs,summaries[kind],assets,kind,count),ensure_ascii=False,indent=2)+'\n')
    with (OUT/'figure_inventory.csv').open('w',newline='',encoding='utf-8-sig') as h:
        keys=['id','volume','chapter_id','source','page','asset','width','height','sha256','aliases'];wr=csv.DictWriter(h,fieldnames=keys,extrasaction='ignore');wr.writeheader();wr.writerows(inv['figures'])
    (OUT/'delivery_inventory.json').write_text(json.dumps(inv,ensure_ascii=False,indent=2)+'\n')
    items=[]
    figure_by_id={f['id']:f for f in inv['figures']}
    for r in inv['files']:
        ids=r.get('figure_ids',[]);first=figure_by_id[ids[0]] if ids else None
        items.append(dict(path=r['path'],kind=r['kind'],bytes=r['bytes'],rows=r.get('rows'),columns=r.get('columns',[]),url=href(r['path'].split('#')[0]),figure_ids=ids,atlas=(f'{first["volume"]}.html#{first["id"]}' if first else None)))
    js='''const rows = __ROWS__;
const q = document.getElementById('file-query'), target = document.getElementById('file-results'), status = document.getElementById('file-status');
function render(){const needle=q.value.toLocaleLowerCase().trim(); const found=rows.filter(r=>(r.path+' '+r.columns.join(' ')+' '+r.figure_ids.join(' ')).toLocaleLowerCase().includes(needle)); target.replaceChildren();
for(const r of found.slice(0,40)){const tr=document.createElement('tr');const a=document.createElement('a');a.href=r.url;a.textContent=r.path;const td=document.createElement('td');td.append(a);tr.append(td);
const k=document.createElement('td');k.textContent=r.kind+' · '+(r.bytes/1024).toFixed(1)+' KB';tr.append(k);const extra=document.createElement('td');if(r.atlas){const b=document.createElement('a');b.href=r.atlas;b.textContent=r.figure_ids.join(', ');extra.append(b);}else extra.textContent=r.rows==null?'':r.rows+' rows · '+r.columns.length+' columns';tr.append(extra);target.append(tr);}
status.textContent='找到 '+found.length+' 条；显示前 '+Math.min(40,found.length)+' 条。完整记录见 CSV。';}q.addEventListener('input',render);render();
'''.replace('__ROWS__',json.dumps(items,ensure_ascii=False).replace('</','<\/'))
    (OUT/'catalogue.js').write_text(js)
    print(json.dumps(dict(unique_figures=len(inv['figures']),volumes={k:sum(f['volume']==k for f in inv['figures']) for k in titles if k!='results_overview'},sources=len(inv['files'])),indent=2))


if __name__=='__main__':build_sources()
