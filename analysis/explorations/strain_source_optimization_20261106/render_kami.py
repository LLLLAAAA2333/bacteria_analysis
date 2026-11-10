"""Fill the installed Kami long-doc template; retain all results inline."""
from pathlib import Path
import html
import json
import subprocess
import base64
import hashlib

from PIL import Image

OUT = Path(__file__).resolve().parent
RUNTIME = Path('/Users/llllaaaa/.codex/runtimes/learn-visually/bin/python')
BUILDER = Path('/Users/llllaaaa/.codex/skills/learn-visually/scripts/build_lesson.py')
TITLE = '单菌识别：模型究竟认对了什么'


def render(blocks, sources, captions, interpretation, summary):
    """Layout existing, checked content without re-running scientific analysis."""
    takeaways = interpretation['takeaways']
    chapters = []
    for kind, value in blocks:
        if kind == 'h2':
            chapters.append(dict(title=value[1].split('. ', 1)[-1], claim='', paragraphs=[]))
        elif kind == 'p' and chapters:
            if not chapters[-1]['claim']:
                chapters[-1]['claim'] = value
            else:
                chapters[-1]['paragraphs'].append(value)
    references = [
        '本研究已保存的动物平均响应、逐条外层预测、候选分数及核验记录；分析日期：2026-11-06。',
        'scikit-learn 官方文档：嵌套交叉验证、分组交叉验证、Linear and Quadratic Discriminant Analysis、RidgeClassifier；运行版本1.9.0；查阅日期2026-11-06。',
        'Lazic SE（2010）. The problem of pseudoreplication in neuroscientific studies: is it affecting your analysis? BMC Neuroscience 11:5. DOI: 10.1186/1471-2202-11-5。',
        '本项目trial_design.csv与trial_curves.parquet索引，以及01_prepare.py的动物内平均步骤；核对日期：2026-11-06。']
    contract = dict(type='long-doc', lang='cn', brief=dict(
        audience='没有建模背景的研究者与合作者', job='通过实际预测、混淆矩阵和逐株结果看清模型效果与局限',
        template='long-doc', formats=['html', 'pdf'], length_target='约18–24页，10张清晰图及106株完整结果，以可读性为准',
        narrative='trial与动物的单位区别、实际答对答错、混淆方向、日期迁移、全部测试记录、技术补充',
        required_facts=takeaways, required_assets=[],
        acceptance_checks=['Kami --deliver 返回 READY', '混淆矩阵保留每条错误并说明行列与计数', '106株607条测试响应全部在文档内可读',
                           'HTML无跳转链接或导航控件', 'PDF无链接动作、目录导航或外部跳转',
                           '逐页检查，无截断和重叠', '中文正文使用Kami嵌入字体'],
        preserve=['既有统计数值、比较方法和科学限定', '科学图的英文文字与图注', '原始数据、模型代码与预测结果'],
        explicit_deviations=['用户要求文内零跳转，省略链接目录并禁用PDF书签导航。',
            '106株表格使用Kami现有compact密集表格样式，完整内容直接排入正文；不设置搜索隐藏或跨页文件入口。',
            '科学图用Matplotlib读取冻结预测后生成，颜色编码实际答对答错，保留英文图中文字；不重新训练模型。']),
        content=dict(title=TITLE, author='现有数据分析记录', date='2026-11-06', subtitle='先看实际答案，再看指标与方法。',
            summary=dict(claim=interpretation['lead'], takeaways=takeaways), chapters=chapters, references=references))
    (OUT / 'content.json').write_text(json.dumps(contract, ensure_ascii=False, indent=2))
    esc = html.escape
    # The installed template supplies the full visual language. These local
    # rules only disable navigation metadata and fit the complete result table.
    styles = '''<style>
      h1,h2,h3,h4,h5,h6 {bookmark-level:none;}
      .source-table {break-inside:auto;table-layout:fixed;}
      .source-table tr {break-inside:avoid;}
      .source-table td,.source-table th {overflow-wrap:anywhere;}
      .source-table thead {display:table-header-group;}
      figure img {display:block;width:100%;height:auto;}
      figcaption {text-align:left;}
      .provenance {overflow-wrap:anywhere;}
      @media print {.chapter {break-before:auto;margin-top:20pt;}.chapter.start-page {break-before:page;}}
      @media screen {.figure-scroll {overflow-x:auto;}.source-table {min-width:780px;}.source-table.compact th,.source-table.compact td {font-size:12px;}}
      @media screen and (max-width:560px) {.figure-scroll.dense img {min-width:640px;}.cover-title {font-size:32px;}.cover {min-height:auto;padding-top:24pt;padding-bottom:24pt;}.cover-meta {margin-top:18pt;}}
    </style>'''
    body = [styles, '<main class="lesson">', '<section class="cover"><div><div class="cover-eyebrow">现有数据分析记录</div>',
        f'<h1 class="cover-title">{esc(TITLE).replace("：", "：<br>", 1)}</h1>',
        '<p class="cover-sub">先看实际答案，再看指标与方法。</p>',
        f'<p class="lead">{esc(interpretation["lead"])}</p><ul>',
        *['<li>' + esc(t) + '</li>' for t in takeaways],
        '</ul></div><div class="cover-meta">现有数据分析记录<br>2026-11-06</div></section>']
    in_chapter = False
    for kind, value in blocks:
        if kind == 'p':
            if not in_chapter:
                # The leading claim is on the cover; the data-scope paragraph
                # goes at the beginning of the first body chapter below.
                continue
            body.append('<p>' + esc(value) + '</p>')
        elif kind == 'h2':
            if in_chapter: body.append('</section>')
            section_class = 'chapter start-page' if value[0] == 'confusion' else 'chapter'
            body.append(f'<section class="{section_class}"><h1>' + esc(value[1].split('. ', 1)[-1]) + '</h1>')
            if not in_chapter:
                body.append('<p>' + esc(blocks[1][1]) + '</p>')
            in_chapter = True
        elif kind == 'table':
            body.append('<div class="table-wrap">' + value.to_html(index=False, border=0, escape=True, classes='kami-table') + '</div>')
        elif kind == 'h3':
            body.append('<h2>' + esc(value) + '</h2>')
        else:
            image = OUT / 'figures' / f'{value}.png'
            with Image.open(image) as img:
                width, height = img.size
            image_class = 'figure-scroll' if value == 'readable_01_changed_decisions' else 'figure-scroll dense'
            body.append(f'<figure><div class="{image_class}"><img src="{esc(str(image))}" width="{width}" height="{height}" alt="{esc(captions[value])}"></div>'
                        f'<figcaption>{esc(captions[value])}</figcaption></figure>')
    body.append('<p class="provenance">保存记录：metrics.csv（总体指标）、strain_summary.csv（逐株结果）、'
                'predictions.parquet（外层预测）、selected_candidates.csv（每折选型）、split_audit.csv（划分审计）、'
                'verification.json（独立核验）。这些文件是可复核的分析来源；本报告所需说明、图和逐株结果已直接呈现。</p>')
    body.append('</section><section class="chapter"><h1>附表：106株的等权识别率与主要错误去向</h1>')
    body.append('<p>各行对应一个来源，全部结果按来源编号排列。旧、新分别表示原5 s基线与嵌套选型的来源召回率；'
                '差值以百分点（pp）表示。n为动物数，同一来源的不同日期等权；所有并列的最大错误去向均保留，“无”表示本次未出现错误。</p>')
    body.append('<p>每个来源仅有4–14只动物。高召回、零召回及主要混淆对象均为本次留出结果，不能据此断言稳定可识别、'
                '绝对不可识别或生物学等价。候选库始终包含106个已知来源，未检验未知来源的拒识能力。</p>')
    body.append('<div class="table-wrap"><table class="kami-table compact source-table"><colgroup>' +
                ''.join(f'<col style="width:{percent}%">' for percent in [8, 21, 5, 10, 10, 11, 35]) + '</colgroup><thead><tr>' +
                ''.join('<th>' + s + '</th>' for s in ['来源', '菌属', 'n', '旧', '新', '差值', '新方法最大错误去向']) + '</tr></thead><tbody>')
    for row in sources.itertuples():
        values = [row.sample_id, row.genus, str(row.n_animals), f'{row.fixed_bins5_recall:.1%}',
                  f'{row.nested_all_recall:.1%}', f'{row.difference * 100:+.1f} pp', row.nested_all_leading_errors.replace('—', '无')]
        body.append('<tr>' + ''.join('<td>' + esc(v) + '</td>' for v in values) + '</tr>')
    body.append('</tbody></table></div><h2>资料与来源</h2><ul>')
    body.extend('<li>' + esc(reference) + '</li>' for reference in references)
    body.append('</ul></section></main>')
    markup = '\n'.join(body)
    assert '<a ' not in markup and '<script' not in markup
    (OUT / 'report.body.html').write_text(markup)
    subprocess.run([str(RUNTIME), '/Users/llllaaaa/.codex/skills/kami/scripts/build.py',
                    '--check-content', str(OUT / 'content.json')], check=True)
    subprocess.run([str(RUNTIME), str(BUILDER), '--title', TITLE, '--body', str(OUT / 'report.body.html'),
                    '--content', str(OUT / 'content.json'), '--out', str(OUT / 'report.html'), '--force'], check=True)
    # Package the same checked PNG bytes inside the delivered HTML. This changes
    # resource locations only; the PDF and scientific figures are unchanged.
    document = (OUT / 'report.html').read_text()
    packed = []
    for image in sorted((OUT / 'figures').glob('*.png')):
        target = f'src="{esc(str(image))}"'
        if target not in document:
            continue
        data = image.read_bytes()
        document = document.replace(target, 'src="data:image/png;base64,' + base64.b64encode(data).decode() + '"')
        packed.append(dict(path=str(image), sha256=hashlib.sha256(data).hexdigest()))
    assert len(packed) == sum(kind == 'figure' for kind, _ in blocks)
    (OUT / 'report.html').write_text(document)
    manifest = json.loads((OUT / 'report.build.json').read_text())
    manifest['image_packaging'] = dict(method='same PNG bytes embedded after Kami READY', images=packed)
    manifest['output_sha256']['html'] = hashlib.sha256(document.encode()).hexdigest()
    (OUT / 'report.build.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

