"""Structural/coverage checks; visual inspection remains a separate human pass."""
from collections import Counter
import csv
from html.parser import HTMLParser
import json
from pathlib import Path
import re

import fitz

OUT = Path(__file__).resolve().parent


class InspectHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags=Counter();self.links=[];self.images=[];self.events=[]
        self.source_rows=0;self.in_source=False;self.in_body=False;self.targets=[]

    def handle_starttag(self, tag, attrs):
        attrs=dict(attrs);self.tags[tag]+=1
        if 'id' in attrs or ('name' in attrs and tag=='a'):self.targets.append((tag,attrs))
        if 'href' in attrs and not (tag=='link' and attrs.get('rel')=='icon' and attrs['href'].startswith('data:')):
            self.links.append((tag,attrs['href']))
        if tag=='img':self.images.append(attrs.get('src',''))
        if tag=='meta' and attrs.get('http-equiv','').lower()=='refresh':self.links.append(('refresh',attrs))
        self.events.extend((tag,k) for k in attrs if k.startswith('on'))
        if tag=='table' and 'source-table' in attrs.get('class','').split():self.in_source=True
        if tag=='tbody' and self.in_source:self.in_body=True
        if tag=='tr' and self.in_source and self.in_body:self.source_rows+=1

    def handle_endtag(self,tag):
        if tag=='tbody':self.in_body=False
        if tag=='table':self.in_source=False


def check():
    markup=(OUT/'report.html').read_text()
    parser=InspectHTML();parser.feed(markup)
    forbidden=['a','area','nav','button','input','select','form','iframe','script','details','base']
    assert not any(parser.tags[t] for t in forbidden)
    assert not parser.links and not parser.events and not parser.targets
    assert len(parser.images)==6 and all(v.startswith('data:image/png;base64,') for v in parser.images)
    assert parser.source_rows==106
    assert not re.search(r'url\([\s\"\x27]*https?://',markup)
    document=fitz.open(OUT/'report.pdf')
    assert not document.get_toc() and not any(page.get_links() for page in document)
    actions=[]
    for xref in range(1,document.xref_length()):
        obj=document.xref_object(xref)
        if re.search(r'/S\s*/(URI|GoToR?|Launch|JavaScript)\b|/OpenAction\b',obj):actions.append(xref)
    assert not actions
    font_counts=Counter()
    page_rows=[]
    text=''
    for i,page in enumerate(document):
        page_text=page.get_text();text+=page_text
        assert len(page_text.strip())>20
        page_rows.append(dict(page=i+1,characters=len(page_text),images=len(page.get_images())))
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                for span in line['spans']:
                    n=sum('\u4e00'<=c<='\u9fff' for c in span['text'])
                    if n:font_counts[span['font']]+=n
    assert font_counts and all('TsangerJinKai' in f for f in font_counts)
    with (OUT/'report_source_outcomes.csv').open() as file: sources=list(csv.DictReader(file))
    with (OUT/'metrics.csv').open() as file: metrics={r['model']:r for r in csv.DictReader(file)}
    assert len(sources)==106 and len({r['sample_id'] for r in sources})==106
    assert sum(int(r['trials']) for r in sources)==2696
    for model in ['select_amplitude','select_bins5','select_full','all_methods']:
        assert sum(int(r[model]) for r in sources)==int(metrics[model]['n_correct'])
    assert all(r['sample_id'] in text for r in sources)
    result=dict(status='PASS',pdf_pages=len(document),html_source_rows=parser.source_rows,
                embedded_figures=len(parser.images),html_navigation_elements=0,pdf_link_actions=0,
                pdf_outline_entries=0,pdf_other_navigation_actions=0,cjk_font_characters=dict(font_counts),
                source_count=106,trial_denominator=2696,page_structure=page_rows,
                visual_status='PENDING: inspect final PDF page images and browser viewports separately')
    (OUT/'delivery_structure_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':check()
