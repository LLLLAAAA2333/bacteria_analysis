"""Inventory saved scientific outputs; never execute analyses or notebooks.

PNG/SVG/PDF siblings are alternative exports. Exact raster duplicates share an
atlas entry. Embedded notebook images are extracted without changing pixels.
PDF-only figures retain every page. Source hashes are recorded before rendering.
"""
from pathlib import Path
import base64
import csv
import hashlib
import json
import re
import shutil

from PIL import Image
import pymupdf

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/all_results_20261106'
ASSETS = OUT / 'assets'
OLD = ROOT / 'reports/figure_guide_20261027'
TOPICS = ['population', 'representation', 'chemical_neural', 'genus', 'local_states', 'examples']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_path(p):
    return not any(x.startswith('.') or x in {'__pycache__', 'models', 'execution_evidence'} for x in p.parts)


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    roots = [ROOT/'poster/figures', ROOT/'poster/tables', ROOT/'poster/docs', ROOT/'poster/data/prepared', ROOT/'output/jupyter-notebook']
    roots += [ROOT/'reports'/t for t in TOPICS]
    roots += [ROOT/'analysis/explorations'/t for t in TOPICS]
    roots += [d for d in (ROOT/'analysis/explorations').iterdir() if d.is_dir() and d.name not in TOPICS+['all_results_20261106']]
    files = sorted({f for r in roots for f in r.rglob('*') if f.is_file() and clean_path(f.relative_to(ROOT))})
    records, figures, pixel_lookup, hashes = [], [], {}, {}
    old = {}
    for name in ['neural_chapters.json', 'chemical_chapters.json']:
        for c in json.loads((OLD/name).read_text())['chapters']:
            for plate in c['plates']:
                for f in plate['figures']:
                    old[f['path']] = dict(chapter=c['id'], title=f['title'], caption_zh=f['caption'], reading=plate['reading'], finding=plate['finding'])

    def group(p):
        rel=p.relative_to(ROOT)
        if rel.parts[0]=='poster': return 'current', 'poster'
        if rel.parts[:2]==('analysis','explorations'):return 'current',rel.parts[2]
        if rel.parts[0]=='reports' and rel.parts[1] in TOPICS:return 'history', '/'.join(rel.parts[1:3])
        return 'notebooks',rel.parts[2] if len(rel.parts)>2 else 'notebooks'

    def add_image(source, path, page=None, context=None):
        with Image.open(path) as im:
            rgb=im.convert('RGBA'); key=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest();size=im.size
        rel=str(source.relative_to(ROOT));bucket, grp=group(source)
        if key in pixel_lookup:
            f=pixel_lookup[key];f['aliases'].append({'source':rel,'page':page});return f['id']
        ident=f'F{len(figures)+1:04d}'
        dst=ASSETS/(ident+path.suffix.lower());shutil.copy2(path,dst)
        f=dict(id=ident,source=rel,page=page,asset=str(dst.relative_to(OUT)),width=size[0],height=size[1],bucket=bucket,group=grp,aliases=[],sha256=sha(path),pixel_sha256=key)
        f.update(old.get(str(source),{}))
        if context:f['notebook_context']=context
        figures.append(f);pixel_lookup[key]=f;return ident

    for p in files:
        ext=p.suffix.lower(); rel=str(p.relative_to(ROOT))
        if ext not in {'.png','.jpg','.jpeg','.svg','.pdf','.csv','.json','.md','.html','.npz','.pkl','.parquet','.txt'}:continue
        r=dict(path=rel,kind=ext[1:],bytes=p.stat().st_size,sha256=sha(p),figure_ids=[])
        hashes[rel]=r['sha256']
        if ext=='.csv':
            try:
                with p.open(newline='',encoding='utf-8-sig') as handle:
                    it=csv.reader(handle);r['columns']=next(it,[]);r['rows']=sum(1 for _ in it)
            except (UnicodeError,csv.Error):r['table_read']='not decoded'
        if ext in {'.png','.jpg','.jpeg'}:
            r['figure_ids']=[add_image(p,p)];r['disposition']='rendered-or-exact-duplicate'
        elif ext in {'.svg','.pdf'}:
            siblings=[p.with_suffix(x) for x in ['.png','.jpg','.jpeg']]
            if any(s.exists() for s in siblings):r['disposition']='alternative-export'
            elif ext=='.pdf':
                doc=pymupdf.open(p)
                r['pdf_pages']=len(doc)
                # Exhaustive pair archives have 1,479 pages each. Preserve the
                # complete original PDF with a cover preview, not thousands of
                # redundant raster pages inside the reading atlas.
                if len(doc)>50:
                    archive=ASSETS/('archive_'+r['sha256'][:12]+'.pdf')
                    shutil.copy2(p,archive);r['archive_asset']=str(archive.relative_to(OUT))
                for i in range(min(len(doc),1) if len(doc)>50 else len(doc)):
                    page=doc[i]
                    tmp=OUT/f'_pdf_{i}.png';page.get_pixmap(dpi=180).save(tmp)
                    r['figure_ids'].append(add_image(p,tmp,i+1));tmp.unlink()
                r['disposition']='complete-large-archive-with-preview' if len(doc)>50 else 'all-pdf-pages-rendered'
            else:
                r['disposition']='svg-only-source'
        else:r['disposition']='indexed-source-or-table'
        records.append(r)

    notebooks=sorted([*(ROOT/'reports/notebooks/analysis').glob('*.ipynb'),*(ROOT/'reports/notebooks/poster').glob('*.ipynb'),*(ROOT/'poster/notebooks').glob('*.ipynb')])
    for p in notebooks:
        n=json.loads(p.read_text());rel=str(p.relative_to(ROOT));hashes[rel]=sha(p);ids=[];last_md=''
        for ci,cell in enumerate(n['cells']):
            src=''.join(cell.get('source',[]))
            if cell['cell_type']=='markdown':last_md=src
            for oi,o in enumerate(cell.get('outputs',[])):
                data=o.get('data',{})
                if 'image/png' in data:
                    tmp=OUT/'_notebook.png';tmp.write_bytes(base64.b64decode(''.join(data['image/png'])))
                    ident=add_image(p,tmp,context=dict(cell=ci+1,output=oi+1,markdown=last_md[:5000],code=src[:5000]));ids.append(ident);tmp.unlink()
                elif data or o.get('text'):
                    text=''.join(data.get('text/plain',o.get('text',[])))
                    if text: records.append(dict(path=f'{rel}#cell-{ci+1}-output-{oi+1}',kind='notebook-text',bytes=len(text.encode()),sha256=hashlib.sha256(text.encode()).hexdigest(),disposition='indexed-notebook-text',text=text[:30000],figure_ids=[]))
        records.append(dict(path=rel,kind='ipynb',bytes=p.stat().st_size,sha256=sha(p),disposition='saved-outputs-extracted',figure_ids=ids))
    # Make sibling export links resolvable to the same figure entry.
    by_path={r['path']:r for r in records}
    for r in records:
        if r['disposition']=='alternative-export':
            for ext in ['.png','.jpg','.jpeg']:
                other=by_path.get(str(Path(r['path']).with_suffix(ext)))
                if other:r['figure_ids']=other['figure_ids'];break
    payload=dict(date='2026-11-06',scope=[str(x.relative_to(ROOT)) for x in roots],rules=['No raw data modified; no fits or notebook execution.','Same-stem formats indexed together; only exact pixel duplicates merged.','All PDF-only pages and saved notebook PNG outputs extracted.','Prior guide, slide layouts, QA screenshots, hidden build caches and obsolete notebook backup copies excluded as packaging duplicates.'],figures=figures,files=records,source_hashes=hashes)
    (OUT/'inventory.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    with (OUT/'file_inventory.csv').open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=['path','kind','bytes','sha256','disposition','rows','columns','figure_ids'],extrasaction='ignore');w.writeheader();w.writerows(records)
    print(json.dumps(dict(files=len(records),unique_figures=len(figures),by_bucket={k:sum(f['bucket']==k for f in figures) for k in ['current','history','notebooks']},svg_only=[r['path'] for r in records if r['disposition']=='svg-only-source']),indent=2))


if __name__=='__main__':main()
