"""Inspect the saved Figure 4 coordinates; never fit PLS or a regression.

Run from the repository root:
    .pixi/envs/default/bin/python analysis/explorations/pls_subsets_20261027/explore_saved_pls.py

Each row is one strain. Both axes are dimensionless, learned on the same 106
strains. These outputs are descriptive inspection resources, not validation.
The plotting functions are also callable from the existing analysis notebook.
"""
from datetime import datetime
from hashlib import sha256
import html
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'poster/src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

from poster_analysis.pls_subset_display import (
    genus_palette, plot_genus_overview, plot_id_overview, plot_subset_panels,
)

SAVED = ROOT / 'poster/data/prepared/figure4_pls_20261018'
COHORT = ROOT / 'analysis/explorations/chemical_neural_plssvd_unit_comparison_20261018/cohort.csv'
MEMBERS = COHORT.with_name('source_membership.csv')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def make_subsets(frame):
    """Cover every nonempty ID block, genus, and recorded date, using metadata.

    ID blocks are display categories only. Date groups overlap for multi-date
    strains; their y remains the saved across-date strain average projection.
    No group is chosen using its correlation, residual, or apparent fit.
    """
    numbers = frame.strain.str.extract(r'^A(\d+)$', expand=False)
    if numbers.isna().any():
        raise ValueError('Expected Axxx strain identifiers')
    blocks = (numbers.astype(int) - 1) // 100
    by_id = {}
    for block in sorted(blocks.unique()):
        name = f'A{100*block+1:03d}-A{100*block+100:03d}'
        by_id[name] = frame.loc[blocks.eq(block), 'strain'].tolist()
    counts = frame.genus.value_counts()
    genera = sorted(counts.index, key=lambda g: (-int(counts[g]), g))
    by_genus = {g: frame.loc[frame.genus.eq(g), 'strain'].tolist() for g in genera}
    dates = frame.dates.str.split(';')
    by_date = {
        f'{date[:4]}-{date[4:6]}-{date[6:]}':
        frame.loc[dates.map(lambda values: date in values), 'strain'].tolist()
        for date in sorted({date for values in dates for date in values})
    }
    return {'ID block': by_id, 'Genus': by_genus, 'Date membership': by_date}


def describe(frame):
    """Separate the fixed line's error from a descriptive within-group r.

    Fixed-line R2 uses the subset mean in SST. It can be negative and is not
    held-out R2. We deliberately omit r for n < 3, where two nonidentical points
    would mechanically give |r|=1. This is a display policy, not a power rule.
    """
    x, y, prediction = (frame[c].to_numpy(float) for c in
                       ['chemical_score', 'unit_response_projection', 'saved_trend'])
    if not len(x) or not np.isfinite([x, y, prediction]).all():
        raise ValueError('Nonempty finite saved coordinates required')
    sse = float(np.sum((y - prediction)**2))
    sst = float(np.sum((y - y.mean())**2))
    r = (float(np.corrcoef(x, y)[0, 1])
         if len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0 else float('nan'))
    return dict(n_strains=len(x), n_genera=frame.genus.nunique(), pearson_r=r,
                pearson_r_squared=r*r,
                fixed_line_r2=1-sse/sst if sst > 0 else float('nan'),
                rmse=float(np.sqrt(sse/len(x))), sse=sse, sst_subset_mean=sst,
                x_min=float(x.min()), x_max=float(x.max()),
                y_min=float(y.min()), y_max=float(y.max()))


def write_explorer(frame, subsets, colors, limits, gamma):
    """Write an offline Plotly scatter with metadata filters and Axxx lookup."""
    points = frame[['strain', 'genus', 'chemical_score',
                    'unit_response_projection', 'dates']].to_dict('records')
    groups = {'All strains': frame.strain.tolist()}
    for kind, mapping in subsets.items():
        groups.update({f'{kind}: {name}': ids for name, ids in mapping.items()})
    options = ''.join(f'<option>{html.escape(name)}</option>' for name in groups)
    # JSON goes in an inert data element; escape '<' against closing script tags.
    numbers = frame.strain.str[1:].astype(int)
    payload = json.dumps(dict(points=points, groups=groups, colors=colors,
                              limits=limits, gamma=gamma,
                              id_min=int(numbers.min()), id_max=int(numbers.max()))).replace('<', '\\u003c')
    page = '''<!doctype html><html lang="en"><meta charset="utf-8">
<title>Frozen PLS coordinates: subset inspection</title>
<style>body{font:15px system-ui,sans-serif;color:#253640;margin:24px auto;max-width:1250px;padding:0 20px}
h1{font-size:23px} .controls{display:flex;gap:18px;flex-wrap:wrap;align-items:center}
select,input{font:inherit;padding:5px} #chart{height:710px}p{line-height:1.5}
.note{color:#52616b;font-size:14px;max-width:1050px}a{color:#28789b}</style>
<h1>Frozen PLS coordinates</h1>
<p class="note">106 strains. Sample-internal descriptive inspection. Original chemical and neural axes,
centers, scales, and calibration line are fixed. Grey points show the rest of the cohort.</p>
<div class="controls"><label>Subset <select id="subset">__OPTIONS__</select></label>
<label>Color <select id="mode"><option value="genus">Genus</option><option value="id">Axxx identifier</option></select></label>
<label>Find strain <input id="search" placeholder="A178" size="9"></label>
<label><input id="labels" type="checkbox">Show Axxx labels</label></div>
<div id="chart"></div><p id="count"></p>
<p class="note">Hover for strain, genus, coordinates and contributing dates. Axxx colors encode identifiers only;
numeric spacing has no biological meaning. Date membership panels retain across-date strain coordinates:
six strains belong to two dates, and those memberships are not independent observations.
The dashed line is the original full-cohort calibration, not a subset fit.</p>
<p><a href="subset_metrics.csv">All descriptive metrics</a> ·
<a href="genus_panels.pdf">All 29 genera</a> ·
<a href="analysis_notes.md">Statistical design and captions</a></p>
<script>__PLOTLY__</script><script type="application/json" id="data">__DATA__</script>
<script>
const d=JSON.parse(document.getElementById('data').textContent);
const q=id=>document.getElementById(id);
const hover='%{customdata[0]}<br>%{customdata[1]}<br>Chemical: %{x:.4f}<br>Neural: %{y:.4f}<br>Dates: %{customdata[2]}<extra></extra>';
const cd=p=>[p.strain,p.genus,p.dates];
function draw(){
 const selected=new Set(d.groups[q('subset').value]), active=d.points.filter(p=>selected.has(p.strain));
 const others=d.points.filter(p=>!selected.has(p.strain));
 const label=q('labels').checked;
 const traces=[{x:others.map(p=>p.chemical_score),y:others.map(p=>p.unit_response_projection),
  customdata:others.map(cd),hovertemplate:hover,mode:'markers',type:'scatter',name:'Other strains',
  marker:{color:'#dce1e4',size:7},showlegend:false},
 {x:d.limits.x,y:d.limits.x.map(x=>x*d.gamma),mode:'lines',name:'Full-cohort line',
  line:{color:'#69777d',width:1.5,dash:'dash'},hoverinfo:'skip',showlegend:false}];
 const trace=(ps,name,color)=>({x:ps.map(p=>p.chemical_score),y:ps.map(p=>p.unit_response_projection),
  customdata:ps.map(cd),hovertemplate:hover,type:'scatter',mode:label?'markers+text':'markers',
  text:ps.map(p=>p.strain),textposition:'top center',textfont:{size:10},name:name,
  marker:{color:color,size:10,line:{color:'white',width:.5}},cliponaxis:false});
 if(q('mode').value==='genus'){
  for(const [g,c] of Object.entries(d.colors)){
   const ps=active.filter(p=>p.genus===g); if(ps.length)traces.push(trace(ps,g+' (n='+ps.length+')',c));
  }
 }else{
  const t=trace(active,'Strain ID',active.map(p=>Number(p.strain.slice(1))));t.showlegend=false;
  const gap=.1*(d.id_max-d.id_min);
  const ticks=[...new Set([d.id_min,...[100,200,300].filter(n=>n-d.id_min>=gap&&d.id_max-n>=gap),d.id_max])];
  Object.assign(t.marker,{colorscale:'Cividis',cmin:d.id_min,cmax:d.id_max,showscale:true,
   colorbar:{title:{text:'Strain ID<br>(identifier only)'},tickvals:ticks,ticktext:ticks.map(n=>'A'+String(n).padStart(3,'0'))}});
  traces.push(t);
 }
 const query=q('search').value.trim().toUpperCase();
 const found=d.points.filter(p=>p.strain===query);
 if(found.length){const t=trace(found,query,'rgba(0,0,0,0)');
  t.marker={symbol:'circle-open',size:21,color:'#111',line:{width:2}};
  t.text=found.map(p=>p.strain);t.mode='markers+text';t.showlegend=false;traces.push(t);}
 Plotly.react('chart',traces,{margin:{l:80,r:230,t:25,b:70},
  xaxis:{title:{text:'Chemical composition score'},range:d.limits.x,zeroline:false},
  yaxis:{title:{text:'Neural configuration score'},range:d.limits.y,zeroline:true,zerolinecolor:'#e5e8ea'},
  legend:{x:1.02,y:1,font:{size:11}},paper_bgcolor:'white',plot_bgcolor:'white',
  font:{family:'Arial, sans-serif',color:'#253640'},uirevision:'frozen'},
  {responsive:true,displaylogo:false,toImageButtonOptions:{filename:'frozen_pls_subset',format:'svg'}});
 q('count').textContent='Selected: '+active.length+' unique strains.'+
  (query?' Lookup: '+(found.length?query+(selected.has(query)?' is selected.':' is outside the selected subset.'):'no exact match.'):'');
}
['subset','mode','labels'].forEach(id=>q(id).addEventListener('change',draw));
q('search').addEventListener('input',draw);draw();
</script></html>'''
    page = page.replace('__OPTIONS__', options).replace('__DATA__', payload)
    page = page.replace('__PLOTLY__', get_plotlyjs())
    (OUT / 'scatter_explorer.html').write_text(page, encoding='utf-8')


def run():
    inputs = [SAVED/'scatter_display.csv', SAVED/'verification.json', COHORT, MEMBERS]
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in inputs}
    original = pd.read_csv(inputs[0], float_precision='round_trip')
    settings = json.loads(inputs[1].read_text())
    cohort = pd.read_csv(COHORT, dtype={'dates': str})
    members = pd.read_csv(MEMBERS, dtype={'date': str})
    if (not original.strain.is_unique or not cohort.strain.is_unique
            or original.genus.isna().any()):
        raise ValueError('Unique strain metadata and nonmissing genera required')
    frame = original.merge(cohort[['strain', 'genus', 'dates']], on=['strain', 'genus'],
                           validate='one_to_one', how='left')
    if len(frame) != settings['n_strains'] or frame.dates.isna().any():
        raise ValueError('Cohort metadata do not match the saved scatter')
    for row in frame.itertuples():
        dates = set(members.loc[members.sample_id.eq(row.strain), 'date'])
        if dates != set(row.dates.split(';')):
            raise ValueError(f'Source dates disagree for {row.strain}')
    np.testing.assert_array_equal(frame[original.columns].to_numpy(), original.to_numpy())
    nonzero = frame.loc[frame.chemical_score.ne(0)].iloc[0]
    gamma = float(nonzero.saved_trend/nonzero.chemical_score)
    np.testing.assert_allclose(frame.saved_trend, gamma*frame.chemical_score,
                               atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(describe(frame)['fixed_line_r2'], settings['projection_r2'],
                               atol=1e-12, rtol=0)
    subsets = make_subsets(frame)
    rows = [dict(subset_type='All', subset='All strains', **describe(frame))]
    memberships = []
    for kind, mapping in subsets.items():
        for name, ids in mapping.items():
            part = frame.loc[frame.strain.isin(ids)]
            rows.append(dict(subset_type=kind, subset=name, **describe(part)))
            memberships.extend(dict(subset_type=kind, subset=name, strain=s) for s in ids)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT/'subset_metrics.csv', index=False)
    pd.DataFrame(memberships).to_csv(OUT/'subset_memberships.csv', index=False)
    frame.to_csv(OUT/'scatter_points.csv', index=False)
    colors, limits = genus_palette(frame), settings['coordinate_limits']
    pd.DataFrame([dict(genus=g, color_hex=c, n_strains=int(frame.genus.eq(g).sum()))
                  for g, c in colors.items()]).to_csv(OUT/'genus_colors.csv', index=False)
    style = {'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none',
             'axes.spines.top': False, 'axes.spines.right': False}
    with plt.rc_context(style):
        figures = {
            'all_by_genus': plot_genus_overview(frame, limits, colors),
            'all_by_id': plot_id_overview(frame, limits),
            'id_block_panels': plot_subset_panels(frame, subsets['ID block'], limits, colors, ncols=2),
            'date_membership_panels': plot_subset_panels(frame, subsets['Date membership'], limits, colors),
            'genus_panels': plot_subset_panels(frame, subsets['Genus'], limits, colors, ncols=4),
        }
        for name, fig in figures.items():
            for ext in ['png', 'pdf', 'svg']:
                fig.savefig(OUT/f'{name}.{ext}', dpi=180, bbox_inches='tight')
            plt.close(fig)
    write_explorer(frame, subsets, colors, limits, gamma)
    assert all(digest(ROOT/path) == value for path, value in hashes.items())
    checks = dict(saved_coordinates_exactly_preserved=True, original_line_preserved=True,
                  full_cohort_r2_matches_saved=True, source_files_unchanged=True,
                  metadata_and_source_dates_match=True, pls_refitted=False,
                  regression_refitted=False, notebook_executed=False)
    manifest = dict(created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                    source_score_id='pls_chemical_score_v1_unit_full_cohort_20261018',
                    input_sha256=hashes, n_strains=len(frame),
                    code_sha256={str(p.relative_to(ROOT)): digest(p) for p in
                                 [Path(__file__).resolve(), ROOT/'poster/src/poster_analysis/pls_subset_display.py']},
                    n_genera=frame.genus.nunique(), n_dates=members.date.nunique(),
                    n_animals=members.animal_id.nunique(), gamma=gamma,
                    coordinate_limits=limits, checks=checks,
                    subset_rules='All nonempty 100-number ID blocks, all genera, all date memberships; no outcome selection',
                    date_memberships=sum(map(len, subsets['Date membership'].values())),
                    correlation_policy='Descriptive only; not reported for n<3; undefined for constant input; no p-values or CIs',
                    fixed_line_r2_definition='1-SSE/sum_subset((y-mean_subset(y))**2); not held-out R2',
                    id_color='Cividis by numeric Axxx identifier; identifier only, not a biological quantity',
                    output_sha256={p.name: digest(p) for p in OUT.iterdir()
                                   if p.is_file() and p.name != 'manifest.json'})
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(metrics.loc[metrics.subset_type.isin(['All', 'ID block']),
                      ['subset', 'n_strains', 'pearson_r', 'fixed_line_r2']].to_string(index=False))
    print(f'{len(subsets["Genus"])} genera; {len(subsets["Date membership"])} date groups; saved coordinates unchanged.')


if __name__ == '__main__':
    run()
