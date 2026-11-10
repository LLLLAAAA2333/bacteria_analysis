"""Supporting review figures and a self-contained all-strain data browser."""
from pathlib import Path
import html
import json
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .constants import NEURONS
from .score_interpretation import digest, weighted_ranks


def render_review(data, tables, curves45, output):
    output = Path(output)
    figures = output/'figures'
    figures.mkdir(exist_ok=True)
    score, genus = data['score'], data['context'].genus
    order = score.sort_values(kind='stable').index
    b = tables['broad_reference'].iloc[:,0]
    metrics = tables['neural_metrics']
    captions = {}

    def save(fig, name, caption):
        fig.savefig(figures/f'{name}.png', dpi=160, bbox_inches='tight')
        fig.savefig(figures/f'{name}.svg', bbox_inches='tight')
        plt.close(fig)
        captions[name] = caption

    with plt.rc_context({'font.family':'DejaVu Sans', 'font.size':10, 'svg.fonttype':'none',
                         'axes.spines.top':False, 'axes.spines.right':False}):
        fig, axes = plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
        for ax, values, label in zip(axes,[b,metrics.measured_population_rms_0_40,metrics.retained_neuron_count],
                                    ['Panel abundance reference B','Measured population RMS (ΔF/F₀)','Retained neurons']):
            ax.scatter(score,values,s=22,alpha=.7,c='#367E93',edgecolor='white',lw=.3)
            ax.set(xlabel='Frozen chemical score',ylabel=label)
        save(fig,'abundance_and_response',
             'All 106 strains, one point per strain. B is the median of centered nonmember family log2 concentrations. '
             'Population RMS uses measured, ungated mean traces over 0–40 s, all 13 neurons. '
             'Retained neurons have at least one date passing the existing SNR ≥ 0.5 and n ≥ 2 animal gate; '
             'this is a gate-dependent count, not an independent physiological measure. No example selection or fitted curves.')

        fig, axes = plt.subplots(2,4,figsize=(13,6.5),layout='constrained')
        raw, qc = tables['member_raw_concentrations'], tables['member_qc_concentrations']
        for j,m in enumerate(data['members']):
            axes[0,j].scatter(score,raw[m],s=17,alpha=.65,c='#367E93')
            axes[0,j].set(yscale='log',xlabel='Frozen score',ylabel='Concentration (ng/mL)',title='\n'.join(textwrap.wrap(m,20)))
            axes[1,j].plot(range(1,40),qc[m]/qc[m].median(),'.-',ms=3,lw=.8,color='#A86939')
            axes[1,j].set(xlabel='QC label number',ylabel='QC / QC median')
        save(fig,'member_measurements',
             'All 106 strain concentrations and all 39 labeled QC samples for each score member. Top y axes are logarithmic '
             'and have separate ranges. Member–score associations are self-containing and are not interpretation evidence. '
             'QC label number is not verified injection order; connected points do not establish chronological drift.')

        assoc = tables['neural_associations'].set_index(['weighting','feature'])
        prefixes = ['unit__','ungated__','addition__','window_05_10__','window_10_15__','removal__']
        labels = ['Unit\ncoefficient','Ungated\ncoefficient','Addition\n0–5 s','Late stimulus\n5–10 s','After removal\n10–15 s','Removal\ncontrast']
        fig,axes=plt.subplots(1,2,figsize=(13,6.4),layout='constrained')
        for ax,weight in zip(axes,['strain_equal','genus_equal']):
            matrix=np.array([[assoc.loc[(weight,p+n),'rho'] for p in prefixes] for n in NEURONS])
            im=ax.imshow(matrix,cmap='RdBu_r',vmin=-.6,vmax=.6,aspect='auto')
            ax.set(xticks=range(len(labels)),xticklabels=labels,yticks=range(13),yticklabels=NEURONS,
                   title='Equal strain weight' if weight=='strain_equal' else 'Equal genus weight')
            ax.tick_params(axis='x',labelsize=8)
        fig.colorbar(im,ax=axes,shrink=.7,label='Rank correlation with score',extend='neither')
        save(fig,'neural_response_associations',
             'All 13 neurons; descriptive rank associations on all 106 strains. Equal genus weights use inverse genus size '
             'and weighted mid-CDF ranks. Addition is mean [0,5) minus prestimulus [−5,0); removal contrast is mean [10,15) '
             'minus [5,10), not the absolute post-removal response. Unit coefficients use the existing gate and normalization. '
             'Ungated coefficients and measured windows retain amplitude. No time window was selected by association strength. '
             'AWCON and AWCOFF are cell-subtype labels, not stimulus phases. Color limits ±0.6 contain every plotted value.')

        names = sorted(tables['nonmember_associations'].feature.unique())
        ca = tables['nonmember_associations'].set_index(['weighting','feature'])
        fig,axes=plt.subplots(1,3,figsize=(21,18),layout='constrained')
        for ax,subset in zip(axes,np.array_split(names,3)):
            matrix=np.array([[ca.loc[(w,n),c] for w in ['strain_equal','genus_equal'] for c in ['rho','partial_rho']] for n in subset])
            im=ax.imshow(matrix,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto')
            display_names=[n.replace('（','(').replace('）',')') for n in subset]
            ax.set(yticks=range(len(subset)),yticklabels=display_names,xticks=range(4),
                   xticklabels=['Strain\nraw','Strain\nadjusted','Genus\nraw','Genus\nadjusted'])
            ax.tick_params(axis='y',labelsize=7)
        fig.colorbar(im,ax=axes,shrink=.35,label='Rank / rank-residual correlation')
        save(fig,'all_nonmember_associations',
             'All 157 eligible nonmember annotations in alphabetical order, without association-based filtering. '
             'Four members and N-Alpha-acetyllysine (same Mass-column family as Trimethyllysine) are excluded. '
             'Adjusted correlations remove ranks of B computed without the target family. '
             'Family denotes a measurement grouping, not a biological family. These are exploratory associations without p-values.')

    write_browser(data,tables,curves45,output,captions)
    (output/'figure_captions.json').write_text(json.dumps(captions,indent=2,ensure_ascii=False)+'\n')
    manifest=json.loads((output/'manifest.json').read_text())
    manifest['code_sha256'][str(Path(__file__).relative_to(data['root']))]=digest(__file__)
    for path in [*figures.glob('*'),output/'review.html',output/'figure_captions.json']:
        manifest['output_sha256'][str(path.relative_to(output))]=digest(path)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


def write_browser(data,tables,curves45,output,captions):
    """All feature scatters and all strain curves, embedded without dependencies."""
    score=data['score']; ids=score.sort_values(kind='stable').index
    names=sorted(tables['nonmember_associations'].feature.unique())
    indices=data['x'].index.get_indexer(ids)
    payload=dict(ids=ids.tolist(),genus=data['context'].loc[ids,'genus'].tolist(),
                 dates=data['context'].loc[ids,'dates'].astype(str).tolist(),
                 score=score.loc[ids].tolist(),names=names,neurons=NEURONS,
                 chemistry=data['x'].loc[ids,names].to_numpy().T.tolist(),
                 curves=curves45[indices].tolist(),
                 controls=tables['nonmember_controls'].loc[ids,names].to_numpy().T.tolist())
    # All series currently complete; JSON null would be required for future gaps.
    encoded=json.dumps(payload,allow_nan=False).replace('</','<\\/')
    image_blocks=''.join(f'<figure><a href="figures/{n}.svg"><img src="figures/{n}.png" loading="lazy"></a><figcaption>{html.escape(c)}</figcaption></figure>' for n,c in captions.items())
    tables_html=''.join(f'<details><summary>{title}</summary><div class="table">{frame.to_html(index=False, float_format=lambda x:f"{x:.4f}",escape=True)}</div></details>' for title,frame in [
        ('All nonmember associations',tables['nonmember_associations']),
        ('All neural associations',tables['neural_associations']),
        ('Genus and member influence on neural direction',tables['influence_directions']),
        ('Reused internal validation',tables['reused_validation'])])
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><link rel="icon" href="data:,"><title>Frozen chemical score — evidence review</title>
<style>body{max-width:1400px;margin:32px auto;padding:0 24px;font:16px/1.5 system-ui;color:#25353d}h1{font-size:28px}h2{margin-top:36px}select,button{font:inherit;padding:6px;margin:6px}svg{max-width:100%;height:auto}img{width:100%;height:auto}figure{margin:28px 0}figcaption,.note{color:#54636d;font-size:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px}.table{overflow:auto;max-height:600px}table{border-collapse:collapse;font-size:12px}th,td{padding:5px;border-bottom:1px solid #ddd;white-space:nowrap}summary{cursor:pointer;padding:12px;background:#f0f4f5;margin-top:8px}</style>
<h1>Frozen chemical score: evidence review</h1>
<p>106 strains · 29 genera · 157 nonmember annotations · 13 neurons. Exploratory evidence, conditional on unresolved measurement checks.</p>
<p class="note">Raw concentrations and measured animal-mean traces remain unchanged. The four-member formula, standardization and neural templates are fixed. No functional or causal label has been established.</p>
<h2>Inspect every nonmember chemical</h2><select id="chemical"></select><button id="prevChem">Previous</button><button id="nextChem">Next</button><div id="scatter"></div>
<p class="note">All 106 strains; hover over points for strain, genus and values. Left: log₂ concentration (ng/mL reference). Right: equal-strain rank residuals after adjusting for B without the selected chemical's measurement family. Axis ranges adapt to each chemical.</p>
<h2>Inspect measured neural time courses</h2><select id="strain"></select><button id="prevStrain">Previous</button><button id="nextStrain">Next</button><p id="strainInfo"></p><div id="curves" class="grid"></div>
<p class="note">Measured ΔF/F₀: equal animals within date, then equal available dates. Grey shading marks stimulus [0,10) s. Per-neuron y ranges are fixed across all strains; different neurons may have different ranges. No gate or template reconstruction is applied to these traces. These are descriptive means, not independent biological replicates or confidence intervals.</p>
<h2>Complete supporting figures</h2>IMAGES<h2>Complete result tables</h2>TABLES
<script>const D=DATA;
const chem=document.querySelector('#chemical'),strain=document.querySelector('#strain');
D.names.forEach((n,i)=>chem.add(new Option(n,i)));D.ids.forEach((s,i)=>strain.add(new Option(s+' · '+D.genus[i],i)));
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
function plot(x,y,title,xlabel,ylabel,limits=null,line=false,labels=[]){const W=540,H=310,L=68,R=20,T=32,B=52;let lo=limits?limits[0]:Math.min(0,...y),hi=limits?limits[1]:Math.max(0,...y);let pad=(hi-lo)*.06||.1;lo-=pad;hi+=pad;let xmin=Math.min(...x),xmax=Math.max(...x),xp=t=>L+(t-xmin)/(xmax-xmin)*(W-L-R),yp=t=>H-B-(t-lo)/(hi-lo)*(H-T-B);let out=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)}"><text x="${L}" y="20" font-size="14">${esc(title)}</text>`;if(line)out+=`<rect x="${xp(0)}" y="${T}" width="${xp(10)-xp(0)}" height="${H-T-B}" fill="#edf0f1"/>`;out+=`<path d="M ${L} ${T} V ${H-B} H ${W-R}" fill="none" stroke="#829199"/><line x1="${L}" x2="${W-R}" y1="${yp(0)}" y2="${yp(0)}" stroke="#c7cfd3"/>`;for(let k=0;k<5;k++){let xx=xmin+(xmax-xmin)*k/4,yy=lo+(hi-lo)*k/4;out+=`<text x="${xp(xx)}" y="${H-B+20}" font-size="11" text-anchor="middle">${xx.toFixed(1)}</text><text x="${L-7}" y="${yp(yy)+4}" font-size="11" text-anchor="end">${yy.toFixed(2)}</text>`;}if(line)out+=`<polyline points="${x.map((v,i)=>xp(v)+','+yp(y[i])).join(' ')}" fill="none" stroke="#256b83" stroke-width="2"/>`;else y.forEach((v,i)=>{out+=`<circle cx="${xp(x[i])}" cy="${yp(v)}" r="3.6" fill="#367e93" opacity=".7"><title>${esc(labels[i]||'')} · x=${x[i].toFixed(4)} · y=${v.toFixed(4)}</title></circle>`});out+=`<text x="${(L+W-R)/2}" y="${H-6}" font-size="12" text-anchor="middle">${esc(xlabel)}</text><text transform="translate(16,${H/2}) rotate(-90)" font-size="12" text-anchor="middle">${esc(ylabel)}</text></svg>`;return out;}
function ranks(v){let s=v.map((x,i)=>[x,i]).sort((a,b)=>a[0]-b[0]),r=Array(v.length);for(let i=0;i<s.length;){let j=i+1;while(j<s.length&&s[j][0]===s[i][0])j++;for(let k=i;k<j;k++)r[s[k][1]]=(i+j-1)/2;i=j;}return r;}
function residual(v,b){let x=ranks(v),z=ranks(b),mx=x.reduce((a,b)=>a+b)/x.length,mz=z.reduce((a,b)=>a+b)/z.length,zz=z.reduce((a,b)=>a+(b-mz)**2,0),s=x.reduce((a,b,i)=>a+(b-mx)*(z[i]-mz),0)/zz;return x.map((v,i)=>v-mx-s*(z[i]-mz));}
function drawChem(){let i=Number(chem.value),y=D.chemistry[i],b=D.controls[i],labels=D.ids.map((s,i)=>s+' · '+D.genus[i]);document.querySelector('#scatter').innerHTML='<div class="grid">'+plot(D.score,y,D.names[i],'Frozen score','log₂ concentration',null,false,labels)+plot(residual(D.score,b),residual(y,b),'Adjusted for B','Score rank residual','Chemical rank residual',null,false,labels)+'</div>';}
const bounds=D.neurons.map((n,j)=>{let a=D.curves.flatMap(c=>c[j]);return [Math.min(0,...a),Math.max(0,...a)];});
function drawStrain(){let i=Number(strain.value);document.querySelector('#strainInfo').textContent=D.ids[i]+' · '+D.genus[i]+' · score '+D.score[i].toFixed(3)+' · acquisition dates '+D.dates[i];document.querySelector('#curves').innerHTML=D.neurons.map((n,j)=>plot(Array.from({length:45},(_,k)=>k-5),D.curves[i][j],n,'Time from stimulus addition (s)','ΔF/F₀',bounds[j],true)).join('');}
chem.onchange=drawChem;strain.onchange=drawStrain;for(const [id,s,delta,draw] of [['prevChem',chem,-1,drawChem],['nextChem',chem,1,drawChem],['prevStrain',strain,-1,drawStrain],['nextStrain',strain,1,drawStrain]])document.getElementById(id).onclick=()=>{s.selectedIndex=(s.selectedIndex+delta+s.options.length)%s.options.length;draw();};drawChem();drawStrain();
</script></html>'''
    page=page.replace('IMAGES',image_blocks).replace('TABLES',tables_html).replace('DATA;',encoded+';')
    (output/'review.html').write_text(page)
