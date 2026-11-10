"""Render the fixed scientific comparisons from saved result tables."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
FIG=OUT/'figures'; SUP=OUT/'supporting_figures'
FIG.mkdir(exist_ok=True); SUP.mkdir(exist_ok=True)
TEAL,BLUE,GRAY,ORANGE='#167C80','#405DA8','#9AA0A6','#C16D39'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#C9CDD0',
    'axes.linewidth':.8,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})


def grid(ax):
    ax.grid(axis='x',color='#E6E9EC',lw=.65)
    ax.set_axisbelow(True); ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=8)


def save(fig,folder,name):
    for suffix in ['png','pdf','svg']:
        fig.savefig(folder/f'{name}.{suffix}',dpi=220,bbox_inches='tight',pad_inches=.14)
    plt.close(fig)


support=pd.read_csv(OUT/'genus_support.csv').set_index('genus')
order=support.sort_values('n',ascending=False,kind='stable').index.tolist()
labels=[f'{g}  (n={support.loc[g,"n"]})' for g in order]
y=np.arange(len(order))
a=pd.read_csv(OUT/'associations.csv')
a=a.loc[a.scope.eq('within_genus')&a.coordinate.eq('relative')]
fig,axes=plt.subplots(1,2,figsize=(11.6,5.8),sharex=True,sharey=True)
fig.subplots_adjust(left=.265,right=.985,top=.89,bottom=.17,wspace=.15)
for ax,short,title in zip(axes,['M','C'],['1-Methylhistidine','Citrulline']):
    partner='C' if short=='M' else 'M'
    base=a.loc[a.relation.eq('ADF_'+short)].set_index('scope_label').loc[order]
    cond=a.loc[a.relation.eq(f'ADF_{short}_given_{partner}')].set_index('scope_label').loc[order]
    valid=cond.valid.to_numpy()
    ax.hlines(y[valid],np.minimum(base.r[valid],cond.r[valid]),np.maximum(base.r[valid],cond.r[valid]),color='#CFD4D8',lw=1.2)
    ax.scatter(base.r,y,s=38,c=GRAY,zorder=3)
    ax.scatter(cond.r,y,s=35,c=TEAL,marker='D',zorder=4)
    ax.axvline(0,color='#737A80',lw=.8)
    ax.set_xlim(-1.05,1.05); ax.set_xticks([-1,-.5,0,.5,1])
    ax.set_yticks(y,labels)
    ax.set_title(title,loc='left',pad=13)
    ax.set_xlabel('Within-genus association with ADF (r)',labelpad=9)
    grid(ax)
axes[0].set_ylim(len(order)-.55,-.55)
fig.legend(handles=[Line2D([0],[0],marker='o',color=GRAY,lw=0,label='Marginal'),
    Line2D([0],[0],marker='D',color=TEAL,lw=0,label='Controlling the other chemical')],
    loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.62,.02))
save(fig,FIG,'genus_adf_directions')

overall=pd.read_csv(OUT/'performance.csv')
overall=overall.loc[overall.weighting.eq('strain_equal')]
sources=pd.read_csv(OUT/'performance_by_source.csv')
fig,axes=plt.subplots(1,2,figsize=(11.0,3.6),sharex=True,layout='constrained')
for ax,target,title in zip(axes,['M','C'],['1-Methylhistidine','Citrulline']):
    for j,(coordinate,color) in enumerate([('relative',TEAL),('raw_G',BLUE)]):
        row=overall.loc[overall.task.eq('conditional_decoding')&overall.coordinate.eq(coordinate)&overall.target.eq(target)].iloc[0]
        ss=sources.loc[sources.task.eq('conditional_decoding')&sources.coordinate.eq(coordinate)&sources.target.eq(target)].sort_values('source_group')
        ax.barh(j,row.gain*100,color=color,height=.38,alpha=.9)
        ax.scatter(ss.gain*100,j+np.linspace(-.12,.12,5),s=21,c='#41484D',edgecolors='white',linewidth=.45,zorder=4)
    ax.axvline(0,color='#737A80',lw=.8)
    ax.set_yticks([0,1],['Relative levels','Raw levels + panel mean'])
    ax.set_ylim(1.55,-.55); ax.set_xlim(-18,16)
    ax.set_title(title,loc='left',pad=14)
    ax.set_xlabel('Error reduction beyond partner (%)',labelpad=9)
    grid(ax)
axes[1].legend(handles=[Patch(facecolor=GRAY,label='Pooled gain'),
    Line2D([0],[0],marker='o',color='#41484D',lw=0,label='Source group')],
    loc='lower right',frameon=False,fontsize=9)
save(fig,FIG,'conditional_adf_information')

enc=overall.loc[overall.task.eq('encoding')&overall.coordinate.eq('relative')].set_index('model')
models=['M','C','M+C','balance','common']
names=['1-Methylhistidine','Citrulline','Both chemicals','Log concentration ratio','Mean relative level']
fig,ax=plt.subplots(figsize=(7.8,3.9),layout='constrained')
ax.barh(np.arange(5),enc.loc[models,'gain']*100,color=[GRAY,GRAY,TEAL,BLUE,GRAY],height=.57)
ax.set_yticks(np.arange(5),names); ax.set_ylim(4.6,-.6)
ax.set_xlim(0,26); ax.set_xticks([0,5,10,15,20,25])
ax.set_title('Chemical prediction of ADF',loc='left',pad=15)
ax.set_xlabel('Squared-error reduction (%)',labelpad=9)
grid(ax)
save(fig,FIG,'joint_chemical_information')

stability=pd.read_csv(OUT/'association_stability.csv')
stability=stability.loc[stability.scope.eq('within_genus')&stability.coordinate.eq('relative')&stability.deleted_kind.eq('source_group')]
fig,axes=plt.subplots(2,2,figsize=(13.2,10.4),sharex=True)
fig.subplots_adjust(left=.245,right=.985,top=.95,bottom=.08,wspace=.72,hspace=.30)
relations=['ADF_M','ADF_C','ADF_M_given_C','ADF_C_given_M']
titles=['1-Methylhistidine','Citrulline','1-Methylhistidine | Citrulline','Citrulline | 1-Methylhistidine']
for ax,relation,title in zip(axes.ravel(),relations,titles):
    p=stability.loc[stability.relation.eq(relation)].set_index('scope_label').loc[order]
    r=a.loc[a.relation.eq(relation)].set_index('scope_label').loc[order]
    ax.hlines(y,p.r_min,p.r_max,color=BLUE,lw=2,alpha=.65)
    ax.scatter(p.r_min,y,s=12,c=BLUE,marker='|'); ax.scatter(p.r_max,y,s=12,c=BLUE,marker='|')
    ax.scatter(r.r,y,s=26,c=TEAL,zorder=4)
    ax.axvline(0,color='#737A80',lw=.8)
    ax.set_yticks(y,[f'{g}  ({p.loc[g,"n_valid"]}/{p.loc[g,"n_deleted"]})' for g in order],fontsize=8)
    ax.set_ylim(len(order)-.55,-.55); ax.set_xlim(-1.05,1.05)
    ax.set_title(title,loc='left',pad=11)
    ax.set_xlabel('Association with ADF (r)',labelpad=8)
    grid(ax)
fig.legend(handles=[Line2D([0],[0],marker='o',color=TEAL,lw=0,label='All observed strains'),
    Line2D([0],[0],color=BLUE,lw=2,label='Source-deletion range')],
    loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.62,.005))
save(fig,SUP,'source_deletion_sensitivity')
print('Saved 3 presentation figures and 1 supporting figure in PNG, PDF and SVG.')
