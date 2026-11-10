"""Render English-labelled scientific figures from saved predictions only."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
FIG = OUT/'figures'
SUP = OUT/'supporting_figures'
for folder in [FIG,SUP]:
    folder.mkdir(exist_ok=True)

TEAL, BLUE, GRAY, ORANGE, PURPLE = '#167C80','#405DA8','#9AA0A6','#C16D39','#7960A8'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
    'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#C9CDD0','axes.linewidth':.8,'xtick.color':'#474D52',
    'ytick.color':'#30363B','text.color':'#20272C','axes.titleweight':'normal',
    'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})


def save(fig, folder, stem):
    for suffix in ['png','pdf','svg']:
        fig.savefig(folder/f'{stem}.{suffix}',dpi=220,bbox_inches='tight',pad_inches=.14)
    plt.close(fig)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#E6E9EC',lw=.65)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=8)


main = pd.read_csv(OUT/'neuron_summary.csv').set_index('neuron')
candidate = pd.concat([pd.read_csv(OUT/f'{folder}/neuron_summary.csv')
    for folder in ['candidate_details','methylhistidine_details']],ignore_index=True)
chem = pd.read_csv(OUT/'chemical_summary.csv').set_index('family')
genus = pd.read_csv(OUT/'genus_consistency.csv')
candidate_genus = pd.read_csv(OUT/'candidate_details/performance_by_genus.csv')
counts = genus.loc[genus.model.eq('full')].set_index('genus').n
order = counts.sort_values(ascending=False,kind='stable').index.tolist()
labels = [f'{g}  (n={counts[g]})' for g in order]
yy = np.arange(len(order))

# Selected chemical-neural links, with independently retuned comparators.
fig,axes = plt.subplots(1,3,figsize=(14.6,3.3),layout='constrained',sharex=True)
for ax,label,neuron in zip(axes,['1-Methylhistidine','Citrulline','Arginine'],['ADF','ADF','AWCON']):
    row = candidate.loc[candidate.label.eq(label)&candidate.neuron.eq(neuron)].iloc[0]
    values = 100*np.array([row.full_gain,row.drop_gain,row.only_gain])
    ax.barh(np.arange(3),values,color=[TEAL,ORANGE,PURPLE],height=.55)
    ax.set_yticks(np.arange(3),['All 13 neurons',f'Without {neuron}',f'{neuron} only'])
    ax.set_ylim(2.6,-.6)
    ax.set_xlim(-4,46)
    ax.set_xticks([0,10,20,30,40])
    ax.axvline(0,color='#737A80',lw=.8)
    ax.set_title(label,loc='left',pad=14)
    ax.set_xlabel('Squared-error reduction (%)',labelpad=9)
    grid(ax)
save(fig,FIG,'candidate_neural_links')

# Genus-specific absolute errors keep very small baseline errors visible.
legend = [Line2D([0],[0],marker=m,color=c,lw=0,markersize=6,label=label)
    for m,c,label in [('o',GRAY,'Genus-mean baseline'),('o',TEAL,'All genera: shared slopes'),
                       ('D',BLUE,'Other genera: transferred slopes')]]
fig,axes = plt.subplots(1,2,figsize=(11.9,5.7),sharey=True,sharex=True)
fig.subplots_adjust(left=.265,right=.985,top=.89,bottom=.18,wspace=.16)
for ax,label in zip(axes,['Citrulline','Arginine']):
    family = chem.index[chem.label.eq(label)].item()
    part = candidate_genus.loc[candidate_genus.target.eq('relative::'+family)]
    a = part.loc[part.model.eq('full')].set_index('genus').loc[order]
    b = part.loc[part.model.eq('transfer')].set_index('genus').loc[order]
    ax.hlines(yy,np.minimum(a.baseline_rmse,np.minimum(a.rmse,b.rmse)),
              np.maximum(a.baseline_rmse,np.maximum(a.rmse,b.rmse)),color='#CCD1D5',lw=1.2)
    ax.scatter(a.baseline_rmse,yy,s=30,c=GRAY,zorder=3)
    ax.scatter(a.rmse,yy-.11,s=30,c=TEAL,zorder=4)
    ax.scatter(b.rmse,yy+.11,s=25,c=BLUE,marker='D',zorder=4)
    ax.set_yticks(yy,labels)
    ax.set_title(label,loc='left',pad=13)
    ax.set_xlabel('Prediction RMSE (log2 units)',labelpad=9)
    ax.set_xlim(0,2.8)
    grid(ax)
axes[0].set_ylim(len(order)-.55,-.55)
fig.legend(handles=legend,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.61,.025),fontsize=9)
save(fig,FIG,'candidate_genus_prediction')

mg = pd.read_csv(OUT/'methylhistidine_details/performance_by_genus.csv')
ma = mg.loc[mg.model.eq('full')].set_index('genus').loc[order]
mb = mg.loc[mg.model.eq('transfer')].set_index('genus').loc[order]
fig,ax = plt.subplots(figsize=(8,5.7))
fig.subplots_adjust(left=.39,right=.98,top=.89,bottom=.20)
ax.hlines(yy,np.minimum(ma.baseline_rmse,np.minimum(ma.rmse,mb.rmse)),
          np.maximum(ma.baseline_rmse,np.maximum(ma.rmse,mb.rmse)),color='#CCD1D5',lw=1.2)
ax.scatter(ma.baseline_rmse,yy,s=30,c=GRAY,zorder=3)
ax.scatter(ma.rmse,yy-.11,s=30,c=TEAL,zorder=4)
ax.scatter(mb.rmse,yy+.11,s=25,c=BLUE,marker='D',zorder=4)
ax.set_yticks(yy,labels)
ax.set_title('1-Methylhistidine',loc='left',pad=13)
ax.set_xlabel('Prediction RMSE (log2 units)',labelpad=9)
ax.set_xlim(0,.69)
ax.set_ylim(len(order)-.55,-.55)
grid(ax)
fig.legend(handles=legend,loc='lower center',ncol=1,frameon=False,bbox_to_anchor=(.66,.005),fontsize=9)
save(fig,FIG,'methylhistidine_genus_prediction')

# Class readout: prediction error alongside the concentration of net benefit.
influence = pd.read_csv(OUT/'genus_influence.csv')
full = genus.loc[genus.model.eq('full')].set_index('genus').loc[order]
trans = genus.loc[genus.model.eq('transfer')].set_index('genus').loc[order]
fig,axes = plt.subplots(1,2,figsize=(11.9,5.7),sharey=True,gridspec_kw={'width_ratios':[1,1]})
fig.subplots_adjust(left=.265,right=.985,top=.89,bottom=.18,wspace=.24)
ax=axes[0]
ax.hlines(yy,np.minimum(full.baseline_rmse,np.minimum(full.rmse,trans.rmse)),
          np.maximum(full.baseline_rmse,np.maximum(full.rmse,trans.rmse)),color='#CCD1D5',lw=1.2)
ax.scatter(full.baseline_rmse,yy,s=30,c=GRAY,zorder=3)
ax.scatter(full.rmse,yy-.11,s=30,c=TEAL,zorder=4)
ax.scatter(trans.rmse,yy+.11,s=25,c=BLUE,marker='D',zorder=4)
ax.set_xlabel('Prediction RMSE (log2 units)',labelpad=9)
ax.set_xlim(0,.275)
ax.set_title('Amino-class readout',loc='left',pad=13)
ax.set_yticks(yy,labels)
axes[0].set_ylim(len(order)-.55,-.55)
ax=axes[1]
for model,offset,color in [('full',-.15,TEAL),('transfer',.15,BLUE)]:
    vals=influence.loc[influence.model.eq(model)].set_index('genus').loc[order,'share_of_net_improvement']*100
    ax.barh(yy+offset,vals,height=.27,color=color)
ax.axvline(0,color='#737A80',lw=.8)
ax.set_xlim(-32,105)
ax.set_title('Where the net benefit comes from',loc='left',pad=13)
ax.set_xlabel('Share of net squared-error reduction (%)',labelpad=9)
for ax in axes:
    grid(ax)
fig.legend(handles=legend,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.61,.025),fontsize=9)
save(fig,FIG,'genus_amino_transfer')

# Complete neuron comparisons are retained as supporting inspection figures.
ordered=main.sort_values('removal_damage',ascending=False)
fig,axes=plt.subplots(1,2,figsize=(9.2,5.9),sharey=True,layout='constrained')
y=np.arange(len(ordered))
for ax,column,title in zip(axes,['removal_damage','only_gain'],['Retrained neuron removal','Single-neuron prediction']):
    value=ordered[column]*100
    ax.barh(y,value,color=np.where(value>=0,TEAL,ORANGE),height=.6)
    ax.axvline(0,color='#737A80',lw=.8)
    ax.set_title(title,loc='left',pad=14)
    ax.set_yticks(y,ordered.index)
    grid(ax)
axes[0].set_ylim(len(y)-.5,-.5)
axes[0].set_xlabel('Loss of improvement after removal (pp)')
axes[1].set_xlabel('Squared-error reduction (%)')
axes[1].axvline(100*ordered.full_gain.iloc[0],color=BLUE,lw=1,ls='--',label='All 13 neurons')
axes[1].legend(frameon=False,loc='lower right',fontsize=9)
save(fig,SUP,'all_neurons_amino_readout')

# Selection is fixed by class-alignment rank, not individual decoding success.
top=chem.loc[chem.is_amino].sort_values('alignment',ascending=False).head(8)
display={'S-Carboxymethyl-cysteine':'S-Carboxymethyl-\ncysteine','Gama-glutamylalanine':'Gama-glutamylalanine'}
fig,axes=plt.subplots(1,2,figsize=(10.8,4.8),sharey=True)
fig.subplots_adjust(left=.235,right=.98,top=.88,bottom=.21,wspace=.25)
y=np.arange(len(top))
color=[TEAL if name in ['Citrulline','Arginine'] else GRAY for name in top.label]
axes[0].barh(y,100*top.alignment_share,color=color,height=.6)
axes[0].set_title('Alignment with the class readout',loc='left',pad=13)
axes[0].set_xlabel('Share of net alignment (%)',labelpad=9)
axes[0].set_yticks(y,[display.get(name,name) for name in top.label])
axes[0].set_ylim(len(y)-.5,-.5)
axes[1].axvline(0,color='#737A80',lw=.8)
axes[1].scatter(100*top.relative_strain_equal_gain,y-.12,c=TEAL,s=38,label='Relative level',zorder=3)
axes[1].scatter(100*top.level_strain_equal_gain,y+.12,c=PURPLE,s=31,marker='s',label='Uncentered log level',zorder=3)
axes[1].set_title('Individual chemical prediction',loc='left',pad=13)
axes[1].set_xlabel('Squared-error reduction (%)',labelpad=9)
axes[1].legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,-.35),ncol=2,fontsize=9)
for ax in axes:
    grid(ax)
save(fig,SUP,'chemical_alignment_top8')

fig,axes=plt.subplots(1,3,figsize=(12.7,5.9),sharey=True,sharex=True,layout='constrained')
order_neuron=main.index.tolist()
y=np.arange(len(order_neuron))
for ax,label in zip(axes,['1-Methylhistidine','Citrulline','Arginine']):
    p=candidate.loc[candidate.label.eq(label)].set_index('neuron').loc[order_neuron]
    value=p.removal_damage*100
    ax.barh(y,value,color=np.where(value>=0,TEAL,ORANGE),height=.6)
    ax.axvline(0,color='#737A80',lw=.8)
    ax.set_title(label,loc='left',pad=14)
    ax.set_yticks(y,order_neuron)
    ax.set_xlabel('Loss of improvement after removal (pp)')
    grid(ax)
axes[0].set_ylim(len(y)-.5,-.5)
save(fig,SUP,'all_neurons_candidates')
print('Saved 4 presentation figures and 3 supporting figures as PNG, PDF and SVG.')
