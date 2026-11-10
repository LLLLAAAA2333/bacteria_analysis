"""Render English scientific figures from saved predictions; no models refit."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
FIG = OUT / 'figures'
BLUE, ORANGE, GRAY = '#247b93', '#ca6638', '#7e858c'
LABELS = dict(amplitude_centroid='Observed-coordinate centroid', amplitude_lda='Shrinkage LDA',
    amplitude_logistic='Logistic regression', amplitude_svm='RBF SVM', amplitude_forest='Random forest',
    timebins_lda='8 time bins · LDA', timebins_logistic='8 time bins · logistic',
    unit_lda='Unit amplitudes · LDA', unit_centroid='Unit amplitudes · centroid',
    mask_logistic='Missingness · logistic', mask_forest='Missingness · forest',
    amplitude_mask_logistic='Amplitudes + missingness · logistic',
    common2_lda='ASH + ASJ · LDA', magnitude_centroid='Observed-neuron RMS · centroid',
    date_only='Date only')


def style(ax, axis='x'):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis=axis, color='#e6e7e8', linewidth=.6)
    ax.set_axisbelow(True)
    getattr(ax, axis+'axis').set_major_formatter(PercentFormatter(1))


def save(fig, name):
    fig.savefig(FIG / f'{name}.png', dpi=180, facecolor='white', bbox_inches='tight')
    fig.savefig(FIG / f'{name}.svg', facecolor='white', bbox_inches='tight')
    plt.close(fig)


def run():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
        'axes.titlesize':12, 'axes.labelsize':10, 'svg.fonttype':'none'})
    metrics = pd.read_csv(OUT/'metrics_single.csv').set_index('model')
    curves = pd.read_csv(OUT/'animal_number_summary.csv')
    support = pd.read_csv(OUT/'animal_observations.csv', dtype={'date':str})
    genus = support.groupby('sample_id').genus.first()
    captions = {}

    methods = ['amplitude_centroid','amplitude_lda','amplitude_logistic','amplitude_svm',
               'amplitude_forest','timebins_lda','timebins_logistic']
    fig, ax = plt.subplots(figsize=(9.3,4.8), layout='constrained')
    y = np.arange(len(methods))
    ax.barh(y+.16,metrics.loc[methods,'top5'],height=.29,color='#c7dce2',label='Top 5')
    ax.barh(y-.16,metrics.loc[methods,'correct'],height=.29,color=[BLUE]*5+[ORANGE]*2,label='Top 1')
    for yy, model in zip(y,methods):
        val = metrics.loc[model,'correct']
        ax.text(val+.008,yy-.16,f'{val:.1%}',va='center',fontsize=9)
    ax.axvline(1/106,color=GRAY,linestyle=':',lw=1,label='Uniform chance')
    ax.set(yticks=y,yticklabels=[LABELS[m] for m in methods],xlim=(0,.75),
           xlabel='Mean source recall',title='Single-animal identification · 106 candidate sources')
    ax.invert_yaxis();style(ax);ax.legend(frameon=False,loc='upper right')
    save(fig,'01_single_animal_methods')
    captions['01_single_animal_methods'] = ('Global leave-one-animal-out classification of 106 known culture sources '
        '(49 animals; 607 animal–source records). The first five classifiers use 13 training-template amplitudes; '
        'the last two use eight 5-s bins per neuron. Dates are weighted equally within source and sources equally. '
        'Top-5 is a candidate-list hit rate, not exact identification. These exploratory comparisons use the same cohort; '
        'the observed best method is not independently selected or confirmed.')

    fig, axes = plt.subplots(2,2,figsize=(10.5,7.3),layout='constrained',sharey=True)
    for ax, cap in zip(axes.flat,(2,3,4,5)):
        data = curves[curves.cohort_max_m.eq(cap)]
        for model,color,label in [('amplitude_lda',BLUE,'13 amplitudes · LDA'),
                                  ('timebins_lda',ORANGE,'8 time bins · LDA'),
                                  ('mask_logistic',GRAY,'Missingness only')]:
            d = data[data.model.eq(model)].sort_values('m')
            ax.plot(d.m,d.accuracy,'o-',color=color,lw=1.8,ms=4,label=label)
            if model != 'mask_logistic':
                ax.fill_between(d.m,d.split_q10,d.split_q90,color=color,alpha=.12,lw=0)
        row = data.iloc[0]
        ax.set(title=f'{int(row.n_strains)} evaluated sources · {int(row.n_dates)} dates',
               xticks=range(1,cap+1),xlim=(.8,cap+.2),ylim=(0,.5),xlabel='Test animals per sample')
        ax.axhline(1/106,color=GRAY,linestyle=':',lw=.8);style(ax,'y')
    axes[0,0].legend(frameon=False,fontsize=8,loc='upper left')
    axes[0,0].set_ylabel('Mean source recall');axes[1,0].set_ylabel('Mean source recall')
    save(fig,'02_animal_number')
    captions['02_animal_number'] = ('Fixed training budget: two animals per date (18 total), 60 whole-animal splits, '
        'and a 106-source candidate library throughout. Each panel keeps its evaluated source–date conditions fixed '
        'across test animal counts; panels differ in eligible cohorts and must not be joined. Responses from distinct '
        'held-out animals receiving the same source on the same date are averaged. Lines are split means; bands are '
        '10th–90th split percentiles, not confidence intervals. Combinations and splits reuse animals. '
        'These models have less training data than Figure 01.')

    pairs = pd.read_csv(OUT/'confusion_pairs.csv')
    fig, axes = plt.subplots(1,2,figsize=(12,5.5),layout='constrained',sharex=True)
    for ax,model,title in zip(axes,('amplitude_lda','timebins_lda'),('13 amplitudes · LDA','8 time bins · LDA')):
        d=pairs[pairs.model.eq(model)].nlargest(12,'mean_confusion').iloc[::-1]
        y=np.arange(len(d))
        ax.plot(d.a_to_b,y-.13,'o',color=BLUE,label='A → B',ms=5)
        ax.plot(d.b_to_a,y+.13,'s',color=ORANGE,label='B → A',ms=4)
        for yy,a,b in zip(y,d.a_to_b,d.b_to_a):ax.plot([a,b],[yy-.13,yy+.13],color='#c8cbd0',lw=1,zorder=0)
        ax.set(yticks=y,yticklabels=d.strain_a+' / '+d.strain_b,xlim=(-.02,1.02),
               xlabel='Fraction of true-source test responses',title=title)
        style(ax);ax.legend(frameon=False,fontsize=8,loc='lower right')
    save(fig,'03_confusion_pairs')
    captions['03_confusion_pairs'] = ('The 12 source pairs with the largest mean of the two directed confusion '
        'rates, selected separately for each LDA representation from global animal holdouts. A and B follow the '
        'displayed left/right source IDs. Rates weight dates equally within source; exact score ties are fractional. '
        'Each source has only 4–14 animal records, so large rates can be driven by few errors. This selected view '
        'does not define stable biological equivalence groups; full matrices and per-source coverage are supplied.')

    controls=['amplitude_logistic','amplitude_mask_logistic','mask_logistic','mask_forest',
              'magnitude_centroid','common2_lda','date_only']
    fig, axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained',sharey=True)
    for ax,column,title,chance in [(axes[0],'correct','106 candidate sources',1/106),
        (axes[1],'within_date_correct','Known recording-date panel',metrics.loc['date_only','correct'])]:
        vals=metrics.loc[controls,column];y=np.arange(len(controls))
        ax.barh(y,vals,color=[BLUE,BLUE,GRAY,GRAY,GRAY,BLUE,GRAY],height=.6)
        for yy,v in zip(y,vals):ax.text(v+.009,yy,f'{v:.1%}',va='center',fontsize=9)
        ax.axvline(chance,color='#34383d',ls=':',lw=1)
        ax.set(yticks=y,yticklabels=[LABELS[m] for m in controls],xlim=(0,.6),
               xlabel='Mean source recall',title=title);style(ax)
    axes[0].invert_yaxis();save(fig,'04_date_and_missingness')
    captions['04_date_and_missingness'] = ('The same global animal-holdout predictions ranked among all 106 sources '
        '(left), or restricted to 11–13 sources observed in the known test date in training (right). Dotted lines '
        'are the relevant uniform guessing rates. Date-only prediction knows the recording date, not the response. '
        'Missingness uses only 13 observed/not-observed indicators. The ASH/ASJ control has no missing channels '
        'but only two neurons, so it cannot isolate a causal missing-data effect. Conditioning on date changes '
        'the classification task; it is not batch correction.')

    transfer=pd.read_csv(OUT/'metrics_transfer.csv')
    extra=pd.read_csv(OUT/'metrics_time_checks.csv')
    transfer=pd.concat([transfer,extra[extra.scheme.str.startswith('six_strains')]],ignore_index=True)
    display=['amplitude_centroid','amplitude_lda','amplitude_logistic','amplitude_svm',
             'amplitude_forest','timebins_lda','timebins_logistic']
    fig,ax=plt.subplots(figsize=(9.5,4.9),layout='constrained')
    y=np.arange(len(display))
    for scheme,offset,color,label in [('six_strains_animal',-.16,BLUE,'New animal; dates shared'),
        ('six_strains_date',.16,ORANGE,'Entire date held out')]:
        vals=transfer[transfer.scheme.eq(scheme)].set_index('model').loc[display,'correct']
        ax.barh(y+offset,vals,height=.29,color=color,label=label)
        for yy,v in zip(y,vals):ax.text(v+.01,yy+offset,f'{v:.1%}',va='center',fontsize=8)
    ax.axvline(1/6,color=GRAY,ls=':',lw=1)
    ax.set(yticks=y,yticklabels=[LABELS[m] for m in display],xlim=(0,.9),
        xlabel='Mean source recall',title='Date transfer · six repeated Bacteroides sources')
    ax.invert_yaxis();style(ax);ax.legend(frameon=False,fontsize=9,loc='lower right')
    save(fig,'05_date_transfer')
    captions['05_date_transfer'] = ('Six sources recorded on two dates each; a six-source candidate library in '
        'both comparisons. Whole-date holdouts exclude every animal and response from that date during template '
        'and classifier fitting. Both evaluations use the same source observations but different training budgets. '
        'Dotted line: 1/6 chance. All sources are Bacteroides; recording date does not identify culture-batch '
        'independence. The two temporal-feature models are explicitly post hoc sensitivity checks.')

    dates=pd.read_csv(OUT/'metrics_date_prediction.csv').set_index('model')
    fig,ax=plt.subplots(figsize=(6.5,3.4),layout='constrained')
    ds=['amplitude','common2','mask'];y=np.arange(3)
    vals=dates.loc[ds,'date_balanced_accuracy']
    ax.barh(y,vals,color=[BLUE,BLUE,GRAY],height=.5)
    for yy,v in zip(y,vals):ax.text(v+.008,yy,f'{v:.1%}',va='center')
    ax.axvline(1/9,color=GRAY,ls=':',lw=1)
    ax.set(yticks=y,yticklabels=['13 amplitudes','ASH + ASJ','Missingness only'],xlim=(0,.5),
        title='Can responses identify the recording date?',xlabel='Mean date recall · 9 candidate dates')
    ax.invert_yaxis();style(ax);save(fig,'06_date_prediction')
    captions['06_date_prediction'] = ('Logistic classification of nine recording dates under whole-animal holdout, '
        'with dates weighted equally. Dotted line: 1/9 chance. Each date measured a different source panel, '
        'so performance can arise from biological source composition, technical conditions, or both. '
        'This diagnostic does not estimate the fraction of source accuracy caused by batch artifacts.')

    cc=pd.concat([pd.read_csv(OUT/'metrics_complete.csv'),extra[extra.scheme.eq('complete_case')]])
    display=['amplitude_centroid','amplitude_lda','amplitude_logistic','timebins_lda','timebins_logistic']
    fig,ax=plt.subplots(figsize=(8.5,3.8),layout='constrained');y=np.arange(len(display))
    vals=cc.set_index('model').loc[display,'correct']
    ax.barh(y,vals,color=[BLUE]*3+[ORANGE]*2,height=.6)
    for yy,v in zip(y,vals):ax.text(v+.008,yy,f'{v:.1%}',va='center')
    ax.axvline(1/51,color=GRAY,ls=':',lw=1)
    ax.set(yticks=y,yticklabels=[LABELS[m] for m in display],xlim=(0,.65),
        title='Complete 13-neuron records · 51 candidate sources',xlabel='Mean source recall')
    ax.invert_yaxis();style(ax);save(fig,'07_complete_case')
    captions['07_complete_case'] = ('Selected sources with at least three complete 13-neuron animal records '
        '(51 sources; 159 records). Classifiers train and test only on these complete records under global '
        'animal holdout; temporal templates use only outer-training animals. No feature imputation is needed '
        'for this cohort. Dotted line: 1/51 chance. This selected, smaller library is not directly comparable '
        'to the full 106-source task. Temporal models are post hoc sensitivity checks.')

    matched=pd.read_csv(OUT/'date_matched_summary.csv')
    display=['amplitude_centroid','amplitude_lda','timebins_lda']
    fig,ax=plt.subplots(figsize=(9.2,3.7),layout='constrained');y=np.arange(3)
    for scheme,offset,color,label in [('same_date_reference',-.16,BLUE,'Same-date references'),
        ('other_date_reference',.16,ORANGE,'Other-date references')]:
        d=matched[matched.scheme.eq(scheme)].set_index('model').loc[display]
        ax.barh(y+offset,d.accuracy,height=.28,color=color,label=label,alpha=.85)
        ax.errorbar(d.accuracy,y+offset,xerr=np.array([d.accuracy-d.split_q10,d.split_q90-d.accuracy]),
                    fmt='none',ecolor='#34383d',capsize=3,lw=1)
        for yy,v,hi in zip(y,d.accuracy,d.split_q90):
            ax.text(hi+.012,yy+offset,f'{v:.1%}',va='center',fontsize=9)
    ax.axvline(1/6,color=GRAY,ls=':',lw=1)
    ax.set(yticks=y,yticklabels=[LABELS[m] for m in display],xlim=(0,.88),
        title='Reference-date transfer · 3 training records per source',xlabel='Mean source recall · 6 candidates')
    ax.invert_yaxis();style(ax);ax.legend(frameon=False,fontsize=9,loc='lower right')
    save(fig,'08_date_matched')
    captions['08_date_matched'] = ('Post hoc matched-count sensitivity check: exactly three classifier-training '
        'records per candidate source, identical test animals, and a six-source library in both conditions. '
        'For sources present on the test date, references come from three calibration animals on that date '
        'or three animals from the other recorded date; the remaining candidates have identical references. '
        'Temporal templates are learned without the entire test date and held fixed between conditions. '
        'Bars are means over 60 reference selections; whiskers are 10th–90th split percentiles, not confidence '
        'intervals. Dotted line: 1/6 chance. All six sources are Bacteroides. The comparison controls classifier training count, '
        'but cannot distinguish technical date effects from other date-associated changes.')

    # Full matrices are explicitly supporting resources, not condensed result figures.
    order=sorted(genus.index,key=lambda s:(genus[s],s))
    for model in ('amplitude_lda','timebins_lda'):
        cm=pd.read_csv(OUT/f'confusion_{model}.csv',index_col=0).loc[order,order]
        fig,ax=plt.subplots(figsize=(13,12),layout='constrained')
        image=ax.imshow(cm,vmin=0,vmax=1,cmap='Blues',interpolation='nearest',rasterized=True)
        ax.set(xticks=range(106),yticks=range(106),xticklabels=order,yticklabels=order,
            xlabel='Predicted source',ylabel='True source',title=f'All 106 sources · {LABELS[model]}')
        ax.tick_params(axis='both',labelsize=5,length=0);plt.setp(ax.get_xticklabels(),rotation=90)
        changes=np.flatnonzero(np.array([genus[s] for s in order])[1:] != np.array([genus[s] for s in order])[:-1])+.5
        for cut in changes:ax.axhline(cut,color='#bcbfc3',lw=.4);ax.axvline(cut,color='#bcbfc3',lw=.4)
        fig.colorbar(image,ax=ax,shrink=.65,label='Out-of-fold prediction fraction')
        name=f'full_confusion_{model}';save(fig,name)
        captions[name]='Full row-normalized global animal-holdout confusion matrix. Sources are ordered by genus then ID; gray boundaries mark genera. Dates are weighted equally within source, and tied winners receive fractional weight. The matrix is an exhaustive inspection resource.'

    single=pd.read_parquet(OUT/'predictions_single.parquet')
    by_date=single.groupby(['model','date','sample_id'])[['correct','within_date_correct']].mean().groupby(
        ['model','date']).mean().reset_index()
    by_date.to_csv(OUT/'metrics_by_date.csv',index=False)
    by_coverage=single.groupby(['model','n_neurons']).agg(accuracy=('correct','mean'),
        n_records=('record_id','size'),n_sources=('sample_id','nunique')).reset_index()
    by_coverage.to_csv(OUT/'descriptive_accuracy_by_coverage.csv',index=False)
    (FIG/'captions.json').write_text(json.dumps(captions,indent=2))
    (FIG/'CAPTIONS.md').write_text('\n\n'.join(f'## {name}\n\n{text}' for name,text in captions.items())+'\n')
    print('Rendered',len(captions),'figures in PNG and SVG')


if __name__=='__main__':run()
