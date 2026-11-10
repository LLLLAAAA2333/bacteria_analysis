"""English figures from saved, matched source-held-out predictions only."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
CHEMICALS = {'M': '1-Methylhistidine', 'C': 'Citrulline'}
FEATURES = {'all': '13 neurons', 'adf': 'ADF only'}
ALGORITHMS = ['ridge', 'forest', 'xgboost']
NAMES = {'ridge': 'Ridge', 'forest': 'Random forest', 'xgboost': 'XGBoost'}
COLORS = {'ridge': '#425E99', 'forest': '#00897B', 'xgboost': '#C17E32'}
MARKERS = {'ridge': 'o', 'forest': 'D', 'xgboost': '^'}


def save(fig, name, *, supporting=False):
    folder = OUT / ('supporting_figures' if supporting else 'figures')
    folder.mkdir(exist_ok=True)
    for suffix in ['png', 'pdf', 'svg']:
        fig.savefig(folder/f'{name}.{suffix}', dpi=220, bbox_inches='tight', pad_inches=.14)
    plt.close(fig)


def legend():
    return [Line2D([], [], color=COLORS[a], marker=MARKERS[a], ls='', ms=7,
                   label=NAMES[a]) for a in ALGORITHMS]


def error_comparison(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7))
    fig.subplots_adjust(left=.12, right=.98, bottom=.23, top=.75, wspace=.38)
    fig.suptitle('Does boosting improve chemical prediction?', x=.055, y=.99,
                 ha='left', fontsize=16)
    fig.text(.055, .89, '52 source-held-out strains · Lower RMSE is better',
             color='#58626B', fontsize=10)
    for ax, target in zip(axes, ['M', 'C']):
        part = metrics.loc[metrics.target.eq(target) & metrics.weighting.eq('strain_equal')]
        baseline = part.baseline_rmse.iloc[0]
        xmax = 1.12*max(baseline, part.rmse.max())
        ax.axvline(baseline, color='#9DA3A8', ls='--', lw=1.2)
        ax.axhline(.5, color='#E6E9EB', lw=.8)
        for row, feature in enumerate(['all', 'adf']):
            group = part.loc[part.feature_set.eq(feature)].set_index('algorithm')
            for a, offset in zip(ALGORITHMS, [.19, 0, -.19]):
                value = group.loc[a, 'rmse']
                y = 1-row+offset
                ax.scatter(value, y, color=COLORS[a], marker=MARKERS[a], s=57, zorder=4)
                ax.text(value+.025*xmax, y, f'{value:.3f}', va='center',
                        ha='left', color=COLORS[a], fontsize=10,
                        bbox=dict(facecolor='white', edgecolor='none', pad=1.1))
        ax.set_yticks([1, 0], ['13 neurons', 'ADF only'])
        ax.set(xlim=(0, xmax), ylim=(-.42, 1.42), xlabel='Held-out RMSE (log2)')
        ax.set_title(CHEMICALS[target], loc='left', pad=12)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
    fig.legend(handles=[*legend(), Line2D([], [], color='#9DA3A8', ls='--',
                                        label='Genus-mean baseline')],
               loc='lower center', ncol=4, bbox_to_anchor=(.54, .015))
    save(fig, 'model_error_comparison')


def source_comparison(pairs):
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 7.7), sharex=True)
    fig.subplots_adjust(left=.09, right=.98, bottom=.14, top=.84, hspace=.46, wspace=.29)
    fig.suptitle('XGBoost gains vary across sources', x=.065, y=.99, ha='left', fontsize=16)
    fig.text(.065, .93, 'Positive values favor XGBoost · Matched held-out samples',
             color='#58626B', fontsize=10)
    for row, target in enumerate(['M', 'C']):
        for col, feature in enumerate(['all', 'adf']):
            ax = axes[row, col]
            part = pairs.loc[pairs.target.eq(target) & pairs.feature_set.eq(feature)]
            ax.axhline(0, color='#AEB5BA', lw=1)
            ax.axvline(4.5, color='#E4E7E9', lw=.8)
            for reference, offset in [('ridge', -.08), ('forest', .08)]:
                d = part.loc[part.reference_algorithm.eq(reference)]
                sources = d.loc[d.scope.eq('source')].set_index('group').loc[['S1','S2','S3','S4','S5']]
                pooled = d.loc[d.scope.eq('overall') & d.group.eq('strain_equal')].iloc[0]
                values = np.r_[sources.xgboost_mse_reduction, pooled.xgboost_mse_reduction]*100
                ax.plot(np.arange(6)+offset, values, ls='', marker=MARKERS[reference],
                        color=COLORS[reference], ms=7)
            ax.set_title(f'{CHEMICALS[target]} · {FEATURES[feature]}', loc='left', fontsize=11)
            labels = [f'{g}\n(n={int(n)})' for g,n in zip(sources.index,sources.n)]+['Pooled\n(n=52)']
            ax.set_xticks(range(6), labels)
            ax.tick_params(axis='x', labelbottom=True, labelsize=9)
            ax.set(xlim=(-.45, 5.45), ylabel='Squared-error reduction (%)')
            ax.yaxis.set_major_locator(MaxNLocator(5))
    for row in axes:
        lo = min(ax.get_ylim()[0] for ax in row)
        hi = max(ax.get_ylim()[1] for ax in row)
        for ax in row:
            ax.set_ylim(lo, hi)
    handles = [Line2D([], [], color=COLORS[a], marker=MARKERS[a], ls='', ms=7,
                      label='XGBoost vs '+NAMES[a]) for a in ['ridge','forest']]
    fig.legend(handles=handles, loc='lower center', ncol=2, bbox_to_anchor=(.54,.015))
    save(fig, 'source_error_comparison')


def ranking_curves(curves, classification, feature):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.1))
    fig.subplots_adjust(left=.09, right=.98, bottom=.09, top=.84, hspace=.43, wspace=.29)
    fig.suptitle(f'High / low chemical ranking · {FEATURES[feature]}', x=.065, y=.99,
                 ha='left', fontsize=16)
    fig.text(.065, .93, '52 source-held-out strains · Positive: above training-genus mean',
             color='#58626B', fontsize=10)
    for row, target in enumerate(['M','C']):
        for col, kind in enumerate(['ROC','PR']):
            ax = axes[row,col]
            for algorithm in ALGORITHMS:
                model = algorithm+'__'+feature
                d = curves.loc[curves.target.eq(target) & curves.model.eq(model) & curves.curve.eq(kind)]
                m = classification.loc[classification.target.eq(target) & classification.model.eq(model)].iloc[0]
                metric = 'roc_auc' if kind=='ROC' else 'average_precision'
                metric_name = 'AUC' if kind=='ROC' else 'AP'
                label = f'{NAMES[algorithm]}  {metric_name} {m[metric]:.3f}'
                if kind=='ROC':
                    ax.plot(d.x, d.y, color=COLORS[algorithm], label=label)
                    point = (1-m.specificity, m.sensitivity)
                else:
                    ax.step(d.x, d.y, where='post', color=COLORS[algorithm], label=label)
                    point = (m.sensitivity, m.precision)
                if np.isfinite(point).all():
                    ax.plot(*point, MARKERS[algorithm], color=COLORS[algorithm], ms=6,
                            mec='white', mew=.6)
            if kind=='ROC':
                ax.plot([0,1], [0,1], '--', color='#A6ADB2', lw=1)
                ax.set(xlabel='False-positive rate', ylabel='True-positive rate')
                ax.legend(loc='lower right')
            else:
                ax.axhline(m.prevalence, color='#A6ADB2', ls='--', lw=1,
                           label=f'Prevalence {m.prevalence:.3f}')
                ax.set(xlabel='Recall', ylabel='Precision')
                ax.legend(loc='lower left')
            ax.set_title(f'{CHEMICALS[target]} · {kind}', loc='left')
            ax.set(xlim=(-.02,1.02), ylim=(-.025,1.025))
            ax.set_xticks([0,.25,.5,.75,1]); ax.set_yticks([0,.25,.5,.75,1])
    fig.text(.98,.015,'Markers: fixed zero cutoff',ha='right',color='#58626B',fontsize=9)
    save(fig, 'roc_pr_'+feature, supporting=True)


def predictions_figure(predictions, feature):
    fig, axes = plt.subplots(2, 3, figsize=(11.1, 8.2))
    fig.subplots_adjust(left=.075, right=.985, bottom=.085, top=.82, hspace=.48, wspace=.36)
    fig.suptitle(f'Continuous predictions · {FEATURES[feature]}', x=.065, y=.99,
                 ha='left', fontsize=16)
    fig.text(.065, .93, '52 source-held-out strains · Deviations from training-genus mean',
             color='#58626B', fontsize=10)
    for row, target in enumerate(['M','C']):
        part = predictions.loc[predictions.target.eq(target) & predictions.model.str.endswith('__'+feature)]
        values = part[['observed_margin','score']].to_numpy()
        lo,hi = values.min(),values.max()
        pad = .07*(hi-lo)
        for col, algorithm in enumerate(ALGORITHMS):
            ax = axes[row,col]
            sub = part.loc[part.model.eq(algorithm+'__'+feature)]
            rmse = np.sqrt(sub.squared_error.mean())
            ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad], '--', color='#A6ADB2', lw=1)
            ax.axhline(0,color='#E3E6E8',lw=.8); ax.axvline(0,color='#E3E6E8',lw=.8)
            ax.scatter(sub.observed_margin,sub.score,color=COLORS[algorithm],s=30,
                       edgecolor='white',linewidth=.4,alpha=.8,label=f'RMSE {rmse:.3f}')
            ax.set(xlim=(lo-pad,hi+pad),ylim=(lo-pad,hi+pad),xlabel='Observed deviation (log2)')
            if col==0:
                ax.set_ylabel('Predicted deviation (log2)')
            ax.set_aspect('equal',adjustable='box')
            ax.set_title(NAMES[algorithm],loc='left',fontsize=11)
            ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.legend(loc='upper left')
        first = axes[row,0].get_position()
        fig.text(first.x0,first.y1+.055,CHEMICALS[target],fontsize=12,fontweight='bold')
    save(fig,'predictions_'+feature,supporting=True)


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9BA3A9',
        'axes.linewidth':.7,'text.color':'#26343C','axes.labelcolor':'#34424A',
        'xtick.color':'#505961','ytick.color':'#505961','legend.frameon':False,
        'legend.fontsize':9,'svg.fonttype':'none','pdf.fonttype':42,'lines.linewidth':1.8})
    read = lambda name: pd.read_csv(OUT/name,float_precision='round_trip')
    error_comparison(read('performance.csv'))
    source_comparison(read('paired_comparisons.csv'))
    curves,classification,predictions = (read(name+'.csv') for name in
                                         ['curve_coordinates','classification_metrics','predictions'])
    for feature in FEATURES:
        ranking_curves(curves,classification,feature)
        predictions_figure(predictions,feature)


if __name__=='__main__':
    main()
