"""English scientific displays for the prespecified forest/Ridge comparison."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
NAMES = {'M': '1-Methylhistidine', 'C': 'Citrulline'}
FEATURES = {'all': '13 neurons', 'adf': 'ADF only'}
COLORS = {'ridge': '#425E99', 'forest': '#00897B'}
MARKERS = {'ridge': 'o', 'forest': 'D'}


def save(fig, name, supporting=False):
    folder = OUT / ('supporting_figures' if supporting else 'figures')
    folder.mkdir(exist_ok=True)
    for suffix in ['png', 'pdf', 'svg']:
        fig.savefig(folder / f'{name}.{suffix}', dpi=220, bbox_inches='tight', pad_inches=.14)
    plt.close(fig)


def legend():
    return [Line2D([], [], color=COLORS[a], marker=MARKERS[a], ls='', ms=7,
                   label='Ridge' if a == 'ridge' else 'Random forest') for a in ['ridge', 'forest']]


def error_comparison(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 4.2))
    fig.subplots_adjust(left=.115, right=.98, bottom=.23, top=.72, wspace=.36)
    fig.suptitle('Does a nonlinear model improve chemical prediction?', x=.06, y=.99, ha='left', fontsize=16)
    fig.text(.06, .88, '52 source-held-out strains · Lower RMSE is better', color='#58626B', fontsize=10)
    for ax, target in zip(axes, ['M', 'C']):
        part = metrics.loc[metrics.target.eq(target) & metrics.weighting.eq('strain_equal')]
        baseline = part.baseline_rmse.iloc[0]
        ax.axvline(baseline, color='#9DA3A8', ls='--', lw=1.2)
        for row, feature in enumerate(['all', 'adf']):
            pair = part.loc[part.feature_set.eq(feature)].set_index('algorithm')
            ax.plot([pair.loc[a, 'rmse'] for a in ['ridge', 'forest']], [1-row]*2, color='#B9C0C5', lw=1.5)
            for algorithm, offset in [('ridge', 12), ('forest', -17)]:
                value = pair.loc[algorithm, 'rmse']
                ax.scatter(value, 1-row, color=COLORS[algorithm], marker=MARKERS[algorithm], s=65, zorder=4)
                ax.annotate(f'{value:.3f}', (value, 1-row), xytext=(0, offset), textcoords='offset points',
                            ha='center', va='center', color=COLORS[algorithm], fontsize=10)
        ax.set_yticks([1, 0], ['13 neurons', 'ADF only'])
        ax.set_ylim(-.6, 1.6)
        ax.set_xlim(0, 1.12*max(baseline, part.rmse.max()))
        ax.set_xlabel('Held-out RMSE (log2)')
        ax.set_title(NAMES[target], loc='left', pad=10)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
    fig.legend(handles=[*legend(), Line2D([], [], color='#9DA3A8', ls='--', label='Genus-mean baseline')],
               loc='lower center', ncol=3, bbox_to_anchor=(.55, .005))
    save(fig, 'model_error_comparison')


def source_comparison(pairs):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.3), sharex=True)
    fig.subplots_adjust(left=.09, right=.98, bottom=.09, top=.84, hspace=.43, wspace=.30)
    fig.suptitle('Where does the forest change prediction error?', x=.07, y=.99, ha='left', fontsize=16)
    fig.text(.07, .93, 'Positive values favor random forest · Matched held-out samples', color='#58626B', fontsize=10)
    for row, target in enumerate(['M', 'C']):
        for col, feature in enumerate(['all', 'adf']):
            ax = axes[row, col]
            part = pairs.loc[pairs.target.eq(target) & pairs.feature_set.eq(feature)]
            sources = part.loc[part.scope.eq('source')].set_index('group').loc[['S1','S2','S3','S4','S5']]
            pooled = part.loc[part.scope.eq('overall') & part.group.eq('strain_equal')].iloc[0]
            values = np.r_[sources.forest_mse_reduction_vs_ridge.to_numpy(), pooled.forest_mse_reduction_vs_ridge] * 100
            ax.axhline(0, color='#AEB5BA', lw=1)
            ax.plot(np.arange(5), values[:5], 'o', color=COLORS['forest'], ms=7)
            ax.plot(5, values[5], 'D', color='#253B42', ms=8)
            ax.axvline(4.5, color='#E4E7E9', lw=.8)
            ax.set_title(f'{NAMES[target]} · {FEATURES[feature]}', loc='left', fontsize=11)
            ax.set_xticks(range(6), [f'{g}\n(n={int(n)})' for g, n in zip(sources.index, sources.n)] + ['Pooled\n(n=52)'])
            ax.tick_params(axis='x', labelbottom=True, labelsize=9)
            ax.set_ylabel('Squared-error reduction (%)')
            ax.set_xlim(-.45, 5.45)
            ax.yaxis.set_major_locator(MaxNLocator(5))
    # A common scale within each chemical preserves the input-set comparison.
    for row in range(2):
        limits = [ax.get_ylim() for ax in axes[row]]
        lo, hi = min(v[0] for v in limits), max(v[1] for v in limits)
        for ax in axes[row]:
            ax.set_ylim(lo, hi)
    save(fig, 'source_error_comparison')


def ranking_curves(curves, classification, feature):
    fig, axes = plt.subplots(2, 2, figsize=(10.1, 7.8))
    fig.subplots_adjust(left=.09, right=.98, bottom=.09, top=.84, hspace=.43, wspace=.29)
    fig.suptitle(f'High / low chemical ranking · {FEATURES[feature]}', x=.07, y=.99, ha='left', fontsize=16)
    fig.text(.07, .93, '52 source-held-out strains · Positive: above training-genus mean', color='#58626B', fontsize=10)
    for row, target in enumerate(['M', 'C']):
        for col, kind in enumerate(['ROC', 'PR']):
            ax = axes[row, col]
            for algorithm in ['ridge', 'forest']:
                model = algorithm+'__'+feature
                d = curves.loc[curves.target.eq(target) & curves.model.eq(model) & curves.curve.eq(kind)]
                m = classification.loc[classification.target.eq(target) & classification.model.eq(model)].iloc[0]
                metric = 'roc_auc' if kind == 'ROC' else 'average_precision'
                metric_name = 'AUC' if kind == 'ROC' else 'AP'
                name = 'Ridge' if algorithm == 'ridge' else 'Random forest'
                label = f'{name}  {metric_name} {m[metric]:.3f}'
                if kind == 'ROC':
                    ax.plot(d.x, d.y, color=COLORS[algorithm], label=label)
                    point = (1-m.specificity, m.sensitivity)
                else:
                    ax.step(d.x, d.y, where='post', color=COLORS[algorithm], label=label)
                    point = (m.sensitivity, m.precision)
                if np.isfinite(point).all():
                    ax.plot(*point, MARKERS[algorithm], color=COLORS[algorithm], ms=6, mec='white', mew=.7)
            if kind == 'ROC':
                ax.plot([0,1], [0,1], '--', color='#A6ADB2', lw=1)
                ax.set(xlabel='False-positive rate', ylabel='True-positive rate')
                ax.legend(loc='lower right')
            else:
                ax.axhline(m.prevalence, color='#A6ADB2', ls='--', lw=1, label=f'Prevalence {m.prevalence:.3f}')
                ax.set(xlabel='Recall', ylabel='Precision')
                ax.legend(loc='lower left')
            ax.set_title(f'{NAMES[target]} · {kind}', loc='left')
            ax.set(xlim=(-.02,1.02), ylim=(-.025,1.025))
            ax.set_xticks([0,.25,.5,.75,1]); ax.set_yticks([0,.25,.5,.75,1])
    fig.text(.98, .015, 'Markers: fixed zero cutoff', ha='right', color='#58626B', fontsize=9)
    save(fig, 'roc_pr_'+feature, supporting=True)


def predictions_figure(predictions, feature):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.1))
    fig.subplots_adjust(left=.11, right=.98, bottom=.09, top=.83, hspace=.42, wspace=.28)
    fig.suptitle(f'Continuous predictions · {FEATURES[feature]}', x=.07, y=.99, ha='left', fontsize=16)
    fig.text(.07, .93, '52 source-held-out strains · Deviations from training-genus mean', color='#58626B', fontsize=10)
    for row, target in enumerate(['M', 'C']):
        part = predictions.loc[predictions.target.eq(target) & predictions.model.str.endswith('__'+feature)]
        values = part[['observed_margin','score']].to_numpy()
        lo, hi = values.min(), values.max(); pad = .07*(hi-lo)
        for col, algorithm in enumerate(['ridge', 'forest']):
            ax = axes[row,col]
            sub = part.loc[part.model.eq(algorithm+'__'+feature)]
            rmse = np.sqrt(sub.squared_error.mean())
            ax.plot([lo-pad,hi+pad], [lo-pad,hi+pad], '--', color='#A6ADB2', lw=1)
            ax.axhline(0, color='#E3E6E8', lw=.8); ax.axvline(0, color='#E3E6E8', lw=.8)
            ax.scatter(sub.observed_margin, sub.score, color=COLORS[algorithm], s=33,
                       edgecolor='white', linewidth=.4, alpha=.8, label=f'RMSE {rmse:.3f}')
            ax.set(xlim=(lo-pad,hi+pad), ylim=(lo-pad,hi+pad),
                   xlabel='Observed deviation (log2)', ylabel='Predicted deviation (log2)')
            ax.set_aspect('equal', adjustable='box')
            name = 'Ridge' if algorithm == 'ridge' else 'Random forest'
            ax.set_title(f'{NAMES[target]} · {name}', loc='left', fontsize=10.5)
            ax.xaxis.set_major_locator(MaxNLocator(5)); ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.legend(loc='upper left')
    save(fig, 'predictions_'+feature, supporting=True)


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.titlesize':12,
                         'axes.spines.top':False, 'axes.spines.right':False, 'axes.edgecolor':'#9BA3A9',
                         'axes.linewidth':.7, 'text.color':'#26343C', 'axes.labelcolor':'#34424A',
                         'xtick.color':'#505961', 'ytick.color':'#505961', 'legend.frameon':False,
                         'legend.fontsize':9, 'svg.fonttype':'none', 'pdf.fonttype':42, 'lines.linewidth':1.9})
    metrics = pd.read_csv(OUT / 'performance.csv')
    pairs = pd.read_csv(OUT / 'paired_comparisons.csv')
    classification = pd.read_csv(OUT / 'classification_metrics.csv')
    curves = pd.read_csv(OUT / 'curve_coordinates.csv')
    predictions = pd.read_csv(OUT / 'predictions.csv')
    error_comparison(metrics)
    source_comparison(pairs)
    for feature in ['all','adf']:
        ranking_curves(curves, classification, feature)
        predictions_figure(predictions, feature)
    print('Saved two main and four supporting figures in PNG/PDF/SVG.')


if __name__ == '__main__':
    main()
