"""Paired summaries and English figures, using saved predictions only."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
FIG = OUT / 'figures'
sys.path.insert(0, str(ROOT / 'poster/src'))
from poster_analysis import strain_identification as si

BLUE, ORANGE, GRAY = '#247b93', '#ca6638', '#7e858c'
FEATURES = dict(bins10='10-s bins', bins5='5-s bins', bins2='2-s bins',
                bins5_unit='5-s bins / response RMS', basis2='2 learned time bases',
                basis3='3 learned time bases', basis5='5 learned time bases')
METHODS = dict(nested_all='Nested selection · all candidates',
    nested_binned='Nested selection · binned only', nested_lowrank='Nested selection · learned bases only',
    nested_meanfill='Nested selection · mean imputation', nested_observed='Nested selection · observed coordinates',
    fixed_bins5='Previous baseline · 5-s bins + LDA')


def axis_style(ax, axis='x'):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis=axis, color='#e6e7e8', linewidth=.6)
    ax.set_axisbelow(True)
    getattr(ax, axis + 'axis').set_major_formatter(PercentFormatter(1))


def save(fig, name):
    for suffix in ('png', 'svg'):
        fig.savefig(FIG / f'{name}.{suffix}', dpi=180, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def run():
    assert json.loads((OUT / 'verification.json').read_text())['status'] == 'PASS'
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 12, 'svg.fonttype': 'none'})
    pred = pd.read_parquet(OUT / 'predictions.parquet')
    primary = pred.loc[pred.scheme.eq('animal') & pred.model.isin(['nested_all', 'fixed_bins5'])].copy()
    metrics = pd.read_csv(OUT / 'metrics.csv').set_index(['scheme', 'model'])
    conditions = pd.read_csv(OUT / 'condition_metrics.csv', dtype={'date': str})
    by_date = conditions.loc[conditions.scheme.eq('animal') & conditions.model.isin(['nested_all', 'fixed_bins5'])]
    by_date = by_date.groupby(['date', 'model']).correct.mean().unstack('model')
    by_date['difference'] = by_date.nested_all - by_date.fixed_bins5
    by_date.to_csv(OUT / 'paired_date_metrics.csv')
    by_animal = primary.groupby(['animal_id', 'model']).correct.mean().unstack('model')
    by_animal['difference'] = by_animal.nested_all - by_animal.fixed_bins5
    by_animal.to_csv(OUT / 'paired_animal_metrics.csv')
    primary['coverage'] = np.where(primary.n_neurons.eq(13), 'Complete (13 neurons)', 'Incomplete (<13 neurons)')
    coverage = si.summarize_predictions(primary, keys=('scheme', 'model', 'coverage'))
    coverage.to_csv(OUT / 'natural_missingness_metrics.csv', index=False)
    sources = primary.groupby('sample_id').agg(genus=('genus', 'first'),
        n_records=('record_id', 'nunique'), n_animals=('animal_id', 'nunique'), n_dates=('date', 'nunique'))
    cm = {}
    for name in ('fixed_bins5', 'nested_all'):
        cm[name] = pd.read_csv(OUT / f'confusion_{name}.csv', index_col=0)
        sources[name + '_recall'] = np.diag(cm[name].loc[sources.index, sources.index])
        errors, rates = [], []
        for source in sources.index:
            wrong = cm[name].loc[source].drop(source)
            maximum = wrong.max()
            tied = wrong.index[np.isclose(wrong, maximum, rtol=0, atol=1e-12)].tolist() if maximum > 1e-12 else []
            errors.append(' / '.join(tied) if tied else '—')
            rates.append(maximum)
        sources[name + '_leading_errors'] = errors
        sources[name + '_leading_error_rate'] = rates
    sources['difference'] = sources.nested_all_recall - sources.fixed_bins5_recall
    sources.to_csv(OUT / 'strain_summary.csv')
    pairs = []
    for i, a in enumerate(sources.index):
        for b in sources.index[i + 1:]:
            pairs.append(dict(source_a=a, source_b=b, baseline_a_to_b=cm['fixed_bins5'].loc[a, b],
                baseline_b_to_a=cm['fixed_bins5'].loc[b, a], optimized_a_to_b=cm['nested_all'].loc[a, b],
                optimized_b_to_a=cm['nested_all'].loc[b, a],
                optimized_mean=(cm['nested_all'].loc[a, b] + cm['nested_all'].loc[b, a]) / 2))
    pairs = pd.DataFrame(pairs).sort_values(['optimized_mean', 'source_a', 'source_b'], ascending=[False, True, True])
    pairs.to_csv(OUT / 'confusion_pairs.csv', index=False)
    selected = pd.read_csv(OUT / 'selected_candidates.csv')
    selected = selected.loc[selected.scheme.eq('animal') & selected.selector.eq('nested_all')]
    frequency = selected.groupby(['candidate', 'feature', 'method', 'parameter', 'n_features']).size().rename('n_outer_folds').reset_index()
    frequency = frequency.sort_values(['n_outer_folds', 'candidate'], ascending=[False, True])
    frequency.to_csv(OUT / 'selection_frequency.csv', index=False)
    summary = dict(baseline_top1=metrics.loc[('animal', 'fixed_bins5'), 'correct'],
        optimized_top1=metrics.loc[('animal', 'nested_all'), 'correct'],
        baseline_top5=metrics.loc[('animal', 'fixed_bins5'), 'top5'],
        optimized_top5=metrics.loc[('animal', 'nested_all'), 'top5'],
        sources_improved=int((sources.difference > 1e-12).sum()),
        sources_worse=int((sources.difference < -1e-12).sum()),
        sources_unchanged=int((sources.difference.abs() <= 1e-12).sum()),
        dates_improved=int((by_date.difference > 1e-12).sum()),
        animals_improved=int((by_animal.difference > 1e-12).sum()),
        animals_worse=int((by_animal.difference < -1e-12).sum()),
        baseline_zero_recall=int((sources.fixed_bins5_recall == 0).sum()),
        optimized_zero_recall=int((sources.nested_all_recall == 0).sum()))
    (OUT / 'result_summary.json').write_text(json.dumps(summary, indent=2))
    captions = {}

    order = ['fixed_bins5', 'nested_all', 'nested_binned', 'nested_lowrank', 'nested_meanfill', 'nested_observed']
    data = metrics.loc[[('animal', name) for name in order]]
    fig, ax = plt.subplots(figsize=(10, 4.6), layout='constrained')
    y = np.arange(len(order))
    ax.barh(y + .15, data.top5, height=.27, color='#d0dee2', label='Top 5')
    ax.barh(y - .15, data.correct, height=.27, color=[BLUE, ORANGE, GRAY, GRAY, GRAY, GRAY], label='Top 1')
    ax.set(yticks=y, yticklabels=[METHODS[n] for n in order], xlim=(0, .85), xlabel='Mean source recall',
           title='Does training-only selection improve new-animal identification?')
    ax.invert_yaxis(); axis_style(ax); ax.legend(frameon=False, loc='lower right')
    save(fig, '01_nested_comparison')
    captions['01_nested_comparison'] = ('Global leave-one-animal-out evaluation: 607 records, 49 animals and 106 candidate sources. '
        'The primary procedure selects among 63 candidates using threefold animal-grouped validation entirely inside each training fold. '
        'The four restricted selectors were predefined diagnostics. Sources are equally weighted, with dates equal within source. '
        'Uniform Top-1 chance is 0.94%; Top-5 is a candidate-list hit rate. This cohort has been explored before and is not an independent confirmation set.')

    names = list(FEATURES)
    data = metrics.loc[[('animal', 'fixed_' + name) for name in names]]
    fig, ax = plt.subplots(figsize=(9.6, 4.6), layout='constrained')
    y = np.arange(len(names))
    ax.plot(data.correct, y, 'o', color=BLUE, label='Top 1')
    ax.plot(data.top5, y, 's', color=GRAY, label='Top 5', ms=4)
    ax.set(yticks=y, yticklabels=[FEATURES[n] for n in names], xlim=(0, .85), xlabel='Mean source recall',
           title='Which temporal representation retains source information?')
    ax.invert_yaxis(); axis_style(ax); ax.legend(frameon=False, loc='lower right')
    save(fig, '02_fixed_features')
    captions['02_fixed_features'] = ('All seven representations use the same fixed auto-shrinkage LDA and the same 49 outer animal holdouts. '
        'Time bases are refitted using training animals only. These are descriptive feature comparisons, not an independently selected best-model estimate. '
        'Unit normalization removes overall observed response RMS; it does not establish concentration invariance.')

    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    y = np.arange(len(by_date))
    for yy, (_, row) in zip(y, by_date.iterrows()):
        ax.plot([row.fixed_bins5, row.nested_all], [yy, yy], color='#b9bec2', lw=1.5)
    ax.plot(by_date.fixed_bins5, y, 'o', color=BLUE, label='Previous baseline')
    ax.plot(by_date.nested_all, y, 's', color=ORANGE, label='Nested selection')
    ax.set(yticks=y, yticklabels=by_date.index, xlim=(0, .85), xlabel='Mean source recall within recording date',
           title='Are paired changes consistent across recording dates?')
    ax.invert_yaxis(); axis_style(ax); ax.legend(frameon=False, loc='lower right')
    save(fig, '03_paired_dates')
    captions['03_paired_dates'] = ('Source-equal recall within each recording date, from the identical outer animal holdouts. '
        'All 106 sources remain candidates. Dates contain different source panels and reuse some sources; these nine points are descriptive strata, '
        'not independent estimates of a common batch effect. No confidence interval is inferred from overlapping training folds.')

    fig, ax = plt.subplots(figsize=(7.7, 4.4), layout='constrained')
    x = np.arange(2)
    for model, offset, color, label in [('fixed_bins5', -.16, BLUE, 'Previous baseline'),
                                       ('nested_all', .16, ORANGE, 'Nested selection')]:
        values = [metrics.loc[(scheme, model), 'correct'] for scheme in ('six_strains_animal', 'six_strains_date')]
        ax.bar(x + offset, values, width=.29, color=color, label=label)
    ax.axhline(1 / 6, color=GRAY, ls=':', label='Uniform chance')
    ax.set(xticks=x, xticklabels=['Held-out animal', 'Held-out recording date'], ylim=(0, 1),
           ylabel='Mean source recall', title='Does the optimization transfer to a different date?')
    axis_style(ax, 'y'); ax.legend(frameon=False, loc='upper right')
    save(fig, '04_date_transfer')
    captions['04_date_transfer'] = ('The six cross-date sources only: 69 records, six candidates and five recording dates. '
        'All six sources are Bacteroides. Each outer animal/date fold independently repeats training-only candidate selection; '
        'inner validation remains animal-grouped, not date-grouped. Date holdout also reduces training counts. '
        'This is a separate six-source task, not a transfer estimate for the full 106-source library.')

    dropped = pd.read_csv(OUT / 'dropout_metrics.csv')
    fig, ax = plt.subplots(figsize=(7.7, 4.4), layout='constrained')
    for model, color, label in [('fixed_bins5', BLUE, 'Previous baseline'), ('nested_all', ORANGE, 'Nested selection')]:
        rows = dropped.loc[dropped.model.eq(model)].sort_values('dropped')
        ax.plot(rows.dropped, rows.correct, 'o-', color=color, label=label)
    ax.set(xticks=[0, 2, 4], ylim=(0, .85), xlabel='Randomly removed neurons', ylabel='Mean source recall',
           title='How does controlled neuron loss affect identification?')
    axis_style(ax, 'y'); ax.legend(frameon=False)
    save(fig, '05_controlled_missingness')
    captions['05_controlled_missingness'] = ('The same 210 originally complete outer-test records from 93 evaluated sources, with all 106 sources remaining candidates, '
        'and 0, 2 or 4 of 13 neurons removed. '
        'For each record and nonzero removal count, 20 random masks are shared by both methods; models and selections are not refitted. '
        'Dates are equal within source and sources equal within this complete-record cohort. Random deletion is independent of source '
        'and does not reproduce all mechanisms of natural missingness. Repeated masks are not independent animals.')

    data = pairs.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.9), layout='constrained')
    y = np.arange(len(data))
    ax.plot(data.optimized_a_to_b, y - .12, 'o', color=BLUE, label='A → B')
    ax.plot(data.optimized_b_to_a, y + .12, 's', color=ORANGE, ms=4, label='B → A')
    ax.set(yticks=y, yticklabels=data.source_a + ' / ' + data.source_b, xlim=(-.02, 1.02),
           xlabel='Fraction of true-source test responses', title='Which source pairs remain confused?')
    axis_style(ax); ax.legend(frameon=False, loc='lower right')
    save(fig, '06_remaining_confusions')
    captions['06_remaining_confusions'] = ('The 12 source pairs with the largest mean of the two directed error rates under the primary nested procedure; '
        'ties in pair selection are ordered by source IDs. A/B follow the displayed left/right IDs. Each source has 4–14 animal records. '
        'This selected view does not establish biological equivalence; full 106-source confusion matrices and all tied leading errors are supplied.')
    (FIG / 'captions.json').write_text(json.dumps(captions, indent=2))
    print(json.dumps(summary, indent=2))
    print(frequency.to_string(index=False))


if __name__ == '__main__':
    run()
