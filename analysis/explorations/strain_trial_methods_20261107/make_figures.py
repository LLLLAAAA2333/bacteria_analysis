"""Readable figures from frozen held-out predictions; no model fitting."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT / 'poster/src'))
from poster_analysis import strain_trial_methods as tm
from poster_analysis import strain_identification as si

FIG = OUT / 'figures'
FEATURE_LABELS = {'amplitude': 'Amplitude', 'bins5': '5-second bins', 'full': 'All time points'}
GREEN, RUST, INK, GRAY = '#287E70', '#B56E43', '#1B365D', '#E9E6DD'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.titlesize': 16,
                     'axes.labelsize': 12, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.facecolor': 'white', 'figure.facecolor': 'white', 'axes.grid': False})


def save(fig, name):
    fig.savefig(FIG / f'{name}.png', dpi=220, bbox_inches='tight', pad_inches=.1)
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight', pad_inches=.1)
    plt.close(fig)


def confusion(predictions, meta, feature, panel_date):
    model = f'select_{feature}'
    panel = predictions[predictions.model.eq(model) & predictions.date.eq(panel_date)]
    sources = sorted(panel.sample_id.unique())
    mapped = panel.predicted.where(panel.predicted.isin(sources), 'Other')
    matrix = pd.crosstab(panel.sample_id, mapped).reindex(index=sources, columns=sources + ['Other'], fill_value=0)
    assert matrix.to_numpy().sum() == len(panel)
    assert np.diag(matrix.to_numpy()[:, :-1]).sum() == panel.correct.sum()
    counts = matrix.sum(axis=1).to_numpy()
    percentages = 100 * matrix.to_numpy() / counts[:, None]
    fig, ax = plt.subplots(figsize=(8.7, 6.9))
    cmap = LinearSegmentedColormap.from_list('readable_blue', ['#FFFFFF', '#D8E3EC', '#1B365D'])
    shown = ax.imshow(percentages, vmin=0, vmax=100, cmap=cmap, aspect='equal')
    for r, c in np.ndindex(matrix.shape):
        count = matrix.iloc[r, c]
        if count:
            ax.text(c, r, str(count), ha='center', va='center', fontsize=11.5,
                    color='white' if percentages[r, c] >= 65 else '#141413')
    for r in range(len(sources)):
        ax.add_patch(Rectangle((r - .5, r - .5), 1, 1, fill=False, edgecolor=GREEN, lw=1.6))
    ax.axvline(len(sources) - .5, color='#77746B', lw=1.2)
    ax.set_xticks(np.arange(len(sources) + 1), sources + ['Other'], rotation=55, ha='right', fontsize=10.5)
    ax.set_yticks(np.arange(len(sources)), [f'{s}  (n={n})' for s, n in zip(sources, counts)], fontsize=10.5)
    ax.set_xlabel('Predicted source', labelpad=9)
    ax.set_ylabel('True source', labelpad=9)
    ax.set_title(FEATURE_LABELS[feature], pad=14)
    for spine in ax.spines.values(): spine.set_visible(False)
    bar = fig.colorbar(shown, ax=ax, fraction=.035, pad=.035, ticks=[0, 25, 50, 75, 100])
    bar.set_label('Share of true-source trials (%)', labelpad=10)
    bar.outline.set_visible(False)
    fig.tight_layout()
    name = f'confusion_{feature}'
    save(fig, name)
    matrix.to_csv(OUT / f'{name}_counts.csv')
    outside = predictions[predictions.model.eq(model) & ~predictions.date.eq(panel_date)]
    return dict(figure=name, date=panel_date, trials=len(panel), correct=int(panel.correct.sum()),
                other=int(matrix.Other.sum()), omitted_trials=len(outside),
                omitted_errors=int((1 - outside.correct).sum()), sources=sources,
                caption=f'{FEATURE_LABELS[feature]}: complete first-date panel ({panel_date}, {len(panel)} trials, '
                f'{panel.animal_id.nunique()} held-out animals). Rows are true sources; columns are predictions. '
                'Numbers are trial counts, color is the row percentage, and green outlines mark correct answers. '
                f'Other retains all {int(matrix.Other.sum())} predictions outside these 13 sources; blank cells are zero. '
                'Classifiers are chosen using training animals only; all 106 labels remain candidates.')


def method_counts(metrics, n_trials):
    families = list(tm.FAMILIES)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 7.5), sharey=True)
    y = np.arange(len(families))
    for ax, feature in zip(axes, tm.FEATURES):
        counts = np.array([int(metrics.loc[f'{f}__{feature}', 'n_correct']) for f in families])
        ax.barh(y, counts, height=.65, color=GREEN, label='Correct')
        ax.barh(y, n_trials - counts, left=counts, height=.65, color='#E8D4C7', label='Incorrect')
        for row, value in enumerate(counts):
            ax.text(n_trials + 65, row, str(value), ha='left', va='center', color=GREEN, fontsize=13)
        ax.set_xlim(0, n_trials + 660)
        ax.set_xticks([0, 1000, 2000], ['0', '1,000', '2,000'])
        ax.tick_params(axis='x', labelsize=11)
        ax.tick_params(axis='y', length=0)
        ax.set_title(FEATURE_LABELS[feature], fontsize=16, pad=12)
        ax.set_xlabel('Trials', fontsize=13)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_bounds(0, n_trials)
    axes[0].set_yticks(y, [tm.FAMILIES[f][0] for f in families], fontsize=13)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, fontsize=13, bbox_to_anchor=(.58, -.015))
    fig.subplots_adjust(left=.245, right=.99, bottom=.1, top=.92, wspace=.1)
    save(fig, 'method_correct_counts')
    return (f'All 16 classifier families on the same {n_trials:,} held-out trials. Green is correct and tan is incorrect; '
           'numbers at bar ends count correct trials. Each row uses the same hyperparameter grid across inputs, '
           'with settings selected inside training animals. These raw counts differ from the animal/date/source-balanced score.'
           )


def paired_changes(predictions):
    pivot = predictions.pivot(index='record_id', columns='model', values='correct')
    pairs = [('select_amplitude', 'select_bins5', 'Amplitude to 5-second bins'),
             ('select_bins5', 'select_full', '5-second bins to all time points')]
    records = []
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.1))
    for ax, (before, after, title) in zip(axes, pairs):
        x, y = pivot[before].astype(int), pivot[after].astype(int)
        counts = np.array([[(x.eq(r) & y.eq(c)).sum() for c in (0, 1)] for r in (0, 1)])
        colors = [['#E8D4C7', '#C2DFD6'], ['#EAC0AA', '#7EB7A9']]
        for r, c in np.ndindex(2, 2):
            ax.add_patch(Rectangle((c-.5, r-.5), 1, 1, facecolor=colors[r][c], edgecolor='white', lw=3))
            ax.text(c, r, f'{counts[r,c]:,}', ha='center', va='center', fontsize=22, color='#141413')
        ax.set(xlim=(-.5,1.5), ylim=(1.5,-.5), aspect='equal')
        ax.set_xticks([0,1], ['Incorrect','Correct'], fontsize=11)
        ax.set_yticks([0,1], ['Incorrect','Correct'], fontsize=11)
        ax.set_xlabel('After', labelpad=8)
        ax.set_ylabel('Before', labelpad=8)
        ax.set_title(title, fontsize=13, pad=12)
        ax.tick_params(length=0)
        for spine in ax.spines.values(): spine.set_visible(False)
        records.append(dict(before=before, after=after, both_wrong=int(counts[0,0]),
                            corrected=int(counts[0,1]), broken=int(counts[1,0]), both_correct=int(counts[1,1])))
    fig.tight_layout(w_pad=2.5)
    save(fig, 'paired_trial_changes')
    return records


def representation_example(meta):
    raw, _, _ = tm.load_trials(ROOT)
    record = meta.iloc[0]
    fold = sorted(meta.animal_id.unique()).index(record.animal_id)
    template = np.load(OUT / 'folds' / f'{fold:02d}' / 'templates.npz')['outer']
    neuron = si.NEURON_ORDER.index('ASH')
    response = raw[int(record.record_id), neuron]
    assert np.isfinite(response).all()
    h = template[neuron]
    amplitude = response @ h / (h @ h)
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    ax.plot(np.arange(40), response, color=INK, lw=1.6, label='All time points: 40 values')
    ax.stairs(response.reshape(8,5).mean(axis=1), np.arange(0,41,5), color=RUST, lw=2.1,
              label='5-second bins: 8 values', baseline=None)
    ax.plot(np.arange(40), amplitude * h, color=GREEN, ls='--', lw=2,
            label='Amplitude: 1 coefficient x training template')
    ax.set(xlabel='Time (s)', ylabel='Response (delta-F/F0)', xlim=(0,40))
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0,1.02),
              borderaxespad=0, fontsize=10)
    fig.tight_layout()
    save(fig, 'representation_example')
    return dict(record_id=int(record.record_id), animal=record.animal_id, source=record.sample_id,
                segment=int(record.segment_index), neuron='ASH', amplitude=float(amplitude),
                caption=f'Three representations of the first chronological trial: {record.sample_id}, '
                f'{record.animal_id}, segment {record.segment_index}, ASH. The amplitude coefficient is {amplitude:.4f} '
                '(delta-F/F0); its reconstruction uses a temporal template learned without this animal. '
                'The plotted reconstruction illustrates the input summary, not a predicted neural response or bacterial concentration.')


def source_table(predictions, meta):
    selected = ['select_amplitude', 'select_bins5', 'select_full', 'all_methods']
    count = predictions[predictions.model.isin(selected)].groupby(['sample_id', 'model']).correct.sum().unstack()
    result = meta.groupby('sample_id').agg(genus=('genus','first'), animals=('animal_id','nunique'),
                 dates=('date','nunique'), trials=('record_id','size')).join(count).reset_index()
    errors, omitted = [], []
    for source in result.sample_id:
        bad = predictions[predictions.model.eq('all_methods') & predictions.sample_id.eq(source) & predictions.correct.eq(0)]
        counts = bad.groupby('predicted').size().rename('n').reset_index().sort_values(['n','predicted'], ascending=[False,True])
        shown = counts.head(2)
        rest = int(counts.n.sum() - shown.n.sum())
        errors.append('；'.join(f'{r.predicted} ({r.n})' for r in shown.itertuples()) or '无')
        omitted.append(rest)
        assert shown.n.sum() + rest == len(bad)
    result['leading_errors'] = errors
    result['other_errors'] = omitted
    result.to_csv(OUT / 'report_source_outcomes.csv', index=False)
    return result


def make():
    assert json.loads((OUT / 'verification.json').read_text())['status'] == 'PASS'
    FIG.mkdir(exist_ok=True)
    meta = pd.read_csv(OUT / 'trial_metadata.csv', dtype={'date':str})
    predictions = pd.read_parquet(OUT / 'predictions.parquet')
    metrics = pd.read_csv(OUT / 'metrics.csv').set_index('model')
    date = sorted(meta.date.unique())[0]
    panels = [confusion(predictions, meta, f, date) for f in tm.FEATURES]
    captions = {p['figure']: p['caption'] for p in panels}
    captions['method_correct_counts'] = method_counts(metrics, len(meta))
    paired = paired_changes(predictions)
    captions['paired_trial_changes'] = 'The same 2,696 trials are paired across inputs. Rows show the earlier representation; '
    captions['paired_trial_changes'] += 'columns show the later one. Upper-right counts corrected errors; lower-left counts newly incorrect answers. '
    captions['paired_trial_changes'] += 'Each input selects its classifier from training animals only. Counts do not treat trials as independent animals.'
    representation = representation_example(meta)
    captions['representation_example'] = representation['caption']
    sources = source_table(predictions, meta)
    models = [f'select_{f}' for f in tm.FEATURES] + ['all_methods']
    first = meta.head(12).copy()
    for model in models:
        view = predictions[predictions.model.eq(model)].set_index('record_id')
        first[model] = view.loc[first.record_id, 'predicted'].to_numpy()
        first[model + '_correct'] = view.loc[first.record_id, 'correct'].to_numpy()
    first.to_csv(OUT / 'report_actual_examples.csv', index=False)
    by_date = predictions[predictions.model.isin(models)].groupby(['date','model']).agg(
        correct=('correct','sum'), trials=('correct','size')).reset_index()
    by_date.to_csv(OUT / 'report_date_outcomes.csv', index=False)
    selection = pd.read_json(OUT / 'selected_candidates.json')
    chosen = selection[selection.model.eq('all_methods')].groupby(['family','feature']).size().rename('folds').reset_index()
    chosen.to_csv(OUT / 'report_global_selections.csv', index=False)
    all_pred = predictions[predictions.model.eq('all_methods')].sort_values('record_id')
    examples = {label: rows.iloc[0][['record_id','sample_id','predicted','date','worm_key','segment_index']].to_dict()
                for label, rows in [('correct', all_pred[all_pred.correct.eq(1)]), ('incorrect', all_pred[all_pred.correct.eq(0)])]}
    result = dict(captions=captions, panels=panels, paired=paired, representation=representation,
                  first_examples=examples, n_trials=len(meta), n_animals=meta.animal_id.nunique(),
                  n_sources=meta.sample_id.nunique(), n_dates=meta.date.nunique(),
                  sources_one_date=int(meta.groupby('sample_id').date.nunique().eq(1).sum()),
                  correct_counts={m:int(metrics.loc[m,'n_correct']) for m in models},
                  scores={m:float(metrics.loc[m,'correct']) for m in models},
                  zero_correct_sources={m:int(sources[m].eq(0).sum()) for m in models},
                  all_correct_sources={m:int(sources[m].eq(sources.trials).sum()) for m in models},
                  figure_count=len(captions))
    (OUT / 'report_data.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, default=int))
    print(json.dumps({k:v for k,v in result.items() if k not in ('captions','panels','representation')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    make()
