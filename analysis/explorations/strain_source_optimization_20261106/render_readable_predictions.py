"""Readable prediction evidence from saved holdout predictions; no model refit."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
FIG = OUT / 'figures'
OLD, NEW = 'fixed_bins5', 'nested_all'
OUTCOME_COLORS = ['#b9b2a8', '#49a7aa', '#d77c53', '#1b365d']
OUTCOME_LABELS = ['Wrong in both', 'Fixed by update', 'New error', 'Correct in both']
CORRECT, WRONG = '#dce8f3', '#f7dfd5'


def save(fig, name):
    for suffix in ('png', 'svg'):
        fig.savefig(FIG / f'{name}.{suffix}', dpi=210, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def count_matrix(rows, true_sources, displayed_predictions):
    """Keep the count of every test response, including errors outside a view."""
    include_other = 'Other' in displayed_predictions
    matrix = np.zeros((len(true_sources), len(displayed_predictions)), dtype=int)
    ri, ci = {s: i for i, s in enumerate(true_sources)}, {s: i for i, s in enumerate(displayed_predictions)}
    for row in rows.itertuples():
        prediction = row.predicted if row.predicted in ci else 'Other'
        assert prediction != 'Other' or include_other
        matrix[ri[row.sample_id], ci[prediction]] += 1
    assert matrix.sum() == len(rows)
    return matrix


def confusion_plot(ax, matrix, sources, predictions, title, maximum, labelsize=11):
    im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=maximum, interpolation='nearest', aspect='equal')
    n = matrix.sum(axis=1)
    ax.set(xticks=np.arange(len(predictions)), xticklabels=predictions,
           yticks=np.arange(len(sources)), yticklabels=[f'{s}  (n={count})' for s, count in zip(sources, n)],
           xlabel='Predicted source', ylabel='True source', title=title)
    plt.setp(ax.get_xticklabels(), rotation=60 if len(predictions) > 8 else 0, ha='right' if len(predictions) > 8 else 'center', fontsize=labelsize)
    plt.setp(ax.get_yticklabels(), fontsize=labelsize)
    ax.set_xticks(np.arange(-.5, len(predictions), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(sources), 1), minor=True)
    ax.grid(which='minor', color='#e2e4e6', linewidth=.5)
    ax.tick_params(which='minor', bottom=False, left=False)
    for r, source in enumerate(sources):
        if source in predictions:
            c = predictions.index(source)
            ax.add_patch(Rectangle((c-.5, r-.5), 1, 1, fill=False, edgecolor='#53616c', linewidth=.8))
        for c, value in enumerate(matrix[r]):
            if value:
                ax.text(c, r, str(value), ha='center', va='center', fontsize=labelsize,
                        color='white' if value > maximum*.55 else '#15242d')
    return im


def run():
    inputs = {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
              for name in ['predictions.parquet', 'metrics.csv', 'strain_summary.csv']}
    pred = pd.read_parquet(OUT / 'predictions.parquet')
    main = pred.loc[pred.scheme.eq('animal') & pred.model.isin([OLD, NEW])].copy()
    assert main.n_top_ties.eq(1).all(), 'Count views require unique Top-1 predictions'
    assert main.correct.isin([0., 1.]).all()
    correct = main.pivot(index='record_id', columns='model', values='correct').astype(int)
    winners = main.pivot(index='record_id', columns='model', values='predicted')
    records = main.loc[main.model.eq(NEW)].set_index('record_id').sort_index()
    assert records.index.equals(correct.index)
    records['old_correct'] = correct[OLD]
    records['new_correct'] = correct[NEW]
    records['old_prediction'] = winners[OLD]
    records['new_prediction'] = winners[NEW]
    records['outcome'] = correct[OLD] * 2 + correct[NEW]
    records.to_csv(OUT / 'readable_record_outcomes.csv')
    counts = records.outcome.value_counts().reindex(range(4), fill_value=0)
    captions, facts = {}, dict(n_records=len(records), old_correct=int(correct[OLD].sum()),
        new_correct=int(correct[NEW].sum()), both_wrong=int(counts[0]), fixed=int(counts[1]),
        new_errors=int(counts[2]), both_correct=int(counts[3]))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.titlesize': 14, 'svg.fonttype': 'none'})

    # Four actual transition counts, not a score comparison.
    fig, ax = plt.subplots(figsize=(7.4, 5.0), layout='constrained')
    arrangement = np.array([[3, 2], [1, 0]])
    ax.imshow(arrangement, cmap=ListedColormap(OUTCOME_COLORS), vmin=-.5, vmax=3.5, aspect='auto')
    ax.set(xticks=[0, 1], xticklabels=['Correct', 'Wrong'], yticks=[0, 1],
           yticklabels=['Correct', 'Wrong'], xlabel='Updated model', ylabel='Previous model',
           title='What changed for the same 607 test responses?')
    for r in range(2):
        for c in range(2):
            category = arrangement[r, c]
            color = 'white' if category == 3 else '#17232d'
            ax.text(c, r-.12, str(counts[category]), ha='center', va='center', fontsize=30, color=color)
            ax.text(c, r+.23, OUTCOME_LABELS[category], ha='center', va='center', fontsize=12, color=color)
    ax.set_xticks([.5], minor=True); ax.set_yticks([.5], minor=True)
    ax.grid(which='minor', color='white', linewidth=3); ax.tick_params(which='minor', bottom=False, left=False)
    save(fig, 'readable_01_changed_decisions')
    captions['readable_01_changed_decisions'] = ('Paired outcomes for the same 607 held-out animal–source responses, with a 106-source candidate library. '
        'Each response is counted once; rows describe the previous model and columns the updated training-only selection procedure. '
        'Counts are not independent animals: 49 animals contribute multiple source responses. No Top-1 ties occurred.')

    # An entire date panel chosen chronologically, not by model performance.
    date = str(records.date.min())
    example = records.loc[records.date.astype(str).eq(date)]
    sources = sorted(example.sample_id.unique()); columns = sources + ['Other']
    for model, title in [(NEW, 'Updated model'), (OLD, 'Previous model')]:
        rows = main.loc[main.model.eq(model) & main.date.astype(str).eq(date)]
        matrix = count_matrix(rows, sources, columns)
        pd.DataFrame(matrix, index=pd.Index(sources, name='true_source'), columns=columns).to_csv(OUT / f'readable_example_confusion_{model}.csv')
        fig, ax = plt.subplots(figsize=(8.0, 7.3), layout='constrained')
        im = confusion_plot(ax, matrix, sources, columns, f'{title} | first recording date', int(matrix.sum(axis=1).max()), 12)
        fig.colorbar(im, ax=ax, shrink=.7, ticks=range(5), label='Test responses')
        stem = 'readable_02_confusion_updated' if model == NEW else 'readable_03_confusion_previous'
        save(fig, stem)
        captions[stem] = (f'All 13 sources and 52 test responses from the earliest recording date ({date}); this panel was selected by date, not performance. '
            'Numbers are response counts; empty cells are zero. Outlined diagonal cells are correct predictions. '
            'Other pools predictions outside the 13 displayed sources, retaining every error. The classifier still chooses among all 106 sources.')
    facts.update(example_date=date, example_sources=sources, example_records=len(example),
                 example_correct=int(example.new_correct.sum()), example_other=int((~example.new_prediction.isin(sources)).sum()))

    # Show every animal for the largest gain and loss, with a fixed tie rule.
    summary = pd.read_csv(OUT / 'strain_summary.csv')
    best = summary.sort_values(['difference', 'sample_id'], ascending=[False, True]).iloc[0].sample_id
    worst = summary.sort_values(['difference', 'sample_id'], ascending=[True, True]).iloc[0].sample_id
    facts['case_sources'] = [best, worst]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 8.2), layout='constrained',
                             gridspec_kw={'height_ratios': [len(records[records.sample_id.eq(best)]), len(records[records.sample_id.eq(worst)])]})
    for ax, source in zip(axes, [best, worst]):
        rows = records.loc[records.sample_id.eq(source)].sort_values(['date', 'animal_id'])
        values = rows[['old_correct', 'new_correct']].to_numpy()
        ax.imshow(values, cmap=ListedColormap([WRONG, CORRECT]), vmin=0, vmax=1, aspect='auto')
        ax.set(xticks=[0, 1], xticklabels=['Previous prediction', 'Updated prediction'],
               yticks=np.arange(len(rows)), yticklabels=rows.worm_key,
               ylabel='Held-out animal', title=f'True source: {source} | {int(rows.old_correct.sum())}/{len(rows)} to {int(rows.new_correct.sum())}/{len(rows)} correct')
        ax.set_xticks([.5], minor=True); ax.set_yticks(np.arange(.5, len(rows)-.5), minor=True)
        ax.grid(which='minor', color='white', linewidth=2); ax.tick_params(which='minor', bottom=False, left=False)
        for r, row in enumerate(rows.itertuples()):
            for c, value in enumerate([row.old_prediction, row.new_prediction]):
                ax.text(c, r, value, ha='center', va='center', fontsize=14, color='#17232d')
    fig.legend(handles=[Patch(facecolor=CORRECT, label='Correct source'), Patch(facecolor=WRONG, label='Wrong source')],
               loc='outside lower center', ncol=2, frameon=False)
    save(fig, 'readable_04_actual_examples')
    captions['readable_04_actual_examples'] = ('Every held-out animal response for the source with the largest recall gain (A241; tie broken by source ID) '
        'and the largest loss (A296). Cell text is the actual predicted source, not a score or probability. '
        'A241 has four animals from 20260311; A296 has seven from 20260520. These deliberately contrasting examples do not represent all 106 sources.')

    transfer = pred.loc[pred.model.eq(NEW) & pred.scheme.isin(['six_strains_animal', 'six_strains_date'])]
    assert transfer.n_top_ties.eq(1).all()
    six = sorted(transfer.sample_id.unique())
    assert len(six) == 6
    for scheme, stem, title in [
        ('six_strains_animal', 'readable_05_six_animal', 'New animal | 40 of 69 correct'),
        ('six_strains_date', 'readable_06_six_date', 'New recording date | 11 of 69 correct')]:
        rows = transfer.loc[transfer.scheme.eq(scheme)]
        matrix = count_matrix(rows, six, six)
        pd.DataFrame(matrix, index=pd.Index(six, name='true_source'), columns=six).to_csv(OUT / f'readable_confusion_{scheme}.csv')
        fig, ax = plt.subplots(figsize=(6.8, 5.8), layout='constrained')
        im = confusion_plot(ax, matrix, six, six, title, 14, 13)
        fig.colorbar(im, ax=ax, shrink=.8, ticks=[0, 2, 4, 6, 8, 10, 12, 14], label='Test responses')
        save(fig, stem)
        captions[stem] = ('The same six Bacteroides sources and 69 animal–source responses, with all six candidates shown. '
            'Numbers are response counts and outlined diagonal cells are correct predictions; both matrices use the same 0–14 color scale. '
            'The updated procedure is selected inside each outer training fold. Date holdout removes every animal from the test date and also reduces training data. '
            'Counts differ from the source-and-date-balanced summary percentages.')

    # Every one of the 607 paired outcomes remains visible, split for legibility.
    source_order = sorted(records.sample_id.unique())
    atlas_cells = []
    atlas_files = []
    for part, start in enumerate(range(0, len(source_order), 27), 1):
        batch = source_order[start:start+27]
        matrix = np.full((len(batch), 14), np.nan)
        labels = []
        for r, source in enumerate(batch):
            rows = records.loc[records.sample_id.eq(source)].sort_values(['date', 'animal_id'])
            matrix[r, :len(rows)] = rows.outcome
            labels.append(f'{source}   {int(rows.old_correct.sum())}/{len(rows)} → {int(rows.new_correct.sum())}/{len(rows)}')
            for c, row in enumerate(rows.itertuples()):
                atlas_cells.append(dict(part=part, source=source, position=c+1, record_id=row.Index,
                                        date=str(row.date), animal_id=row.animal_id, outcome=int(row.outcome)))
        fig, ax = plt.subplots(figsize=(7.6, 8.4), layout='constrained')
        cmap = ListedColormap(OUTCOME_COLORS); cmap.set_bad('#ffffff')
        ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=-.5, vmax=3.5, aspect='auto')
        ax.set(xticks=np.arange(14), xticklabels=np.arange(1, 15), yticks=np.arange(len(batch)),
            yticklabels=labels, xlabel='Test response within each source', ylabel='Source | correct / tested: previous → updated',
            title=f'Every test response | sources {start+1}–{start+len(batch)} of 106')
        ax.tick_params(axis='y', labelsize=10)
        ax.set_xticks(np.arange(-.5, 14, 1), minor=True); ax.set_yticks(np.arange(-.5, len(batch), 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=1.2); ax.tick_params(which='minor', left=False, bottom=False)
        fig.legend(handles=[Patch(facecolor=c, label=l) for c,l in zip(OUTCOME_COLORS, OUTCOME_LABELS)],
                   loc='outside lower center', ncol=2, frameon=False, fontsize=10)
        stem = f'readable_07_all_responses_{part}'
        save(fig, stem); atlas_files.append(stem)
        captions[stem] = ('One colored cell is one held-out animal–source response, aligned between the two models. '
            'All 106 sources are shown across four consecutive panels, ordered by source ID; the four panels contain all 607 responses once. '
            'Within each source, columns are ordered by date then animal ID; a column is not the same animal across rows. '
            'White cells are unused positions, not failed predictions. Row labels give raw correct/tested counts, not date-balanced recall.')
    pd.DataFrame(atlas_cells).to_csv(OUT / 'readable_atlas_cells.csv', index=False)
    assert len(atlas_cells) == len(records) == 607
    assert pd.DataFrame(atlas_cells).record_id.nunique() == 607
    facts['atlas_files'] = atlas_files
    (FIG / 'readable_captions.json').write_text(json.dumps(captions, indent=2))
    (OUT / 'readable_facts.json').write_text(json.dumps(facts, indent=2))
    assert all(hashlib.sha256((OUT / name).read_bytes()).hexdigest() == digest for name,digest in inputs.items())
    (OUT / 'readable_inputs.json').write_text(json.dumps(inputs, indent=2))
    print(json.dumps(facts, indent=2))


if __name__ == '__main__':
    run()
