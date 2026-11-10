"""Independently recompute nested choices, scores, and paired comparisons."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
OLD = OUT.parent / 'strain_source_decoding_20261106'
sys.path.insert(0, str(ROOT / 'poster/src'))
from poster_analysis import strain_identification as si


def check():
    raw, meta, inputs = si.load_inputs(ROOT)
    manifest = json.loads((OUT / 'manifest.json').read_text())
    assert manifest['status'] == 'completed' and not manifest['warnings']
    assert inputs == manifest['input_files']
    assert all(si.sha256(ROOT / p) == h for p, h in manifest['code_and_protocol'].items())
    audit = pd.read_csv(OUT / 'split_audit.csv')
    inner = np.load(OUT / 'inner_correct.npz', allow_pickle=False)
    scores = np.load(OUT / 'outer_scores.npz', allow_pickle=False)
    choices = pd.read_csv(OUT / 'selected_candidates.csv')
    metrics = pd.read_csv(OUT / 'inner_candidate_metrics.csv')
    pred = pd.read_parquet(OUT / 'predictions.parquet')
    grid = pd.read_csv(OUT / 'candidate_grid.csv')
    max_inner_error = max_rank_error = 0.
    outer_rows = audit.loc[audit.level.eq('outer')]
    for row in outer_rows.itertuples():
        train, test = np.array(json.loads(row.train_records)), np.array(json.loads(row.test_records))
        assert not set(meta.iloc[train].animal_id) & set(meta.iloc[test].animal_id)
        assert set(meta.iloc[test].sample_id) <= set(meta.iloc[train].sample_id)
        if row.scheme == 'six_strains_date':
            assert not set(meta.iloc[train].date) & set(meta.iloc[test].date)
        inners = audit.loc[audit.scheme.eq(row.scheme) & audit.fold.eq(row.fold) & audit.level.eq('inner')]
        validation = []
        for sub in inners.itertuples():
            fit, val = json.loads(sub.train_records), json.loads(sub.test_records)
            assert set(fit) | set(val) == set(train)
            assert not set(meta.iloc[fit].animal_id) & set(meta.iloc[val].animal_id)
            assert set(meta.iloc[val].sample_id) <= set(meta.iloc[fit].sample_id)
            validation.extend(val)
        assert sorted(validation) == sorted(train)
        prefix = f'{row.scheme}_{row.fold}'
        np.testing.assert_array_equal(inner[prefix + '_records'], train)
        correct = inner[prefix + '_correct']
        independent = pd.DataFrame(correct).assign(sample_id=meta.iloc[train].sample_id.to_numpy(),
            date=meta.iloc[train].date.to_numpy()).groupby(['sample_id', 'date']).mean().groupby('sample_id').mean().mean()
        saved = metrics.loc[metrics.scheme.eq(row.scheme) & metrics.fold.eq(row.fold)].sort_values('order')
        error = np.max(np.abs(independent.to_numpy() - saved.inner_accuracy.to_numpy()))
        max_inner_error = max(max_inner_error, float(error))
        assert error < 1e-12
        chosen = choices.loc[choices.scheme.eq(row.scheme) & choices.fold.eq(row.fold)]
        for selection in chosen.itertuples():
            eligible = grid.copy()
            if selection.selector == 'nested_binned': eligible = eligible[eligible.feature.str.startswith('bins')]
            if selection.selector == 'nested_lowrank': eligible = eligible[eligible.feature.str.startswith('basis')]
            if selection.selector == 'nested_meanfill': eligible = eligible[eligible.method.ne('observed')]
            if selection.selector == 'nested_observed': eligible = eligible[eligible.method.eq('observed')]
            maximum = independent.loc[eligible.order].max()
            eligible = eligible[(independent.loc[eligible.order].to_numpy() >= maximum - 1e-12)]
            expected = eligible.sort_values(['n_features', 'order']).iloc[0].candidate
            assert selection.candidate == expected
        classes = scores[prefix + '_classes']
        np.testing.assert_array_equal(scores[prefix + '_records'], test)
        for model, rows in pred.loc[pred.scheme.eq(row.scheme) & pred.fold.eq(row.fold)].groupby('model'):
            rows = rows.set_index('record_id').loc[test]
            matrix = scores[prefix + '_' + model]
            for j, record in enumerate(rows.itertuples()):
                target = matrix[j, np.flatnonzero(classes == record.sample_id)[0]]
                tied = np.isclose(matrix[j], target, rtol=0, atol=1e-10)
                above = np.sum((matrix[j] > target) & ~tied)
                top1 = 1 / tied.sum() if above == 0 else 0.
                top5 = np.clip(5 - above, 0, tied.sum()) / tied.sum()
                winners = '|'.join(classes[np.isclose(matrix[j], matrix[j].max(), rtol=0, atol=1e-10)])
                assert record.predicted == winners
                error = max(abs(record.correct - top1), abs(record.top5 - top5))
                max_rank_error = max(max_rank_error, error)
                assert error < 1e-12
    old = pd.read_parquet(OLD / 'predictions_single.parquet')
    previous = pd.read_parquet(OLD / 'predictions_time_checks.parquet')
    max_baseline_error = 0.
    for scheme in pred.scheme.unique():
        a = pred.loc[pred.scheme.eq(scheme) & pred.model.eq('fixed_bins5')].set_index('record_id').sort_index()
        b = (old.loc[old.model.eq('timebins_lda')] if scheme == 'animal' else
             previous.loc[previous.scheme.eq(scheme) & previous.model.eq('timebins_lda')])
        b = b.set_index('record_id').loc[a.index]
        assert a.predicted.equals(b.predicted)
        error = np.max(np.abs(a[['correct', 'top5', 'reciprocal_rank']].to_numpy() - b[['correct', 'top5', 'reciprocal_rank']].to_numpy()))
        max_baseline_error = max(max_baseline_error, float(error))
        assert error < 1e-12
    recomputed = pred.groupby(['scheme', 'model', 'sample_id', 'date'])[['correct', 'top5', 'reciprocal_rank']].mean()
    recomputed = recomputed.groupby(['scheme', 'model', 'sample_id']).mean().groupby(['scheme', 'model']).mean()
    saved = pd.read_csv(OUT / 'metrics.csv').set_index(['scheme', 'model']).loc[recomputed.index]
    max_metric_error = float(np.max(np.abs(recomputed.to_numpy() - saved[recomputed.columns].to_numpy())))
    assert max_metric_error < 1e-12
    reference = np.load(OUT / 'first_fold_reference.npz', allow_pickle=False)
    training = meta.iloc[reference['train']]
    groups = list(training.groupby(['sample_id', 'date']))
    means = np.stack([si.finite_mean(raw[g.index]) for _, g in groups])
    sources = np.array([key[0] for key, _ in groups])
    max_basis_error = 0.
    for neuron in range(13):
        valid = np.isfinite(means[:, neuron]).all(axis=1)
        labels, count = np.unique(sources[valid], return_counts=True)
        mass = dict(zip(labels, count))
        weight = np.array([1 / mass[s] / len(labels) for s in sources[valid]])
        matrix = means[valid, neuron]
        covariance = (matrix * weight[:, None]).T @ matrix
        values, vectors = np.linalg.eigh(covariance)
        learned = reference['bases'][neuron]
        error = np.max(np.abs(learned.T @ learned - vectors[:, -5:] @ vectors[:, -5:].T))
        max_basis_error = max(max_basis_error, float(error))
        np.testing.assert_allclose(reference['eigenvalues'][neuron], values[-5:][::-1], atol=1e-11)
        assert error < 1e-10
    # Reconstruct the first outer-fold discriminants by direct Gaussian distance,
    # rather than calling the implementation's feature/scoring functions.
    spec = grid.iloc[int(reference['selected_index'])]
    test_raw = raw[reference['test']]
    if spec.feature.startswith('basis'):
        rank = int(spec.feature[-1])
        features = np.stack([test_raw[:, neuron] @ reference['bases'][neuron, :rank].T
                             for neuron in range(13)], axis=1).reshape(len(test_raw), -1)
    else:
        width = int(spec.feature.split('_')[0].removeprefix('bins'))
        features = np.stack([np.stack([test_raw[:, neuron, start:start + width].mean(axis=1)
            for start in range(0, 40, width)], axis=1) for neuron in range(13)], axis=1).reshape(len(test_raw), -1)
        if spec.feature.endswith('_unit'):
            rms = np.array([np.sqrt(np.mean(curve[np.isfinite(curve)] ** 2)) for curve in test_raw])
            features /= np.where(rms > 1e-12, rms, 1.)[:, None]
    z = (features - reference['mean']) / reference['scale']
    reconstructed = np.zeros((len(z), len(reference['classes'])))
    if spec.method == 'observed':
        for row, values in enumerate(z):
            mask = np.isfinite(values)
            inverse = np.linalg.inv(reference['covariance'][np.ix_(mask, mask)])
            delta = values[mask][None, :] - reference['centroids'][:, mask]
            reconstructed[row] = -.5 * np.einsum('ki,ij,kj->k', delta, inverse, delta)
    else:
        reconstructed = np.nan_to_num(z, nan=0.) @ reference['coefficients'].T + reference['intercept']
    saved_scores = scores['animal_0_nested_all']
    max_score_error = float(np.max(np.abs((reconstructed - reconstructed[:, :1]) - (saved_scores - saved_scores[:, :1]))))
    assert max_score_error < 1e-8
    dp = pd.read_parquet(OUT / 'dropout_predictions.parquet')
    assert meta.iloc[dp.record_id.to_numpy()].n_neurons.eq(13).all()
    for row in dp.drop_duplicates(['record_id', 'dropped', 'repeat']).itertuples():
        removed = [] if row.deleted_neurons == '' else [int(n) for n in row.deleted_neurons.split(',')]
        assert len(set(removed)) == row.dropped and all(0 <= n < 13 for n in removed)
    keys = ['record_id', 'dropped', 'repeat']
    paired = dp.pivot(index=keys, columns='model', values='deleted_neurons')
    assert paired.nested_all.equals(paired.fixed_bins5)
    zeros = dp.loc[dp.dropped.eq(0)].set_index(['model', 'record_id'])
    original = pred.loc[pred.scheme.eq('animal')].set_index(['model', 'record_id']).loc[zeros.index]
    np.testing.assert_array_equal(zeros.correct, original.correct)
    assert zeros.predicted.equals(original.predicted)
    summary = dict(status='PASS', outer_folds=len(outer_rows), split_audits=len(audit),
        inner_selections=len(choices), inner_candidate_results=len(metrics), outer_predictions=len(pred),
        dropout_predictions=len(dp), baseline_reproduction_max_error=max_baseline_error,
        inner_metric_max_error=max_inner_error, rank_max_error=max_rank_error,
        metric_max_error=max_metric_error, basis_projector_max_error=max_basis_error,
        direct_gaussian_score_max_error=max_score_error,
        inputs_unchanged=True, scientific_code_unchanged=True)
    (OUT / 'verification.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    check()
