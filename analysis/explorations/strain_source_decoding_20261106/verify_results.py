"""Independent checks of saved splits, predictions, and a reference fit."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'poster/src'))
from poster_analysis import strain_identification as si


def run():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    assert all(si.sha256(v['path']) == v['sha256'] for v in manifest['input_files'].values())
    assert all(si.sha256(ROOT / p) == h for p, h in manifest['sources'].items())
    raw, meta, _ = si.load_inputs(ROOT)
    saved_meta = pd.read_csv(OUT / 'animal_observations.csv', dtype={'date': str})
    assert saved_meta[['sample_id', 'date', 'animal_id']].equals(meta[['sample_id', 'date', 'animal_id']])
    audits = pd.read_csv(OUT / 'split_audit.csv', dtype={'fold': str})
    all_folds = {}
    for row in audits.itertuples():
        train, test = json.loads(row.train_records), json.loads(row.test_records)
        train_animals = set(meta.iloc[train].animal_id)
        test_animals = set(meta.iloc[test].animal_id)
        assert not train_animals & test_animals
        assert set(meta.iloc[test].sample_id) <= set(meta.iloc[train].sample_id)
        assert len(train_animals) == row.n_train_animals
        assert len(test_animals) == row.n_test_animals
        if row.scheme in ('six_strains_date', 'date_leaveout_templates'):
            assert not set(meta.iloc[train].date) & set(meta.iloc[test].date)
        if row.scheme == 'animal_leaveout':
            assert len(test_animals) == 1 and len(train_animals) == 48
            assert set(train) | set(test) == set(meta.index)
            assert meta.iloc[train].sample_id.nunique() == 106
        if row.scheme == 'fixed_training_budget':
            assert len(train_animals) == 18
            assert meta.iloc[train].groupby('date').animal_id.nunique().eq(2).all()
            assert meta.iloc[train].sample_id.nunique() == 106
        all_folds[(row.scheme, row.fold)] = (set(train), set(test))
    assert audits.scheme.eq('animal_leaveout').sum() == 49
    assert audits.scheme.eq('fixed_training_budget').sum() == 60

    template_audits = json.loads((OUT / 'template_audit.json').read_text())
    unidentified = [(r['scheme'], r['fold']) for r in template_audits if not all(r['identified'])]
    assert not unidentified
    assert not json.loads((OUT / 'model_warnings.json').read_text())

    single = pd.read_parquet(OUT / 'predictions_single.parquet')
    assert set(single.model) == set(si.MAIN_MODELS) | {'date_only'}
    assert single.groupby('model').size().eq(len(meta)).all()
    assert not single.duplicated(['model', 'record_id']).any()
    assert single.n_candidates.eq(106).all()
    classes = np.sort(meta.sample_id.unique())
    score_archive = np.load(OUT / 'single_scores.npz', allow_pickle=False)
    max_rank_error = 0.
    for (fold, model), rows in single.loc[~single.model.eq('date_only')].groupby(['fold', 'model']):
        scores = score_archive[f'{fold}_{model}']
        for score, row in zip(scores, rows.itertuples()):
            actual = score[np.flatnonzero(classes == row.sample_id)[0]]
            tied = np.flatnonzero(np.abs(score - actual) <= 1e-10)
            above = np.count_nonzero((score > actual) & (np.abs(score-actual) > 1e-10))
            expected = np.array([1/len(tied) if above == 0 else 0.,
                min(max(5-above, 0), len(tied))/len(tied),
                sum(1/(above+k) for k in range(1,len(tied)+1))/len(tied)])
            errors = np.abs(expected - [row.correct, row.top5, row.reciprocal_rank])
            max_rank_error = max(max_rank_error, float(errors.max()))
            assert errors.max() < 1e-12
            assert row.record_id in all_folds[('animal_leaveout', str(fold))][1]
    date_only = single.loc[single.model.eq('date_only')]
    np.testing.assert_allclose(date_only.correct, 1/date_only.within_date_candidates)

    max_metric_error = 0.
    for name in ('single', 'complete', 'transfer'):
        pred = pd.read_parquet(OUT / f'predictions_{name}.parquet')
        metrics = pd.read_csv(OUT / f'metrics_{name}.csv')
        for result in metrics.itertuples():
            rows = pred.loc[pred.model.eq(result.model) & pred.scheme.eq(result.scheme)]
            for metric in ('correct', 'top5', 'reciprocal_rank'):
                source_values = []
                for _, source in rows.groupby('sample_id'):
                    source_values.append(np.mean([day[metric].mean() for _, day in source.groupby('date')]))
                expected = np.mean(source_values)
                error = abs(expected - getattr(result, metric))
                max_metric_error = max(max_metric_error, error)
                assert error < 1e-12
        if name == 'complete':
            assert pred.n_neurons.eq(13).all()
            assert pred.n_candidates.eq(51).all()
        if name == 'transfer':
            assert pred.n_candidates.eq(6).all()
            assert pred.genus.eq('Bacteroides').all()
    for model in si.MAIN_MODELS:
        cm = pd.read_csv(OUT / f'confusion_{model}.csv', index_col=0)
        np.testing.assert_allclose(cm.sum(axis=1), 1., atol=1e-12)
        expected = pd.read_csv(OUT / 'metrics_single.csv').set_index('model').loc[model, 'correct']
        np.testing.assert_allclose(np.diag(cm).mean(), expected, atol=1e-12)

    grouped = pd.read_parquet(OUT / 'predictions_groups.parquet')
    group_ids = grouped[['repeat', 'm', 'sample_id', 'date', 'record_ids', 'animal_ids',
                         'max_test_animals', 'n_neurons']].drop_duplicates()
    assert set(grouped.model) == set(si.CURVE_MODELS)
    for row in group_ids.itertuples():
        ids = list(map(int, row.record_ids.split(',')))
        record = meta.iloc[ids]
        assert len(ids) == len(set(ids)) == record.animal_id.nunique() == row.m
        assert record.date.nunique() == record.sample_id.nunique() == 1
        assert record.sample_id.iloc[0] == row.sample_id and record.date.iloc[0] == row.date
        train, test = all_folds[('fixed_training_budget', str(row.repeat))]
        assert set(ids) <= test and not set(ids) & train
        assert set(row.animal_ids.split(';')) == set(record.animal_id)
        assert np.isfinite(raw[ids]).all(axis=2).any(axis=0).sum() == row.n_neurons
    # For each fixed cohort, the evaluation conditions are identical across m.
    by_split = pd.read_csv(OUT / 'animal_number_by_split.csv')
    for max_m in (2, 3, 4, 5):
        sub = group_ids.loc[group_ids.max_test_animals.ge(max_m) & group_ids.m.le(max_m)]
        conditions = sub.groupby(['repeat', 'm']).apply(
            lambda x: frozenset(zip(x.sample_id, x.date)), include_groups=False)
        assert conditions.nunique() == 1
        # Independently re-evaluate every LDA point, not just its trend.
        check = grouped.loc[grouped.model.eq('amplitude_lda') & grouped.max_test_animals.ge(max_m)
                            & grouped.m.le(max_m)]
        expected = (check.groupby(['repeat','m','sample_id','date']).correct.mean()
                    .groupby(['repeat','m','sample_id']).mean().groupby(['repeat','m']).mean())
        saved = (by_split.loc[by_split.model.eq('amplitude_lda') & by_split.cohort_max_m.eq(max_m)]
                 .set_index(['repeat','m']).correct.sort_index())
        np.testing.assert_allclose(expected.sort_index(), saved, atol=1e-12)

    arrays = np.load(OUT / 'training_templates_and_reference.npz', allow_pickle=False)
    train = arrays['reference_train_records']
    test = arrays['reference_test_records']
    # Independent eigendecomposition of training condition-mean outer products,
    # instead of the implementation's weighted SVD on an animal/condition slab.
    rebuilt = []
    for cell in range(13):
        means, labels = [], []
        for (source, date), condition in meta.iloc[train].groupby(['sample_id', 'date']):
            x = raw[condition.index, cell]
            x = x[np.isfinite(x).all(axis=1)]
            if len(x) < 2:
                continue
            mu = x.mean(axis=0)
            v = x.var(axis=0, ddof=1).mean()
            coherent = np.square(mu).mean() - v/len(x)
            snr = np.sqrt(max(coherent,0)/v) if v > 0 else (np.inf if coherent > 0 else 0.)
            if snr >= .5:
                means.append(mu); labels.append(source)
        labels = np.array(labels)
        weights = np.array([1/np.count_nonzero(labels == s) for s in labels])
        covariance = sum(w*np.outer(v,v) for w,v in zip(weights,means))/len(set(labels))
        _, vectors = np.linalg.eigh(covariance)
        h = vectors[:,-1] * np.sqrt(40)
        if h[np.argmax(abs(h))] < 0:
            h = -h
        rebuilt.append(h)
    template_error = float(np.max(np.abs(np.array(rebuilt) - arrays['animal_leaveout_0'])))
    assert template_error < 1e-10
    h = np.array(rebuilt)
    amps = np.array([[np.dot(v, hc)/np.dot(hc,hc) for v,hc in zip(row,h)] for row in raw])
    np.testing.assert_allclose(amps[train], arrays['reference_train_amplitudes'], equal_nan=True, atol=1e-10)
    np.testing.assert_allclose(amps[test], arrays['reference_test_amplitudes'], equal_nan=True, atol=1e-10)
    y = meta.iloc[train].sample_id.to_numpy()
    weight = np.array([1/np.count_nonzero(y == label) for label in y])
    means, scales = [], []
    for column in amps[train].T:
        valid = np.isfinite(column)
        mu = np.average(column[valid], weights=weight[valid])
        sd = np.sqrt(np.average((column[valid]-mu)**2, weights=weight[valid]))
        means.append(mu); scales.append(sd if sd >= 1e-8 else 1.)
    z = (amps-np.array(means))/np.array(scales)
    centers = []
    for label in classes:
        members = z[train[y == label]]
        centers.append([v[np.isfinite(v)].mean() if np.isfinite(v).any() else 0. for v in members.T])
    centers = np.array(centers)
    scores = []
    for observation in z[test]:
        valid = np.isfinite(observation)
        scores.append([-np.mean((observation[valid]-center[valid])**2) for center in centers])
    centroid_error = float(np.max(np.abs(np.array(scores)-arrays['reference_scores'])))
    assert centroid_error < 1e-9
    result = dict(status='PASS', n_split_audits=len(audits),
        n_verified_test_combinations=len(group_ids), n_sources=106, n_animals=49,
        global_animal_disjoint=True, date_transfer_disjoint=True,
        fixed_training_and_fixed_evaluation_cohorts=True, all_training_templates_identified=True,
        max_rank_metric_error=max_rank_error, max_summary_metric_error=max_metric_error,
        independent_template_max_abs_error=template_error,
        independent_centroid_score_max_abs_error=centroid_error,
        input_hashes_unchanged=True, recorded_code_hashes_match=True)
    (OUT / 'verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    run()
