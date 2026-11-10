"""Scientific checks for trial alignment, grouped scoring and model interfaces."""
import numpy as np
import pandas as pd
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threadpoolctl import threadpool_limits

from poster_analysis import strain_trial_methods as tm
from poster_analysis import strain_identification as si
from poster_analysis import strain_identification_optimization as old


def fixture():
    rng = np.random.default_rng(17)
    meta = pd.DataFrame([dict(sample_id=f'A{s:03d}', date=f'd{d}', animal_id=f'd{d}|w{a}', trial=t)
        for d in range(2) for a in range(4) for s in range(3) for t in range(1 + a)])
    raw = rng.normal(size=(len(meta), 13, 40))
    raw[::7, 2] = np.nan
    return raw, meta


def test_whole_animal_splits_keep_all_stimuli_and_trials_together():
    _, meta = fixture()
    for _, train, test in si.animal_splits(meta):
        assert not set(meta.iloc[train].animal_id) & set(meta.iloc[test].animal_id)
        seen = []
        for _, fit, val in old.inner_splits(meta, train):
            assert not set(meta.iloc[fit].animal_id) & set(meta.iloc[val].animal_id)
            assert not set(fit) & set(test) and not set(val) & set(test)
            assert set(meta.iloc[val].sample_id) <= set(meta.iloc[fit].sample_id)
            seen.extend(val)
        assert sorted(seen) == sorted(train)


def test_more_trials_do_not_inflate_animal_weight_in_metrics():
    _, meta = fixture()
    w = tm.metric_weights(meta)
    first = meta[meta.animal_id.eq('d0|w0') & meta.sample_id.eq('A000')]
    more = pd.concat([meta, first, first], ignore_index=True)
    ww = tm.metric_weights(more)
    original = meta.assign(weight=w).groupby(['sample_id', 'date', 'animal_id']).weight.sum()
    repeated = more.assign(weight=ww).groupby(['sample_id', 'date', 'animal_id']).weight.sum()
    np.testing.assert_allclose(original, repeated)
    np.testing.assert_allclose(meta.assign(weight=w).groupby('sample_id').weight.sum(), 1 / 3)


def test_features_are_row_local_and_preserve_missing_neurons():
    raw, _ = fixture()
    templates = np.arange(1, 41)[None, :] * np.ones((13, 1))
    actual = tm.features(raw, templates)
    np.testing.assert_allclose(actual['bins5'][0, :8], raw[0, 0].reshape(8, 5).mean(axis=1))
    assert np.isnan(actual['bins5'][0, 16:24]).all()
    assert np.isnan(actual['full'][0, 80:120]).all()
    assert np.isnan(actual['amplitude'][0, 2])
    np.testing.assert_allclose(actual['full'][0, :40], raw[0, 0])
    np.testing.assert_allclose(actual['amplitude'][0, 0], raw[0, 0] @ templates[0] / (templates[0] ** 2).sum())
    changed = raw.copy(); changed[1:] *= 1e8
    for feature in tm.FEATURES:
        np.testing.assert_allclose(tm.features(changed, templates)[feature][0], actual[feature][0], equal_nan=True)
        np.testing.assert_allclose(tm.features(raw * 3, templates)[feature], 3 * actual[feature], equal_nan=True)


def test_template_learning_averages_training_repeats_and_ignores_test_rows():
    raw, meta = fixture()
    _, train, test = next(si.animal_splits(meta))
    template, details = tm.fit_trial_templates(raw, meta, train)
    changed = raw.copy(); changed[test] = 1e20
    template_changed, _ = tm.fit_trial_templates(changed, meta, train)
    np.testing.assert_allclose(template, template_changed)
    averages = []; rows = []
    for (source, date, animal), group in meta.iloc[train].groupby(['sample_id', 'date', 'animal_id']):
        averages.append(si.finite_mean(raw[group.index.to_numpy()]))
        rows.append(dict(sample_id=source, date=date, animal_id=animal))
    expected, reference = si.fit_templates(np.stack(averages), pd.DataFrame(rows), np.arange(len(rows)))
    np.testing.assert_allclose(template, expected)
    assert details == reference and details['n_training_animals'] == 7


def test_fixed_previous_recipe_exactly_matches_existing_lda_implementation():
    raw, meta = fixture();x = tm.features(raw)['bins5']
    _, train, test = next(si.animal_splits(meta))
    spec = next(s for s in tm.candidate_grid() if s['family'] == 'observed_lda' and s['feature'] == 'bins5' and s['params']['shrinkage'] == 'auto')
    new = tm.fit_model(x[train], meta.iloc[train].sample_id, spec)
    reference = old.fit_model(x[train], meta.iloc[train].sample_id,
                             dict(method='observed', parameter='auto', feature='bins5'))
    np.testing.assert_allclose(tm.score_model(new, x[test]), old.score_model(reference, x[test]), atol=1e-12)


def test_tie_breaking_is_fixed_and_keeps_fractional_sensitivity():
    classes = np.array(['A001', 'A002', 'A003', 'A004', 'A005', 'A006'])
    scores = np.array([[1., 1., 0., 0., 0., 0.], [0., 0., 0., 0., 0., 0.]])
    result = tm.rank_predictions(scores, classes, ['A002', 'A006'])
    assert result.predicted.tolist() == ['A001', 'A001']
    assert result.correct.tolist() == [0, 0] and result.top5.tolist() == [1, 0]
    np.testing.assert_allclose(result.expected_top1, [.5, 1 / 6])


def test_every_family_handles_high_dimension_and_missing_input():
    raw, meta = fixture();x = tm.features(raw)['full']
    _, train, test = next(si.animal_splits(meta))
    for family in tm.FAMILIES:
        spec = next(s for s in tm.candidate_grid() if s['family'] == family and s['feature'] == 'full')
        state = tm.fit_model(x[train], meta.iloc[train].sample_id, spec)
        score = tm.score_model(state, x[test])
        assert score.shape == (len(test), 3) and np.isfinite(score).all(), family
        # Modifying only held-out rows cannot change fitted preprocessing.
        x_copy = x.copy();x_copy[test] = 1e20
        fitted_again = tm.fit_model(x_copy[train], meta.iloc[train].sample_id, spec)
        np.testing.assert_allclose(tm.score_model(fitted_again, x[test]), score, atol=1e-10)


def test_candidate_grid_is_a_complete_matched_feature_comparison():
    grid = pd.DataFrame(tm.candidate_grid())
    assert len(grid) == 102 and len(tm.model_keys()) == 52
    for _, family in grid.groupby('family'):
        assert family.groupby('feature').size().nunique() == 1
        assert set(family.feature) == set(tm.FEATURES)


def test_small_complete_fold_reuses_selected_scores_consistently():
    raw, meta = fixture()
    meta['record_id'] = np.arange(len(meta))
    _, train, test = next(si.animal_splits(meta))
    original_families = tm.FAMILIES
    try:
        tm.FAMILIES = {key: original_families[key] for key in ('observed_lda', 'ridge')}
        with TemporaryDirectory() as directory:
            tm.run_fold(raw, meta, 0, train, test, directory)
            path = Path(directory)
            result = pd.read_parquet(path / 'predictions.parquet')
            assert result.groupby('model').size().eq(len(test)).all()
            assert set(result.model) == set(tm.model_keys())
            evidence = json.loads((path / 'fold.json').read_text())
            chosen = tm.candidate_grid()[evidence['selections']['all_methods']]
            scores = np.load(path / 'scores.npz')
            np.testing.assert_array_equal(scores['all_methods'], scores[chosen['family'] + '__' + chosen['feature']])
            assert len(pd.read_csv(path / 'split_audit.csv')) == 4
    finally:
        tm.FAMILIES = original_families


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        tests = [(n, f) for n, f in list(globals().items()) if n.startswith('test_') and callable(f)]
        for name, fn in tests:
            fn(); print('PASS', name, flush=True)
        print(f'{len(tests)} trial-method checks passed')
