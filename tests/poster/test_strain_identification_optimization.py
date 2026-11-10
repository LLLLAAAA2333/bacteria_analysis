"""Checks of leakage barriers and missing-coordinate Gaussian scoring."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from poster_analysis import strain_identification as si
from poster_analysis import strain_identification_optimization as opt


def fixture():
    rng = np.random.default_rng(32)
    meta = pd.DataFrame([dict(sample_id=f's{s}', date=f'd{d}', animal_id=f'd{d}|{a}')
                         for d in range(2) for a in range(4) for s in range(3)])
    raw = rng.normal(size=(len(meta), 13, 40))
    return raw, meta


def test_inner_animals_partition_only_outer_training():
    _, meta = fixture()
    _, train, test = next(si.animal_splits(meta))
    validation = []
    for _, fit, valid in opt.inner_splits(meta, train):
        assert not set(fit) & set(test) and not set(valid) & set(test)
        assert set(fit) | set(valid) == set(train)
        assert not set(meta.iloc[fit].animal_id) & set(meta.iloc[valid].animal_id)
        validation.extend(valid)
    assert sorted(validation) == sorted(train)


def test_basis_ignores_test_and_matches_weighted_covariance():
    raw, meta = fixture()
    _, train, test = next(si.animal_splits(meta))
    bases, values = opt.fit_time_bases(raw, meta, train)
    changed, changed_meta = raw.copy(), meta.copy()
    changed[test] = 1e10
    changed_meta.loc[test, 'sample_id'] = 'new_test_name'
    actual, _ = opt.fit_time_bases(changed, changed_meta, train)
    np.testing.assert_array_equal(actual, bases)
    means = np.stack([raw[g.index].mean(axis=0) for _, g in meta.iloc[train].groupby(['sample_id', 'date'])])
    covariance = means[:, 0].T @ means[:, 0] / len(means)
    eig, vectors = np.linalg.eigh(covariance)
    np.testing.assert_allclose(values[0], eig[-5:][::-1], atol=1e-13)
    np.testing.assert_allclose(bases[0].T @ bases[0], vectors[:, -5:] @ vectors[:, -5:].T, atol=1e-12)


def test_features_preserve_missing_and_five_second_baseline():
    raw, meta = fixture()
    raw[0, 3] = np.nan
    bases, _ = opt.fit_time_bases(raw, meta, np.arange(len(meta)))
    features = opt.feature_bundle(raw, bases)
    np.testing.assert_allclose(features['bins5'], si.make_features(raw, np.ones((13, 40)))['timebins'], equal_nan=True)
    for feature, width in [('bins5', 8), ('basis2', 2), ('basis3', 3), ('basis5', 5)]:
        assert np.isnan(features[feature][0, 3 * width:4 * width]).all()


def test_observed_gaussian_scores_use_only_measured_coordinates():
    state = dict(spec={'method': 'observed'}, classes=np.array(['a', 'b']), mean=np.zeros(3),
                 scale=np.ones(3), centroids=np.array([[1., 100., -1.], [2., -200., 1.]]),
                 covariance=np.array([[2., .3, .2], [.3, 3., -.1], [.2, -.1, 1.]]))
    x = np.array([[1., np.nan, .5], [np.nan, np.nan, np.nan]])
    scores = opt.score_model(state, x)
    covariance = state['covariance'][np.ix_([0, 2], [0, 2])]
    distances = []
    for center in state['centroids'][:, [0, 2]]:
        delta = x[0, [0, 2]] - center
        distances.append(-.5 * delta @ np.linalg.inv(covariance) @ delta)
    np.testing.assert_allclose(scores[0] - scores[0, 0], np.array(distances) - distances[0], atol=1e-12)
    np.testing.assert_array_equal(scores[1], [0., 0.])
    state['centroids'][:, 1] *= 1000
    np.testing.assert_allclose(opt.score_model(state, x), scores)


def test_nested_selection_ignores_outer_signals_and_labels():
    raw, meta = fixture()
    _, train, test = next(si.animal_splits(meta))
    selected, accuracy, correct, _, warnings = opt.tune_training(raw, meta, train)
    assert not warnings
    raw[test] = 1e8
    meta.loc[test, 'sample_id'] = 'outside'
    again, a, c, _, _ = opt.tune_training(raw, meta, train)
    assert again == selected
    np.testing.assert_array_equal(a, accuracy)
    np.testing.assert_array_equal(c, correct)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        tests = [(name, fn) for name, fn in list(globals().items()) if name.startswith('test_') and callable(fn)]
        for name, fn in tests:
            fn()
            print('PASS', name, flush=True)
        print(f'{len(tests)} optimization checks passed')
