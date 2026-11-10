"""Scientific invariants for the new-animal source-identification analysis."""
import numpy as np
import pandas as pd

from poster_analysis import strain_identification as si


def fixture_data():
    rng = np.random.default_rng(4)
    rows, curves = [], []
    shape = np.sin(np.linspace(0, np.pi, 40))
    for date in ('d1', 'd2'):
        for animal in range(4):
            for strain in range(3):
                rows.append(dict(sample_id=f's{strain}', date=date, worm_key=str(animal),
                    animal_id=f'{date}|{animal}', genus='g', record_id=len(rows)))
                amp = (strain + 1) * np.linspace(.2, 1., 13)
                curves.append(amp[:, None] * shape + rng.normal(0, .005, (13, 40)))
    return np.stack(curves), pd.DataFrame(rows)


def test_global_animal_exclusion_and_coverage():
    _, meta = fixture_data()
    for _, train, test in si.animal_splits(meta):
        audit = si.split_audit(meta, train, test)
        assert audit['n_shared_animals'] == 0
        assert audit['n_train_classes'] == 3
        assert len(test) == 3
    with np.testing.assert_raises_regex(AssertionError, 'animal crosses'):
        si.split_audit(meta, np.arange(1, len(meta)), np.array([0]))


def test_templates_ignore_test_signals_and_labels():
    raw, meta = fixture_data()
    _, train, test = next(si.animal_splits(meta))
    expected, _ = si.fit_templates(raw, meta, train)
    altered = raw.copy()
    altered[test] = 1e6
    labels = meta.copy()
    labels.loc[test, 'sample_id'] = 'never_in_training'
    actual, _ = si.fit_templates(altered, labels, train)
    np.testing.assert_allclose(actual, expected, equal_nan=True)
    # Training-only scale is also unaffected by any held-out values.
    xf = si.make_features(raw, expected)['amplitude']
    a = si.fit_classifier(xf[train], meta.iloc[train].sample_id, 'centroid')
    xf[test] = -1e9
    b = si.fit_classifier(xf[train], meta.iloc[train].sample_id, 'centroid')
    np.testing.assert_array_equal(a['mean'], b['mean'])
    np.testing.assert_array_equal(a['scale'], b['scale'])


def test_test_averaging_respects_source_date_and_animals():
    raw, meta = fixture_data()
    _, train, test = next(si.budget_splits(meta, repeats=1))
    assert len(set(meta.iloc[train].animal_id)) == 4
    averages, groups = si.aggregate_test_animals(raw, meta, test)
    for values, row in zip(averages, groups.itertuples()):
        indices = np.array([int(i) for i in row.record_ids.split(',')])
        selected = meta.iloc[indices]
        assert selected.animal_id.nunique() == row.m
        assert selected.sample_id.nunique() == selected.date.nunique() == 1
        assert set(indices) <= set(test)
        np.testing.assert_allclose(values, raw[indices].mean(axis=0))


def test_ties_are_fractional_and_confusion_is_normalized():
    scores = np.array([[1., 1., 0.], [0., 0., 0.]])
    ranks = si.rank_scores(scores, ['a', 'b', 'c'], ['a', 'c'])
    np.testing.assert_allclose(ranks.correct, [.5, 1/3])
    np.testing.assert_allclose(ranks.reciprocal_rank, [.75, (1+1/2+1/3)/3])
    pred = ranks.assign(sample_id=['a', 'c'], date=['d', 'd'])
    cm = si.confusion_matrix(pred, ['a', 'b', 'c'])
    np.testing.assert_allclose(cm.loc['a'], [.5, .5, 0.])
    np.testing.assert_allclose(cm.loc['c'], [1/3, 1/3, 1/3])


def test_masked_distance_uses_same_test_coordinates_for_all_classes():
    state = dict(method='centroid', mean=np.array([0., 0.]), scale=np.array([1., 1.]),
                 centroids=np.array([[1., 100.], [2., 0.]]))
    result = si.classifier_scores(state, np.array([[1., np.nan]]))
    np.testing.assert_allclose(result, [[0., -1.]])


def test_dates_equal_within_source_and_sources_equal():
    p = pd.DataFrame(dict(scheme=['s']*4, model=['m']*4, sample_id=['a','a','a','b'],
        date=['x','x','y','x'], correct=[1.,1.,0.,0.], top5=[1.]*4,
        reciprocal_rank=[1.,1.,.5,.25], n_candidates=[2]*4))
    result = si.summarize_predictions(p).iloc[0]
    assert result.correct == .25  # source a: (1+0)/2; source b: 0
    assert result.micro_accuracy == .5


if __name__ == '__main__':
    tests = [(name, function) for name, function in list(globals().items())
             if name.startswith('test_') and callable(function)]
    for name, function in tests:
        function()
        print('PASS', name)
    print(f'{len(tests)} scientific-invariant checks passed')
