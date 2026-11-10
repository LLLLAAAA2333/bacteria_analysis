"""Recompute the saved comparison without fitting or selecting from test data."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def independent_weights(frame):
    """Explicit nested means, independently of the model module's formula."""
    weights = pd.Series(0., index=frame.index)
    source_groups = list(frame.groupby('sample_id'))
    for _, source in source_groups:
        dates = list(source.groupby('date'))
        for _, day in dates:
            animals = list(day.groupby('animal_id'))
            for _, animal in animals:
                weights.loc[animal.index] = 1 / len(source_groups) / len(dates) / len(animals) / len(animal)
    np.testing.assert_allclose(weights.sum(), 1.)
    return weights.to_numpy()


def independent_ranks(scores, classes, truth):
    answers, top5, ties, fractions = [], [], [], []
    for row, actual in zip(scores, truth):
        remaining = list(range(len(classes)))
        order = []
        while len(order) < 5:
            maximum = max(row[i] for i in remaining)
            group = [i for i in remaining if abs(row[i] - maximum) <= 1e-10]
            group.sort(key=lambda i: classes[i])
            order.extend(group)
            remaining = [i for i in remaining if i not in group]
        winners = np.flatnonzero(np.abs(row - row.max()) <= 1e-10)
        answers.append(classes[order[0]])
        top5.append(actual in classes[order[:5]])
        ties.append(len(winners))
        fractions.append(float(actual in classes[winners]) / len(winners))
    return np.asarray(answers), np.asarray(top5), np.asarray(ties), np.asarray(fractions)


def verify():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    assert manifest['status'] == 'completed'
    meta = pd.read_csv(OUT / 'trial_metadata.csv', dtype={'date': str})
    meta = meta.set_index('record_id', drop=False)
    predictions = pd.read_parquet(OUT / 'predictions.parquet')
    grid = json.loads((OUT / 'candidate_grid.json').read_text())
    families = list(dict.fromkeys(s['family'] for s in grid))
    models = families + ['all_methods', 'fixed_previous_recipe']
    classes = np.sort(meta.sample_id.unique())
    assert len(meta) == 2696 and len(classes) == 106 and meta.animal_id.nunique() == 49
    assert len(grid) == 34 and len(families) == 16
    assert sorted(predictions.model.unique()) == sorted(models)
    assert not predictions.duplicated(['record_id', 'model']).any()
    assert len(predictions) == len(meta) * len(models)
    assert predictions.n_candidates.eq(106).all()
    for _, group in predictions.groupby('model'):
        assert set(group.record_id) == set(meta.index)
        np.testing.assert_array_equal(group.correct, group.predicted.eq(group.sample_id).astype(int))
        aligned = meta.loc[group.record_id]
        for column in ['sample_id', 'date', 'animal_id', 'animal_record_id', 'segment_index', 'n_neurons']:
            np.testing.assert_array_equal(group[column].to_numpy(), aligned[column].to_numpy())

    audit_count, inner_rows, all_test = 0, 0, []
    warnings_expected = 0
    for fold in range(49):
        directory = OUT / 'folds' / f'{fold:02d}'
        audits = pd.read_csv(directory / 'split_audit.csv')
        evidence = json.loads((directory / 'fold.json').read_text())
        saved_inner = json.loads((directory / 'inner_metrics.json').read_text())
        assert len(audits) == 4
        outer_train = outer_test = None
        validations = []
        for record in audits.itertuples():
            train, test = json.loads(record.train_records), json.loads(record.test_records)
            tr, te = meta.loc[train], meta.loc[test]
            assert len(train) == len(set(train)) and len(test) == len(set(test))
            assert not set(train) & set(test)
            assert not set(tr.animal_id) & set(te.animal_id)
            assert set(tr.sample_id) == set(classes)
            assert set(te.sample_id) <= set(tr.sample_id)
            assert json.loads(record.train_animals) == sorted(tr.animal_id.unique())
            assert json.loads(record.test_animals) == sorted(te.animal_id.unique())
            for animal in te.animal_id.unique():
                assert set(meta.index[meta.animal_id.eq(animal)]) <= set(test)
            if record.level == 'outer':
                assert te.animal_id.nunique() == 1
                assert te.animal_id.iloc[0] == evidence['held_out']
                assert set(train) | set(test) == set(meta.index)
                outer_train, outer_test = train, test
            else:
                assert set(train) | set(test) == set(outer_train)
                assert not (set(train) | set(test)) & set(outer_test)
                validations.extend(test)
            audit_count += 1
        assert sorted(validations) == sorted(outer_train)
        all_test.extend(outer_test)
        inner = np.load(directory / 'inner_predictions.npz')
        np.testing.assert_array_equal(inner['records'], outer_train)
        correct = inner['correct']
        assert correct.shape == (len(outer_train), len(grid))
        assert set(np.unique(correct)) <= {0, 1}
        accuracy = independent_weights(meta.loc[outer_train]) @ correct
        np.testing.assert_allclose(accuracy, [r['inner_accuracy'] for r in saved_inner], atol=6e-11, rtol=0)
        for name in families + ['all_methods']:
            eligible = [i for i, spec in enumerate(grid) if name == 'all_methods' or spec['family'] == name]
            best = max(accuracy[eligible])
            expected = next(i for i in eligible if accuracy[i] >= best - 1e-12)
            assert evidence['selections'][name] == expected
        fixed = next(i for i, spec in enumerate(grid) if spec['family'] == 'observed_lda'
                     and spec['params']['shrinkage'] == 'auto')
        assert evidence['selections']['fixed_previous_recipe'] == fixed
        score_file = np.load(directory / 'scores.npz')
        np.testing.assert_array_equal(score_file['records'], outer_test)
        np.testing.assert_array_equal(score_file['classes'], classes)
        for name in models:
            scores = score_file[name]
            assert scores.shape == (len(outer_test), 106) and np.isfinite(scores).all()
            group = predictions[predictions.fold.eq(fold) & predictions.model.eq(name)]
            group = group.set_index('record_id').loc[outer_test]
            answers, top5, ties, expected = independent_ranks(scores, classes, group.sample_id.to_numpy())
            np.testing.assert_array_equal(answers, group.predicted)
            np.testing.assert_array_equal(top5, group.top5.astype(bool))
            np.testing.assert_array_equal(ties, group.n_top_ties)
            np.testing.assert_allclose(expected, group.expected_top1, atol=1e-14)
            assert group.candidate.eq(grid[evidence['selections'][name]]['candidate']).all()
        chosen_family = grid[evidence['selections']['all_methods']]['family']
        np.testing.assert_array_equal(score_file['all_methods'], score_file[chosen_family])
        warnings_expected += sum(len(row['warnings']) for row in evidence['fits'])
        inner_rows += len(outer_train)

    assert sorted(all_test) == list(meta.index)
    assert audit_count == 196
    metrics = pd.read_csv(OUT / 'metrics.csv').set_index('model')
    sources = pd.read_csv(OUT / 'source_metrics.csv').set_index(['model', 'sample_id'])
    for name, group in predictions.groupby('model'):
        weights = independent_weights(group)
        for field in ['correct', 'top5', 'expected_top1']:
            np.testing.assert_allclose(weights @ group[field], metrics.loc[name, field], atol=1e-12)
        assert int(group.correct.sum()) == int(metrics.loc[name, 'n_correct'])
        assert int(group.n_top_ties.gt(1).sum()) == int(metrics.loc[name, 'tied_predictions'])
        for source, rows in group.groupby('sample_id'):
            expected = rows.groupby(['date', 'animal_id'])[['correct', 'top5', 'expected_top1']].mean().groupby('date').mean().mean()
            np.testing.assert_allclose(sources.loc[(name, source), expected.index], expected, atol=1e-12)

    assert len(pd.read_csv(OUT / 'warnings.csv')) == warnings_expected
    assert all(digest(item['path']) == item['sha256'] for item in manifest['input_files'].values())
    assert all(digest(ROOT / path) == value for path, value in manifest['code_and_protocol'].items())
    report = dict(status='PASS', trials=len(meta), animals=49, sources=106, families=16,
                  candidates=34, outer_folds=49, audited_splits=audit_count,
                  inner_validation_rows=inner_rows, predictions=len(predictions),
                  score_arrays_verified=49 * len(models), warnings_retained=warnings_expected,
                  checks=['all trials tested once per method', 'all animal groups disjoint',
                          'all 106 classes retained in every training split',
                          'inner selections rederived from saved correctness',
                          'all saved scores independently ranked including ties and Top-5',
                          'animal/date/source-balanced metrics independently recomputed',
                          'all source results rederived', 'input and model code hashes unchanged'])
    (OUT / 'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    verify()
