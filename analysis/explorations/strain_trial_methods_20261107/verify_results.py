"""Recompute the saved comparison without fitting or selecting from test data."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT / 'poster/src'))
from poster_analysis import strain_identification as original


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


def verify(allow_partial=False):
    manifest = json.loads((OUT / 'manifest.json').read_text())
    assert manifest['status'] == 'completed' or (allow_partial and manifest['status'] == 'paused_after_current_batch')
    folds = sorted(int(p.parent.name) for p in (OUT / 'folds').glob('*/fold.json'))
    if not allow_partial: assert folds == list(range(49))
    meta = pd.read_csv(OUT / 'trial_metadata.csv', dtype={'date': str})
    meta = meta.set_index('record_id', drop=False)
    predictions = (pd.concat([pd.read_parquet(OUT / 'folds' / f'{f:02d}' / 'predictions.parquet') for f in folds],ignore_index=True)
                   if allow_partial else pd.read_parquet(OUT / 'predictions.parquet'))
    tested_animals = [sorted(meta.animal_id.unique())[f] for f in folds]
    expected_records = set(meta.index[meta.animal_id.isin(tested_animals)])
    grid = json.loads((OUT / 'candidate_grid.json').read_text())
    families = list(dict.fromkeys(s['family'] for s in grid))
    features = ['amplitude', 'bins5', 'full']
    models = [f'{family}__{feature}' for family in families for feature in features]
    models += [f'select_{feature}' for feature in features] + ['all_methods']
    classes = np.sort(meta.sample_id.unique())
    assert len(meta) == 2696 and len(classes) == 106 and meta.animal_id.nunique() == 49
    assert len(grid) == 102 and len(families) == 16 and len(models) == 52
    for family in families:
        settings = [[s['params'] for s in grid if s['family'] == family and s['feature'] == feature]
                    for feature in features]
        assert settings[0] == settings[1] == settings[2]
    assert sorted(predictions.model.unique()) == sorted(models)
    assert not predictions.duplicated(['record_id', 'model']).any()
    assert len(predictions) == len(expected_records) * len(models)
    assert predictions.n_candidates.eq(106).all()
    for _, group in predictions.groupby('model'):
        assert set(group.record_id) == expected_records
        np.testing.assert_array_equal(group.correct, group.predicted.eq(group.sample_id).astype(int))
        aligned = meta.loc[group.record_id]
        for column in ['sample_id', 'date', 'animal_id', 'animal_record_id', 'segment_index', 'n_neurons']:
            np.testing.assert_array_equal(group[column].to_numpy(), aligned[column].to_numpy())

    audit_count, inner_rows, all_test = 0, 0, []
    warnings_expected = 0
    animal_curves, animal_meta, _ = original.load_inputs(ROOT)
    unidentified_templates = []
    for fold in folds:
        directory = OUT / 'folds' / f'{fold:02d}'
        audits = pd.read_csv(directory / 'split_audit.csv')
        evidence = json.loads((directory / 'fold.json').read_text())
        saved_inner = json.loads((directory / 'inner_metrics.json').read_text())
        assert len(audits) == 4
        template_file = np.load(directory / 'templates.npz')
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
            animal_fit = np.flatnonzero(animal_meta.animal_id.isin(tr.animal_id))
            reference_templates, template_details = original.fit_templates(animal_curves, animal_meta, animal_fit)
            template_key = 'outer' if record.level == 'outer' else f'inner_{record.inner_fold}'
            np.testing.assert_allclose(template_file[template_key], reference_templates, atol=1e-10, rtol=1e-10, equal_nan=True)
            identified = np.asarray(template_details['identified'], bool)
            np.testing.assert_allclose((reference_templates[identified] ** 2).mean(axis=1), 1., atol=1e-12)
            unidentified_templates.append(int((~identified).sum()))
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
        for name in models:
            if name == 'all_methods':
                eligible = list(range(len(grid)))
            elif name.startswith('select_'):
                eligible = [i for i, spec in enumerate(grid) if spec['feature'] == name.removeprefix('select_')]
            else:
                family, feature = name.split('__')
                eligible = [i for i, spec in enumerate(grid) if spec['family'] == family and spec['feature'] == feature]
            best = max(accuracy[eligible])
            expected = next(i for i in eligible if accuracy[i] >= best - 1e-12)
            assert evidence['selections'][name] == expected
        # Our own checkpoint stores the source-label vector as an object array.
        # Scores are numeric; pickle is used only for these locally written IDs.
        score_file = np.load(directory / 'scores.npz', allow_pickle=True)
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
        chosen = grid[evidence['selections']['all_methods']]
        chosen_pair = chosen['family'] + '__' + chosen['feature']
        np.testing.assert_array_equal(score_file['all_methods'], score_file[chosen_pair])
        for feature in features:
            selected = grid[evidence['selections'][f'select_{feature}']]
            np.testing.assert_array_equal(score_file[f'select_{feature}'], score_file[selected['family'] + '__' + feature])
        warnings_expected += sum(len(row['warnings']) for row in evidence['fits'])
        inner_rows += len(outer_train)

    assert sorted(all_test) == sorted(expected_records)
    assert audit_count == 4 * len(folds)
    if not allow_partial:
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
    assert all(digest(ROOT/item['relative_path'] if 'relative_path' in item else item['path']) == item['sha256']
               for item in manifest['input_files'].values())
    assert all(digest(ROOT / path) == value for path, value in manifest['code_and_protocol'].items())
    report = dict(status='PASS', scope='completed checkpoints only' if allow_partial else 'full comparison',
                  trials=len(meta), animals=49, sources=106, tested_trials=len(expected_records),tested_animals=len(folds),
                  tested_sources=predictions.sample_id.nunique(),completed_folds=folds,families=16,
                  candidates=102, inputs=features, outer_folds=len(folds), audited_splits=audit_count,
                  template_fits_verified=4 * len(folds), max_unidentified_templates=max(unidentified_templates),
                  inner_validation_rows=inner_rows, predictions=len(predictions),
                  score_arrays_verified=len(folds) * len(models), warnings_retained=warnings_expected,
                  checks=['all trials tested once per method', 'all animal groups disjoint',
                          'all 106 classes retained in every training split',
                          'identical inner/outer memberships and grids across all three inputs',
                          'training templates independently refit from frozen animal averages',
                          'inner selections rederived from saved correctness',
                          'all saved scores independently ranked including ties and Top-5',
                          'input and model code hashes unchanged'])
    if not allow_partial:report['checks'] += ['animal/date/source-balanced metrics independently recomputed','all source results rederived']
    filename='checkpoint_verification.json' if allow_partial else 'verification.json'
    (OUT / filename).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    import argparse
    from threadpoolctl import threadpool_limits
    parser=argparse.ArgumentParser()
    parser.add_argument('--completed-checkpoints',action='store_true',help='Verify a deliberately paused partial run without reporting overall accuracy')
    args=parser.parse_args()
    with threadpool_limits(limits=1): verify(args.completed_checkpoints)
