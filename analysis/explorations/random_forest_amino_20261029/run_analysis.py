"""Run only the prespecified two-chemical forest/Ridge comparison.

Run from the repository Python environment. Existing source-separated neural
features are reused; no Notebook or raw dataset is rerun or changed.
"""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_curve, roc_curve
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PREV = OUT.parent / 'neural_chemical_followup_20261029'
AMINO = OUT.parent / 'amino_neural_drivers_20261029'
EVAL = OUT.parent / 'adf_prediction_performance_20261029'
SAVED = OUT.parent / 'chemical_neural_plssvd_unit_comparison_20261018'
sys.path.insert(0, str(ROOT / 'poster/src'))
sys.path.insert(0, str(EVAL))
from poster_analysis.amino_decoding import fit_known_genus, performance
from poster_analysis.nonlinear_amino import (
    forest_grid, fit_nested_forest, fit_genus_forest, predict_genus_forest,
    manual_tree_prediction, select_configuration)
from evaluate_predictions import binary_metrics, zero_roundoff

SEED = 20261029
N_TREES = 500
SENSITIVITY_SEEDS = [20261030, 20261031]
CHEMICALS = {'M': '1-Methylhistidine', 'C': 'Citrulline'}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(filename, value):
    (OUT / filename).write_text(json.dumps(plain(value), indent=2, ensure_ascii=False) + '\n')


def protect_inputs():
    protected = {}
    for folder in [PREV, AMINO, EVAL]:
        manifest = folder / 'delivery_manifest.json'
        for relative, expected in json.loads(manifest.read_text())['file_hashes'].items():
            path = folder / relative
            assert digest(path) == expected, path
            protected[str(path.relative_to(ROOT))] = expected
        protected[str(manifest.relative_to(ROOT))] = digest(manifest)
    additional = [
        ROOT / 'analysis/explorations/pls_cross_validation_20261027/source_assignments.csv',
        SAVED / 'source_membership.csv',
        ROOT / 'poster/notebooks/03_global_chemical_neural.ipynb',
        ROOT / 'poster/docs/captions.md', ROOT / 'poster/docs/figure_catalogue.md',
        ROOT / 'poster/src/poster_analysis/amino_decoding.py',
        ROOT / 'poster/src/poster_analysis/neural_chemical_followup.py',
        ROOT / 'poster/src/poster_analysis/nonlinear_amino.py',
        ROOT / 'tests/poster/test_nonlinear_amino.py', OUT / 'PROTOCOL.md', Path(__file__),
    ]
    for path in additional:
        protected[str(path.relative_to(ROOT))] = digest(path)
    write_json('input_hashes_before.json', protected)
    return protected


def make_summaries(predictions):
    overall, by_source, by_genus = performance(predictions)
    for frame in [overall, by_source, by_genus]:
        frame['chemical'] = frame.target.map(CHEMICALS)
        frame['algorithm'] = frame.model.str.split('__').str[0]
        frame['feature_set'] = frame.model.str.split('__').str[1]
    for name, frame in [('performance', overall), ('performance_by_source', by_source), ('performance_by_genus', by_genus)]:
        frame.to_csv(OUT / f'{name}.csv', index=False)

    paired = []
    for scope, frame, groups in [
        ('overall', overall, ['weighting']), ('source', by_source, ['source_group']),
        ('genus', by_genus, ['genus'])]:
        for key, part in frame.groupby(['target', 'feature_set', *groups]):
            target, features, value = key
            index = part.set_index('algorithm')
            ridge, forest = index.loc['ridge'], index.loc['forest']
            paired.append(dict(scope=scope, target=target, chemical=CHEMICALS[target], feature_set=features,
                               group=value, n=int(ridge.n), ridge_rmse=ridge.rmse, forest_rmse=forest.rmse,
                               ridge_gain=ridge.gain, forest_gain=forest.gain,
                               forest_mse_reduction_vs_ridge=1-forest.mse/ridge.mse,
                               forest_minus_ridge_mse=forest.mse-ridge.mse,
                               gain_difference=forest.gain-ridge.gain))
    pd.DataFrame(paired).to_csv(OUT / 'paired_comparisons.csv', index=False)

    metric_rows, curve_rows, subgroup_rows = [], [], []
    for (target, model), part in predictions.groupby(['target', 'model']):
        truth = zero_roundoff(part.observed-part.baseline) > 0
        score = zero_roundoff(part.predicted-part.baseline)
        m = binary_metrics(truth, score)
        meta = dict(target=target, chemical=CHEMICALS[target], model=model)
        metric_rows.append(dict(**meta, **m, mae=float(np.abs(part.observed-part.predicted).mean())))
        fpr, tpr, thresholds = roc_curve(truth, score, drop_intermediate=False)
        precision, recall, prthreshold = precision_recall_curve(truth, score, drop_intermediate=False)
        for kind, x, y, threshold in [('ROC', fpr, tpr, thresholds), ('PR', recall, precision, np.r_[prthreshold, np.nan])]:
            curve_rows.extend(dict(**meta, curve=kind, x=float(a), y=float(b), threshold_ge=float(c))
                              for a, b, c in zip(x, y, threshold))
        for field in ['source_group', 'genus']:
            for group, sub in part.groupby(field):
                s = zero_roundoff(sub.predicted-sub.baseline)
                y = zero_roundoff(sub.observed-sub.baseline) > 0
                subgroup_rows.append(dict(**meta, group_type=field, group=group, **binary_metrics(y, s)))
    pd.DataFrame(metric_rows).to_csv(OUT / 'classification_metrics.csv', index=False)
    pd.DataFrame(subgroup_rows).to_csv(OUT / 'classification_by_group.csv', index=False)
    pd.DataFrame(curve_rows).to_csv(OUT / 'curve_coordinates.csv', index=False)
    per_strain = predictions.copy()
    per_strain['squared_error'] = (per_strain.observed-per_strain.predicted) ** 2
    per_strain['baseline_squared_error'] = (per_strain.observed-per_strain.baseline) ** 2
    per_strain['observed_margin'] = zero_roundoff(per_strain.observed-per_strain.baseline)
    per_strain['score'] = zero_roundoff(per_strain.predicted-per_strain.baseline)
    per_strain['true_positive'] = per_strain.observed_margin > 0
    per_strain['predicted_positive'] = per_strain.score > 0
    per_strain.to_csv(OUT / 'predictions.csv', index=False)
    return overall


def main():
    protected = protect_inputs()
    source = pd.read_csv(ROOT / 'analysis/explorations/pls_cross_validation_20261027/source_assignments.csv', index_col=0)
    genus = source.genus
    chemistry = pd.read_csv(AMINO / 'chemical_values.csv', index_col=0).loc[source.index]
    family_meta = pd.read_csv(AMINO / 'chemical_family_metadata.csv', index_col=0)
    family = {key: 'relative::' + family_meta.index[family_meta.label.eq(name)].item() for key, name in CHEMICALS.items()}
    y = pd.DataFrame({key: chemistry[value] for key, value in family.items()}, index=source.index)
    assert len(y) == 106
    features = pd.read_csv(PREV / 'features_screened_amplitude.csv.gz').set_index(['feature_fit_id', 'strain'])
    training_ids = json.loads((PREV / 'feature_fit_training_ids.json').read_text())
    fit_by_train = {tuple(sorted(ids)): key for key, ids in training_ids.items()}
    cache = {train: features.loc[key] for train, key in fit_by_train.items()}
    splits = pd.read_csv(PREV / 'splits.csv')
    columns = {'adf': ['ADF'], 'all': features.columns.tolist()}
    assert len(columns['all']) == 13 and len(fit_by_train) == 15
    membership = pd.read_csv(SAVED / 'source_membership.csv')
    split_checks = []
    for row in splits.itertuples():
        train, test = json.loads(row.train_ids_json), json.loads(row.test_ids_json)
        assert not set(train) & set(test)
        assert not set(source.loc[train, 'source_group']) & set(source.loc[test, 'source_group'])
        train_m = membership.loc[membership.sample_id.isin(train)]
        test_m = membership.loc[membership.sample_id.isin(test)]
        assert not set(train_m.date) & set(test_m.date)
        assert not set(train_m.animal_id) & set(test_m.animal_id)
        key = fit_by_train[tuple(sorted(train))]
        assert set(training_ids[key]) == set(train)
        split_checks.append(dict(outer_fold=row.outer_fold, inner_fold=row.inner_fold,
                                 n_train=len(train), n_test=len(test), feature_fit_id=key,
                                 shared_sources=0, shared_dates=0, shared_animals=0))
    pd.DataFrame(split_checks).to_csv(OUT / 'split_verification.csv', index=False)
    refs, old_indices, old_audits = {}, {}, {}
    for target, subdir in [('M', 'methylhistidine_details'), ('C', 'candidate_details')]:
        folder = AMINO / subdir
        old = pd.read_csv(folder / 'predictions.csv')
        refs[target] = old.loc[old.target.eq(family[target])]
        old_indices[target] = {r['state_id']: r for r in json.loads((folder / 'parameter_index.json').read_text())}
        old_audits[target] = json.loads((folder / 'inner_audit.json').read_text())
    config = dict(seed=SEED, sensitivity_seeds=SENSITIVITY_SEEDS, n_estimators=N_TREES,
                  grids={key: forest_grid(len(value)) for key, value in columns.items()},
                  feature_sets=columns, targets=family, sklearn=sklearn.__version__,
                  numpy=np.__version__, pandas=pd.__version__, joblib=joblib.__version__,
                  protocol_sha256=digest(OUT / 'PROTOCOL.md'),
                  primary_metric='pooled held-out squared error', same_source_splits=True)
    write_json('parameters.json', config)
    (OUT / 'models').mkdir(exist_ok=True)
    rows, state_rows, tune_rows, inner_frames, audit_rows, seeds, ridge_tunes = [], [], [], [], [], [], []
    ridge_errors, tree_errors, reconstructed_inner_errors = [], [], []
    ridge_parameters, ridge_index = {}, []
    for fold in sorted(source.source_group.unique()):
        train = source.index[source.source_group.ne(fold)].tolist()
        test = source.index[source.source_group.eq(fold) & genus.isin(genus.loc[train])].tolist()
        fit_id = fit_by_train[tuple(sorted(train))]
        x = cache[tuple(sorted(train))]
        inner = [dict(fold=r.inner_fold, train=json.loads(r.train_ids_json), test=json.loads(r.test_ids_json))
                 for r in splits.loc[splits.outer_fold.eq(fold) & splits.inner_fold.ne('outer')].itertuples()]
        outer_saved = splits.loc[splits.outer_fold.eq(fold) & splits.inner_fold.eq('outer')].iloc[0]
        assert train == json.loads(outer_saved.train_ids_json)
        assert test == [s for s in json.loads(outer_saved.test_ids_json) if genus[s] in set(genus.loc[train])]
        for feature_set, selected in columns.items():
            ridge = fit_known_genus(y.loc[train], genus, x, test, inner, cache, selected)
            rid = f'R_{fold}_{feature_set}'
            for name in ['coefficient', 'intercept', 'center_x', 'feature_scale', 'chosen_lambda']:
                ridge_parameters[rid + '__' + name] = ridge[name]
            ridge_index.append(dict(state_id=rid, train_ids=train, test_ids=test, columns=selected,
                                    target_order=list(y.columns), feature_fit_id=fit_id))
            for j, target in enumerate(y.columns):
                original = 'only::ADF' if feature_set == 'adf' else 'full'
                ref = refs[target].loc[refs[target].model.eq(original) & refs[target].source_group.eq(fold)].set_index('strain').loc[test]
                old_id = ref.state_id.unique().item()
                index = old_indices[target][old_id]
                assert index['train_ids'] == train and index['test_ids'] == test and index['columns'] == selected
                error = float(np.max(np.abs(ridge['prediction'][:, j]-ref.predicted.to_numpy())))
                ridge_errors.append(error)
                np.testing.assert_allclose(ridge['prediction'][:, j], ref.predicted, atol=1e-12, rtol=0)
                np.testing.assert_allclose(ridge['baseline'][:, j], ref.baseline, atol=1e-12, rtol=0)
                assert ridge['chosen_lambda'][j] == ref.lambda_.iloc[0]
                previous_audits = {a['inner_fold']: a for a in old_audits[target] if a['state_id'] == old_id}
                for audit in ridge['inner_audit']:
                    old_audit = previous_audits[audit['inner_fold']]
                    assert audit['template_train_ids'] == old_audit['template_train_ids']
                    assert audit['validation_ids'] == old_audit['validation_ids']
                for k, loss in enumerate(ridge['inner_losses'][:, j]):
                    ridge_tunes.append(dict(state_id=rid, source_group=fold, feature_set=feature_set,
                                            target=target, grid_index=k, inner_sse=loss, selected=k==ridge['inner_selected'][j]))
                for i, strain in enumerate(test):
                    rows.append(dict(state_id=rid, model='ridge__'+feature_set, target=target,
                                     chemical=CHEMICALS[target], strain=strain, genus=genus[strain], source_group=fold,
                                     observed=y.loc[strain, target], predicted=ridge['prediction'][i, j],
                                     baseline=ridge['baseline'][i, j], seed=np.nan))

                fitted = fit_nested_forest(y.loc[train, target], genus, x, test, inner, cache, selected,
                                           n_estimators=N_TREES, seed=SEED)
                sid = f'F_{fold}_{feature_set}_{target}'
                state = fitted['state']
                joblib.dump(state, OUT / 'models' / f'{sid}.joblib', compress=3)
                independent = manual_tree_prediction(state, x.loc[test, selected], genus)
                tree_errors.append(float(np.max(np.abs(independent-fitted['prediction']))))
                np.testing.assert_allclose(independent, fitted['prediction'], atol=1e-12, rtol=0)
                np.testing.assert_allclose(fitted['baseline'], ref.baseline, atol=1e-12, rtol=0)
                state_rows.append(dict(state_id=sid, source_group=fold, feature_set=feature_set,
                                       target=target, feature_fit_id=fit_id, selected_config=fitted['chosen_config']['config_id'],
                                       **{k: v for k, v in fitted['chosen_config'].items() if k != 'config_id'},
                                       n_train=len(train), n_test=len(test), n_inner_validation=fitted['n_inner_validation']))
                validation = fitted['inner_predictions'].assign(state_id=sid, target=target, feature_set=feature_set, outer_fold=fold)
                inner_frames.append(validation)
                reconstructed = []
                for k, candidate in enumerate(fitted['configs']):
                    subset = validation.loc[validation.config_id.eq(candidate['config_id'])]
                    loss = float(np.sum((subset.observed-subset.predicted)**2))
                    reconstructed.append(loss)
                    reconstructed_inner_errors.append(abs(loss-fitted['inner_losses'][k]))
                    tune_rows.append(dict(state_id=sid, source_group=fold, target=target, feature_set=feature_set,
                                          **candidate, inner_sse=loss, selected=k==fitted['chosen_index']))
                assert select_configuration(reconstructed) == fitted['chosen_index']
                for audit in fitted['inner_audit']:
                    old = previous_audits[audit['inner_fold']]
                    assert audit['train_ids'] == old['template_train_ids']
                    assert audit['validation_ids'] == old['validation_ids']
                    audit_rows.append(dict(state_id=sid, outer_fold=fold,
                                            feature_fit_id=fit_by_train[tuple(sorted(audit['train_ids']))], **audit))
                for i, strain in enumerate(test):
                    rows.append(dict(state_id=sid, model='forest__'+feature_set, target=target,
                                     chemical=CHEMICALS[target], strain=strain, genus=genus[strain], source_group=fold,
                                     observed=y.loc[strain, target], predicted=fitted['prediction'][i],
                                     baseline=fitted['baseline'][i], seed=SEED))
                for seed in SENSITIVITY_SEEDS:
                    changed = fit_genus_forest(x.loc[train, selected], y.loc[train, target], genus,
                                                fitted['chosen_config'], n_estimators=N_TREES, seed=seed)
                    pred = predict_genus_forest(changed, x.loc[test, selected], genus)
                    seeds.extend(dict(state_id=sid, model='forest__'+feature_set, target=target, seed=seed,
                                       strain=s, genus=genus[s], source_group=fold, observed=y.loc[s, target],
                                       predicted=pred['prediction'][i], baseline=pred['baseline'][i]) for i, s in enumerate(test))
                print(f'{fold} / {feature_set} / {CHEMICALS[target]}: selected {fitted["chosen_config"]}; held-out predictions saved.', flush=True)
                # Preserve completed predictions and tuning if the run is interrupted.
                pd.DataFrame(rows).to_csv(OUT / 'predictions_in_progress.csv', index=False)
                pd.DataFrame(state_rows).to_csv(OUT / 'selected_parameters.csv', index=False)
                pd.DataFrame(tune_rows).to_csv(OUT / 'forest_tuning.csv', index=False)
                pd.concat(inner_frames, ignore_index=True).to_csv(OUT / 'inner_predictions.csv.gz', index=False)

    predictions = pd.DataFrame(rows)
    expected = set(refs['M'].strain)
    for _, part in predictions.groupby(['model', 'target']):
        assert part.strain.is_unique and set(part.strain) == expected and len(part) == 52
    overall = make_summaries(predictions)
    pd.DataFrame(ridge_tunes).to_csv(OUT / 'ridge_tuning.csv', index=False)
    write_json('inner_audit.json', audit_rows)
    write_json('ridge_parameter_index.json', ridge_index)
    np.savez_compressed(OUT / 'ridge_parameters.npz', **ridge_parameters)
    sensitivity = pd.concat([predictions.loc[predictions.model.str.startswith('forest')], pd.DataFrame(seeds)], ignore_index=True)
    sensitivity.to_csv(OUT / 'seed_sensitivity_predictions.csv', index=False)
    seed_metrics = performance(sensitivity, keys=('model', 'target', 'seed'))[0]
    seed_metrics.to_csv(OUT / 'seed_sensitivity_metrics.csv', index=False)
    for path, expected_hash in protected.items():
        assert digest(ROOT / path) == expected_hash, path
    write_json('verification.json', dict(
        completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        n_forest_states=len(state_rows), n_ridge_target_states=len(ridge_errors),
        n_split_checks=len(split_checks), n_inner_target_checks=len(audit_rows),
        n_unique_cached_training_sets=len(training_ids), n_protected_files=len(protected),
        max_ridge_reproduction_error=max(ridge_errors), max_manual_forest_prediction_error=max(tree_errors),
        max_inner_sse_reconstruction_error=max(reconstructed_inner_errors),
        all_parameters_chosen_from_inner_predictions=True,
        identical_outer_and_inner_evaluation_ids=True, exact_training_feature_ids_verified=True,
        no_shared_source_date_or_animal=True, protected_files_unchanged=True,
        n_synthetic_tests=6, selected_baseline_states=sum(r['baseline_only'] for r in state_rows),
    ))
    snapshot = OUT / 'code_at_run'
    snapshot.mkdir(exist_ok=True)
    for path in [Path(__file__), ROOT / 'poster/src/poster_analysis/nonlinear_amino.py',
                 ROOT / 'tests/poster/test_nonlinear_amino.py']:
        (snapshot / path.name).write_bytes(path.read_bytes())
    print(overall.loc[overall.weighting.eq('strain_equal'),
                      ['target', 'model', 'rmse', 'baseline_rmse', 'gain']].to_string(index=False), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
