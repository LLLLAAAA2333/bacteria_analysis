"""Independent read-only audit of the saved all-family amplitude experiment.

Uses source tables, elementary matrix algebra and saved fold lists, without
importing the new fitting module. No models are selected or changed here.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path('/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis')
OUT = ROOT / 'analysis/explorations/chemical_amplitude_ridge_20261017'
tables = ROOT / 'reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables'
x = pd.read_csv(tables / 'fresh_chemical_log2.csv', index_col='strain').sort_index()
metadata = pd.read_csv(tables / 'fresh_feature_metadata.csv', index_col='metabolite').loc[x.columns]
context = pd.read_csv(tables / 'sample_context.csv', index_col='strain').loc[x.index]
a = pd.read_csv(ROOT / 'poster/data/prepared/responses_unbinned/tables/strain_coefficients.csv', index_col='strain')
source = pd.read_parquet(ROOT / 'reports/population/exploration_20260929/tables/animal_curves.parquet',
                         columns=['sample_id', 'date', 'worm_key']).reset_index()
source = source[['sample_id', 'date', 'worm_key']].drop_duplicates().astype(str)
source = source.loc[source.sample_id.isin(x.index)]
source['animal_id'] = source.date + '::' + source.worm_key
saved_source = pd.read_csv(OUT / 'source_membership.csv', dtype=str)
assert set(map(tuple, source.to_numpy())) == set(map(tuple, saved_source.to_numpy()))
animals = source.groupby('sample_id').animal_id.agg(set).to_dict()
dates = source.groupby('sample_id').date.agg(set).to_dict()
folds = pd.read_csv(OUT / 'folds.csv')
inner = pd.read_csv(OUT / 'inner_audit.csv.gz')
losses = pd.read_csv(OUT / 'inner_losses.csv.gz').set_index('inner_parameter_row')
tuning = pd.read_csv(OUT / 'tuning.csv')
pred = pd.read_csv(OUT / 'predictions.csv.gz')
manifest = json.loads((OUT / 'manifest.json').read_text())


def union(mapping, ids):
    return set().union(*(mapping[s] for s in ids))


def expected_train(original, test, purged):
    held = union(animals, test)
    return [s for s in original if not purged or not animals[s] & held]


def audit_sources(row, train, test, purged):
    assert not set(train) & set(test)
    assert not set(context.loc[train].genus) & set(context.loc[test].genus)
    shared_animals = union(animals, train) & union(animals, test)
    shared_dates = union(dates, train) & union(dates, test)
    assert len(shared_animals) == row.n_shared_animals
    assert len(shared_dates) == row.n_shared_dates
    if purged:
        assert not shared_animals and not shared_dates


max_scale_error, max_coefficient_error, max_metric_error = 0., 0., 0.
with np.load(OUT / 'fold_parameters.npz', allow_pickle=False) as parameters, threadpool_limits(limits=1):
    annotation = parameters['annotation_names'].tolist()
    families = parameters['family_names'].tolist()
    neurons = parameters['neuron_names'].tolist()
    family_map = metadata.loc[annotation, 'family'].to_numpy()
    averaging = np.stack([(family_map == f) / np.sum(family_map == f) for f in families], axis=1)
    np.testing.assert_allclose(averaging.sum(axis=0), 1.)
    lam = parameters['lambda_grid']
    assert len(annotation) == 162 and len(families) == 149 and len(neurons) == 13
    for row in folds.itertuples(index=False):
        k, purged = row.parameter_row, row.scheme.endswith('no_shared_animals')
        train, test = json.loads(row.train_ids_json), json.loads(row.test_ids_json)
        expected_test = x.index[context.genus.eq(row.fold_id)].tolist()
        original = x.index[~context.genus.eq(row.fold_id)].tolist()
        assert test == expected_test and train == expected_train(original, test, purged)
        assert set(json.loads(row.purged_ids_json)) == set(original) - set(train)
        audit_sources(row, train, test, purged)
        raw = x.loc[train, annotation].to_numpy()
        mean, sd = raw.mean(axis=0), raw.std(axis=0, ddof=1)
        np.testing.assert_allclose(parameters['chemical_mean'][k], mean, atol=1e-12)
        np.testing.assert_allclose(parameters['chemical_sd'][k], sd, atol=1e-12)
        family = ((raw - mean) / sd) @ averaging
        target = a.loc[train, neurons].to_numpy()
        xm, ym = family.mean(axis=0), target.mean(axis=0)
        xc, yc = family - xm, target - ym
        if np.isinf(row.lambda_selected):
            coefficient = np.zeros((149, 13))
        else:
            coefficient = np.linalg.solve(xc.T @ xc + len(train) * row.lambda_selected * np.eye(149),
                                          xc.T @ yc)
        error = float(np.abs(coefficient - parameters['coefficient'][k]).max())
        max_coefficient_error = max(error, max_coefficient_error)
        np.testing.assert_allclose(coefficient, parameters['coefficient'][k], rtol=0., atol=1e-10)
        np.testing.assert_allclose(parameters['intercept'][k], ym - xm @ coefficient, atol=1e-12)
        np.testing.assert_allclose(parameters['training_mean'][k], ym, atol=1e-12)
        validation = inner.loc[inner.parameter_row.eq(k)]
        observed_ids = []
        for v in validation.itertuples(index=False):
            tr, va = json.loads(v.train_ids_json), json.loads(v.validation_ids_json)
            expected_val = [s for s in train if context.loc[s, 'genus'] == v.inner_fold]
            original_inner = [s for s in train if context.loc[s, 'genus'] != v.inner_fold]
            assert va == expected_val and tr == expected_train(original_inner, va, purged)
            assert set(json.loads(v.purged_ids_json)) == set(original_inner) - set(tr)
            audit_sources(v, tr, va, purged)
            assert set(tr + va).issubset(train)
            observed_ids.extend(va)
            im = parameters['inner_chemical_mean'][v.inner_parameter_row]
            iss = parameters['inner_chemical_sd'][v.inner_parameter_row]
            iraw = x.loc[tr, annotation].to_numpy()
            error = max(float(abs(im - iraw.mean(axis=0)).max()),
                        float(abs(iss - iraw.std(axis=0, ddof=1)).max()))
            max_scale_error = max(error, max_scale_error)
            assert error < 1e-11
        assert sorted(observed_ids) == sorted(train) and len(set(observed_ids)) == len(train)
        total = losses.loc[validation.inner_parameter_row, [f'lambda_{i}_sse' for i in range(len(lam))]].sum().to_numpy()
        saved = tuning.loc[tuning.parameter_row.eq(k)]
        np.testing.assert_allclose(total, saved.inner_sse.to_numpy(), atol=1e-10)
        mse = total / (len(train) * 13)
        chosen = np.flatnonzero(mse <= mse.min() + 1e-12 * max(1., abs(mse.min())))[-1]
        assert lam[chosen] == row.lambda_selected and saved.selected.sum() == 1
        assert saved.iloc[chosen].selected
    for scheme, frame in pred.groupby('scheme'):
        assert frame.groupby(['strain', 'neuron']).size().eq(1).all()
        assert len(frame) == 106 * 13 and not frame.isna().any().any()
        actual = frame.pivot(index='strain', columns='neuron', values='observed').loc[x.index, neurons]
        np.testing.assert_allclose(actual, a.loc[x.index, neurons], rtol=0., atol=1e-15)
        summary = pd.read_csv(OUT / 'overall.csv').query('scheme == @scheme')
        counts = context.genus.value_counts()
        for row in summary.itertuples(index=False):
            baseline = ((frame.observed - frame.training_mean) ** 2).to_numpy()
            error = ((frame.observed - frame[row.model]) ** 2).to_numpy()
            weights = (np.ones(len(frame)) if row.weighting == 'strain_equal'
                       else 1. / frame.genus.map(counts).to_numpy())
            gain = 1. - (weights @ error) / (weights @ baseline)
            max_metric_error = max(max_metric_error, abs(gain - row.gain_over_mean))
            assert abs(gain - row.gain_over_mean) < 1e-12

# Existing single-axis controls must reproduce their earlier ordinary LOGO result.
previous_path = ROOT / 'poster/data/prepared/chemical_pca_amplitude_20261017/comparison_summary.csv'
previous = pd.read_csv(previous_path).set_index('axis')
overall = pd.read_csv(OUT / 'overall.csv')
for axis in ['global', 'PC1', 'PC2']:
    observed = overall.query('scheme == "leave_one_genus_out" and model == @axis and weighting == "strain_equal"')
    assert abs(observed.gain_over_mean.iloc[0] - previous.loc[axis, 'logo_strain_equal']) < 1e-12
for table in ['neuron_performance', 'genus_performance', 'strain_performance']:
    contributions = pd.read_csv(OUT / f'{table}.csv')
    for (scheme, model), group in contributions.groupby(['scheme', 'model']):
        part = pred.loc[pred.scheme.eq(scheme)]
        assert abs(group.benefit.sum() - (((part.observed-part.training_mean)**2)
                                         - ((part.observed-part[model])**2)).sum()) < 1e-10
for name, expected in {**manifest['input_sha256'], **manifest['code_sha256'],
                       **manifest['protected_sha256']}.items():
    with (ROOT / name).open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected, name
for name, expected in manifest['output_sha256'].items():
    with (OUT / name).open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected, name
checks = pd.read_csv(OUT / 'figure_checks.csv')
assert len(checks) == 26 and checks.n_points.eq(106).all() and checks.all_points_visible.all()
evidence = dict(outer_source_partitions_checked=len(folds), inner_source_partitions_checked=len(inner),
    raw_source_memberships_reconstructed=len(source), all_149_families_retained=True,
    all_13_raw_targets_and_106_strains_retained=True, inner_train_scale_max_abs_error=max_scale_error,
    outer_ridge_normal_equation_max_abs_error=max_coefficient_error,
    independently_recomputed_metric_max_abs_error=max_metric_error,
    inner_loss_aggregation_and_penalty_selection_checked=True,
    earlier_ordinary_global_pc1_pc2_results_reproduced=True,
    input_code_output_and_protected_hashes_match=True,
    plotted_panels_checked=len(checks), plotted_points_per_panel=106,
    ordinary_controls_reference_sha256=hashlib.sha256(previous_path.read_bytes()).hexdigest())
(OUT / 'independent_verification.json').write_text(json.dumps(evidence, indent=2) + '\n')
print(json.dumps(evidence, indent=2))
