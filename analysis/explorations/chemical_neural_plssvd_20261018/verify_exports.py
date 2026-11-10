"""Read-only numerical audit of saved fits; no refitting or model selection.

Uses elementary matrix algebra and NumPy SVD rather than the fitted estimator.
Writes verification.json only. Run with the existing project Python.
"""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for piece in iter(lambda: stream.read(1 << 20), b''):
            h.update(piece)
    return h.hexdigest()


def audit():
    design = json.loads((OUT/'design_manifest.json').read_text())
    for name, expected in design['sha256'].items():
        assert digest(OUT/name) == expected
    protected = json.loads((OUT/'protected_files_before.json').read_text())
    changed = [p for p, expected in protected.items() if digest(ROOT/p) != expected]
    assert not changed, changed
    log2 = pd.read_csv(OUT/'input_log2_chemistry.csv', index_col='strain')
    amplitude = pd.read_csv(OUT/'raw_amplitudes.csv', index_col='strain')
    metadata = pd.read_csv(OUT/'feature_metadata.csv', index_col='annotation')
    cohort = pd.read_csv(OUT/'cohort.csv', index_col='strain')
    membership = pd.read_csv(OUT/'source_membership.csv', dtype=str)
    animals = membership.groupby('sample_id').animal_id.agg(set).to_dict()
    dates = membership.groupby('sample_id').date.agg(set).to_dict()
    assignment = pd.read_csv(OUT/'block_assignments.csv', index_col='strain')
    folds = pd.read_csv(OUT/'fold_results.csv')
    metrics = pd.read_csv(OUT/'metrics.csv')
    scores = pd.read_csv(OUT/'scores.csv')
    chemical = pd.read_csv(OUT/'family_weights.csv')
    neural = pd.read_csv(OUT/'neural_weights.csv')
    stability = pd.read_csv(OUT/'direction_stability.csv').set_index('fit_id')
    assert log2.shape == (106, 162) and amplitude.shape == (106, 13)
    assert assignment.groupby('genus').block.nunique().eq(1).all()
    assert assignment.groupby('block').genus.nunique().ge(2).all()
    assert len(set(assignment.index)) == 106 and len(folds) == 8
    pd.testing.assert_frame_equal(amplitude,
        pd.read_csv(ROOT/'poster/data/prepared/responses_unbinned/tables/strain_coefficients.csv',
                    index_col='strain').loc[amplitude.index, amplitude.columns])
    pd.testing.assert_frame_equal(log2,
        pd.read_csv(ROOT/'reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables/fresh_chemical_log2.csv',
                    index_col='strain').loc[log2.index, log2.columns])
    for row in folds.itertuples(index=False):
        train, test = json.loads(row.train_ids_json), json.loads(row.test_ids_json)
        expected_test = assignment.index[assignment.block.eq(row.block)].tolist()
        assert test == expected_test
        assert not set(cohort.loc[train].genus) & set(cohort.loc[test].genus)
        original = [i for i in log2.index if i not in test]
        held_animals = set().union(*(animals[i] for i in test))
        expected_train = ([i for i in original if not animals[i] & held_animals]
                          if row.scheme == 'animal_purged' else original)
        assert train == expected_train
        assert len(train) == row.n_train and len(test) == row.n_test
        assert len(set().union(*(animals[i] for i in train)) & held_animals) == row.n_shared_animals
        held_dates = set().union(*(dates[i] for i in test))
        assert len(set().union(*(dates[i] for i in train)) & held_dates) == row.n_shared_dates
        if row.scheme == 'animal_purged':
            assert row.n_shared_animals == 0 and row.n_shared_dates == 0
            assert row.n_train < design['min_train'] and row.status == 'infeasible'
        else:
            assert row.status == 'fitted'
    held = scores.loc[scores.scope.eq('held_out')]
    assert len(held) == 106 and held.strain.value_counts().eq(1).all()
    fit_ids = ['full_cohort']+[f'ordinary_block_{k}' for k in range(1, 5)]
    assert set(scores.fit_id) == set(fit_ids)
    error_max, metric_max, svd_alignment_error = 0., 0., 0.
    directions = {}
    with np.load(OUT/'model_parameters.npz', allow_pickle=False) as p:
        annotations, families, neurons = [p[key].tolist() for key in
            ['annotation_names', 'family_names', 'neuron_names']]
        assert len(families) == 149 and neurons == amplitude.columns.tolist()
        mapping = metadata.loc[annotations].family.to_numpy()
        averaging = np.stack([(mapping == f)/np.sum(mapping == f) for f in families], axis=1)
        for fit_id in fit_ids:
            if fit_id == 'full_cohort':
                train = log2.index.tolist()
            else:
                block = int(fit_id.rsplit('_', 1)[1])
                row = folds.loc[folds.scheme.eq('ordinary') & folds.block.eq(block)].iloc[0]
                train = json.loads(row.train_ids_json)
            key = fit_id+'__'
            mean, sd = p[key+'chemical_mean'], p[key+'chemical_sd']
            fm, am = p[key+'family_mean'], p[key+'neural_mean']
            w, v, gamma = p[key+'family_weight'], p[key+'neural_weight'], float(p[key+'gamma'])
            raw, a = log2.loc[train, annotations].to_numpy(), amplitude.loc[train, neurons].to_numpy()
            np.testing.assert_allclose(mean, raw.mean(axis=0), rtol=1e-13, atol=1e-12)
            np.testing.assert_allclose(sd, raw.std(axis=0, ddof=1), rtol=1e-13, atol=1e-12)
            family = ((raw-mean)/sd) @ averaging
            np.testing.assert_allclose(fm, family.mean(axis=0), atol=1e-13)
            np.testing.assert_allclose(am, a.mean(axis=0), atol=1e-13)
            np.testing.assert_allclose([w @ w, v @ v], [1., 1.], atol=1e-13)
            assert w[np.argmax(abs(w))] > 0
            cross = (family-fm).T @ (a-am)
            u, singular, vt = np.linalg.svd(cross, full_matrices=False)
            alignment = max(abs(1.-abs(u[:, 0] @ w)), abs(1.-abs(vt[0] @ v)))
            assert alignment < 1e-12
            svd_alignment_error = max(svd_alignment_error, alignment)
            xtrain, ytrain = (family-fm) @ w, (a-am) @ v
            np.testing.assert_allclose(xtrain @ ytrain, singular[0], rtol=1e-13, atol=1e-11)
            np.testing.assert_allclose(gamma, (xtrain @ ytrain)/(xtrain @ xtrain), atol=1e-13)
            theta = averaging @ w / sd
            directions[fit_id] = theta, v
            cw = chemical.loc[chemical.fit_id.eq(fit_id)].set_index('family').loc[families]
            nw = neural.loc[neural.fit_id.eq(fit_id)].set_index('neuron').loc[neurons]
            np.testing.assert_allclose(cw.weight, w, atol=1e-15)
            np.testing.assert_allclose(nw.weight, v, atol=1e-15)
            np.testing.assert_allclose(cw.squared_weight, w*w, atol=1e-15)
            np.testing.assert_allclose(nw.squared_weight, v*v, atol=1e-15)
            for row in metrics.loc[metrics.fit_id.eq(fit_id)].itertuples(index=False):
                frame = scores.loc[scores.fit_id.eq(fit_id) & scores.scope.eq(row.scope)]
                ids = frame.strain.tolist()
                s = ((log2.loc[ids, annotations].to_numpy()-mean)/sd) @ averaging
                x = (s-fm) @ w
                y = (amplitude.loc[ids, neurons].to_numpy()-am) @ v
                expected = np.c_[x, y, gamma*x]
                err = float(np.max(abs(expected-frame[['x', 'y', 'predicted_y']].to_numpy())))
                assert err < 1e-11
                error_max = max(error_max, err)
                np.testing.assert_allclose(x, (log2.loc[ids, annotations].to_numpy()-mean) @ theta-fm @ w,
                                           rtol=1e-12, atol=1e-11)
                sse, base = np.sum((y-gamma*x)**2), np.sum(y*y)
                expected_metrics = [pearsonr(x, y).statistic, spearmanr(x, y).statistic,
                                    np.sqrt(sse/len(ids)), 1.-sse/base]
                actual_metrics = [row.pearson_r, row.spearman_rho, row.rmse, row.projection_gain]
                metric_error = float(np.max(abs(np.asarray(expected_metrics)-actual_metrics)))
                assert metric_error < 1e-11
                metric_max = max(metric_max, metric_error)
        for fit_id, pair in directions.items():
            for name, a, b in zip(['chemical_abs_cosine', 'neural_abs_cosine'], pair,
                                 directions['full_cohort']):
                cosine = abs(a @ b)/(np.linalg.norm(a)*np.linalg.norm(b))
                np.testing.assert_allclose(cosine, stability.loc[fit_id, name], atol=1e-13)
    result = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),
        fitted_models_checked=len(fit_ids), source_partitions_checked=len(folds),
        metric_rows_checked=len(metrics), all_106_held_out_exactly_once=True,
        all_149_families_and_13_raw_coordinates_preserved=True,
        max_score_reconstruction_error=error_max, max_metric_reconstruction_error=metric_max,
        max_svd_direction_alignment_error=svd_alignment_error,
        protected_file_count=len(protected), changed_protected_files=changed,
        source_isolated_models_fitted=0, source_isolated_validation='infeasible under locked design',
        no_naive_p_values_or_pooled_oof_correlation=True,
        audit_code_sha256=digest(Path(__file__)))
    (OUT/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    audit()
