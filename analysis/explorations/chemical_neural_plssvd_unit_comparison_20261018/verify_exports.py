"""Independent algebra audit of the saved unit-target comparison; no refits."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BASE = ROOT / 'analysis/explorations/chemical_neural_plssvd_20261018'


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def audit():
    protected = json.loads((OUT / 'protected_files_before.json').read_text())
    changed = [p for p, h in protected.items() if digest(ROOT / p) != h]
    assert not changed, changed
    reuse = json.loads((OUT / 'design_reuse.json').read_text())
    for name, expected in reuse['design_files_sha256'].items():
        assert digest(OUT / name) == expected == digest(BASE / name)
    for name in ['input_log2_chemistry.csv', 'raw_amplitudes.csv', 'feature_metadata.csv',
                 'cohort.csv', 'source_membership.csv']:
        assert digest(OUT / name) == digest(BASE / name)
    a = pd.read_csv(OUT / 'raw_amplitudes.csv', index_col='strain')
    u = pd.read_csv(OUT / 'unit_responses.csv', index_col='strain')
    magnitude = pd.read_csv(OUT / 'amplitude_norms.csv', index_col='strain').amplitude_norm
    norm = np.linalg.norm(a, axis=1)
    np.testing.assert_allclose(magnitude, norm, atol=1e-14)
    np.testing.assert_allclose(u, a.to_numpy()/norm[:, None], atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(u, axis=1), 1., atol=1e-14)
    np.testing.assert_array_equal(u.eq(0), a.eq(0))
    np.testing.assert_array_equal(np.sign(u), np.sign(a))
    assert u.shape == (106, 13) and int(u.eq(0).sum().sum()) == 454
    log2 = pd.read_csv(OUT / 'input_log2_chemistry.csv', index_col='strain')
    metadata = pd.read_csv(OUT / 'feature_metadata.csv', index_col='annotation')
    design = pd.read_csv(OUT / 'validation_design.csv')
    assert design.query('scheme == "animal_purged"').status.eq('infeasible').all()
    assert design.query('scheme == "animal_purged"').n_train.tolist() == [37, 19, 20, 9]
    metrics, scores = [pd.read_csv(OUT / name) for name in ['metrics.csv', 'scores.csv']]
    chemical, neural = [pd.read_csv(OUT / name) for name in ['family_weights.csv', 'neural_weights.csv']]
    for name, frame in [('metrics.csv', metrics), ('scores.csv', scores),
                        ('family_weights.csv', chemical), ('neural_weights.csv', neural)]:
        old = pd.read_csv(BASE / name)
        reused = frame.loc[frame.variant.eq('raw_amplitude'), old.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(reused, old, check_dtype=False, rtol=1e-13, atol=1e-14)
    assert len(metrics) == 27 and len(chemical) == 3*5*149 and len(neural) == 3*5*13
    for variant, frame in scores.loc[scores.scope.eq('held_out')].groupby('variant'):
        assert len(frame) == 106 and frame.strain.value_counts().eq(1).all()
    fit_ids = ['full_cohort']+[f'ordinary_block_{k}' for k in range(1, 5)]
    max_score, max_metric, max_svd = 0., 0., 0.
    with np.load(OUT / 'model_parameters.npz', allow_pickle=False) as p, \
            np.load(BASE / 'model_parameters.npz', allow_pickle=False) as old:
        names, families, neurons = [p[n].tolist() for n in ['annotation_names', 'family_names', 'neuron_names']]
        mapping = metadata.loc[names].family.to_numpy()
        average = np.stack([(mapping == f)/np.sum(mapping == f) for f in families], axis=1)
        assert len(families) == 149 and neurons == u.columns.tolist()
        for fit_id in fit_ids:
            if fit_id == 'full_cohort':
                train = log2.index.tolist()
            else:
                k = int(fit_id.rsplit('_', 1)[1])
                row = design.loc[design.scheme.eq('ordinary') & design.block.eq(k)].iloc[0]
                train = json.loads(row.train_ids_json)
            old_key = fit_id+'__'
            for variant in ['unit_refit', 'unit_fixed_raw_axes']:
                key = variant+'__'+fit_id+'__'
                mean, sd = p[key+'chemical_mean'], p[key+'chemical_sd']
                fm, um = p[key+'family_mean'], p[key+'neural_mean']
                w, v, gamma = p[key+'family_weight'], p[key+'neural_weight'], float(p[key+'gamma'])
                raw = log2.loc[train, names].to_numpy()
                np.testing.assert_allclose(mean, raw.mean(axis=0), atol=1e-12)
                np.testing.assert_allclose(sd, raw.std(axis=0, ddof=1), atol=1e-12)
                np.testing.assert_allclose(mean, old[old_key+'chemical_mean'], atol=1e-12)
                np.testing.assert_allclose(sd, old[old_key+'chemical_sd'], atol=1e-12)
                s = ((raw-mean)/sd) @ average
                np.testing.assert_allclose(fm, s.mean(axis=0), atol=1e-13)
                np.testing.assert_allclose(um, u.loc[train, neurons].mean().to_numpy(), atol=1e-13)
                np.testing.assert_allclose([w @ w, v @ v], [1., 1.], atol=1e-13)
                xt, yt = (s-fm) @ w, (u.loc[train, neurons].to_numpy()-um) @ v
                np.testing.assert_allclose(gamma, (xt @ yt)/(xt @ xt), atol=1e-13)
                if variant == 'unit_refit':
                    left, singular, right = np.linalg.svd((s-fm).T @ (u.loc[train, neurons].to_numpy()-um), full_matrices=False)
                    alignment = max(abs(1.-abs(left[:, 0] @ w)), abs(1.-abs(right[0] @ v)))
                    assert alignment < 1e-12
                    max_svd = max(max_svd, alignment)
                    np.testing.assert_allclose(xt @ yt, singular[0], atol=1e-11)
                    assert w[np.argmax(abs(w))] > 0
                else:
                    for name in ['family_weight', 'neural_weight', 'chemical_mean', 'chemical_sd', 'family_mean']:
                        np.testing.assert_array_equal(p[key+name], old[old_key+name])
                for frame, column, expected in [(chemical, 'family', w), (neural, 'neuron', v)]:
                    selected = frame.loc[frame.variant.eq(variant) & frame.fit_id.eq(fit_id)]
                    selected = selected.set_index(column).loc[families if column == 'family' else neurons]
                    np.testing.assert_allclose(selected.weight, expected, atol=1e-15)
                    np.testing.assert_allclose(selected.squared_weight, expected**2, atol=1e-15)
                for row in metrics.loc[metrics.variant.eq(variant) & metrics.fit_id.eq(fit_id)].itertuples(index=False):
                    frame = scores.loc[scores.variant.eq(variant) & scores.fit_id.eq(fit_id) & scores.scope.eq(row.scope)]
                    ids = frame.strain.tolist()
                    family = ((log2.loc[ids, names].to_numpy()-mean)/sd) @ average
                    x, y = (family-fm) @ w, (u.loc[ids, neurons].to_numpy()-um) @ v
                    expected = np.c_[x, y, gamma*x]
                    error = float(np.max(abs(expected-frame[['x', 'y', 'predicted_y']].to_numpy())))
                    assert error < 1e-11
                    max_score = max(max_score, error)
                    sse, baseline = np.sum((y-gamma*x)**2), np.sum(y*y)
                    expected_metric = [pearsonr(x, y).statistic, spearmanr(x, y).statistic,
                                       np.sqrt(sse/len(ids)), 1.-sse/baseline]
                    difference = float(np.max(abs(np.asarray(expected_metric)-[row.pearson_r, row.spearman_rho, row.rmse, row.projection_gain])))
                    assert difference < 1e-11
                    max_metric = max(max_metric, difference)
                    if variant == 'unit_fixed_raw_axes':
                        raw_points = scores.loc[scores.variant.eq('raw_amplitude') & scores.fit_id.eq(fit_id)
                                                & scores.scope.eq(row.scope)].set_index('strain').loc[ids]
                        np.testing.assert_allclose(x, raw_points.x, atol=1e-11)
    comparison = pd.read_csv(OUT / 'comparison.csv')
    for row in comparison.itertuples(index=False):
        expected = metrics.loc[metrics.scope.eq(row.scope) & metrics.block.eq(row.block)].set_index('variant')
        for variant in ['raw_amplitude', 'unit_refit', 'unit_fixed_raw_axes']:
            for measure in ['spearman_rho', 'pearson_r']:
                np.testing.assert_allclose(getattr(row, variant+'__'+measure), expected.loc[variant, measure], atol=1e-14)
    checks = pd.read_csv(OUT / 'figure_checks.csv')
    assert len(checks) == 15 and checks.all_visible.all()
    result = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),
        protected_file_count=len(protected), changed_protected_files=changed,
        unit_response_shape=list(u.shape), zero_coordinates_preserved=454,
        all_sample_norms_one=True, raw_fits_refitted=0, new_plssvd_fits_audited=5,
        frozen_axis_controls_audited=5, raw_result_tables_reused=4,
        new_metric_rows_reconstructed=18, comparison_rows_checked=5,
        source_partitions_identical_to_previous=8, source_isolated_fits=0,
        max_score_reconstruction_error=max_score, max_metric_reconstruction_error=max_metric,
        max_svd_alignment_error=max_svd, scatter_panels_checked=15,
        audit_code_sha256=digest(Path(__file__)))
    (OUT / 'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    audit()
