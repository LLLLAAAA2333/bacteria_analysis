"""Run the requested same-score linear/quadratic comparison on saved inputs.

From repository root:
    .pixi/envs/default/bin/python poster/scripts/compare_score_nonlinear.py
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'poster/src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from poster_analysis.constants import NEURONS
from poster_analysis.score_nonlinear import compare_models, plot_prediction_errors, LAMBDAS, OBJECTIVES, MODELS
from poster_analysis.provenance import require_bundle, digest
from poster_analysis.style import apply_style, save_figure


def run():
    started, timer = datetime.now(timezone.utc).isoformat(), time.monotonic()
    cached = ROOT / 'poster/data/prepared/local_states_unbinned'
    require_bundle(cached, ROOT)
    previous = ROOT / 'poster/data/prepared/score_family_ridge_20261012'
    previous_manifest = json.loads((previous/'manifest.json').read_text())
    previous_predictions = previous/'predictions.csv'
    assert digest(previous_predictions) == previous_manifest['output_sha256'][str(previous_predictions.relative_to(ROOT))]
    chemistry = ROOT/'reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables'
    paths = dict(log2=chemistry/'fresh_chemical_log2.csv', metadata=chemistry/'fresh_feature_metadata.csv',
        context=chemistry/'sample_context.csv', coefficients=ROOT/'poster/data/prepared/responses_unbinned/tables/strain_coefficients.csv',
        previous_predictions=previous_predictions, previous_manifest=previous/'manifest.json')
    for name in ['contrast_fold_selection', 'population_fold_selection', 'fold_parameters', 'population_predictions']:
        paths[name] = cached/f'{name}.csv'
    paths['reference_manifest'] = cached/'manifest.json'
    input_hashes = {str(p.relative_to(ROOT)): digest(p) for p in paths.values()}
    x = pd.read_csv(paths['log2'], index_col='strain')
    metadata = pd.read_csv(paths['metadata'], index_col='metabolite')
    context = pd.read_csv(paths['context'], index_col='strain')
    coefficients = pd.read_csv(paths['coefficients'], index_col='strain').loc[:, list(NEURONS)]
    y = coefficients.div(np.linalg.norm(coefficients, axis=1), axis=0)
    ids = sorted(context.index[context.genus.isin(OBJECTIVES)])
    x, y, context = x.loc[ids], y.loc[ids], context.loc[ids]
    assert np.isfinite(x).all().all() and np.isfinite(y).all().all() and len(ids) == 40
    folds = pd.concat([pd.read_csv(paths['contrast_fold_selection']),
                      pd.read_csv(paths['population_fold_selection']).query('genus == "Bifidobacterium"')], ignore_index=True)
    assert len(folds) == 62
    result = compare_models(x, metadata, y, context, folds, progress=lambda s: print(s, flush=True))
    pred, parity = result['predictions'], []
    old = pd.read_csv(paths['fold_parameters'])
    for (genus, objective, scheme, fold_id), block in pred.groupby(['genus', 'objective', 'scheme', 'fold_id']):
        params = old.loc[old.genus.eq(genus) & old.objective.eq(objective) & old.scheme.eq(scheme) & old.fold_id.eq(fold_id)]
        cp = params.query('parameter == "chemical"').dropna(subset=['weight']).set_index('coordinate')
        nm = params.query('parameter == "neural"').set_index('coordinate').loc[list(NEURONS)]
        test = sorted(block.strain.unique())
        score = ((x.loc[test, cp.index] - cp['mean']) / cp.sd) @ cp.weight if len(cp) else pd.Series(0., index=test)
        expected = nm.intercept.to_numpy() + score.to_numpy()[:, None] * nm.slope.to_numpy()
        actual = block.pivot(index='strain', columns='neuron', values='score_linear').loc[test, list(NEURONS)].to_numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        parity.append(dict(genus=genus, scheme=scheme, fold_id=fold_id, max_abs_error=float(np.max(np.abs(actual-expected)))))
    keys = ['genus', 'scheme', 'fold_id', 'strain', 'neuron']
    prior = pd.read_csv(previous_predictions)
    joined = pred.merge(prior, on=keys, suffixes=('', '_previous'), validate='one_to_one')
    assert len(joined) == len(pred) == len(prior) == 1040
    np.testing.assert_allclose(joined.score_linear, joined.score_ols, atol=1e-12)
    np.testing.assert_allclose(joined.observed, joined.observed_previous, atol=1e-12)
    np.testing.assert_allclose(joined.chemical_score, joined.chemical_score_previous, atol=1e-12)
    # Reconstruct selected curves from exported parameters, not prediction indexing.
    rebuilt = pred.merge(result['parameters'], on=['genus', 'objective', 'scheme', 'fold_id', 'neuron'],
                         suffixes=('', '_parameter'), validate='many_to_one')
    q = np.zeros(len(rebuilt))
    active = rebuilt.curvature_available
    z = (rebuilt.loc[active, 'chemical_score'] - rebuilt.loc[active, 'score_mean']) / rebuilt.loc[active, 'score_sd']
    q[active] = (z**2 - rebuilt.loc[active, 'q_projection_intercept'] - z * rebuilt.loc[active, 'q_projection_slope']) / rebuilt.loc[active, 'q_rms']
    reconstructed = rebuilt.intercept + rebuilt.slope * rebuilt.chemical_score + rebuilt.gamma * q
    np.testing.assert_allclose(rebuilt.score_quadratic, reconstructed, atol=1e-12)
    for (genus, scheme), group in pred.groupby(['genus', 'scheme']):
        assert len(group) == len(context.index[context.genus.eq(genus)]) * len(NEURONS)
        assert not group.duplicated(['strain', 'neuron']).any()
        for _, unit in group.groupby('strain'):
            np.testing.assert_allclose(np.sum(unit.observed**2), 1., atol=1e-12)
    assert all(digest(ROOT/name) == value for name, value in input_hashes.items())
    destination = ROOT/'poster/data/prepared/score_nonlinear_20261012'
    destination.mkdir(parents=True, exist_ok=True)
    result['score_parity'] = pd.DataFrame(parity)
    result['overall_comparison'] = result['performance'].query('neuron == "all13"').copy()
    for name, frame in result.items():
        frame.to_csv(destination/f'{name}.csv', index=False)
    apply_style()
    fig = plot_prediction_errors(result['performance'])
    exports = save_figure(fig, ROOT/'poster/figures/supporting/fig04_score_nonlinear_errors')
    plt.close(fig)
    code = [Path(__file__), ROOT/'poster/src/poster_analysis/score_nonlinear.py',
            ROOT/'poster/src/poster_analysis/family_prediction.py', ROOT/'poster/src/poster_analysis/local_states.py',
            ROOT/'poster/src/poster_analysis/chemical_axes.py', ROOT/'poster/src/poster_analysis/constants.py',
            ROOT/'poster/src/poster_analysis/style.py', ROOT/'tests/poster/test_score_nonlinear.py',
            ROOT/'poster/docs/score_nonlinear_protocol.md']
    manifest = dict(started_at_utc=started, finished_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.monotonic()-timer, user_request_date='2026-10-12',
        n_outer_folds=len(folds), n_inner_folds=len(result['inner_audit']), n_strains=40, n_neurons=13,
        selection_objectives=OBJECTIVES, models=MODELS,
        curvature_model='a + b*score + gamma*q; q = residualized standardized score squared, training RMS=1',
        curvature_loss='SSE/n_train + lambda*gamma**2; intercept and linear slope unpenalized',
        lambdas=[float(v) if np.isfinite(v) else 'infinity' for v in LAMBDAS],
        lambda_selection='Separate per neuron; lowest pooled inner MSE, numeric ties favor larger lambda; infinity is exact linear fallback',
        inner_folds='Same grouping as outer folds; training-only chemical scales, clustering, score selection and curvature construction',
        metric='Pooled heldout RMSE, each strain once per scheme; SSE change is nonlinear/linear - 1',
        uncertainty='Descriptive paired CV; overlapping folds and reused dataset, no naive independent-fold confidence intervals or p values',
        fixed_components='Neural screening/templates/unit coordinates and global chemical QC as in current score validation',
        limitations='Internal comparison on linearly selected scores; one quadratic model cannot test all nonlinearity',
        sources_unchanged=True, max_score_parity_error=float(result['score_parity'].max_abs_error.max()),
        previous_score_parity_error=float(np.max(np.abs(joined.score_linear - joined.score_ols))),
        parameter_reconstruction_error=float(np.max(np.abs(rebuilt.score_quadratic - reconstructed))),
        versions=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__),
        input_sha256=input_hashes, code_sha256={str(p.relative_to(ROOT)):digest(p) for p in code},
        output_sha256={str(p.relative_to(ROOT)):digest(p) for p in [*destination.glob('*.csv'), *exports]})
    (destination/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(result['overall_comparison'][['genus', 'scheme', 'model', 'rmse', 'sse_change_from_linear']].to_string(index=False), flush=True)
    print(f'Saved: {destination}', flush=True)


if __name__ == '__main__':
    run()
