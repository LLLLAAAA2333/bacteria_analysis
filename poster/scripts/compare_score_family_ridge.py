"""Run the user-requested, paired within-genus prediction comparison.

From repository root:
    .pixi/envs/default/bin/python poster/scripts/compare_score_family_ridge.py
This reads existing chemistry and neural coordinates, not raw response curves.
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
from poster_analysis.family_prediction import compare_models, plot_prediction_errors, LAMBDAS, OBJECTIVES
from poster_analysis.provenance import require_bundle, digest
from poster_analysis.style import apply_style, save_figure


def run():
    started, timer = datetime.now(timezone.utc).isoformat(), time.monotonic()
    cached = ROOT / 'poster/data/prepared/local_states_unbinned'
    original_manifest = require_bundle(cached, ROOT)
    chemistry = ROOT / 'reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables'
    paths = dict(log2=chemistry/'fresh_chemical_log2.csv', metadata=chemistry/'fresh_feature_metadata.csv',
        context=chemistry/'sample_context.csv', coefficients=ROOT/'poster/data/prepared/responses_unbinned/tables/strain_coefficients.csv')
    reference_names = ['contrast_fold_selection', 'population_fold_selection', 'fold_parameters',
                       'population_predictions', 'contrast_predictions']
    for name in reference_names:
        paths[name] = cached / f'{name}.csv'
    paths['reference_manifest'] = cached / 'manifest.json'
    input_hashes = {str(p.relative_to(ROOT)): digest(p) for p in paths.values()}
    x = pd.read_csv(paths['log2'], index_col='strain')
    metadata = pd.read_csv(paths['metadata'], index_col='metabolite')
    context = pd.read_csv(paths['context'], index_col='strain')
    coefficients = pd.read_csv(paths['coefficients'], index_col='strain').loc[:, list(NEURONS)]
    y = coefficients.div(np.linalg.norm(coefficients, axis=1), axis=0)
    ids = sorted(context.index[context.genus.isin(OBJECTIVES)])
    x, y, context = x.loc[ids], y.loc[ids], context.loc[ids]
    assert np.isfinite(x).all().all() and np.isfinite(y).all().all()
    assert len(ids) == 40
    folds = pd.concat([pd.read_csv(paths['contrast_fold_selection']),
                      pd.read_csv(paths['population_fold_selection']).query('genus == "Bifidobacterium"')], ignore_index=True)
    assert len(folds) == 62
    result = compare_models(x, metadata, y, context, folds, progress=lambda s: print(s, flush=True))
    pred = result['predictions']
    # Reconstruct every score prediction from the OLD saved fold parameters.
    old = pd.read_csv(paths['fold_parameters'])
    parity = []
    for (genus, objective, scheme, fold_id), block in pred.groupby(['genus','objective','scheme','fold_id']):
        parameters = old.loc[old.genus.eq(genus) & old.objective.eq(objective) & old.scheme.eq(scheme) & old.fold_id.eq(fold_id)]
        cp = parameters.query('parameter == "chemical"').dropna(subset=['weight']).set_index('coordinate')
        nm = parameters.query('parameter == "neural"').set_index('coordinate').loc[list(NEURONS)]
        test = sorted(block.strain.unique())
        score = ((x.loc[test, cp.index] - cp['mean']) / cp.sd) @ cp.weight if len(cp) else pd.Series(0., index=test)
        expected = nm.intercept.to_numpy() + score.to_numpy()[:, None] * nm.slope.to_numpy()
        actual = block.pivot(index='strain', columns='neuron', values='score_ols').loc[test, list(NEURONS)].to_numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        parity.append(dict(genus=genus, scheme=scheme, fold_id=fold_id, max_abs_error=float(np.max(np.abs(actual-expected)))))
    old_bif = pd.read_csv(paths['population_predictions']).query('genus == "Bifidobacterium"')
    keys = ['genus','scheme','fold_id','strain','neuron']
    joined = pred.merge(old_bif, on=keys, suffixes=('', '_old'), validate='one_to_one')
    np.testing.assert_allclose(joined.score_ols, joined.model_prediction, atol=1e-12)
    np.testing.assert_allclose(joined.observed, joined.observed_old, atol=1e-12)
    for (genus, scheme), group in pred.groupby(['genus','scheme']):
        expected = len(context.index[context.genus.eq(genus)]) * len(NEURONS)
        assert len(group) == expected and not group.duplicated(['strain','neuron']).any()
        for _, unit in group.groupby('strain'):
            np.testing.assert_allclose(np.sum(unit.observed**2), 1., atol=1e-12)
    assert all(digest(ROOT/name) == value for name, value in input_hashes.items())
    destination = ROOT / 'poster/data/prepared/score_family_ridge_20261012'
    destination.mkdir(parents=True, exist_ok=True)
    result['score_parity'] = pd.DataFrame(parity)
    for name, frame in result.items():
        frame.to_csv(destination/f'{name}.csv', index=False)
    apply_style()
    fig = plot_prediction_errors(result['performance'])
    exports = save_figure(fig, ROOT/'poster/figures/supporting/fig04_score_family_ridge_errors')
    plt.close(fig)
    code = [Path(__file__), ROOT/'poster/src/poster_analysis/family_prediction.py',
            ROOT/'poster/src/poster_analysis/local_states.py', ROOT/'poster/src/poster_analysis/chemical_axes.py',
            ROOT/'poster/src/poster_analysis/constants.py', ROOT/'tests/poster/test_family_prediction.py']
    manifest = dict(started_at_utc=started, finished_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.monotonic()-timer, user_request_date='2026-10-12',
        n_outer_folds=62, n_strains=40, n_neurons=13,
        selection_objectives=OBJECTIVES,
        models=['score_ols','score_ridge','family_ridge','training_mean'],
        family_scope='Only members of the same training-selected chemical state for every model',
        family_features='Mean of training-standardized annotation log2 concentrations within each family',
        ridge_scaling='Additional training-only mean and sample SD per family/score; unscaled neural targets',
        ridge_loss='SSE/n_train + lambda * sum(coefficients**2); intercept unpenalized',
        lambdas=LAMBDAS.tolist(), lambda_selection='Separate per model, shared over 13 neurons; smallest pooled inner MSE; numeric ties prefer larger lambda',
        inner_folds='Same grouping type as outer folds; reselect chemistry on each inner training subset',
        metric='Pooled heldout RMSE per neuron; each strain once per scheme, not equal weighting of unequal species folds',
        uncertainty='Descriptive paired CV errors. Overlapping training sets; no naive independent-fold p values or confidence intervals.',
        fixed_components='Neural screening/templates/unit coordinates and global chemical QC are fixed as in current score validation',
        limitations='Internal comparison of current score-selected groups; not independent cohort, not raw-response nested validation, not family causality.',
        sources_unchanged=True, max_score_parity_error=float(result['score_parity'].max_abs_error.max()),
        input_sha256=input_hashes, code_sha256={str(p.relative_to(ROOT)):digest(p) for p in code},
        output_sha256={str(p.relative_to(ROOT)):digest(p) for p in [*destination.glob('*.csv'), *exports]})
    (destination/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(result['performance'].query('neuron == "all13"')[['genus','scheme','model','rmse','sse_improvement_over_score','sse_improvement_over_score_ridge','sse_improvement_over_mean']].to_string(index=False), flush=True)
    print(f'Saved: {destination}', flush=True)


if __name__ == '__main__':
    run()
