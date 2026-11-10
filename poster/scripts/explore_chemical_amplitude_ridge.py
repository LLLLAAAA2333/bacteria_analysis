"""Execute the approved all-family -> raw amplitude experiment, leaving main figures intact.

Run at the repository root: .pixi/envs/default/bin/python
poster/scripts/explore_chemical_amplitude_ridge.py. Callable fitting functions
live in poster_analysis.chemical_amplitude_ridge for use in an existing notebook.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'poster/src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from poster_analysis import chemical_amplitude_ridge as cr
from poster_analysis.constants import NEURONS, NEURON_COLORS
from poster_analysis.neural_decoding import source_membership
from poster_analysis.provenance import digest

OUT = ROOT / 'analysis/explorations/chemical_amplitude_ridge_20261017'
AUTHORIZATION = ('可以接受横轴改成监督预测的 amplitude。先按 Pro 的首选方案，用全部 149 个 family '
    '做 13 维原始 amplitude 的 Ridge 检验，完成留一属及去共享动物验证，画出 13 个神经元的折外预测'
    '与实测散点，暂时不替换 Figure 4 主图。')
TEST_COMMAND = ('PYTHONPATH=poster/src OPENBLAS_NUM_THREADS=1 .pixi/envs/default/bin/python '
    '-m unittest tests.poster.test_chemical_amplitude_ridge tests.poster.test_independent_global_score '
    'tests.poster.test_chemical_pca_comparison -v')


def load_inputs():
    chemical = ROOT / 'reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables'
    neural = ROOT / 'poster/data/prepared/responses_unbinned'
    paths = dict(chemistry=chemical / 'fresh_chemical_log2.csv',
        metadata=chemical / 'fresh_feature_metadata.csv', context=chemical / 'sample_context.csv',
        amplitudes=neural / 'tables/strain_coefficients.csv', templates=neural / 'tables/templates.csv',
        neural_manifest=neural / 'manifest.json',
        animals=ROOT / 'reports/population/exploration_20260929/tables/animal_curves.parquet')
    log2 = pd.read_csv(paths['chemistry'], index_col='strain').sort_index()
    metadata = pd.read_csv(paths['metadata'], index_col='metabolite').loc[log2.columns].copy()
    metadata.index.name = 'annotation'
    context = pd.read_csv(paths['context'], index_col='strain').loc[log2.index]
    a = pd.read_csv(paths['amplitudes'], index_col='strain').loc[log2.index, NEURONS]
    assert log2.shape == (106, 162) and a.shape == (106, 13)
    assert log2.index.is_unique and context.genus.nunique() == 29
    assert metadata.family.nunique() == 149 and metadata.family.notna().all()
    assert metadata.qc_rsd_recomputed.between(0., .30, inclusive='right').all()
    assert np.isfinite(log2.to_numpy()).all() and np.isfinite(a.to_numpy()).all()
    saved = json.loads(paths['neural_manifest'].read_text())
    for key in ['amplitudes', 'templates']:
        assert digest(paths[key]) == saved['output_sha256']['tables/' + paths[key].name]
    templates = pd.read_csv(paths['templates'])
    rms = templates.groupby('cell').template.agg(lambda v: np.sqrt(np.mean(v ** 2)))
    np.testing.assert_allclose(rms.loc[NEURONS], 1., atol=1e-12)
    # pandas restores the saved MultiIndex, including its other index levels.
    raw = pd.read_parquet(paths['animals'], columns=['sample_id', 'date', 'worm_key']).reset_index()
    membership, animals, dates = source_membership(raw, log2.index)
    assert membership.animal_id.nunique() == 49 and membership.date.nunique() == 9
    cohort = context.assign(amplitude_norm=np.linalg.norm(a, axis=1),
        n_zero_amplitudes=a.eq(0).sum(axis=1), n_animals=[len(v) for v in animals],
        n_dates=[len(v) for v in dates])
    return paths, log2, metadata, a, cohort, membership, animals, dates


def verify_saved_predictions(log2, metadata):
    """Reload parameters; reconstruct all five predictions using elementary algebra."""
    predictions = pd.read_csv(OUT / 'predictions.csv.gz')
    folds = pd.read_csv(OUT / 'folds.csv')
    checks = []
    with np.load(OUT / 'fold_parameters.npz', allow_pickle=False) as p:
        annotation, families, neurons = (p[key].tolist() for key in
                                         ['annotation_names', 'family_names', 'neuron_names'])
        for row in folds.itertuples(index=False):
            k, ids = row.parameter_row, json.loads(row.test_ids_json)
            z = (log2.loc[ids, annotation].to_numpy() - p['chemical_mean'][k]) / p['chemical_sd'][k]
            # Independent within-family mean: no global-score or PCA helper used.
            family_for_annotation = metadata.loc[annotation, 'family'].to_numpy()
            family = np.stack([z[:, family_for_annotation == f].mean(axis=1) for f in families], axis=1)
            axes = np.c_[family.mean(axis=1), (family - p['pca_mean'][k]) @ p['pca_loading'][k]]
            reconstructed = dict(ridge=family @ p['coefficient'][k] + p['intercept'][k],
                training_mean=np.broadcast_to(p['training_mean'][k], (len(ids), len(neurons))))
            for i, axis in enumerate(cr.AXES):
                reconstructed[axis] = axes[:, i, None] * p['control_slope'][k, i] + p['control_intercept'][k, i]
            part = predictions.loc[predictions.parameter_row.eq(k)]
            for model, expected in reconstructed.items():
                actual = part.pivot(index='strain', columns='neuron', values=model).loc[ids, neurons].to_numpy()
                error = float(np.max(np.abs(actual - expected)))
                assert error < 1e-9
                checks.append(dict(scheme=row.scheme, fold_id=row.fold_id, model=model,
                                   n_values=actual.size, max_abs_error=error))
    return pd.DataFrame(checks)


def draw_figures(predictions):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})
    directory = OUT / 'figures'
    directory.mkdir(exist_ok=True)
    limits = {}
    for neuron, frame in predictions.groupby('neuron'):
        lo = min(0., frame.observed.min(), frame.ridge.min())
        hi = max(0., frame.observed.max(), frame.ridge.max())
        padding = .06 * max(hi - lo, .01)
        limits[neuron] = (lo - padding, hi + padding)
    checks = []
    for scheme in cr.SCHEMES:
        figure, axes = plt.subplots(4, 4, figsize=(12.2, 12.6), layout='constrained')
        title = ('Leave-one-genus-out' if scheme == cr.SCHEMES[0]
                 else 'Leave-one-genus-out: no shared animals')
        figure.suptitle(title, fontsize=15)
        figure.supxlabel('Out-of-fold predicted amplitude (ΔF/F₀)', fontsize=12)
        figure.supylabel('Observed amplitude (ΔF/F₀)', fontsize=12)
        for ax, neuron in zip(axes.flat, NEURONS):
            frame = predictions.loc[predictions.scheme.eq(scheme) & predictions.neuron.eq(neuron)]
            x, y = frame.ridge.to_numpy(), frame.observed.to_numpy()
            lo, hi = limits[neuron]
            ax.plot([lo, hi], [lo, hi], color='#7d858c', lw=.85, ls='--', zorder=0)
            artist = ax.scatter(x, y, s=22, alpha=.72, c=NEURON_COLORS[neuron],
                                edgecolors='#3e4850', linewidths=.25)
            ax.set(xlim=(lo, hi), ylim=(lo, hi), title=neuron)
            ax.set_aspect('equal', adjustable='box')
            ax.locator_params(axis='both', nbins=4)
            offsets = np.asarray(artist.get_offsets())
            assert len(offsets) == 106 and not np.ma.getmaskarray(artist.get_offsets()).any()
            np.testing.assert_allclose(offsets, np.c_[x, y], rtol=0., atol=0.)
            assert np.all((offsets >= lo) & (offsets <= hi))
            checks.append(dict(scheme=scheme, neuron=neuron, n_points=len(offsets),
                axis_min=lo, axis_max=hi, n_observed_zeros=int(np.sum(y == 0)),
                observed_min=float(y.min()), observed_max=float(y.max()),
                all_points_visible=True, identical_x_y_limits=True))
        for ax in list(axes.flat)[len(NEURONS):]:
            ax.set_visible(False)
        name = 'ridge_logo' if scheme == cr.SCHEMES[0] else 'ridge_logo_no_shared_animals'
        for extension in ['png', 'pdf', 'svg']:
            figure.savefig(directory / f'{name}.{extension}', dpi=180)
        plt.close(figure)
    return pd.DataFrame(checks)


def write_report(summary, result, cohort, verification):
    rows = ['# All-family Ridge prediction of raw amplitude', '',
        'All 106 strains, 149 fixed chemical families (162 QC annotations), 13 raw signed '
        'amplitude coordinates. One nested-selected penalty shared across neurons. '
        'These are supervised held-out predictions, not a neural-independent chemical score.', '',
        '## Performance', '', 'Gain = 1 − pooled model SSE / pooled outer-training-mean SSE. '
        'Positive values improve on the fold-specific mean; negative values are worse. '
        'All calculations use original amplitude units, including every zero and extreme.', '',
        '| Validation | Model | Strain-equal gain | Genus-equal gain |',
        '|---|---|---:|---:|']
    overall = summary['overall']
    for scheme in cr.SCHEMES:
        label = 'Genus held out' if scheme == cr.SCHEMES[0] else 'Genus held out; animals purged'
        for model in cr.MODELS:
            part = overall.loc[overall.scheme.eq(scheme) & overall.model.eq(model)].set_index('weighting')
            rows.append(f'| {label} | {model} | {part.loc["strain_equal", "gain_over_mean"]:.2%} '
                        f'| {part.loc["genus_equal", "gain_over_mean"]:.2%} |')
    rows += ['', '## All-neuron Ridge results', '',
        '| Neuron | Genus-held-out gain | Animal-purged gain |', '|---|---:|---:|']
    detail = summary['neuron_performance'].query('model == "ridge"')
    for neuron in NEURONS:
        values = detail.loc[detail.neuron.eq(neuron)].set_index('scheme').gain_over_mean
        rows.append(f'| {neuron} | {values[cr.SCHEMES[0]]:.2%} | {values[cr.SCHEMES[1]]:.2%} |')
    rows += ['', '## Validation and source coverage', '']
    for scheme in cr.SCHEMES:
        folds = result['folds'].loc[result['folds'].scheme.eq(scheme)]
        inner = result['inner_audit'].loc[result['inner_audit'].scheme.eq(scheme)]
        counts = folds.lambda_selected.value_counts().sort_index()
        penalties = ', '.join(f'{alpha:g}: {n}' for alpha, n in counts.items())
        rows += [f'- `{scheme}`: {len(folds)} outer folds; outer training '
            f'{folds.n_train.min()}–{folds.n_train.max()} strains; {len(inner)} inner folds; '
            f'inner training {inner.n_train.min()}–{inner.n_train.max()} strains. '
            f'Maximum outer animal/date overlap: {folds.n_shared_animals.max()}/'
            f'{folds.n_shared_dates.max()}; inner: {inner.n_shared_animals.max()}/'
            f'{inner.n_shared_dates.max()}. Selected λ counts: {penalties}.']
    rows += ['', 'Animal identity includes collection date. Purging shared animals also removes shared '
        'dates in these data and reduces training size. Changes in performance cannot be assigned '
        'separately to animal reuse, date, or training size.', '', '## Error concentration', '',
        'The following descriptive audit uses the six strains with largest observed 13D amplitude '
        'norm (ceiling of 5% of 106), fixed without examining model gains. All strain, genus, and '
        'neuron contributions are exported; this audit does not exclude any point.', '']
    largest = cohort.amplitude_norm.nlargest(6).index
    rows += ['Strains: ' + ', '.join(largest) + '.', '']
    for scheme in cr.SCHEMES:
        all_strains = summary['strain_performance'].loc[
            lambda f: f.scheme.eq(scheme) & f.model.eq('ridge')]
        extreme = all_strains.loc[all_strains.strain.isin(largest)]
        neurons = detail.loc[detail.scheme.eq(scheme)]
        dominant = neurons.sort_values('benefit', ascending=False).iloc[0]
        rows += [f'- `{scheme}`: these six strains account for '
            f'{extreme.baseline_sse.sum() / all_strains.baseline_sse.sum():.2%} of baseline SSE '
            f'and contribute {extreme.benefit.sum() / all_strains.baseline_sse.sum():.2%} '
            f'of pooled-baseline SSE as prediction benefit. The largest neuron benefit '
            f'is {dominant.neuron}: {dominant.benefit_over_pooled_baseline_sse:.2%} '
            f'of pooled-baseline SSE. Negative benefit indicates increased error.']
    rows += ['', '## Figures and interpretation limits', '',
        '- [Ordinary genus-held-out scatter](figures/ridge_logo.png)',
        '- [Animal-purged genus-held-out scatter](figures/ridge_logo_no_shared_animals.png)', '',
        'Each panel contains all 106 strains; x is the nested Ridge outer-fold prediction, y is '
        'measured raw amplitude. Dashed line: y=x. Same x/y limits within each neuron, also '
        'matched between validation schemes; ranges differ between neurons. No binning, '
        'clipping, regression recalibration, or selected neurons. PDF and SVG versions are supplied.', '',
        'The same saved neural templates, SNR screening and globally defined chemical QC remain '
        'fixed. This is conditional internal validation, not animal-level raw-data validation '
        'or proof of causal chemical effects, chemical-batch independence, or phylogenetic independence. '
        'The existing “families” are measurement groups, not pathway averages. '
        'No ordinary correlation p values or fold-independent confidence intervals are reported. '
        'No alternate model search or main Figure 4 replacement is part of this execution.', '',
        '## Reproducibility', '',
        f'All five models in all 58 outer folds were reconstructed from saved parameters; '
        f'maximum absolute error: {verification.max_abs_error.max():.3g}. '
        'See `folds.csv`, `inner_audit.csv.gz`, `tuning.csv`, `inner_losses.csv.gz`, '
        '`fold_parameters.npz`, `source_membership.csv`, `predictions.csv.gz`, '
        '`overall.csv` and the complete contribution tables. '
        'The protocol and manifest record the authorization, objective, preprocessing, inputs, '
        'source hashes and protected Figure 4 files.']
    (OUT / 'REPORT.md').write_text('\n'.join(rows) + '\n')


def run():
    if (OUT / 'manifest.json').exists():
        raise FileExistsError(f'Completed bundle exists: {OUT}; do not silently rerun or overwrite it')
    OUT.mkdir(parents=True, exist_ok=True)
    started, clock = datetime.now(timezone.utc).isoformat(), time.perf_counter()
    protected = (list((ROOT / 'poster/figures/main').glob('*'))
        + list((ROOT / 'poster/notebooks').glob('*.ipynb'))
        + [ROOT / 'poster/poster_computation_guide.html', ROOT / 'poster/docs/captions.md',
           ROOT / 'poster/docs/figure_catalogue.md'])
    protected_hashes = {str(p.relative_to(ROOT)): digest(p) for p in protected if p.is_file()}
    paths, log2, metadata, a, cohort, membership, animals, dates = load_inputs()
    input_hashes = {str(p.relative_to(ROOT)): digest(p) for p in paths.values()}
    metadata.to_csv(OUT / 'feature_metadata.csv')
    cohort.to_csv(OUT / 'cohort.csv')
    membership.to_csv(OUT / 'source_membership.csv', index=False)
    a.to_csv(OUT / 'raw_amplitudes.csv')
    protocol = ROOT / 'poster/docs/chemical_amplitude_ridge_protocol_20261017.md'
    shutil.copy2(protocol, OUT / 'PROTOCOL.md')
    print(f'Starting: {len(log2)} strains; {log2.shape[1]} annotations; '
          f'{metadata.family.nunique()} families; {a.shape[1]} raw amplitude targets', flush=True)
    with threadpool_limits(limits=1):
        result = cr.run_validation(log2, a, metadata, cohort.genus, animals, dates,
                                   progress=lambda message: print(message, flush=True))
    for key in ['predictions', 'folds', 'tuning', 'inner_audit', 'inner_losses']:
        name = key + ('.csv.gz' if key in ['predictions', 'inner_audit', 'inner_losses'] else '.csv')
        result[key].to_csv(OUT / name, index=False)
    np.savez_compressed(OUT / 'fold_parameters.npz', **result['parameters'])
    summary = cr.summarize_predictions(result['predictions'])
    for key, frame in summary.items():
        frame.to_csv(OUT / f'{key}.csv', index=False)
    verification = verify_saved_predictions(log2, metadata)
    verification.to_csv(OUT / 'prediction_reconstruction.csv', index=False)
    draw_figures(result['predictions']).to_csv(OUT / 'figure_checks.csv', index=False)
    write_report(summary, result, cohort, verification)
    for name, expected in {**input_hashes, **protected_hashes}.items():
        assert digest(ROOT / name) == expected, f'Input or protected file changed: {name}'
    code = [Path(__file__), ROOT / 'tests/poster/test_chemical_amplitude_ridge.py', protocol]
    code += [ROOT / f'poster/src/poster_analysis/{name}.py' for name in
        ['chemical_amplitude_ridge', 'independent_global_score', 'chemical_pca_comparison',
         'neural_decoding', 'local_states', 'global_score', 'constants', 'provenance']]
    manifest = dict(started_at_utc=started, finished_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.perf_counter() - clock, user_authorization=AUTHORIZATION,
        n_strains=len(log2), n_genera=cohort.genus.nunique(), n_annotations=log2.shape[1],
        n_families=metadata.family.nunique(), n_neurons=len(NEURONS),
        n_outer_folds=len(result['folds']), n_inner_folds=len(result['inner_audit']),
        lambda_grid=[float(v) if np.isfinite(v) else 'infinity' for v in cr.LAMBDAS],
        objective='mean strain raw-amplitude SSE + lambda * squared Frobenius norm of B',
        preprocessing='training annotation mean/sample SD; within-family mean; no family or target scaling',
        selection='pooled inner LOGO raw SSE; equal strains and coordinates; stronger penalty on ties',
        source_animal_identity='date::worm_key', source_animals=membership.animal_id.nunique(),
        source_dates=membership.date.nunique(), input_sha256=input_hashes,
        code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code},
        protected_sha256=protected_hashes, inputs_unchanged=True, protected_files_unchanged=True,
        max_prediction_reconstruction_error=float(verification.max_abs_error.max()),
        command='.pixi/envs/default/bin/python poster/scripts/explore_chemical_amplitude_ridge.py',
        planned_tests_command=TEST_COMMAND,
        versions=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                      matplotlib=matplotlib.__version__),
        c2c_archive=dict(succeeded=False,
            reason='Snapshot exceeds byte limits; narrow the workspace.',
            fallback='Direct user authorization, protocol, hashes and local execution/test evidence'),
        limitations=['Fixed full-cohort neural representation and chemical QC',
            'Animal purging also separates dates and reduces training size',
            'Measurement families are not biochemical pathways',
            'No causal, chemical-batch, phylogenetic or end-to-end raw-data independence claim'])
    manifest['output_sha256'] = {str(p.relative_to(OUT)): digest(p)
        for p in sorted(OUT.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(summary['overall'].query('weighting == "strain_equal"')[
        ['scheme', 'model', 'gain_over_mean']].to_string(index=False), flush=True)
    print(f'Finished in {manifest["elapsed_seconds"]:.1f}s. Saved to {OUT}', flush=True)


if __name__ == '__main__':
    run()
