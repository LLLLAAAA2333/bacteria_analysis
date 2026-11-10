"""Run the investigator-requested linear/nonlinear comparison; preserve Figure 4."""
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
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from threadpoolctl import threadpool_limits

from explore_chemical_amplitude_ridge import load_inputs
from poster_analysis import chemical_amplitude_models as cm
from poster_analysis.constants import NEURONS, NEURON_COLORS
from poster_analysis.provenance import digest

BASE = ROOT / 'analysis/explorations/chemical_amplitude_ridge_20261017'
OUT = ROOT / 'analysis/explorations/chemical_amplitude_model_comparison_20261018'
PROTOCOL = ROOT / 'poster/docs/chemical_amplitude_model_comparison_protocol_20261018.md'
AUTHORIZATION = ('那就先做模型对照：每个神经元单独调参的 Ridge，再加一个非线性模型。保持全部 '
    '149 个 family、原始 amplitude、留一属及去共享动物验证不变，比较折外预测效果，暂时不改 Figure 4。')
LABELS = {'training_mean': 'Training mean', 'ridge_shared': 'Shared-penalty Ridge',
          'ridge_per_neuron': 'Per-neuron Ridge', 'rbf_ridge': 'Per-neuron RBF Ridge'}


def check_previous(result):
    """Check exact fold reuse and numerical reproduction of the old linear model."""
    old = pd.read_csv(BASE / 'predictions.csv.gz').set_index(['scheme', 'strain', 'neuron'])
    new = result['predictions'].set_index(['scheme', 'strain', 'neuron']).loc[old.index]
    difference = max(float(np.abs(old.ridge-new.ridge_shared).max()),
                     float(np.abs(old.training_mean-new.training_mean).max()))
    assert difference < 1e-10
    np.testing.assert_allclose(new.observed, old.observed, rtol=0., atol=1e-15)
    previous_audit = pd.read_csv(BASE / 'inner_audit.csv.gz')
    columns = ['scheme', 'fold_id', 'inner_fold', 'train_ids_json', 'validation_ids_json',
               'purged_ids_json', 'n_shared_animals', 'n_shared_dates', 'inner_parameter_row']
    pd.testing.assert_frame_equal(previous_audit[columns], result['inner_audit'][columns])
    old_loss = pd.read_csv(BASE / 'inner_losses.csv.gz').sort_values('inner_parameter_row')
    expected = old_loss[[f'lambda_{i}_sse' for i in range(len(cm.LAMBDAS))]].to_numpy()
    actual = result['inner_parameters']['inner_linear_sse'].sum(axis=2)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)
    assert np.array_equal(result['folds'].lambda_selected, result['folds'].shared_lambda)
    return dict(reference_prediction_max_abs_error=difference,
        reference_inner_loss_max_abs_error=float(np.abs(expected-actual).max()),
        outer_folds_reused=58, inner_source_partitions_reused=len(previous_audit))


def verify_exports(log2, metadata, amplitudes, membership):
    """Reconstruct exported points, source splits, scales and bandwidths independently."""
    folds, inner = pd.read_csv(OUT / 'folds.csv'), pd.read_csv(OUT / 'inner_audit.csv.gz')
    pred = pd.read_csv(OUT / 'predictions.csv.gz')
    genus = pd.read_csv(OUT / 'cohort.csv', index_col='strain').genus
    animal_sets = membership.groupby('sample_id').animal_id.agg(set).to_dict()
    date_sets = membership.groupby('sample_id').date.agg(set).to_dict()

    def audit(row, train, test, original):
        purged = row.scheme == cm.SCHEMES[1]
        held = set().union(*(animal_sets[s] for s in test))
        expected = [s for s in original if not purged or not animal_sets[s] & held]
        assert train == expected and not set(train) & set(test)
        assert not set(genus.loc[train]) & set(genus.loc[test])
        shared_animals = set().union(*(animal_sets[s] for s in train)) & held
        shared_dates = (set().union(*(date_sets[s] for s in train))
                        & set().union(*(date_sets[s] for s in test)))
        assert len(shared_animals) == row.n_shared_animals
        assert len(shared_dates) == row.n_shared_dates
        if purged:
            assert not shared_animals and not shared_dates

    checks, max_distance_error, max_scale_error, max_dual_error = [], 0., 0., 0.
    with np.load(OUT / 'fold_parameters.npz', allow_pickle=False) as p, \
            np.load(OUT / 'inner_parameters.npz', allow_pickle=False) as ip, threadpool_limits(limits=1):
        names, families = p['annotation_names'].tolist(), p['family_names'].tolist()
        mapping = metadata.loc[names, 'family'].to_numpy()
        averaging = np.stack([(mapping == f)/np.sum(mapping == f) for f in families], axis=1)
        assert len(names) == 162 and len(families) == 149
        for row in folds.itertuples(index=False):
            prefix, train, test = f'f{row.parameter_row:03d}_', json.loads(row.train_ids_json), json.loads(row.test_ids_json)
            assert test == log2.index[genus.eq(row.fold_id)].tolist()
            audit(row, train, test, log2.index[~genus.eq(row.fold_id)].tolist())
            raw, target = log2.loc[train, names].to_numpy(), amplitudes.loc[train].to_numpy()
            mean, sd = p[prefix+'chemical_mean'], p[prefix+'chemical_sd']
            np.testing.assert_allclose(mean, raw.mean(axis=0), atol=1e-12)
            np.testing.assert_allclose(sd, raw.std(axis=0, ddof=1), atol=1e-12)
            x = ((raw-mean)/sd) @ averaging
            test_x = ((log2.loc[test, names].to_numpy()-mean)/sd) @ averaging
            np.testing.assert_allclose(x, p[prefix+'train_family'], atol=1e-12)
            training_mean = target.mean(axis=0)
            reconstructed = {'training_mean': np.tile(training_mean, (len(test), 1))}
            for model in ['ridge_shared', 'ridge_per_neuron']:
                reconstructed[model] = test_x @ p[prefix+model+'_coefficient'] + p[prefix+model+'_intercept']
            nonlinear = np.empty((len(test), len(NEURONS)))
            selected = pd.read_csv(OUT / 'selection.csv').query('parameter_row == @row.parameter_row and model == "rbf_ridge"').set_index('neuron')
            for j, neuron in enumerate(NEURONS):
                gamma, dual = p[prefix+'rbf_gamma'][j], p[prefix+'rbf_dual'][:, j]
                kernel = np.exp(-gamma * cdist(x, x, metric='sqeuclidean'))
                column_mean, grand_mean = kernel.mean(axis=0), kernel.mean()
                cross = np.exp(-gamma * cdist(test_x, x, metric='sqeuclidean'))
                centered_cross = cross-cross.mean(axis=1)[:, None]-column_mean[None]+grand_mean
                nonlinear[:, j] = centered_cross @ dual + training_mean[j]
                alpha = selected.loc[neuron, 'lambda_']
                expected_dual = (np.zeros(len(train)) if np.isinf(alpha) else np.linalg.solve(
                    kernel-column_mean[None]-column_mean[:, None]+grand_mean+len(train)*alpha*np.eye(len(train)),
                    target[:, j]-training_mean[j]))
                max_dual_error = max(max_dual_error, float(np.abs(expected_dual-dual).max()))
                np.testing.assert_allclose(expected_dual, dual, rtol=1e-8, atol=2e-9)
            reconstructed['rbf_ridge'] = nonlinear
            part = pred.loc[pred.parameter_row.eq(row.parameter_row)]
            for model, expected in reconstructed.items():
                actual = part.pivot(index='strain', columns='neuron', values=model).loc[test, NEURONS].to_numpy()
                error = float(np.abs(expected-actual).max())
                assert error < 1e-9
                checks.append(dict(scheme=row.scheme, fold_id=row.fold_id, model=model,
                                   n_values=actual.size, max_abs_error=error))
            for v in inner.loc[inner.parameter_row.eq(row.parameter_row)].itertuples(index=False):
                tr, va = json.loads(v.train_ids_json), json.loads(v.validation_ids_json)
                assert va == [s for s in train if genus[s] == v.inner_fold]
                audit(v, tr, va, [s for s in train if genus[s] != v.inner_fold])
                n = v.inner_parameter_row
                raw = log2.loc[tr, names].to_numpy()
                im, iss = ip['inner_chemical_mean'][n], ip['inner_chemical_sd'][n]
                err = max(float(np.abs(im-raw.mean(axis=0)).max()), float(np.abs(iss-raw.std(axis=0, ddof=1)).max()))
                max_scale_error = max(max_scale_error, err)
                assert err < 1e-11
                distance = pdist(((raw-im)/iss) @ averaging, metric='sqeuclidean')
                median = np.median(distance[distance > 1e-12])
                err = float(abs(median-ip['inner_distance_scale'][n]))
                max_distance_error = max(max_distance_error, err)
                assert err < 1e-8
        for scheme, frame in pred.groupby('scheme'):
            assert len(frame) == 106*13 and frame.groupby(['strain', 'neuron']).size().eq(1).all()
            assert not frame.isna().any().any()
            actual = frame.pivot(index='strain', columns='neuron', values='observed').loc[log2.index, NEURONS]
            np.testing.assert_allclose(actual, amplitudes, rtol=0., atol=1e-15)
    pd.DataFrame(checks).to_csv(OUT / 'prediction_reconstruction.csv', index=False)
    return dict(outer_partitions_checked=len(folds), inner_partitions_checked=len(inner),
        max_prediction_reconstruction_error=max(r['max_abs_error'] for r in checks),
        max_inner_scale_error=max_scale_error, max_training_distance_median_error=max_distance_error,
        max_independent_kernel_solve_error=max_dual_error, all_149_families_retained=True,
        all_13_raw_targets_and_106_strains_retained=True)


def draw_figures(predictions, summary):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})
    directory = OUT / 'figures'
    directory.mkdir(exist_ok=True)
    models = ['ridge_shared', 'ridge_per_neuron', 'rbf_ridge']
    limits = {}
    for neuron, frame in predictions.groupby('neuron'):
        lo = min(0., frame[['observed', *models]].min().min())
        hi = max(0., frame[['observed', *models]].max().max())
        padding = .06*max(hi-lo, .01)
        limits[neuron] = lo-padding, hi+padding
    checks = []
    with PdfPages(directory / 'all_oof_scatters.pdf') as atlas:
        for scheme in cm.SCHEMES:
            short = 'logo' if scheme == cm.SCHEMES[0] else 'logo_no_shared_animals'
            validation = 'Genus held out' if scheme == cm.SCHEMES[0] else 'Genus held out; no shared animals'
            for model in models:
                figure, axes = plt.subplots(4, 4, figsize=(12.2, 12.6), layout='constrained')
                figure.suptitle(LABELS[model]+'\n'+validation, fontsize=14)
                figure.supxlabel('Out-of-fold predicted amplitude (ΔF/F₀)', fontsize=12)
                figure.supylabel('Observed amplitude (ΔF/F₀)', fontsize=12)
                for ax, neuron in zip(axes.flat, NEURONS):
                    frame = predictions.loc[predictions.scheme.eq(scheme) & predictions.neuron.eq(neuron)]
                    lo, hi = limits[neuron]
                    ax.plot([lo, hi], [lo, hi], ls='--', lw=.85, color='#7d858c', zorder=0)
                    points = ax.scatter(frame[model], frame.observed, s=22, alpha=.72,
                        c=NEURON_COLORS[neuron], edgecolors='#3e4850', linewidths=.25)
                    ax.set(xlim=(lo, hi), ylim=(lo, hi), title=neuron)
                    ax.set_aspect('equal', adjustable='box')
                    ax.locator_params(axis='both', nbins=4)
                    offsets = np.asarray(points.get_offsets())
                    assert len(offsets) == 106 and not np.ma.getmaskarray(points.get_offsets()).any()
                    np.testing.assert_array_equal(offsets, frame[[model, 'observed']].to_numpy())
                    assert np.all((offsets >= lo) & (offsets <= hi))
                    checks.append(dict(scheme=scheme, model=model, neuron=neuron, n_points=106,
                        axis_min=lo, axis_max=hi, all_points_visible=True))
                for ax in list(axes.flat)[13:]:
                    ax.set_visible(False)
                for extension in ['png', 'pdf', 'svg']:
                    figure.savefig(directory / f'{model}_{short}.{extension}', dpi=160)
                atlas.savefig(figure)
                plt.close(figure)
    table = summary['neuron_performance']
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 7.), sharex=True, sharey=True, layout='constrained')
    styles = {'ridge_shared': ('#7d858c', 'o'), 'ridge_per_neuron': ('#397fa5', 'D'),
              'rbf_ridge': ('#c6753d', 's')}
    for ax, scheme in zip(axes, cm.SCHEMES):
        for offset, (model, (color, marker)) in zip([-.18, 0., .18], styles.items()):
            values = table.loc[table.scheme.eq(scheme) & table.model.eq(model)].set_index('neuron').loc[NEURONS]
            ax.scatter(100.*values.gain_over_mean, np.arange(13)+offset,
                       s=32, c=color, marker=marker, label=LABELS[model])
        ax.axvline(0., lw=.8, color='#8d969c', ls='--')
        ax.set(yticks=np.arange(13), yticklabels=NEURONS, ylim=(12.6, -.6))
        ax.set_title('Genus held out' if scheme == cm.SCHEMES[0] else 'Genus held out; no shared animals')
        ax.tick_params(axis='y', labelleft=True)
        ax.grid(axis='x', color='#edf0f2', lw=.5)
    axes[0].legend(loc='lower left', fontsize=8, frameon=False)
    fig.supxlabel('Reduction in held-out error versus training mean (%)', fontsize=11)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(directory / f'neuron_model_comparison.{extension}', dpi=180)
    plt.close(fig)
    pd.DataFrame(checks).to_csv(OUT / 'figure_checks.csv', index=False)


def write_report(summary, result, verification):
    lines = ['# Does model flexibility improve held-out amplitude prediction?', '',
        'All 106 strains, all 149 fixed measurement families (162 QC annotations), all 13 raw signed '
        'amplitude coordinates; no scaling of neural targets. Outer and inner source partitions are '
        'identical to the previous shared-penalty Ridge experiment. Both new models tune independently '
        'for each neuron using inner genus-held-out raw MSE.', '',
        '## Pooled raw-amplitude error', '',
        'Gain = 1 − model SSE / fold-training-mean SSE. Positive means lower error, negative means '
        'higher error. Strain-equal is primary; genus-equal gives each genus equal total evaluation weight.', '',
        '| Validation | Model | Strain-equal gain | Genus-equal gain |', '|---|---|---:|---:|']
    overall = summary['overall']
    for scheme in cm.SCHEMES:
        label = 'Genus held out' if scheme == cm.SCHEMES[0] else 'Genus held out; animals purged'
        for model in cm.MODELS:
            part = overall.loc[overall.scheme.eq(scheme) & overall.model.eq(model)].set_index('weighting')
            lines.append(f'| {label} | {LABELS[model]} | {part.loc["strain_equal", "gain_over_mean"]:.2%} '
                         f'| {part.loc["genus_equal", "gain_over_mean"]:.2%} |')
    lines += ['', '## Every neuron', '',
        'Each cell lists shared Ridge / per-neuron Ridge / RBF Ridge gain over the mean baseline.', '',
        '| Neuron | Genus held out | Animals purged |', '|---|---|---|']
    table = summary['neuron_performance']
    for neuron in NEURONS:
        values = []
        for scheme in cm.SCHEMES:
            part = table.loc[table.scheme.eq(scheme) & table.neuron.eq(neuron)].set_index('model')
            values.append(' / '.join(f'{part.loc[m, "gain_over_mean"]:.2%}' for m in cm.MODELS[1:]))
        lines.append(f'| {neuron} | {values[0]} | {values[1]} |')
    lines += ['', '## Checks and interpretation limits', '',
        f'- Reused and checked {len(result["folds"])} outer folds and {len(result["inner_audit"])} '
        'inner partitions; old shared-penalty choices, inner losses and predictions reproduced.',
        f'- All exported predictions independently reconstructed, maximum absolute difference '
        f'{verification["max_prediction_reconstruction_error"]:.3g}; kernel coefficients also '
        'checked against a direct centered-kernel solve.',
        '- Both new models include the exact training-mean fallback. All tuning is training-only; '
        'RBF bandwidth reference distances are refitted inside each inner training set.',
        '- Animal purging also removes shared dates and reduces outer training to 44–95 strains '
        '(inner minimum 11). Performance changes cannot be assigned separately to these effects.',
        '- Fixed neural templates, SNR gating and chemical QC remain conditional full-cohort '
        'representations. These results do not establish causal chemical effects or validate an '
        'end-to-end model from new raw animals. Families are measurement groups, not pathways.',
        '- This tests one nonlinear model and one relaxation of shared tuning. It does not rule '
        'out all nonlinear relationships. No further model search or Figure 4 replacement was performed.', '',
        '## Supporting figures and exports', '',
        '[All-neuron error comparison](figures/neuron_model_comparison.png). '
        '[Complete scatter PDF, three models × two schemes](figures/all_oof_scatters.pdf). '
        'Separate PNG/PDF/SVG scatters are in `figures/`. Each panel retains all 106 strains, '
        'zeros and extremes. x is outer-fold predicted amplitude, y is observed original amplitude, '
        'dashed line y=x. Per-neuron x/y ranges match across every model and validation scheme. '
        'No binning, clipping, selected examples or recalibration.', '',
        '`overall.csv`, `neuron_performance.csv`, `genus_performance.csv` and '
        '`strain_performance.csv` retain all error contributions. `selection.csv` and `tuning.csv.gz` '
        'retain every per-neuron hyperparameter and inner loss. `fold_parameters.npz` and '
        '`inner_parameters.npz` contain the saved raw-unit regression/kernel states, chemical '
        'scales, training family vectors and inner losses. See `PROTOCOL.md`, '
        '`verification.json` and `manifest.json` for method and execution evidence.']
    (OUT / 'REPORT.md').write_text('\n'.join(lines)+'\n')


def run():
    if (OUT / 'manifest.json').exists():
        raise FileExistsError('Completed comparison exists; do not silently overwrite or rerun it')
    OUT.mkdir(parents=True, exist_ok=True)
    started, clock = datetime.now(timezone.utc).isoformat(), time.perf_counter()
    previous_manifest = json.loads((BASE / 'manifest.json').read_text())
    for name, expected in previous_manifest['output_sha256'].items():
        assert digest(BASE / name) == expected, name
    paths, log2, metadata, amplitudes, cohort, membership, animals, dates = load_inputs()
    inputs = list(paths.values()) + [BASE / name for name in
        ['manifest.json', 'folds.csv', 'inner_audit.csv.gz', 'inner_losses.csv.gz', 'predictions.csv.gz']]
    input_hashes = {str(p.relative_to(ROOT)): digest(p) for p in inputs}
    for name, expected in previous_manifest['input_sha256'].items():
        assert digest(ROOT / name) == expected, name
    protected = list((ROOT / 'poster/figures/main').glob('*')) + list((ROOT / 'poster/notebooks').glob('*.ipynb'))
    protected += [ROOT / 'poster/poster_computation_guide.html', ROOT / 'poster/docs/captions.md',
                  ROOT / 'poster/docs/figure_catalogue.md'] + [p for p in BASE.rglob('*') if p.is_file()]
    protected_hashes = {str(p.relative_to(ROOT)): digest(p) for p in protected if p.is_file()}
    shutil.copy2(PROTOCOL, OUT / 'PROTOCOL.md')
    metadata.to_csv(OUT / 'feature_metadata.csv')
    amplitudes.to_csv(OUT / 'raw_amplitudes.csv')
    cohort.to_csv(OUT / 'cohort.csv')
    membership.to_csv(OUT / 'source_membership.csv', index=False)
    with threadpool_limits(limits=1):
        result = cm.run_comparison(log2, amplitudes, metadata, cohort.genus, animals, dates,
            pd.read_csv(BASE / 'folds.csv'), progress=lambda message: print(message, flush=True))
    reference_check = check_previous(result)
    for name in ['predictions', 'folds', 'inner_audit', 'selection', 'tuning']:
        filename = name+('.csv.gz' if name in ['predictions', 'inner_audit', 'tuning'] else '.csv')
        result[name].to_csv(OUT / filename, index=False)
    np.savez_compressed(OUT / 'fold_parameters.npz', **result['parameters'])
    np.savez_compressed(OUT / 'inner_parameters.npz', **result['inner_parameters'])
    summary = cm.summarize_predictions(result['predictions'])
    for name, values in summary.items():
        values.to_csv(OUT / (name+'.csv'), index=False)
    verification = {**reference_check, **verify_exports(log2, metadata, amplitudes, membership)}
    (OUT / 'verification.json').write_text(json.dumps(verification, indent=2)+'\n')
    draw_figures(result['predictions'], summary)
    write_report(summary, result, verification)
    for name, expected in {**input_hashes, **protected_hashes}.items():
        assert digest(ROOT / name) == expected, name
    code = [Path(__file__), PROTOCOL, ROOT / 'tests/poster/test_chemical_amplitude_models.py',
            ROOT / 'poster/scripts/explore_chemical_amplitude_ridge.py']
    code += [ROOT / f'poster/src/poster_analysis/{name}.py' for name in
        ['chemical_amplitude_models', 'chemical_amplitude_ridge', 'independent_global_score',
         'neural_decoding', 'constants', 'provenance']]
    manifest = dict(started_at_utc=started, finished_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.perf_counter()-clock, user_authorization=AUTHORIZATION,
        n_strains=106, n_genera=29, n_annotations=162, n_families=149, n_neurons=13,
        n_outer_folds=len(result['folds']), n_inner_folds=len(result['inner_audit']),
        lambda_grid=[float(v) if np.isfinite(v) else 'infinity' for v in cm.LAMBDAS],
        rbf_gamma_multipliers=cm.WIDTH_MULTIPLIERS.tolist(),
        rbf_gamma='multiplier / median positive training pairwise squared distance',
        target='all raw signed amplitude coordinates; no target scaling',
        chemical_preprocessing='training annotation sample z, then within-family mean; all 149 families',
        tuning='per-neuron pooled inner raw MSE; equal strains; stronger lambda then broader kernel on ties',
        input_sha256=input_hashes, code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code},
        protected_sha256=protected_hashes, inputs_unchanged=True, protected_files_unchanged=True,
        verification=verification,
        command='.pixi/envs/default/bin/python poster/scripts/compare_chemical_amplitude_models.py',
        versions=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                      matplotlib=matplotlib.__version__),
        c2c_archive=dict(succeeded=False, reason='Snapshot exceeds byte limits; narrow the workspace.',
            fallback='Direct authorization, protocol, local hashes and actual logs'))
    manifest['output_sha256'] = {str(p.relative_to(OUT)): digest(p) for p in sorted(OUT.rglob('*'))
        if p.is_file() and p.name != 'manifest.json'}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(summary['overall'].query('weighting == "strain_equal"')[
        ['scheme', 'model', 'gain_over_mean', 'gain_over_shared']].to_string(index=False), flush=True)
    print(f'Finished in {manifest["elapsed_seconds"]:.1f}s; saved to {OUT}', flush=True)


if __name__ == '__main__':
    run()
