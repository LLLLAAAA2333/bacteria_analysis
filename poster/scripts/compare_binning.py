"""Figure 1 supplement: directly fit 40 samples and compare with eight 5-s bins.

Run explicitly from this repository with ``pixi run python
poster/scripts/compare_binning.py``. This requested comparison reads reviewed
animal-mean caches, refits within animal-held-out folds, and saves its own figures
and tables. It does not execute or edit any notebook or regenerate the atlas.
"""
from pathlib import Path
import hashlib
import json
import sys
from datetime import datetime, timezone

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'poster/src'))
from poster_analysis.atlas import load_atlas_data
from poster_analysis.binning_comparison import (
    fit_binning_pair, template_comparison_tables, run_binning_loao,
    summarize_binning_errors,
)
from poster_analysis.constants import NEURONS, NEURON_COLORS
from poster_analysis.paths import prepared_response_path, report_path, figure_dir, table_dir
from poster_analysis.preparation import load_animal_inputs
from poster_analysis.style import apply_style, save_figure

# Fixed comparison settings; neither is selected using held-out prediction error.
SNR_THRESHOLD = .5
MIN_TRAIN_ANIMALS = 2
METHOD_COLORS = {1: '#2166AC', 5: '#BC6C35'}


def plot_template_comparison(curves, cells):
    """All requested neuron shapes, with the same normalization and y scale."""
    fig, axes = plt.subplots(3, 5, figsize=(12.5, 7.0), sharex=True, sharey=True,
                             layout='constrained')
    limit = np.nanmax(np.abs(curves[['template_1s', 'template_5s']].to_numpy())) * 1.1
    for ax, cell in zip(axes.flat, cells):
        selected = curves.loc[curves.cell.eq(cell)].sort_values('time_s')
        ax.axvspan(0, 10, color='#D8DEE5', alpha=.3, zorder=-2)
        ax.axhline(0, color='#8E9AAA', lw=.5, zorder=-1)
        ax.stairs(selected.template_5s.to_numpy()[::5], np.arange(0, 41, 5),
                  color=METHOD_COLORS[5], lw=1.5, baseline=None)
        ax.plot(selected.time_s, selected.template_1s, color=METHOD_COLORS[1], lw=1.7)
        ax.set(title=cell, xlim=(0, 40), ylim=(-limit, limit), xticks=[0, 10, 40])
        ax.title.set_color(NEURON_COLORS[cell])
        ax.title.set_fontweight('bold')
    for ax in list(axes.flat)[len(cells):]:
        ax.axis('off')
    fig.supxlabel('Time (s)')
    fig.supylabel('Template (RMS = 1)')
    handles = [Line2D([0], [0], color=METHOD_COLORS[s], lw=1.8,
                       label=label) for s, label in [(1, '1-s fit (40 samples)'), (5, '5-s fit (8 bins)')]]
    axes.flat[-2].legend(handles=handles, loc='center', frameon=False, fontsize=10)
    return fig


def plot_prediction_comparison(summary, cells):
    """Paired neuron means plus every available paired strain error difference."""
    cell_means = summary['cells'].reindex(cells)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.1), layout='constrained')
    for j, cell in enumerate(cells):
        means = cell_means.loc[cell]
        axes[0].plot([j - .13, j + .13], [means.mse_1s, means.mse_5s],
                     color='#687F99', lw=1.2, zorder=1)
        for seconds, offset in [(1, -.13), (5, .13)]:
            axes[0].scatter(j + offset, means[f'mse_{seconds}s'], color=METHOD_COLORS[seconds],
                            s=32, zorder=3)
        strains = summary['strains'].loc[summary['strains'].cell.eq(cell)].sort_values('sample_id')
        jitter = np.linspace(-.17, .17, len(strains))
        axes[1].scatter(j + jitter, strains.mse_1s_minus_5s, s=8, color='#8E9AAA',
                        alpha=.42, edgecolors='none', rasterized=True)
        axes[1].scatter(j, means.mse_1s_minus_5s, color='#26354A', s=36, zorder=3)
    axes[0].set(title='Prediction of held-out 1-s curves',
                ylabel=r'MSE ($(\Delta F/F_0)^2$)', ylim=(0, None))
    handles = [Line2D([0], [0], marker='o', ls='', color=METHOD_COLORS[s], label=label)
               for s, label in [(1, '1-s fit'), (5, '5-s fit')]]
    axes[0].legend(handles=handles, frameon=False, loc='upper left')
    axes[1].axhline(0, color='#687F99', lw=.8, ls='--', zorder=-1)
    # Retain every tail while separating the small changes around zero.
    axes[1].set_yscale('symlog', linthresh=.001)
    axes[1].set_yticks([-.1, -.01, -.001, 0, .001, .01],
                       ['−0.1', '−0.01', '−0.001', '0', '0.001', '0.01'])
    axes[1].set(title='Paired strain differences',
                ylabel=r'$\Delta$MSE: 1-s minus 5-s ($(\Delta F/F_0)^2$; symlog)')
    axes[1].legend(handles=[
        Line2D([0], [0], ls='', marker='o', color='#8E9AAA', label='Strain'),
        Line2D([0], [0], ls='', marker='o', color='#26354A', label='Equal-strain mean'),
    ], frameon=False, loc='best')
    for ax in axes:
        ax.set(xticks=np.arange(len(cells)), xticklabels=cells,
               xlabel='Neuron class', xlim=(-.6, len(cells) - .4))
        ax.tick_params(axis='x', rotation=45, labelsize=9)
    return fig


def main():
    apply_style()
    prepared = prepared_response_path(ROOT)
    atlas = load_atlas_data(prepared)
    if atlas['parameters']['min_animals'] != MIN_TRAIN_ANIMALS:
        raise ValueError('Comparison minimum differs from the current atlas')
    source_paths = {
        'animal_curves': ROOT / 'reports/population/exploration_20260929/tables/animal_curves.parquet',
        'animal_metrics': ROOT / 'reports/population/exploration_20260929/tables/animal_metrics.csv',
        'trial_curves': ROOT / 'reports/population/exploration_20260929/tables/trial_curves.parquet',
        'observations': report_path('response_structure', ROOT) / 'data/observations.parquet',
    }
    inputs = load_animal_inputs(source_paths['animal_curves'], source_paths['animal_metrics'],
                                source_paths['trial_curves'], source_paths['observations'], cells=NEURONS)
    raw, conditions, cells = inputs['raw'], np.asarray(inputs['conditions']), inputs['cells']
    np.testing.assert_array_equal(conditions, atlas['arrays']['conditions'])
    fits = fit_binning_pair(raw, conditions[:, 0], SNR_THRESHOLD, MIN_TRAIN_ANIMALS)
    # Validate the default fit against the published atlas before the new comparison.
    for key in ['means', 'counts', 'snr', 'templates', 'coefficients', 'reconstruction', 'eligible']:
        np.testing.assert_allclose(fits[5][key], atlas['arrays'][key], equal_nan=True,
                                   rtol=1e-12, atol=1e-14, err_msg=key)
    curves, shape_metrics = template_comparison_tables(fits, cells)
    errors = run_binning_loao(raw, inputs['animals'], conditions, cells,
                              SNR_THRESHOLD, MIN_TRAIN_ANIMALS,
                              progress=lambda text: print(text, flush=True))
    summary = summarize_binning_errors(errors)
    support, tables = figure_dir('supporting', ROOT), table_dir(ROOT)
    outputs = []
    frames = dict(templates=curves, shape_metrics=shape_metrics, loao_errors=errors,
                  loao_conditions=summary['conditions'], loao_strains=summary['strains'],
                  loao_cells=summary['cells'].reset_index())
    for name, frame in frames.items():
        path = tables / f'fig01_binning_{name}.csv'
        frame.to_csv(path, index=False)
        outputs.append(path)
    for fig, stem in [(plot_template_comparison(curves, cells), 'fig01_binning_template_comparison'),
                      (plot_prediction_comparison(summary, cells), 'fig01_binning_prediction_comparison')]:
        outputs.extend(save_figure(fig, support / stem))
        plt.close(fig)
    sources = pd.DataFrame([
        dict(role=role, path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for role, path in source_paths.items()
    ])
    sources.to_csv(tables / 'fig01_binning_sources.csv', index=False)
    caption = (
        'Figure 1 supplement. Template resolution and prediction of held-out animal responses. '
        'Templates are fitted separately for all 13 neuron classes by uncentred weighted '
        'rank-1 SVD, using the same complete 0–39 s animal-mean ΔF/F₀ curves, individual-SNR '
        'threshold 0.5 and minimum of two training animals per strain × acquisition-block '
        'condition. Strains have equal fit weights, divided equally among their retained '
        'blocks. Blue curves use all 40 samples; orange steps use eight consecutive 5-s '
        'means. Both templates have RMS=1; signs are aligned by their dot product for '
        'display only. Gray shading marks stimulation (0–10 s). All neuron classes are '
        'shown without selection.\n\n'
        'Both models predict the same 40 untouched samples of each held-out animal. The '
        'whole animal is excluded across all conditions and cells before re-estimating '
        'SNR, templates and condition coefficients. Each 5-s prediction is repeated five '
        'times without interpolation. The left panel pairs neuron-specific mean MSEs; '
        'the right panel shows every available paired strain difference and its '
        'equal-strain mean. Negative changes favor the 1-s fit. '
        'The right axis uses a symmetric logarithmic scale, linear within ±0.001 MSE; '
        'all finite strain differences, including the tails, remain visible. '
        'Errors are averaged '
        'equally over held-out animals, available blocks within strain, then strains. '
        'Below-threshold training conditions predict zero for both models; inadequate '
        'training coverage or unavailable predictions are excluded on common support. '
        f'{int(errors.scored.sum()):,} of {len(errors):,} observed animal–condition–neuron '
        'targets are scored; neuron-specific coverage is in fig01_binning_loao_cells.csv. '
        'Folds overlap and animals recur across strains; dots are descriptive, without '
        'independence-based confidence intervals or p values. This comparison measures '
        'prediction consequences of binning, not a percentage of noise removed.\n'
    )
    caption_path = tables / 'fig01_binning_caption.md'
    caption_path.write_text(caption)
    overall = summary['cells'][['mse_1s', 'mse_5s', 'mse_zero', 'mse_1s_minus_5s']].mean().to_dict()
    record = dict(
        executed_at_utc=datetime.now(timezone.utc).isoformat(),
        producer='poster/scripts/compare_binning.py', raw_shape=list(raw.shape),
        response_window_s=[0, 40], target_times_s=list(range(40)), stimulus_s=[0, 10],
        snr_threshold=SNR_THRESHOLD, min_training_animals=MIN_TRAIN_ANIMALS,
        snr_definition='P=mean_t(mu^2); V=mean_t(var_animal(ddof=1)); C=P-V/n; sqrt(max(C,0)/V)',
        snr_grid_s=1, fit_grids_s=[1, 5], target_grid_s=1,
        fit_weights='Equal strains, then equal retained condition blocks within strain',
        fit='Uncentred weighted SVD, RMS=1, largest-absolute time point positive',
        display_sign='Align the 1-s template to the expanded 5-s template by dot product only for plotting',
        prediction='Training condition coefficient times training template; no held-out coefficient fitting',
        expansion_5s='Repeat each native bin five times; no interpolation',
        prediction_figure_difference_scale=dict(type='symlog', linear_threshold_mse=.001),
        error_aggregation='Equal held-out animals, then blocks, then strains; overall equal neurons',
        n_observed=len(errors), n_scored=int(errors.scored.sum()),
        score_reasons=errors.score_reason.value_counts().to_dict(),
        overall_equal_neurons=overall, input_checks=inputs['metadata'],
        default_fit_matches_current_atlas=True,
        code_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in [Path(__file__), ROOT / 'poster/src/poster_analysis/preparation.py',
                                  ROOT / 'poster/src/poster_analysis/binning_comparison.py']},
        output_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in [*outputs, tables / 'fig01_binning_sources.csv', caption_path]},
    )
    (tables / 'fig01_binning_parameters.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    print('\nTemplate shapes:', flush=True)
    print(shape_metrics[['cell', 'shape_cosine', 'shape_rms_difference']].to_string(index=False))
    print('\nPaired held-out errors:', flush=True)
    print(summary['cells'].reindex(cells)[['n_strains', 'n_scored', 'mse_1s', 'mse_5s', 'mse_1s_minus_5s']].to_string())
    print('\nOverall equal-neuron MSE:', overall)
    print('Score support:', record['score_reasons'])
    return record


if __name__ == '__main__':
    main()
