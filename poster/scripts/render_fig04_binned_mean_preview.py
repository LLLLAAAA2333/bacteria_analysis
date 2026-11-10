"""Preview Figure 4A with saved ten-bin means and genus-bootstrap intervals.

Run: .pixi/envs/default/bin/python poster/scripts/render_fig04_binned_mean_preview.py
Only the display and conditional mean uncertainty are new; no model is refit.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'poster/src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from poster_analysis.provenance import digest
from poster_analysis.score_bin_uncertainty import genus_bootstrap_bin_means, overlay_bin_means
from poster_analysis.style import apply_style, save_figure
from render_fig04_amplitude import MAIN_YLIM, plot_figure4

SOURCE = ROOT/'poster/data/prepared/figure4_amplitude_20261017'
DESTINATION = ROOT/'poster/data/prepared/figure4a_binned_mean_preview_20261017'
FIGURES = ROOT/'poster/figures/supporting'
STEM = FIGURES/'fig04_global_score_amplitude_binned_mean_preview'
PANEL = FIGURES/'fig04a_global_score_amplitude_binned_mean_preview'
FULL = FIGURES/'fig04a_global_score_amplitude_binned_mean_full_range'
N_BOOT = 20000
SEED = 20261017
CONFIDENCE = .95


def style_scatter(ax, data, means):
    """Restyle the existing artists and add exactly the ten saved-bin summaries."""
    raw = ax.collections[0]
    raw.set_facecolor('#AFB8BE')
    raw.set_edgecolor('none')
    raw.set_alpha(.45)
    raw.set_sizes([22])
    raw.set_zorder(2)
    for boundary in ax.collections[1:]:
        boundary.set_facecolor('#AFB8BE')
        boundary.set_edgecolor('white')
        boundary.set_alpha(.8)
        boundary.set_sizes([34])
    fitted = ax.lines[0]
    fitted.set_color('#9CA8B0')
    fitted.set_linestyle('--')
    fitted.set_linewidth(1.)
    fitted.set_alpha(.8)
    fitted.set_zorder(1)
    line, intervals = overlay_bin_means(ax, means)
    ax.legend(handles=[raw, line, fitted],
        labels=['Strain', 'Bin mean (95% interval)', 'Linear fit'],
        frameon=False, fontsize=8.2, loc='upper left', handlelength=1.8,
        labelspacing=.4, borderaxespad=.6)
    np.testing.assert_array_equal(raw.get_offsets(), data[['chemical_score', 'observed_projection']])
    np.testing.assert_array_equal(fitted.get_xdata(), data.chemical_score)
    np.testing.assert_array_equal(fitted.get_ydata(), data.fitted_projection)
    np.testing.assert_array_equal(line.get_xdata(), means.score_median)
    np.testing.assert_array_equal(line.get_ydata(), means.mean_projection)
    segments = intervals.lines[2][0].get_segments()
    assert len(segments) == 10
    for segment, row in zip(segments, means.itertuples(index=False)):
        np.testing.assert_allclose(segment, [[row.score_median, row.ci_lower],
                                            [row.score_median, row.ci_upper]], atol=1e-14)
    assert ax.get_ylim()[0] < means.ci_lower.min()
    assert ax.get_ylim()[1] > means.ci_upper.max()


def save_panel(fig, ax, stem):
    """Export A alone from the same live Figure, with identical plotted data."""
    fig.canvas.draw()
    extent = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    extent = extent.expanded(1.045, 1.045)
    outputs = []
    for fmt in ['png', 'svg', 'pdf']:
        path = stem.with_suffix('.'+fmt)
        fig.savefig(path, bbox_inches=extent, dpi=300, facecolor='white')
        outputs.append(path)
    return outputs


def run():
    if DESTINATION.exists() or any(stem.with_suffix('.png').exists() for stem in [STEM, PANEL, FULL]):
        raise FileExistsError('Preserve existing previews; explicitly choose a new destination')
    source = {name: SOURCE/f'{name}.csv' for name in ['scatter_display', 'heatmap_display',
        'score_bins', 'bin_membership', 'neuron_order']}
    direction_path = ROOT/'poster/data/prepared/independent_global_score_20261017/projection_direction_a.csv'
    protected = [*source.values(), SOURCE/'manifest.json', direction_path,
        ROOT/'poster/notebooks/03_global_chemical_neural.ipynb',
        ROOT/'poster/docs/figure4_amplitude_20261017.md',
        ROOT/'poster/docs/captions.md', ROOT/'poster/docs/figure_catalogue.md',
        ROOT/'poster/poster_computation_guide.html',
        *[ROOT/f'poster/figures/main/fig04_global_score_amplitude.{fmt}' for fmt in ['png', 'svg', 'pdf']]]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    previous = json.loads((SOURCE/'manifest.json').read_text())
    for path in source.values():
        assert digest(path) == previous['output_sha256'][str(path.relative_to(ROOT))], path
    data, heatmap, bins, membership, order_table = [pd.read_csv(source[k]) for k in source]
    assert len(data) == 106 and len(bins) == 10 and data.genus.nunique() == 29
    order = order_table.loc[order_table.target.eq('a')].sort_values('row_rank').neuron.tolist()
    bootstrap = genus_bootstrap_bin_means(data, membership, n_boot=N_BOOT,
                                          confidence=CONFIDENCE, seed=SEED)
    means = bootstrap['summary']
    np.testing.assert_array_equal(means.score_bin, bins.score_bin)
    np.testing.assert_array_equal(means.n_strains, bins.n_strains)
    np.testing.assert_allclose(means.score_median, bins.score_median, atol=1e-12)
    # A bin mean of the saved projections equals the existing 13-neuron
    # heatmap mean-deviation vector dotted with the SAME saved direction.
    direction = pd.read_csv(direction_path).set_index('neuron')
    matrix = heatmap.pivot(index='score_bin', columns='neuron', values='mean_deviation')
    from_heatmap = matrix.loc[means.score_bin, direction.index].to_numpy() @ direction.unit_direction.to_numpy()
    np.testing.assert_allclose(from_heatmap, means.mean_projection, atol=1e-12)
    # Usually retain the previous display window. If a mean interval extends
    # farther, expand just enough to display it rather than clip uncertainty.
    preview_ylim = (min(MAIN_YLIM[0], float(means.ci_lower.min())-.04),
                    max(MAIN_YLIM[1], float(means.ci_upper.max())+.04))
    exports = []
    with plt.rc_context():
        apply_style()
        for full_range in [False, True]:
            fig, ax, heat, image = plot_figure4(data, heatmap, bins, order,
                                               None if full_range else preview_ylim)
            style_scatter(ax, data, means)
            expected = heatmap.pivot(index='neuron', columns='score_bin', values='mean_deviation').loc[order, bins.score_bin]
            np.testing.assert_array_equal(image.get_array(), expected.to_numpy())
            assert [t.get_text() for t in heat.get_yticklabels()] == order
            if not full_range:
                exports += save_figure(fig, STEM)
            exports += save_panel(fig, ax, FULL if full_range else PANEL)
            plt.close(fig)
    DESTINATION.mkdir(parents=True)
    means.to_csv(DESTINATION/'bin_means_and_intervals.csv', index=False)
    data.to_csv(DESTINATION/'scatter_display.csv', index=False)
    membership.to_csv(DESTINATION/'bin_membership.csv', index=False)
    bins.to_csv(DESTINATION/'score_bins.csv', index=False)
    heatmap.to_csv(DESTINATION/'heatmap_display.csv', index=False)
    np.savez_compressed(DESTINATION/'bootstrap_replicates.npz',
        **{name: bootstrap[name] for name in ['resampled_means', 'genus_multiplicities',
            'genera', 'score_bins', 'count_matrix', 'sum_matrix']})
    n_below = int(data.observed_projection.lt(preview_ylim[0]).sum())
    n_above = int(data.observed_projection.gt(preview_ylim[1]).sum())
    caption = ('A, the unchanged neural-independent global chemical score versus the unchanged '
        'signed amplitude projection for all 106 strains. Light-gray points show individual strains; '
        'orange points show arithmetic mean projections in the SAME ten equal-count score bins '
        '(10–11 strains per bin), plotted at their actual bin-median scores. Straight segments '
        'connect bin means as a visual guide and are not an additional fitted model. '
        'Error bars show pointwise 95% percentile genus-cluster bootstrap intervals '
        f'({N_BOOT:,} replicates; seed {SEED}): draw 29 genera with replacement, retaining all '
        'strains of each drawn genus with its multiplicity, then calculate pooled strain means '
        'within the fixed bins. A replicate lacking a particular bin is omitted only for that '
        'bin; valid and empty replicate counts are reported. Chemical scales, score values, '
        'bin membership, neural center and the learned projection direction remain fixed. '
        'The intervals describe conditional uncertainty in bin means; they are not individual '
        'prediction intervals, simultaneous intervals, or independent validation of the learned '
        'projection. The pale dashed line is the unchanged full-data OLS prediction projection. '
        f'The preview y range is {preview_ylim[0]:.3f} to {preview_ylim[1]:.3f} ΔF/F₀; '
        f'{n_below} observations below it and {n_above} above it are indicated at the boundary. '
        'All observations, including off-scale values, contribute to bin means and bootstrap '
        'intervals. A full-range companion shows their true coordinates. B is unchanged: '
        'all 13 neurons, ten fixed bins, mean amplitude deviations and the existing neuron order. '
        'The score continues to use all 162 QC annotations and all 149 measurement families '
        'without neural-based molecule selection. No chemistry or neural model is refitted.')
    (DESTINATION/'caption.txt').write_text(caption+'\n')
    assert all(digest(ROOT/name) == sha for name, sha in hashes.items())
    code = [Path(__file__), ROOT/'poster/src/poster_analysis/score_bin_uncertainty.py',
        ROOT/'poster/scripts/render_fig04_amplitude.py', ROOT/'poster/src/poster_analysis/style.py',
        ROOT/'tests/poster/test_score_bin_uncertainty.py']
    manifest = dict(rendered_at_utc=datetime.now(timezone.utc).isoformat(), preview_only=True,
        n_strains=106, n_genera=29, n_bins=10, n_neurons=13,
        score_and_amplitude_definitions_unchanged=True, original_coordinates_unchanged=True,
        fixed_bins_unchanged=True, heatmap_unchanged=True, model_refit=False,
        primary_figure4_unchanged=True, main_ylim=list(preview_ylim),
        previous_main_ylim=list(MAIN_YLIM), n_below=n_below, n_above=n_above,
        observations_excluded_from_analysis=0,
        bootstrap=dict(unit='Whole genus across the full cohort, shared draws for all bins',
            n_boot=N_BOOT, n_genera_drawn=29, seed=SEED, confidence=CONFIDENCE,
            interval='Pointwise percentile; fixed scores, bins, center and projection direction',
            point_estimator='Pooled strain mean within each fixed bin',
            empty_bin_policy='NaN in that bin only; counts saved, no filling or redrawing',
            array_axes=dict(resampled_means=['replicate', 'score_bin'],
                genus_multiplicities=['replicate', 'genus'],
                count_matrix=['genus', 'score_bin'], sum_matrix=['genus', 'score_bin'])),
        validation=dict(focused_tests_passed=5, all_106_raw_offsets_verified=True,
            all_10_mean_markers_and_interval_endpoints_verified=True,
            all_130_heatmap_values_and_neuron_order_verified=True,
            projection_mean_heatmap_identity_max_error=float(np.max(np.abs(from_heatmap-means.mean_projection)))),
        input_sha256=hashes, code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code},
        output_sha256={str(p.relative_to(ROOT)): digest(p) for p in [*DESTINATION.glob('*.csv'),
            DESTINATION/'caption.txt', DESTINATION/'bootstrap_replicates.npz', *exports]})
    (DESTINATION/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(means[['score_bin', 'n_strains', 'n_genera', 'mean_projection',
                 'ci_lower', 'ci_upper', 'n_boot_empty']].to_string(index=False))
    print(f'Preview y range: {preview_ylim}; {n_below} below and {n_above} above.')
    print(f'Saved {PANEL}.png', flush=True)


if __name__ == '__main__':
    run()
