"""Assemble current Figure 4 from saved independent-score amplitude results.

    .pixi/envs/default/bin/python poster/scripts/render_fig04_amplitude.py

MAIN_YLIM controls the display only. All observations remain in the fitted
line and observed bin means; off-scale values get boundary markers.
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

from poster_analysis.constants import NEURONS
from poster_analysis.provenance import digest
from poster_analysis.style import apply_style, save_figure

MAIN_YLIM = (-.8, .9)
DESTINATION = ROOT/'poster/data/prepared/figure4_amplitude_20261017'
MAIN = ROOT/'poster/figures/main/fig04_global_score_amplitude'
FULL = ROOT/'poster/figures/supporting/fig04_global_score_amplitude_full_range'
REPORT = ROOT/'poster/docs/figure4_amplitude_20261017.md'


def plot_figure4(data, summary, bins, order, ylim=None):
    """Same chemical score in a numeric scatter and a quantile-bin heatmap."""
    fig = plt.figure(figsize=(14., 5.4), layout='constrained')
    grid = fig.add_gridspec(1, 3, width_ratios=[1., 1.25, .04], wspace=.12)
    scatter, heat, cax = [fig.add_subplot(grid[0, i]) for i in range(3)]
    scatter.scatter(data.chemical_score, data.observed_projection, s=30, color='#70858F',
                    alpha=.85, edgecolor='white', linewidth=.45, zorder=3)
    scatter.plot(data.chemical_score, data.fitted_projection, color='#35464F', lw=1.5, zorder=2)
    scatter.axhline(0, color='#D6DDE0', lw=.7, zorder=0)
    if ylim is None:
        yy = data[['observed_projection', 'fitted_projection']].to_numpy()
        pad = .08*np.ptp(yy)
        ylim = (yy.min()-pad, yy.max()+pad)
    scatter.set(ylim=ylim, xlabel='Global chemical score', ylabel='Amplitude projection (ΔF/F₀)')
    scatter.margins(x=.06)
    scatter.grid(axis='y', color='#EDF0F2', lw=.6)
    notes = []
    for mask, boundary, marker, label in [
        (data.observed_projection.lt(ylim[0]), ylim[0], 'v', 'below'),
        (data.observed_projection.gt(ylim[1]), ylim[1], '^', 'above')]:
        if mask.any():
            scatter.scatter(data.loc[mask, 'chemical_score'], np.full(int(mask.sum()), boundary),
                marker=marker, s=42, color='#70858F', edgecolor='white', linewidth=.45,
                clip_on=False, zorder=5)
            notes.append(f'{int(mask.sum())} {label} range')
    if notes:
        scatter.text(.98, .025, '; '.join(notes), transform=scatter.transAxes,
                     ha='right', va='bottom', fontsize=9, color='#4C5357')
    matrix = summary.pivot(index='neuron', columns='score_bin', values='mean_deviation').loc[order, bins.score_bin]
    limit = float(np.abs(matrix.to_numpy()).max())
    image = heat.imshow(matrix, cmap='RdBu_r', vmin=-limit, vmax=limit,
                        aspect='auto', interpolation='nearest')
    labels = [f'{r.score_median:.2f}\n(n={int(r.n_strains)})' for r in bins.itertuples(index=False)]
    heat.set(xticks=np.arange(len(bins)), xticklabels=labels,
             yticks=np.arange(len(order)), yticklabels=order,
             xlabel='Global chemical score (bin median)')
    heat.tick_params(axis='x', labelsize=8, length=0, pad=6)
    heat.tick_params(axis='y', labelsize=10, length=0)
    colorbar = fig.colorbar(image, cax=cax)
    colorbar.set_label('Mean amplitude deviation (ΔF/F₀)', fontsize=10)
    colorbar.ax.tick_params(labelsize=9)
    for ax, letter in [(scatter, 'A'), (heat, 'B')]:
        ax.text(-.12, 1.02, letter, transform=ax.transAxes, fontsize=14, weight='bold')
    fig.suptitle('Global chemical score and neural amplitude', fontsize=15, weight='bold')
    return fig, scatter, heat, image


def run():
    if DESTINATION.exists() or MAIN.with_suffix('.png').exists() or REPORT.exists():
        raise FileExistsError('Preserve an existing assembly; explicitly choose a new destination')
    score_root = ROOT/'poster/data/prepared/independent_global_score_20261017'
    bin_root = ROOT/'poster/data/prepared/independent_global_score_amplitude_binned10_20261017'
    score_manifest = json.loads((score_root/'manifest.json').read_text())
    bin_manifest = json.loads((bin_root/'manifest.json').read_text())
    source = dict(scatter=score_root/'display_a.csv', summary=bin_root/'neural_summary_a.csv',
        bins=bin_root/'score_bins.csv', order=bin_root/'neuron_order.csv', membership=bin_root/'bin_membership.csv')
    for key, path in source.items():
        manifest = score_manifest if key == 'scatter' else bin_manifest
        assert digest(path) == manifest['output_sha256'][str(path.relative_to(ROOT))], path
    protected = [*source.values(), score_root/'manifest.json', bin_root/'manifest.json',
                 ROOT/'poster/notebooks/03_global_chemical_neural.ipynb']
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    data, summary, bins, order_table, membership = [pd.read_csv(source[k]) for k in source]
    order = order_table.loc[order_table.target.eq('a')].sort_values('row_rank').neuron.tolist()
    assert len(data) == 106 and data.strain.is_unique and len(order) == 13 and set(order) == set(NEURONS)
    np.testing.assert_allclose(membership.set_index('strain').loc[data.strain, 'chemical_score'], data.chemical_score, atol=1e-12)
    assert bins.n_strains.sum() == 106 and len(bins) == 10
    display = data.copy()
    display['below_main_range'] = data.observed_projection.lt(MAIN_YLIM[0])
    display['above_main_range'] = data.observed_projection.gt(MAIN_YLIM[1])
    clipped = display.loc[display.below_main_range | display.above_main_range,
        ['strain', 'genus', 'chemical_score', 'observed_projection', 'below_main_range', 'above_main_range']].copy()
    clipped['marker_y'] = np.where(clipped.below_main_range, MAIN_YLIM[0], MAIN_YLIM[1])
    assert set(clipped.strain).issubset(set(membership.strain))
    n_below, n_above = int(display.below_main_range.sum()), int(display.above_main_range.sum())
    exports = []
    with plt.rc_context():
        apply_style()
        for stem, limits in [(MAIN, MAIN_YLIM), (FULL, None)]:
            fig, scatter, heat, image = plot_figure4(data, summary, bins, order, limits)
            np.testing.assert_array_equal(scatter.collections[0].get_offsets(), data[['chemical_score', 'observed_projection']])
            np.testing.assert_array_equal(scatter.lines[0].get_xdata(), data.chemical_score)
            np.testing.assert_array_equal(scatter.lines[0].get_ydata(), data.fitted_projection)
            expected = summary.pivot(index='neuron', columns='score_bin', values='mean_deviation').loc[order, bins.score_bin]
            np.testing.assert_array_equal(image.get_array(), expected.to_numpy())
            assert [t.get_text() for t in heat.get_yticklabels()] == order
            if limits is not None:
                np.testing.assert_allclose(scatter.get_ylim(), limits, atol=0)
                masks = [display.below_main_range, display.above_main_range]
                collections = iter(scatter.collections[1:])
                for mask, boundary in zip(masks, limits):
                    if mask.any():
                        marker = next(collections)
                        np.testing.assert_array_equal(marker.get_offsets(), np.column_stack([
                            data.loc[mask, 'chemical_score'], np.full(int(mask.sum()), boundary)]))
            else:
                assert len(scatter.collections) == 1
                assert scatter.get_ylim()[0] < data.observed_projection.min()
            exports += save_figure(fig, stem)
            plt.close(fig)
    DESTINATION.mkdir(parents=True)
    display.to_csv(DESTINATION/'scatter_display.csv', index=False)
    clipped.to_csv(DESTINATION/'offscale_points.csv', index=False)
    summary.to_csv(DESTINATION/'heatmap_display.csv', index=False)
    bins.to_csv(DESTINATION/'score_bins.csv', index=False)
    membership.to_csv(DESTINATION/'bin_membership.csv', index=False)
    order_table.to_csv(DESTINATION/'neuron_order.csv', index=False)
    short = (f'A, the neural-independent global chemical score versus the projection of signed neural amplitude a '
        f'in all 106 strains. The display window is −0.8 to 0.9 ΔF/F₀; {n_below} lower-range observations are '
        f'marked by downward triangles at their true chemical scores. All observations remain in the fit and heatmap. '
        'B, observed amplitude means in ten equal-count score bins (10–11 strains), minus each neuron’s full-cohort mean. '
        'All 13 neurons are ordered by descending Spearman trend across bin means. The line and heatmap are descriptive.')
    full = (short+' The chemical score uses all 162 QC annotations: training-standardized log₂ concentrations are '
        'averaged within each of 149 measurement families and then equally across families; no neural feature '
        'selection is used. The plotted amplitude projection is (a − mean(a)) dotted with the unit-length saved '
        '13-neuron OLS slope vector, and the line projects saved OLS predictions. Its positive slope follows '
        'from this learned direction and is not independent predictive evidence. The axis restriction changes '
        'display only: no observation is removed from fitting, centering, binning, or validation. A full-range '
        'companion retains all actual coordinates. Heatmap columns show bin medians at equal width despite '
        'unequal score ranges; ties in neuron trend use original neuron order. No per-strain unit normalization, '
        'row SD scaling, smoothing, or heatmap color clipping is applied. Signs follow the existing templates '
        'and zeros include SNR-gated values. This assembly performs no refitting or new statistical testing.')
    (DESTINATION/'caption_short.txt').write_text(short+'\n')
    (DESTINATION/'caption_full.txt').write_text(full+'\n')
    REPORT.write_text('\n'.join([
        '# 当前 Figure 4：独立 global score 与 amplitude', '',
        f'![Figure 4]({MAIN}.png)', '',
        '2026-10-17。按研究者要求将 amplitude 散点和已选定的 10 箱、13 神经元趋势热图合并为当前 Figure 4。', '',
        '- 两面板使用同一个独立于神经数据的全 QC score：162 个注释，149 个测量 family 等权。',
        f'- A 的纵轴显示范围为 {MAIN_YLIM[0]} 到 {MAIN_YLIM[1]} ΔF/F₀；{n_below} 个点低于下界、{n_above} 个点高于上界。三角标记保留它们的真实 score 横坐标。',
        '- 纵轴收紧只影响展示。全部 106 株仍用于原拟合、投影中心、分箱均值和留出验证；没有按此窗口删除数据或重新拟合。',
        '- B 保留全部 13 个神经元、10 个等样本量箱及原有 Spearman 趋势排序。颜色仍为箱均值减该神经元全体均值，保留 ΔF/F₀ 单位。',
        '- 神经投影方向从数据学习，其正拟合斜率由构造决定；此图不替代留出预测检查。', '',
        f'[完整纵轴支持图]({FULL}.png) · [所有超界点及真实数值]({DESTINATION}/offscale_points.csv) · [原拟合及验证]({ROOT}/poster/docs/independent_global_score_results_20261017.md)', '',
        '## English caption', '', full, '']))
    assert all(digest(ROOT/name) == sha for name, sha in hashes.items())
    code = [Path(__file__), ROOT/'poster/src/poster_analysis/style.py', ROOT/'poster/src/poster_analysis/constants.py']
    manifest = dict(rendered_at_utc=datetime.now(timezone.utc).isoformat(), current_figure4=str(MAIN.relative_to(ROOT)),
        n_strains=106, n_neurons=13, n_bins=10, primary_target='Signed amplitude a, delta F/F0',
        independent_global_score=True, n_annotations=162, n_families=149, main_ylim=list(MAIN_YLIM),
        n_below=n_below, n_above=n_above, observations_excluded_from_analysis=0, refit=False,
        boundary_markers='True chemical score, triangle at display boundary; original y stored in offscale_points.csv',
        input_sha256=hashes, code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code},
        output_sha256={str(p.relative_to(ROOT)): digest(p) for p in [*DESTINATION.glob('*.csv'),
            DESTINATION/'caption_short.txt', DESTINATION/'caption_full.txt', REPORT, *exports]})
    (DESTINATION/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(f'Figure 4: all 106 points retained, {n_below} below and {n_above} above main display range.')
    print('Scatter coordinates, saved line, boundary markers and all 130 heatmap cells verified.')
    print(f'Saved {MAIN}.png')


if __name__ == '__main__':
    run()
