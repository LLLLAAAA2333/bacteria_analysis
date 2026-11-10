"""Remove bin summaries from the saved global/chemical-PC comparison.

Run: .pixi/envs/default/bin/python poster/scripts/render_chemical_pca_raw_scatter.py
This is a display-only change: all coordinates, fits and limits are reused.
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
from poster_analysis.style import apply_style, save_figure

SOURCE = ROOT/'poster/data/prepared/chemical_pca_amplitude_20261017'
DESTINATION = ROOT/'poster/data/prepared/chemical_pca_amplitude_raw_display_20261017'
STEM = ROOT/'poster/figures/supporting/fig04a_chemical_pca_amplitude_raw_scatter'
FULL = ROOT/'poster/figures/supporting/fig04a_chemical_pca_amplitude_raw_scatter_full_range'
AXES = ['global', 'PC1', 'PC2']


def plot_raw_comparison(data, variance_ratios, ylim):
    """All 106 original points and the saved OLS line in each of three panels."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), sharey=True)
    fig.subplots_adjust(left=.055, right=.99, bottom=.14, top=.77, wspace=.12)
    titles = ['Global score', f'PC1 ({variance_ratios[0]:.1%} chemical variance)',
              f'PC2 ({variance_ratios[1]:.1%} chemical variance)']
    for ax, name, title in zip(axes, AXES, titles):
        frame = data.loc[data.axis.eq(name)]
        assert len(frame) == 106 and frame.strain.is_unique
        points = ax.scatter(frame.chemical_score, frame.observed_projection,
            s=28, color='#70858F', alpha=.75, edgecolor='white', linewidth=.35, zorder=3)
        ordered = frame.sort_values(['chemical_score', 'strain'])
        line, = ax.plot(ordered.chemical_score, ordered.fitted_projection,
                       color='#35464F', lw=1.5, zorder=2)
        ax.axhline(0, color='#D6DDE0', lw=.7, zorder=0)
        ax.grid(axis='y', color='#EDF0F2', lw=.6)
        ax.set(title=title, xlabel='Global chemical score' if name == 'global' else f'{name} score', ylim=ylim)
        ax.margins(x=.06)
        notes, boundary_count = [], 0
        for mask, boundary, marker, word in [
            (frame.observed_projection.lt(ylim[0]), ylim[0], 'v', 'below'),
            (frame.observed_projection.gt(ylim[1]), ylim[1], '^', 'above')]:
            if mask.any():
                artist = ax.scatter(frame.loc[mask, 'chemical_score'], np.full(int(mask.sum()), boundary),
                    marker=marker, s=36, color='#70858F', edgecolor='white', linewidth=.4,
                    alpha=.8, clip_on=False, zorder=4)
                np.testing.assert_array_equal(artist.get_offsets(), np.column_stack([
                    frame.loc[mask, 'chemical_score'], np.full(int(mask.sum()), boundary)]))
                boundary_count += 1
                notes.append(f'{int(mask.sum())} {word} range')
        if notes:
            ax.text(.98, .025, '; '.join(notes), transform=ax.transAxes,
                    ha='right', va='bottom', fontsize=9, color='#4C5357')
        np.testing.assert_array_equal(points.get_offsets(), frame[['chemical_score', 'observed_projection']])
        np.testing.assert_array_equal(line.get_xdata(), ordered.chemical_score)
        np.testing.assert_array_equal(line.get_ydata(), ordered.fitted_projection)
        # Only raw points, optional boundary points, fit and zero reference.
        assert len(ax.collections) == 1+boundary_count
        assert len(ax.lines) == 2 and len(ax.containers) == 0
    axes[0].set_ylabel('Fixed amplitude projection (ΔF/F₀)')
    fig.suptitle('Chemical axes and neural amplitude', y=.98, fontsize=16, weight='bold')
    fig.legend(handles=[points, line], labels=['Strain', 'Linear fit'],
        loc='upper center', bbox_to_anchor=(.5, .925), ncol=2, frameon=False, fontsize=10)
    return fig


def run():
    if DESTINATION.exists() or any(s.with_suffix('.png').exists() for s in [STEM, FULL]):
        raise FileExistsError('Preserve existing results; choose a new destination explicitly')
    source = [SOURCE/'manifest.json', SOURCE/'scatter_display.csv', SOURCE/'comparison_summary.csv']
    protected = [*source, ROOT/'poster/notebooks/03_global_chemical_neural.ipynb',
        ROOT/'poster/docs/captions.md', ROOT/'poster/docs/figure_catalogue.md',
        ROOT/'poster/poster_computation_guide.html',
        *[ROOT/f'poster/figures/main/fig04_global_score_amplitude.{fmt}' for fmt in ['png', 'svg', 'pdf']]]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    previous = json.loads(source[0].read_text())
    for path in source[1:]:
        assert digest(path) == previous['output_sha256'][str(path.relative_to(ROOT))]
    data = pd.read_csv(source[1])
    assert data.groupby('axis').size().to_dict() == {'global': 106, 'PC1': 106, 'PC2': 106}
    assert set(data.axis) == set(AXES) and len(data) == 318
    y = data.pivot(index='strain', columns='axis', values='observed_projection')
    np.testing.assert_array_equal(y['global'], y.PC1)
    np.testing.assert_array_equal(y['global'], y.PC2)
    exports = []
    with plt.rc_context():
        apply_style()
        for stem, limits in [(STEM, previous['preview_ylim']), (FULL, previous['full_ylim'])]:
            fig = plot_raw_comparison(data, previous['pca']['explained_variance_ratio'], limits)
            exports += save_figure(fig, stem)
            plt.close(fig)
    DESTINATION.mkdir(parents=True)
    # Byte copies preserve every saved coordinate and statistic exactly.
    for path in source[1:]:
        (DESTINATION/path.name).write_bytes(path.read_bytes())
    caption = ('All 106 strains in each panel. The x axes are the unchanged global chemical score, '
        'chemical PC1 and chemical PC2; all 149 fixed measurement families and 162 QC annotations '
        'remain in the chemical construction. PCA uses chemical centering only, with components '
        'fixed by descending chemical variance and signs determined by chemical loadings. '
        'All panels use the same unchanged saved Figure 4A signed amplitude projection, in ΔF/F₀. '
        'Points are individual strains; lines are the unchanged full-data OLS fits, retaining all '
        'observations. No bin means, bin-connecting lines, error bars or smoothing are displayed. '
        'The shared y limits are identical to the preceding PCA comparison. Off-scale observations '
        'are marked at the boundary at their true x coordinates, with a full-range companion '
        'showing all original coordinates. The saved neural direction was fitted to the global '
        'score; these scatterplots are descriptive. Original 13-neuron leaveout comparisons '
        'remain in the unchanged source analysis. No model or PCA is refitted by this renderer.')
    (DESTINATION/'caption.txt').write_text(caption+'\n')
    assert all(digest(ROOT/name) == sha for name, sha in hashes.items())
    codes = [Path(__file__), ROOT/'poster/src/poster_analysis/style.py']
    manifest = dict(rendered_at_utc=datetime.now(timezone.utc).isoformat(), display_only=True,
        axes=AXES, n_strains_per_panel=106, n_panels=3, n_families=149,
        bin_summaries=False, error_bars=False, smoothing=False, refit=False,
        coordinates_and_fitted_values_unchanged=True, analysis_inputs_unchanged=True,
        preview_ylim=previous['preview_ylim'], full_ylim=previous['full_ylim'],
        validation=dict(all_318_scatter_offsets_verified=True, all_saved_fit_values_verified=True,
            shared_y_verified=True, absence_of_bin_and_errorbar_artists_verified=True),
        input_sha256=hashes, code_sha256={str(p.relative_to(ROOT)): digest(p) for p in codes},
        output_sha256={str(p.relative_to(ROOT)): digest(p) for p in [*DESTINATION.glob('*.csv'),
            DESTINATION/'caption.txt', *exports]})
    (DESTINATION/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(f'Saved {STEM}.png')
    print('All original coordinates, saved fits and axis limits retained; no bins or error bars.')


if __name__ == '__main__':
    run()
