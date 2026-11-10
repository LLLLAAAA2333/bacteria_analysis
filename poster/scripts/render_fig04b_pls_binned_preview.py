"""Preview the fixed-PLS score with the current Figure 4B ten-bin display.

Run: .pixi/envs/default/bin/python poster/scripts/render_fig04b_pls_binned_preview.py
All 106 strains contribute. The score and amplitude definitions stay fixed.
"""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'poster/src'))
from poster_analysis.binned_score_display import binned_neural_means, neuron_trend_order
from poster_analysis.constants import NEURONS
from poster_analysis.style import apply_style

FIXED = ROOT/'poster/data/prepared/fixed_pls_chemical_score_20261018'
SOURCE = ROOT/'analysis/explorations/chemical_neural_plssvd_unit_comparison_20261018'
PREVIEW_A = ROOT/'analysis/explorations/figure4a_pls_preview_20261018'
PREVIEW_B = ROOT/'analysis/explorations/figure4b_pls_preview_20261018'
OUTPUT = ROOT/'analysis/explorations/figure4b_pls_binned_preview_20261018'
SCORE_ID = 'pls_chemical_score_v1_unit_full_cohort_20261018'
N_BINS = 10


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def plot_preview(summary, bins, neuron_order):
    """13 x 10 observed bin-mean deviations; no SD or unit normalization.

    Row ordering and equal-count bin definitions match the current Figure 4
    method. The numeric score differs because this preview uses frozen PLS x.
    """
    matrix = summary.pivot(index='neuron', columns='score_bin', values='mean_deviation').loc[
        neuron_order, bins.score_bin]
    limit = max(float(np.abs(matrix.to_numpy()).max()), 1e-12)
    fig = plt.figure(figsize=(10.4, 5.6))
    heat = fig.add_axes([.12, .24, .72, .59])
    cax = fig.add_axes([.88, .24, .020, .59])
    image = heat.imshow(matrix.to_numpy(), cmap='RdBu_r', vmin=-limit, vmax=limit,
        aspect='auto', interpolation='nearest')
    labels = [f'{r.score_median:.2f}\n(n={r.n_strains})' for r in bins.itertuples(index=False)]
    heat.set(xticks=np.arange(N_BINS), xticklabels=labels,
        yticks=np.arange(len(neuron_order)), yticklabels=neuron_order,
        xlabel='Chemical composition score (bin median)')
    heat.tick_params(axis='x', length=0, labelsize=8.5, pad=6)
    heat.tick_params(axis='y', length=0, pad=6)
    for spine in heat.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, cax=cax)
    colorbar.set_label('Mean amplitude deviation (ΔF/F₀)', fontsize=10, labelpad=9)
    colorbar.ax.tick_params(labelsize=9, length=3.5)
    fig.text(.035, .92, 'B', fontsize=16, weight='bold', va='center')
    fig.text(.12, .92, 'Neural amplitude across chemical-score bins', fontsize=13,
        color='#20282C', va='center')
    return fig, heat, image, matrix


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fixed_manifest = json.loads((FIXED/'manifest.json').read_text())
    a_manifest = json.loads((PREVIEW_A/'manifest.json').read_text())
    assert fixed_manifest['score_id'] == a_manifest['score_id'] == SCORE_ID
    for folder in [FIXED, PREVIEW_A, PREVIEW_B]:
        previous = json.loads((folder/'manifest.json').read_text())
        for name, expected in previous['output_sha256'].items():
            assert digest(folder/name) == expected, name
    source_manifest = json.loads((SOURCE/'manifest.json').read_text())
    assert digest(SOURCE/'raw_amplitudes.csv') == source_manifest['output_sha256']['raw_amplitudes.csv']
    inputs = [FIXED/'manifest.json', FIXED/'fixed_scores.csv', SOURCE/'raw_amplitudes.csv',
        SOURCE/'manifest.json', PREVIEW_A/'scatter_display.csv']
    protected = {ROOT/name for name in json.loads((PREVIEW_B/'protected_files_before.json').read_text())}
    for folder in [FIXED, PREVIEW_A, PREVIEW_B]:
        protected.update(p for p in folder.iterdir() if p.is_file())
    protected.update(inputs)
    code = [Path(__file__), ROOT/'poster/src/poster_analysis/binned_score_display.py',
        ROOT/'poster/src/poster_analysis/style.py', ROOT/'poster/src/poster_analysis/constants.py']
    protected.update(code[1:])
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sorted(protected)}
    (OUTPUT/'protected_files_before.json').write_text(json.dumps(hashes, indent=2)+'\n')

    read = lambda path: pd.read_csv(path, float_precision='round_trip')
    fixed = read(FIXED/'fixed_scores.csv')
    raw = read(SOURCE/'raw_amplitudes.csv').set_index('strain')
    a_display = read(PREVIEW_A/'scatter_display.csv').set_index('strain')
    assert len(fixed) == len(raw) == len(a_display) == 106
    assert fixed.strain.is_unique and raw.index.is_unique
    assert set(fixed.strain) == set(raw.index) == set(a_display.index)
    assert raw.columns.tolist() == list(NEURONS) and len(NEURONS) == 13
    np.testing.assert_array_equal(fixed.chemical_score, a_display.loc[fixed.strain, 'chemical_score'])
    frame = fixed.merge(raw.add_prefix('observed_'), left_on='strain', right_index=True,
        validate='one_to_one')
    membership, bins, summary = binned_neural_means(frame, N_BINS)
    order_table = neuron_trend_order(summary)
    order = order_table.neuron.tolist()
    assert set(order) == set(NEURONS) and len(order) == 13
    assert len(membership) == 106 and membership.strain.is_unique
    assert len(bins) == N_BINS and bins.n_strains.sum() == 106
    assert bins.n_strains.between(10, 11).all()
    assert bins.score_median.is_monotonic_increasing
    assert len(summary) == 130
    # Independently reconstruct every plotted mean from its member strains.
    source_values = raw.loc[fixed.strain, list(NEURONS)]
    max_error = 0.
    for row in summary.itertuples(index=False):
        ids = membership.loc[membership.score_bin.eq(row.score_bin), 'strain']
        expected = source_values.loc[ids, row.neuron].mean()
        deviation = expected-source_values[row.neuron].mean()
        max_error = max(max_error, abs(row.mean-expected), abs(row.mean_deviation-deviation))
    assert max_error < 1e-12

    with plt.rc_context():
        apply_style()
        fig, heat, image, matrix = plot_preview(summary, bins, order)
        np.testing.assert_array_equal(image.get_array(), matrix.to_numpy())
        assert [t.get_text() for t in heat.get_yticklabels()] == order
        assert image.get_clim()[0] <= matrix.to_numpy().min()
        assert image.get_clim()[1] >= matrix.to_numpy().max()
        assert heat.get_xlim() == (-.5, 9.5) and heat.get_ylim() == (12.5, -.5)
        color_limits = list(image.get_clim())
        fig.canvas.draw()
        for fmt in ['png', 'pdf', 'svg']:
            fig.savefig(OUTPUT/f'fig04b_pls_binned_preview.{fmt}', dpi=300, facecolor='white')
        plt.close(fig)
    membership.to_csv(OUTPUT/'bin_membership.csv', index=False, float_format='%.17g')
    bins.to_csv(OUTPUT/'score_bins.csv', index=False, float_format='%.17g')
    summary.to_csv(OUTPUT/'neural_summary_a.csv', index=False, float_format='%.17g')
    matrix.to_csv(OUTPUT/'heatmap_display.csv', float_format='%.17g')
    order_table.to_csv(OUTPUT/'neuron_order.csv', index=False, float_format='%.17g')
    caption = (
        'B, observed amplitude deviations across ten equal-count bins of the same frozen '
        'PLS chemical composition score used in preview A. All 106 strains and all 13 neurons '
        'are retained; each bin contains 10-11 strains. Equal-width columns show bin median '
        'scores and sample counts despite unequal numeric score ranges. Each color value is '
        'the arithmetic within-bin mean of saved signed amplitude coefficients minus that '
        'neuron\'s mean across all 106 strains, retaining ΔF/F₀ units. This follows the current '
        'formal Figure 4 heatmap convention. Rows are ordered by descending Spearman '
        'correlation between the ten bin means and bin median scores; ties use the original '
        'neuron order. This is a descriptive display order, not a significance test. '
        'The common linear color scale is centered at zero and covers all 130 displayed cells. '
        'No row SD scaling, per-strain unit normalization, smoothing, predicted responses or '
        'color clipping is used. The frozen score, amplitudes and fitted axes are unchanged. '
        'Bin means summarize individual variation and do not provide independent validation '
        'of the supervised chemical-neural association. The unbinned preview remains available '
        'for the individual values. Formal Figure 4 is unchanged.'
    )
    (OUTPUT/'caption.txt').write_text(caption+'\n')
    (OUTPUT/'README.md').write_text(
        '# Figure 4B binned preview — 2026-10-18\n\n'
        'This version follows the current formal heatmap convention while retaining the '
        'frozen PLS score used in preview A. It is a separate preview.\n\n'
        '![Figure 4B binned preview](fig04b_pls_binned_preview.png)\n\n'
        '- Ten equal-count chemical-score bins; all 106 strains and 13 neurons retained.\n'
        '- Color = observed bin-mean amplitude minus neuron full-cohort mean, in ΔF/F₀.\n'
        '- Neuron rows follow the existing descending binned-trend ordering rule.\n'
        '- No SD scaling, unit normalization, fitting or change to preview A.\n'
        '- Bins are newly assigned from the frozen PLS score; old independent-score bin '
        'memberships are not reused.\n\n'
        '[Vector PDF](fig04b_pls_binned_preview.pdf) · [SVG](fig04b_pls_binned_preview.svg) · '
        '[Bin membership](bin_membership.csv) · [All bin summaries](neural_summary_a.csv)\n\n'
        '## Caption\n\n'+caption+'\n')
    changed = [name for name, expected in hashes.items() if digest(ROOT/name) != expected]
    assert not changed, changed
    checks = dict(n_strains=106, n_neurons=13, n_bins=N_BINS, n_displayed_cells=130,
        n_strains_per_bin=bins.n_strains.tolist(), same_scores_as_a=True,
        membership_complete_and_unique=True, independently_reconstructed_max_error=float(max_error),
        common_color_limits=color_limits, n_color_clipped_cells=0,
        neuron_order=order, neuron_order_rule='Descending binned Spearman trend; original order breaks ties',
        statistic='Observed bin mean minus neuron full-cohort mean, in delta F/F0',
        row_sd_scaling=False, per_strain_unit_normalization=False, refitted=False,
        n_protected_files=len(hashes), changed_protected_files=changed,
        formal_figure4_changed=False, previous_previews_changed=False)
    (OUTPUT/'verification.json').write_text(json.dumps(checks, indent=2)+'\n')
    manifest = dict(rendered_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        score_id=SCORE_ID, preview_only=True, n_bins=N_BINS,
        binning='pandas.qcut of the frozen chemical score, ten equal-count bins',
        input_sha256={str(p.relative_to(ROOT)): digest(p) for p in inputs},
        code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code},
        verification=checks,
        output_sha256={p.name: digest(p) for p in sorted(OUTPUT.iterdir())
            if p.is_file() and p.name != 'manifest.json'})
    (OUTPUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(checks, indent=2))
    print(f'Saved preview: {OUTPUT}/fig04b_pls_binned_preview.png')


if __name__ == '__main__':
    run()
