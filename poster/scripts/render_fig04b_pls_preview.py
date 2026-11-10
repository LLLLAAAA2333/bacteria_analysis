"""Render Figure 4B from saved signed amplitudes, without fitting or scaling.

Run: .pixi/envs/default/bin/python poster/scripts/render_fig04b_pls_preview.py
plot_preview is also callable from a Notebook. Rows are neurons, columns are
individual strains sorted by the same frozen chemical score used in preview A.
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
from poster_analysis.style import apply_style

FIXED = ROOT/'poster/data/prepared/fixed_pls_chemical_score_20261018'
SOURCE = ROOT/'analysis/explorations/chemical_neural_plssvd_unit_comparison_20261018'
PREVIEW_A = ROOT/'analysis/explorations/figure4a_pls_preview_20261018'
OUTPUT = ROOT/'analysis/explorations/figure4b_pls_preview_20261018'
SCORE_ID = 'pls_chemical_score_v1_unit_full_cohort_20261018'
COLOR_LIMIT = 3.0  # One symmetric physical scale, covering every saved amplitude.


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def plot_preview(ordered_amplitudes, color_limit=COLOR_LIMIT):
    """106 strains x 13 neurons -> an unscaled, signed 13 x 106 heatmap.

    Each equal-width column is one strain, not an interval of chemical score.
    Neuron order is preserved; no centering, unit normalization or row scaling.
    """
    fig = plt.figure(figsize=(10.4, 5.6))
    heat = fig.add_axes([.12, .22, .74, .61])
    cax = fig.add_axes([.90, .22, .020, .61])
    matrix = ordered_amplitudes.to_numpy().T
    image = heat.imshow(matrix, cmap='RdBu_r', vmin=-color_limit,
        vmax=color_limit, aspect='auto', interpolation='nearest')
    heat.set(yticks=np.arange(13), yticklabels=ordered_amplitudes.columns,
        xticks=[0, 26, 52, 79, 105], xticklabels=['1', '27', '53', '80', '106'],
        xlabel='Strain rank by chemical composition score')
    heat.tick_params(axis='y', length=0, pad=6)
    heat.tick_params(axis='x', length=3.5, pad=5)
    for spine in heat.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, cax=cax, ticks=[-3., -1.5, 0., 1.5, 3.])
    colorbar.set_label('Amplitude (ΔF/F₀)', labelpad=9)
    colorbar.ax.tick_params(length=3.5)
    fig.text(.035, .92, 'B', fontsize=16, weight='bold', va='center')
    fig.text(.12, .92, 'Observed neural amplitudes', fontsize=13,
        color='#20282C', va='center')
    return fig, heat, image


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fixed_manifest = json.loads((FIXED/'manifest.json').read_text())
    a_manifest = json.loads((PREVIEW_A/'manifest.json').read_text())
    assert fixed_manifest['score_id'] == a_manifest['score_id'] == SCORE_ID
    for name, expected in fixed_manifest['output_sha256'].items():
        assert digest(FIXED/name) == expected, name
    for name, expected in a_manifest['output_sha256'].items():
        assert digest(PREVIEW_A/name) == expected, name
    source_manifest = json.loads((SOURCE/'manifest.json').read_text())
    assert digest(SOURCE/'raw_amplitudes.csv') == source_manifest['output_sha256']['raw_amplitudes.csv']
    inputs = [FIXED/'manifest.json', FIXED/'fixed_scores.csv', FIXED/'fixed_parameters.npz',
        SOURCE/'raw_amplitudes.csv', SOURCE/'manifest.json',
        PREVIEW_A/'manifest.json', PREVIEW_A/'scatter_display.csv']
    protected_names = set(json.loads((PREVIEW_A/'protected_files_before.json').read_text()))
    protected = {ROOT/name for name in protected_names}
    protected.update(p for p in PREVIEW_A.iterdir() if p.is_file())
    protected.update(inputs)
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sorted(protected)}
    (OUTPUT/'protected_files_before.json').write_text(json.dumps(hashes, indent=2)+'\n')

    read = lambda path: pd.read_csv(path, float_precision='round_trip')
    fixed = read(FIXED/'fixed_scores.csv')
    preview_a = read(PREVIEW_A/'scatter_display.csv').set_index('strain')
    raw = read(SOURCE/'raw_amplitudes.csv').set_index('strain')
    assert len(fixed) == len(raw) == len(preview_a) == 106
    assert fixed.strain.is_unique and raw.index.is_unique and preview_a.index.is_unique
    assert set(fixed.strain) == set(raw.index) == set(preview_a.index)
    np.testing.assert_array_equal(preview_a.loc[fixed.strain, 'chemical_score'], fixed.chemical_score)
    with np.load(FIXED/'fixed_parameters.npz', allow_pickle=False) as p:
        neurons = p['neuron_names'].tolist()
    assert len(neurons) == 13 and raw.columns.tolist() == neurons
    assert np.isfinite(raw.to_numpy()).all()
    order = fixed.sort_values(['chemical_score', 'strain'], kind='stable').reset_index(drop=True)
    order.insert(0, 'strain_rank', np.arange(1, 107))
    ordered = raw.loc[order.strain, neurons]
    matrix = ordered.to_numpy().T
    assert matrix.shape == (13, 106)
    assert np.max(np.abs(matrix)) <= COLOR_LIMIT

    with plt.rc_context():
        apply_style()
        fig, heat, image = plot_preview(ordered)
        np.testing.assert_array_equal(image.get_array(), matrix)
        assert [t.get_text() for t in heat.get_yticklabels()] == neurons
        assert image.get_clim() == (-COLOR_LIMIT, COLOR_LIMIT)
        assert heat.get_xlim() == (-.5, 105.5) and heat.get_ylim() == (12.5, -.5)
        fig.canvas.draw()
        for fmt in ['png', 'pdf', 'svg']:
            fig.savefig(OUTPUT/f'fig04b_pls_preview.{fmt}', dpi=300, facecolor='white')
        plt.close(fig)
    order.to_csv(OUTPUT/'column_order.csv', index=False, float_format='%.17g')
    ordered.to_csv(OUTPUT/'raw_amplitude_display.csv', float_format='%.17g')
    caption = (
        'B, observed signed neural amplitudes for all 106 strains and 13 neurons. '
        'Columns are individual strains ordered from lower to higher frozen PLS chemical '
        'composition score, using exactly the same score as preview A. Each column has equal '
        'width; the horizontal axis is strain rank, not a linear chemical-score axis. '
        'Rows retain the original neuron order. Colors show saved SNR-screened signed '
        'template amplitude coefficients in ΔF/F₀, with one linear, zero-centered scale '
        'from -3 to +3 covering all 1,378 cells. Zeros are retained, including SNR-gated zeros. '
        'There is no binning, centering, per-neuron scaling, per-strain unit normalization, '
        'smoothing, clustering or model reconstruction. A uses a unit-response projection; '
        'B retains the original amplitude magnitudes. The chemical score was learned using '
        'neural information in this cohort, so B is a descriptive display rather than '
        'independent validation of A. Formal Figure 4 is unchanged.'
    )
    (OUTPUT/'caption.txt').write_text(caption+'\n')
    (OUTPUT/'README.md').write_text(
        '# Figure 4B preview — 2026-10-18\n\n'
        'Isolated preview requested by the investigator; formal Figure 4 and preview A remain unchanged.\n\n'
        '![Figure 4B preview](fig04b_pls_preview.png)\n\n'
        f'Score ID: `{SCORE_ID}`. All 106 strains, 13 neurons and 1,378 original signed '
        'amplitude values are displayed. Columns follow the frozen chemical-score order; '
        'rows retain the original neuron order. No fit or amplitude transformation was performed.\n\n'
        '[Vector PDF](fig04b_pls_preview.pdf) · [SVG](fig04b_pls_preview.svg) · '
        '[Column identities and scores](column_order.csv) · '
        '[All displayed amplitudes](raw_amplitude_display.csv)\n\n'
        '## Caption\n\n'+caption+'\n')
    changed = [name for name, expected in hashes.items() if digest(ROOT/name) != expected]
    assert not changed, changed
    checks = dict(n_strains=106, n_neurons=13, n_cells=int(matrix.size),
        exact_raw_amplitude_values_verified=True, same_scores_as_preview_a=True,
        score_ascending=bool(order.chemical_score.is_monotonic_increasing),
        row_order=neurons, raw_amplitude_range=[float(matrix.min()), float(matrix.max())],
        color_limits=[-COLOR_LIMIT, COLOR_LIMIT], n_cells_outside_color_limits=0,
        n_missing_cells=int(np.isnan(matrix).sum()), n_zero_cells=int((matrix == 0).sum()),
        binned=False, centered=False, row_standardized=False, unit_normalized=False,
        refitted=False, n_protected_files=len(hashes), changed_protected_files=changed,
        preview_a_changed=False, formal_figure4_replaced=False)
    (OUTPUT/'verification.json').write_text(json.dumps(checks, indent=2)+'\n')
    manifest = dict(rendered_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        score_id=SCORE_ID, preview_only=True,
        input_sha256={str(p.relative_to(ROOT)): digest(p) for p in inputs},
        code_sha256={str(Path(__file__).relative_to(ROOT)): digest(Path(__file__)),
            'poster/src/poster_analysis/style.py': digest(ROOT/'poster/src/poster_analysis/style.py')},
        plot_parameters=dict(figure_size_inches=[10.4, 5.6], cmap='RdBu_r',
            color_limits=[-COLOR_LIMIT, COLOR_LIMIT], interpolation='nearest',
            column_order='Ascending frozen chemical score; strain ID breaks ties',
            row_order='Original saved neuron order', equal_column_widths=True),
        verification=checks,
        output_sha256={p.name: digest(p) for p in sorted(OUTPUT.iterdir())
            if p.is_file() and p.name != 'manifest.json'})
    (OUTPUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(checks, indent=2))
    print(f'Saved preview: {OUTPUT}/fig04b_pls_preview.png')


if __name__ == '__main__':
    run()
