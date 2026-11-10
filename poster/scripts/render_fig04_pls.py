"""Assemble approved Figure 4 from the saved A and ten-bin B previews.

Run: .pixi/envs/default/bin/python poster/scripts/render_fig04_pls.py
No score fitting, bin selection or neural fitting. draw_figure4 is Notebook-callable.
"""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'poster/src'))
from poster_analysis.style import apply_style, save_figure

A = ROOT/'analysis/explorations/figure4a_pls_preview_20261018'
B = ROOT/'analysis/explorations/figure4b_pls_binned_preview_20261018'
FIXED = ROOT/'poster/data/prepared/fixed_pls_chemical_score_20261018'
SOURCE = ROOT/'analysis/explorations/chemical_neural_plssvd_unit_comparison_20261018'
OUT = ROOT/'poster/data/prepared/figure4_pls_20261018'
MAIN = ROOT/'poster/figures/main/fig04_chemical_neural_correspondence'
SCORE_ID = 'pls_chemical_score_v1_unit_full_cohort_20261018'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def draw_figure4(data, bins, matrix, examples, a_settings, color_limits, projection_r2):
    """Use unchanged saved A coordinates and B mean-deviation values."""
    fig = plt.figure(figsize=(14.6, 6.3))
    scatter = fig.add_axes([.065, .33, .345, .53])
    heat = fig.add_axes([.515, .33, .40, .53])
    cax = fig.add_axes([.935, .33, .014, .53])
    points = scatter.scatter(data.chemical_score, data.unit_response_projection,
        s=32, color='#70858F', alpha=.82, edgecolor='white', linewidth=.45, zorder=3)
    ordered = data.sort_values('chemical_score')
    scatter.plot(ordered.chemical_score, ordered.saved_trend, color='#35464F',
        lw=1.15, linestyle=(0, (4, 3)), zorder=2)
    scatter.axhline(0, color='#E0E5E7', lw=.65, zorder=0)
    scatter.grid(axis='y', color='#EDF0F2', lw=.6)
    scatter.set(xlim=a_settings['coordinate_bounds']['x'],
        ylim=a_settings['coordinate_bounds']['y'],
        xlabel='Chemical composition score', ylabel='Neural configuration score',
        xticks=[-10, -5, 0, 5], yticks=np.arange(-1., .61, .2))
    scatter.text(.035, .955, f"$R^2$ = {projection_r2:.2f}",
        transform=scatter.transAxes, va='top', color='#35464F', fontsize=10)
    image = heat.imshow(matrix.to_numpy(), cmap='RdBu_r', vmin=color_limits[0],
        vmax=color_limits[1], aspect='auto', interpolation='nearest')
    labels = [f'{r.score_median:.2f}\n(n={r.n_strains})' for r in bins.itertuples(index=False)]
    heat.set(xticks=np.arange(10), xticklabels=labels,
        yticks=np.arange(13), yticklabels=matrix.index,
        xlabel='Chemical composition score (bin median)')
    heat.tick_params(axis='x', labelsize=8, length=0, pad=6)
    heat.tick_params(axis='y', length=0, pad=6)
    for spine in heat.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, cax=cax)
    colorbar.set_label('Mean amplitude deviation (ΔF/F₀)', fontsize=10, labelpad=8)
    colorbar.ax.tick_params(labelsize=9)
    for ax, letter in [(scatter, 'A'), (heat, 'B')]:
        ax.text(-.12, 1.04, letter, transform=ax.transAxes, fontsize=16, weight='bold')
    fig.suptitle('Chemical composition and neural responses', fontsize=15, y=.965, weight='bold')
    for direction, position, align, heading in [
        ('lower', .065, 'left', 'Lower-score profile'),
        ('higher', .410, 'right', 'Higher-score profile')]:
        names = [' / '.join(json.loads(s)) for s in
            examples.loc[examples.direction.eq(direction), 'member_annotations_json']]
        fig.text(position, .165, heading, ha=align, va='top', fontsize=9,
            weight='bold', color='#35464F')
        fig.text(position, .125, '\n'.join(names), ha=align, va='top', fontsize=8.5,
            linespacing=1.5, color='#53626A')
    return fig, scatter, heat, points, image


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    manifests = {name: json.loads((folder/'manifest.json').read_text())
        for name, folder in [('A', A), ('B', B), ('fixed', FIXED)]}
    for name, folder in [('A', A), ('B', B), ('fixed', FIXED)]:
        assert manifests[name]['score_id'] == SCORE_ID
        for file, expected in manifests[name]['output_sha256'].items():
            assert digest(folder/file) == expected, file
    paths = [A/'manifest.json', A/'scatter_display.csv', A/'chemical_direction_examples.csv',
        B/'manifest.json', B/'score_bins.csv', B/'bin_membership.csv', B/'neuron_order.csv',
        B/'neural_summary_a.csv', FIXED/'manifest.json', FIXED/'fixed_parameters.npz',
        FIXED/'annotation_parameters.csv', FIXED/'fixed_scores.csv',
        SOURCE/'raw_amplitudes.csv', SOURCE/'input_log2_chemistry.csv', SOURCE/'metrics.csv']
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    read = lambda path: pd.read_csv(path, float_precision='round_trip')
    data, examples = read(A/'scatter_display.csv'), read(A/'chemical_direction_examples.csv')
    metrics = read(SOURCE/'metrics.csv')
    saved_metric = metrics.loc[metrics.variant.eq('unit_refit') &
        metrics.fit_id.eq('full_cohort') & metrics.scope.eq('full_cohort')]
    assert len(saved_metric) == 1
    projection_r2 = float(saved_metric.iloc[0].projection_gain)
    observed_y = data.unit_response_projection.to_numpy()
    saved_yhat = data.saved_trend.to_numpy()
    checked_r2 = 1.-np.sum((observed_y-saved_yhat)**2)/np.sum((observed_y-observed_y.mean())**2)
    np.testing.assert_allclose(projection_r2, checked_r2, atol=1e-12, rtol=0)
    bins, membership = read(B/'score_bins.csv'), read(B/'bin_membership.csv')
    summary, row_order = read(B/'neural_summary_a.csv'), read(B/'neuron_order.csv')
    matrix = summary.pivot(index='neuron', columns='score_bin', values='mean_deviation').loc[
        row_order.sort_values('row_rank').neuron, bins.score_bin]
    assert len(data) == 106 and data.strain.is_unique and matrix.shape == (13, 10)
    assert len(membership) == 106 and membership.strain.is_unique and bins.n_strains.sum() == 106
    fixed_scores = read(FIXED/'fixed_scores.csv').set_index('strain')
    np.testing.assert_array_equal(data.chemical_score, fixed_scores.loc[data.strain, 'chemical_score'])
    np.testing.assert_array_equal(membership.chemical_score,
        fixed_scores.loc[membership.strain, 'chemical_score'])

    # Verify the documented coordinate transformations with frozen parameters.
    raw = read(SOURCE/'raw_amplitudes.csv').set_index('strain')
    log2 = read(SOURCE/'input_log2_chemistry.csv').set_index('strain')
    annotation = read(FIXED/'annotation_parameters.csv').set_index('annotation')
    with np.load(FIXED/'fixed_parameters.npz', allow_pickle=False) as p:
        annotations, families, neurons = [p[k].tolist() for k in
            ['annotation_names', 'family_names', 'neuron_names']]
        z = (log2.loc[data.strain, annotations].to_numpy()-p['chemical_mean'])/p['chemical_sd']
        mapping = annotation.loc[annotations, 'family'].to_numpy()
        family = np.column_stack([z[:, mapping == f].mean(axis=1) for f in families])
        rebuilt_x = (family-p['family_mean']) @ p['family_weight']
        amplitude = raw.loc[data.strain, neurons].to_numpy()
        norms = np.linalg.norm(amplitude, axis=1)
        assert (norms > 0).all()
        unit = amplitude/norms[:, None]
        rebuilt_y = (unit-p['neural_mean']) @ p['neural_weight']
    x_error = float(np.max(np.abs(rebuilt_x-data.chemical_score)))
    y_error = float(np.max(np.abs(rebuilt_y-data.unit_response_projection)))
    assert x_error < 1e-12 and y_error < 1e-12
    mean_error = 0.
    for row in summary.itertuples(index=False):
        ids = membership.loc[membership.score_bin.eq(row.score_bin), 'strain']
        expected = raw.loc[ids, row.neuron].mean()-raw.loc[data.strain, row.neuron].mean()
        mean_error = max(mean_error, abs(expected-row.mean_deviation))
    assert mean_error < 1e-12
    with plt.rc_context():
        apply_style()
        fig, scatter, heat, points, image = draw_figure4(data, bins, matrix, examples,
            manifests['A']['verification'], manifests['B']['verification']['common_color_limits'],
            projection_r2)
        np.testing.assert_array_equal(points.get_offsets(),
            data[['chemical_score', 'unit_response_projection']].to_numpy())
        np.testing.assert_array_equal(image.get_array(), matrix.to_numpy())
        assert [t.get_text() for t in heat.get_yticklabels()] == matrix.index.tolist()
        outputs = save_figure(fig, MAIN)
        plt.close(fig)
    for source, name in [(A/'scatter_display.csv', 'scatter_display.csv'),
        (A/'chemical_direction_examples.csv', 'chemical_direction_examples.csv'),
        (B/'score_bins.csv', 'score_bins.csv'), (B/'bin_membership.csv', 'bin_membership.csv'),
        (B/'neuron_order.csv', 'neuron_order.csv'), (B/'neural_summary_a.csv', 'neural_summary_a.csv'),
        (B/'heatmap_display.csv', 'heatmap_display.csv')]:
        shutil.copy2(source, OUT/name)
        assert digest(source) == digest(OUT/name)
    assert all(digest(ROOT/name) == h for name, h in hashes.items())
    checks = dict(n_strains=106, n_neurons=13, n_families=149, n_bins=10,
        a_all_106_saved_coordinates_unchanged=True, b_all_130_values_unchanged=True,
        x_transformation_reconstruction_max_error=x_error,
        y_transformation_reconstruction_max_error=y_error,
        b_mean_deviation_reconstruction_max_error=float(mean_error),
        a_units='dimensionless', b_units='delta F/F0', neural_refit=False, chemical_refit=False,
        main_annotation='R² = 0.41', projection_r2=projection_r2,
        binning_recomputed=False, coordinate_limits=manifests['A']['verification']['coordinate_bounds'],
        color_limits=manifests['B']['verification']['common_color_limits'])
    (OUT/'verification.json').write_text(json.dumps(checks, indent=2)+'\n')
    manifest = dict(rendered_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        investigator_instruction='就按我们最后两张图，将其整理成figure4吧，讲清楚坐标是怎么变换的',
        score_id=SCORE_ID, current_main_figure=str(MAIN.relative_to(ROOT)),
        source_previews=[str(A.relative_to(ROOT)), str(B.relative_to(ROOT))],
        input_sha256=hashes, code_sha256={str(Path(__file__).relative_to(ROOT)): digest(Path(__file__)),
            'poster/src/poster_analysis/style.py': digest(ROOT/'poster/src/poster_analysis/style.py')},
        verification=checks,
        output_sha256={str(p.relative_to(ROOT)): digest(p) for p in [*outputs,
            *[OUT/name for name in ['scatter_display.csv', 'chemical_direction_examples.csv',
                'score_bins.csv', 'bin_membership.csv', 'neuron_order.csv', 'neural_summary_a.csv',
                'heatmap_display.csv', 'verification.json']]]})
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(checks, indent=2))
    print(f'Current Figure 4: {MAIN}.png')


if __name__ == '__main__':
    run()
