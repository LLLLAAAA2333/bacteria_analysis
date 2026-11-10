"""Render an isolated Figure 4A preview from existing frozen coordinates.

Run with .pixi/envs/default/bin/python poster/scripts/render_fig04a_pls_preview.py.
plot_preview can also be called from a Notebook. No fitting is performed.
All text is English; both plotted coordinates are dimensionless.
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
OUTPUT = ROOT/'analysis/explorations/figure4a_pls_preview_20261018'
SCORE_ID = 'pls_chemical_score_v1_unit_full_cohort_20261018'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def plot_preview(data, rho, lower_names, higher_names):
    """Plot all saved x/y coordinates, plus short composition direction labels.

    data: 106 rows; chemical_score and unit_response_projection are unscaled
    saved values. saved_trend is the existing gamma*x calibration, not a new fit.
    Endpoint names describe existing constituent-score loadings, not effects.
    """
    fig = plt.figure(figsize=(7.7, 7.0))
    ax = fig.add_axes([.14, .32, .82, .56])
    points = ax.scatter(data.chemical_score, data.unit_response_projection,
        s=32, color='#70858F', alpha=.82, edgecolor='white', linewidth=.45,
        zorder=3)
    ordered = data.sort_values('chemical_score')
    ax.plot(ordered.chemical_score, ordered.saved_trend,
        color='#35464F', lw=1.15, linestyle=(0, (4, 3)), zorder=2)
    ax.axhline(0, color='#E0E5E7', lw=.65, zorder=0)
    ax.grid(axis='y', color='#EDF0F2', lw=.6)
    xx = data.chemical_score.to_numpy()
    yy = data.unit_response_projection.to_numpy()
    ax.set(xlim=(xx.min()-.05*np.ptp(xx), xx.max()+.05*np.ptp(xx)),
        ylim=(yy.min()-.07*np.ptp(yy), yy.max()+.07*np.ptp(yy)),
        xlabel='Chemical composition score', ylabel='Neural configuration score')
    ax.set_xticks([-10, -5, 0, 5])
    ax.set_yticks(np.arange(-1., .61, .2))
    ax.tick_params(length=3.5)
    ax.text(.035, .955, f'Spearman $\\rho$ = {rho:.2f}',
        transform=ax.transAxes, va='top', color='#35464F', fontsize=10.5)
    fig.text(.035, .935, 'A', fontsize=16, weight='bold', va='center')
    fig.text(.14, .935, 'Chemical composition and neural configuration',
        fontsize=13, va='center', color='#20282C')
    # This is an axis explanation below the plot, not an extra fitted panel.
    for position, align, heading, names in [
        (.14, 'left', 'Lower-score profile', lower_names),
        (.96, 'right', 'Higher-score profile', higher_names)]:
        fig.text(position, .185, heading, ha=align, va='top', fontsize=10,
            weight='bold', color='#35464F')
        fig.text(position, .147, '\n'.join(names), ha=align, va='top',
            fontsize=9.5, linespacing=1.55, color='#53626A')
    return fig, ax, points


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frozen_manifest = json.loads((FIXED/'manifest.json').read_text())
    assert frozen_manifest['score_id'] == SCORE_ID
    for name, expected in frozen_manifest['output_sha256'].items():
        assert digest(FIXED/name) == expected, name
    for name, expected in frozen_manifest['source_sha256'].items():
        assert digest(ROOT/name) == expected, name

    inputs = [FIXED/'manifest.json', FIXED/'fixed_scores.csv',
        FIXED/'fixed_parameters.npz', FIXED/'family_parameters.csv',
        SOURCE/'scores.csv', SOURCE/'metrics.csv', SOURCE/'unit_responses.csv',
        SOURCE/'model_parameters.npz']
    # Protect the frozen score, previous analyses, and all formal Figure 4 files.
    baseline_file = (ROOT/'docs/handoffs/'
        'fig04_pls_score_interpretation_chatgpt_pro_20261018/protected_files_before.json')
    protected = {ROOT/name for name in json.loads(baseline_file.read_text())}
    protected.update(inputs)
    protected.update(p for p in FIXED.iterdir() if p.is_file())
    protected.update((ROOT/'poster/figures/main').glob('fig04*'))
    protected.update([ROOT/'poster/docs/captions.md', ROOT/'poster/docs/figure_catalogue.md',
        ROOT/'poster/docs/figure4_amplitude_20261017.md',
        ROOT/'poster/notebooks/03_global_chemical_neural.ipynb'])
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sorted(protected) if p.is_file()}
    (OUTPUT/'protected_files_before.json').write_text(json.dumps(hashes, indent=2)+'\n')

    read = lambda path: pd.read_csv(path, float_precision='round_trip')
    fixed = read(FIXED/'fixed_scores.csv')
    saved = read(SOURCE/'scores.csv')
    saved = saved.loc[saved.variant.eq('unit_refit') &
        saved.fit_id.eq('full_cohort') & saved.scope.eq('full_cohort')]
    assert len(fixed) == len(saved) == 106
    assert fixed.strain.is_unique and saved.strain.is_unique
    saved = saved.set_index('strain').loc[fixed.strain]
    np.testing.assert_array_equal(fixed.genus, saved.genus)
    x_error = float(np.max(np.abs(fixed.chemical_score.to_numpy()-saved.x.to_numpy())))
    assert x_error < 1e-12
    data = fixed.copy()
    data['unit_response_projection'] = saved.y.to_numpy()
    data['saved_trend'] = saved.predicted_y.to_numpy()
    assert np.isfinite(data[['chemical_score', 'unit_response_projection', 'saved_trend']]).all().all()

    # Reconstruct y only to verify the saved frozen projection, never refit it.
    unit = read(SOURCE/'unit_responses.csv').set_index('strain')
    with np.load(FIXED/'fixed_parameters.npz', allow_pickle=False) as frozen:
        u = unit.loc[data.strain, frozen['neuron_names'].tolist()].to_numpy()
        np.testing.assert_allclose(np.linalg.norm(u, axis=1), 1., atol=1e-12, rtol=0)
        reconstructed_y = (u-frozen['neural_mean']) @ frozen['neural_weight']
    y_error = float(np.max(np.abs(reconstructed_y-data.unit_response_projection)))
    assert y_error < 1e-12
    with np.load(SOURCE/'model_parameters.npz', allow_pickle=False) as p:
        gamma = float(p['unit_refit__full_cohort__gamma'])
    np.testing.assert_allclose(data.saved_trend, gamma*data.chemical_score, rtol=0, atol=1e-12)
    metrics = read(SOURCE/'metrics.csv')
    metric = metrics.loc[metrics.variant.eq('unit_refit') &
        metrics.fit_id.eq('full_cohort') & metrics.scope.eq('full_cohort')]
    assert len(metric) == 1 and int(metric.iloc[0]['n']) == 106
    rho = float(metric.iloc[0].spearman_rho)

    families = read(FIXED/'family_parameters.csv')
    assert len(families) == 149 and families.family.is_unique
    lower = families.loc[families.structure_loading.lt(0)].nsmallest(3, 'structure_loading')
    higher = families.loc[families.structure_loading.gt(0)].nlargest(3, 'structure_loading')
    anchors = pd.concat([lower.assign(direction='lower'), higher.assign(direction='higher')])
    anchors[['direction', 'family', 'member_annotations_json', 'structure_loading']].to_csv(
        OUTPUT/'chemical_direction_examples.csv', index=False)
    lower_names = [' / '.join(json.loads(s)) for s in lower.member_annotations_json]
    higher_names = [' / '.join(json.loads(s)) for s in higher.member_annotations_json]

    with plt.rc_context():
        apply_style()
        fig, ax, points = plot_preview(data, rho, lower_names, higher_names)
        np.testing.assert_array_equal(points.get_offsets(),
            data[['chemical_score', 'unit_response_projection']].to_numpy())
        limits = dict(x=list(ax.get_xlim()), y=list(ax.get_ylim()))
        inside = ((data.chemical_score > limits['x'][0]) &
            (data.chemical_score < limits['x'][1]) &
            (data.unit_response_projection > limits['y'][0]) &
            (data.unit_response_projection < limits['y'][1]))
        assert inside.all() and len(points.get_offsets()) == 106
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        text_boxes = [t.get_window_extent(renderer) for t in fig.texts]
        assert all(fig.bbox.contains(*b.p0) and fig.bbox.contains(*b.p1) for b in text_boxes)
        for suffix in ['png', 'pdf', 'svg']:
            fig.savefig(OUTPUT/f'fig04a_pls_preview.{suffix}', dpi=300, facecolor='white')
        plt.close(fig)

    data.to_csv(OUTPUT/'scatter_display.csv', index=False, float_format='%.17g')
    caption = (
        'A, frozen PLS chemical composition score versus the existing unit-response projection '
        'for all 106 strains. Both axes are dimensionless and were learned on the displayed '
        'cohort using all 149 chemical measurement families and all 13 neural coordinates. '
        'The neural projection is (a/||a||2 - mu_U) dot v_U. The full coordinate ranges are '
        'shown. Spearman rho = 0.621 is the saved full-cohort descriptive association; '
        'the dashed line is the saved full-cohort gamma*x calibration. '
        'Ordinary genus-held-out correspondence was inconsistent (rho = -0.244, 0.455, '
        '0.293, 0.409); source-purged fits were not performed under the existing sample-size rule. '
        'The lower and higher chemical profile labels show the three most negative and '
        'three most positive existing family-score Pearson loadings, respectively. '
        'They describe constituent co-variation, not causal effects, independent validation, '
        'or a concentration ratio; all 149 families remain in the frozen score. '
        'This preview reuses existing scores, weights, calibration and statistics without refitting.'
    )
    (OUTPUT/'caption.txt').write_text(caption+'\n')
    (OUTPUT/'README.md').write_text(
        '# Figure 4A preview — 2026-10-18\n\n'
        'Isolated preview requested by the investigator. Formal Figure 4 remains unchanged.\n\n'
        '![Figure 4A preview](fig04a_pls_preview.png)\n\n'
        f'Score ID: `{SCORE_ID}`. All 106 observed points and their full ranges are retained. '
        'The scatter, dashed calibration and rho reuse the existing unit-refit full-cohort result. '
        'No fitting, feature selection, binning, smoothing, coordinate scaling or jitter was performed. '
        'Chemical labels select three existing loadings at each signed extreme for explanation only.\n\n'
        '[Vector PDF](fig04a_pls_preview.pdf) · [SVG](fig04a_pls_preview.svg) · '
        '[All plotted coordinates](scatter_display.csv) · '
        '[Chemical label provenance](chemical_direction_examples.csv)\n\n'
        '## Caption\n\n'+caption+'\n')
    changed = [name for name, expected in hashes.items() if digest(ROOT/name) != expected]
    assert not changed, changed
    checks = dict(n_displayed=106, n_inside_full_range=int(inside.sum()),
        n_families_in_fixed_score=149, x_difference_from_saved_unit_result=x_error,
        y_reconstruction_max_error=y_error, coordinate_bounds=limits,
        spearman_rho_reused=rho, gamma_reused=gamma,
        n_protected_files=len(hashes), changed_protected_files=changed,
        all_figure_text_inside_canvas=True, refitted=False,
        chemical_characterization_performed=False, formal_figure4_replaced=False)
    (OUTPUT/'verification.json').write_text(json.dumps(checks, indent=2)+'\n')
    output_files = [p for p in OUTPUT.iterdir() if p.is_file() and p.name != 'manifest.json']
    manifest = dict(rendered_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        score_id=SCORE_ID, source_variant='unit_refit', source_fit_id='full_cohort',
        preview_only=True, plot_parameters=dict(point_size=32, point_alpha=.82,
            x_padding_fraction=.05, y_padding_fraction=.07, figure_size_inches=[7.7, 7.0]),
        input_sha256={str(p.relative_to(ROOT)): digest(p) for p in inputs},
        code_sha256={str(Path(__file__).relative_to(ROOT)): digest(Path(__file__)),
            'poster/src/poster_analysis/style.py': digest(ROOT/'poster/src/poster_analysis/style.py')},
        verification=checks,
        output_sha256={p.name: digest(p) for p in sorted(output_files)})
    (OUTPUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(checks, indent=2))
    print(f'Saved preview: {OUTPUT}/fig04a_pls_preview.png')


if __name__ == '__main__':
    run()
