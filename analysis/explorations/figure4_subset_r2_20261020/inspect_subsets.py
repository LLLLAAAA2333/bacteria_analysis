"""Inspect requested subsets of frozen Figure 4A, without fitting any model.

Run from the repository with .pixi/envs/default/bin/python followed by this path.
The original coordinates, calibration line, and axis limits are retained.
"""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / 'poster/data/prepared/figure4_pls_20261018'


def subset_metrics(frame):
    """Evaluate saved predictions against this subset's own mean baseline.

    x and y are dimensionless frozen scores. Pearson r squared is descriptive;
    it is not the R squared of the unchanged full-cohort calibration line.
    """
    x = frame.chemical_score.to_numpy(float)
    y = frame.unit_response_projection.to_numpy(float)
    prediction = frame.saved_trend.to_numpy(float)
    if len(frame) < 2 or not np.isfinite([x, y, prediction]).all():
        raise ValueError('At least two finite saved points are required')
    sse = float(np.sum((y - prediction) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    fixed_r2 = 1. - sse / sst if sst > 0 else float('nan')
    r = float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) > 0 and np.ptp(y) > 0 else float('nan')
    np.testing.assert_allclose(fixed_r2, r2_score(y, prediction), atol=1e-12, rtol=0)
    return dict(n_strains=len(frame), fixed_line_r2=fixed_r2,
                pearson_r=r, pearson_r_squared=r * r,
                sse=sse, sst_subset_mean=sst,
                mean_y=float(y.mean()),
                mean_prediction_error=float((y - prediction).mean()),
                x_min=float(x.min()), x_max=float(x.max()),
                y_min=float(y.min()), y_max=float(y.max()))


def run():
    paths = [SOURCE / 'scatter_display.csv', SOURCE / 'verification.json']
    hashes = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths}
    data = pd.read_csv(paths[0], float_precision='round_trip')
    settings = json.loads(paths[1].read_text())
    assert len(data) == 106 and data.strain.is_unique and data.genus.notna().all()
    reference = data.set_index('strain')
    strain_numbers = data.strain.str.extract(r'^A(\d+)$', expand=False)
    assert strain_numbers.notna().all()
    in_range = strain_numbers.astype(int).between(1, 100)
    genus_counts = (data.groupby('genus').size().rename('n_strains').reset_index()
                    .sort_values(['n_strains', 'genus'], ascending=[False, True]))
    top_genera = genus_counts.genus.iloc[:2].tolist()
    # These names define the requested two most numerous genera in the saved cohort.
    assert top_genera == ['Bacteroides', 'Bifidobacterium']
    subsets = {'All strains': data, 'A001-A100': data.loc[in_range],
               **{genus: data.loc[data.genus.eq(genus)] for genus in top_genera},
               'Two largest genera combined': data.loc[data.genus.isin(top_genera)]}
    rows, memberships = [], []
    for name, frame in subsets.items():
        np.testing.assert_array_equal(
            frame[['chemical_score', 'unit_response_projection', 'saved_trend']].to_numpy(),
            reference.loc[frame.strain, ['chemical_score', 'unit_response_projection', 'saved_trend']].to_numpy())
        rows.append(dict(subset=name, **subset_metrics(frame)))
        memberships.append(frame.assign(subset=name))
    metrics = pd.DataFrame(rows)
    np.testing.assert_allclose(metrics.iloc[0].fixed_line_r2,
                               settings['projection_r2'], atol=1e-12, rtol=0)
    metrics.to_csv(OUT / 'subset_metrics.csv', index=False)
    pd.concat(memberships, ignore_index=True).to_csv(OUT / 'subset_points.csv', index=False)
    genus_counts.to_csv(OUT / 'genus_counts.csv', index=False)

    colors = {'Bacteroides': '#28789B', 'Bifidobacterium': '#C77B36'}
    bounds = settings['coordinate_limits']
    # Recover the existing line coefficient from a saved point; do not estimate it.
    nonzero = data.loc[data.chemical_score.ne(0)].iloc[0]
    gamma = float(nonzero.saved_trend / nonzero.chemical_score)
    np.testing.assert_allclose(data.saved_trend, gamma * data.chemical_score,
                               atol=1e-14, rtol=1e-14)
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelcolor': '#35464F', 'text.color': '#35464F',
                         'axes.edgecolor': '#9AA7AD', 'svg.fonttype': 'none'}):
        fig, axes = plt.subplots(2, 2, figsize=(10.6, 8), sharex=True, sharey=True)
        names = ['A001-A100', *top_genera, 'Two largest genera combined']
        line_x = np.array(bounds['x'])
        for ax, name in zip(axes.flat, names):
            frame = subsets[name]
            ax.plot(line_x, gamma * line_x, color='#53626A', lw=1.15,
                    linestyle=(0, (4, 3)), zorder=1)
            for genus, group in frame.groupby('genus', sort=False):
                ax.scatter(group.chemical_score, group.unit_response_projection,
                           s=36, color=colors.get(genus, '#9AA7AD'),
                           edgecolors='white', linewidths=.45, alpha=.9, zorder=3)
            ax.axhline(0, color='#E0E5E7', linewidth=.7, zorder=0)
            ax.set(xlim=bounds['x'], ylim=bounds['y'],
                   xticks=[-10, -5, 0, 5], yticks=[-1., -.5, 0, .5])
            row = metrics.loc[metrics.subset.eq(name)].iloc[0]
            ax.set_title(f'{name} (n = {len(frame)})', loc='left', fontsize=11, pad=10)
            ax.text(.035, .94, f'Fixed-line $R^2$ = {row.fixed_line_r2:.2f}',
                    transform=ax.transAxes, va='top', fontsize=10)
        fig.supxlabel('Chemical composition score', y=.075)
        fig.supylabel('Neural configuration score', x=.035)
        handles = [Line2D([], [], marker='o', linestyle='', color=colors[g], label=g)
                   for g in top_genera]
        handles.extend([Line2D([], [], marker='o', linestyle='', color='#9AA7AD', label='Other genera'),
                        Line2D([], [], color='#53626A', linestyle='--', label='Original full-cohort line')])
        fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
                   bbox_to_anchor=(.52, .005), fontsize=9)
        fig.subplots_adjust(left=.10, right=.975, top=.94, bottom=.15,
                            hspace=.30, wspace=.16)
        for extension in ['png', 'pdf', 'svg']:
            fig.savefig(OUT / f'figure4_subset_comparison.{extension}', dpi=180)
        plt.close(fig)

    (OUT / 'caption.txt').write_text(
        'Subsets of the frozen Figure 4A coordinates. A001-A100 includes the 42 strains '
        'with those identifiers that are present in the 106-strain Figure 4 cohort; '
        'it does not contain 100 measured points. Bacteroides (n=29) and Bifidobacterium '
        '(n=11) are the two most numerous genera in that saved cohort, selected by count '
        'before evaluating their fits. The last panel combines these two genera (n=40). '
        'All panels retain the original x/y coordinates, full-cohort axis limits, '
        'PLS directions, centers, scales, and scalar calibration line. '
        'Fixed-line R squared is 1-SSE/SST, with SST measured about each subset\'s '
        'own observed neural-score mean. Negative values indicate that the original '
        'line has greater squared error than that constant subset mean. '
        'The CSV separately reports descriptive Pearson r and r squared; these are '
        'not substituted for the fixed-line R squared. No PLS or regression was '
        'refitted. This is a descriptive subset inspection of the same cohort used '
        'to learn the original axes, not held-out validation.\n', encoding='utf-8')
    for relative, expected in hashes.items():
        assert sha256((ROOT / relative).read_bytes()).hexdigest() == expected
    manifest = dict(
        created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        source_score_id='pls_chemical_score_v1_unit_full_cohort_20261018',
        source_sha256=hashes,
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        selection=dict(strain_range_inclusive=['A001', 'A100'],
                       range_selected_ids=subsets['A001-A100'].strain.tolist(),
                       ids_in_range_absent_from_figure4=[f'A{i:03d}' for i in range(1, 101)
                           if f'A{i:03d}' not in set(data.strain)],
                       top_genera_scope='Original 106-strain Figure 4 cohort',
                       top_genera=top_genera, tie_break='Alphabetical genus name'),
        fixed_line=dict(formula='saved_trend = gamma * chemical_score', gamma=gamma,
                        refitted=False),
        r2_definition='1 - sum_subset((y-saved_trend)^2) / sum_subset((y-mean_subset(y))^2)',
        coordinate_limits=bounds,
        checks=dict(saved_coordinates_and_predictions_exactly_preserved=True,
                    full_cohort_r2_matches_original=True,
                    r2_matches_sklearn=True, source_files_unchanged=True,
                    pls_refitted=False, regression_refitted=False,
                    notebooks_executed=False))
    manifest['output_sha256'] = {p.name: sha256(p.read_bytes()).hexdigest()
        for p in OUT.iterdir() if p.is_file() and p.name != 'manifest.json'}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(metrics[['subset', 'n_strains', 'fixed_line_r2', 'pearson_r_squared']].to_string(index=False))
    print('Checks passed: original coordinates/line/limits retained; no fitting.')


if __name__ == '__main__':
    run()
