"""Render FIG04 from verified saved results; no notebook execution or fitting.

From the repository root:
    .pixi/envs/default/bin/python poster/scripts/render_fig04_common_projection.py
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'poster/src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from poster_analysis.local_states import DISPLAY_TABLES, GENERA, GROUPS
from poster_analysis.constants import NEURONS
from poster_analysis.local_state_display import (
    plot_main_projections, projection_display_data, plot_family_regression_schematic,
)
from poster_analysis.provenance import require_bundle, digest
from poster_analysis.style import apply_style, save_figure


def render():
    source = ROOT / 'poster/data/prepared/local_states_unbinned'
    require_bundle(source, ROOT)
    paths = [source / f'{name}.csv' for name in DISPLAY_TABLES]
    before = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    tables = {name: pd.read_csv(source / f'{name}.csv') for name in DISPLAY_TABLES}
    originals = {name: frame.copy(deep=True) for name, frame in tables.items()}
    apply_style()
    display = projection_display_data(tables)
    fig = plot_main_projections(tables)
    checks = []
    for k, genus in enumerate(GENERA):
        s = display.loc[display.genus.eq(genus)]
        ax, heat_ax = fig.axes[2*k:2*k+2]
        for group, collection in zip(GROUPS, ax.collections):
            expected = s.loc[s.rank_group.eq(group)].sort_values('chemical_score')
            np.testing.assert_allclose(collection.get_offsets(),
                                       expected[['chemical_score', 'display_projection']])
        line_x, line_y = ax.lines[0].get_data()
        expected = s.sort_values('chemical_score')
        np.testing.assert_allclose(line_y, expected.display_prediction)
        m = tables['neural_slopes'].loc[lambda x: x.genus.eq(genus)]
        np.testing.assert_allclose(line_y,
            np.linalg.norm(m.slope) * (line_x - s.chemical_score.mean()), atol=1e-12)
        heat = tables['group_neural_means'].loc[lambda f: f.genus.eq(genus)]
        heat = heat.pivot(index='neuron', columns='rank_group', values='centered_mean').loc[list(NEURONS), GROUPS]
        np.testing.assert_allclose(heat_ax.collections[0].get_array().ravel(), heat.to_numpy().ravel())
        checks.append(dict(genus=genus, n_points=len(s), n_families=tables['selected_members'].loc[lambda f: f.genus.eq(genus)].family.nunique(),
                           point_projection_max_error=float(np.max(np.abs(s.display_projection - s.fitted_direction_projection))),
                           heatmap_unchanged=True))
    assert fig.axes[0].get_ylim() == fig.axes[2].get_ylim()
    assert fig.axes[0].get_xlim() == fig.axes[2].get_xlim()
    assert fig.axes[0].get_ylabel() == fig.axes[2].get_ylabel()
    output_dir = ROOT / 'poster/figures'
    previous = {}
    for ext in ('png', 'svg', 'pdf'):
        existing = output_dir / 'main' / f'fig04_local_chemical_states.{ext}'
        backup = output_dir / 'supporting' / f'fig04_before_common_projection_20261011.{ext}'
        if existing.exists() and not backup.exists():
            shutil.copyfile(existing, backup)
        if backup.exists():
            previous[str(backup.relative_to(ROOT))] = digest(backup)
    outputs = save_figure(fig, output_dir / 'main/fig04_local_chemical_states')
    fig.canvas.draw()
    plt.close(fig)
    schematic = plot_family_regression_schematic()
    np.testing.assert_allclose([bar.get_height() for bar in schematic.axes[1].patches], [.4, .4])
    np.testing.assert_allclose([bar.get_height() for bar in schematic.axes[2].patches], [.6, .2])
    outputs += save_figure(schematic, output_dir / 'supporting/fig04_family_regression_schematic')
    plt.close(schematic)
    for name, frame in tables.items():
        pd.testing.assert_frame_equal(frame, originals[name])
    assert before == {str(p.relative_to(ROOT)): digest(p) for p in paths}
    display.to_csv(ROOT / 'poster/tables/fig04_common_projection_display.csv', index=False)
    outputs += [ROOT / 'poster/tables/fig04_common_projection_display.csv']
    metadata = dict(
        purpose='Display-only change: common learned projection for both genera',
        fits_executed=0, selected_states_unchanged=True, validation_results_unchanged=True,
        formula='(unit neural vector - saved genus mean) dot (saved slope / L2 norm of saved slope)',
        line='Projection of saved intercept + saved slope * chemical score; no new regression',
        shared_x_and_y_limits=True,
        interpretation='Directions differ by genus and are learned on the displayed data. Positive training slope follows from the axis definition, not independent prediction evidence.',
        input_sha256=before,
        code_sha256={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT / 'poster/src/poster_analysis/local_state_display.py']},
        checks=checks, previous_figures=previous,
        output_sha256={str(p.relative_to(ROOT)): digest(p) for p in outputs},
        schematic=dict(hypothetical=True, samples={'P':[2, 0], 'Q':[0, 2]},
                       score='(F1+F2)/2', score_model='0.4*S', family_model='0.3*F1+0.1*F2',
                       no_observations_or_fitted_coefficients=True))
    (ROOT / 'poster/tables/fig04_common_projection_render.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({'fits_executed':0, 'checks':checks, 'figures':[str(p) for p in outputs]}, indent=2))


if __name__ == '__main__':
    render()
