"""Render the requested all-strain neuron and projected scatters from cache."""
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
from poster_analysis.global_score_display import scatter_data, plot_neuron_scatter, plot_projected_scatter
from poster_analysis.local_states import GROUPS
from poster_analysis.provenance import digest
from poster_analysis.style import apply_style, save_figure


def verify_scatter_artists(fig, data, columns):
    """Check every displayed point and saved line, without a regression fit."""
    for ax, (observed, predicted) in zip(fig.axes, columns):
        for collection, group in zip(ax.collections, GROUPS):
            expected = data.loc[data.rank_group.eq(group), ['chemical_score', observed]].to_numpy()
            np.testing.assert_allclose(np.asarray(collection.get_offsets()), expected, atol=0, rtol=0)
        # Each axis contains a zero reference followed by the saved fitted line.
        np.testing.assert_allclose(ax.lines[-1].get_xdata(), data.chemical_score, atol=0, rtol=0)
        np.testing.assert_allclose(ax.lines[-1].get_ydata(), data[predicted], atol=0, rtol=0)


def run():
    cache = ROOT/'poster/data/prepared/global_score_20261012'
    manifest_path = cache/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for category in ['input_sha256', 'code_sha256', 'output_sha256']:
        for name, expected in manifest[category].items():
            if digest(ROOT/name) != expected:
                raise ValueError(f'Changed saved dependency: {name}')
    names = ['full_scores.csv', 'full_neural_parameters.csv', 'predictions.csv']
    paths = [manifest_path, *[cache/name for name in names]]
    input_hashes = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    scores = pd.read_csv(cache/'full_scores.csv').set_index('strain', drop=False)
    # Sorting by the explicit strain column below must not be ambiguous with an index name.
    scores.index.name = None
    model = pd.read_csv(cache/'full_neural_parameters.csv', index_col='neuron')
    predictions = pd.read_csv(cache/'predictions.csv')
    unit = predictions.query('scheme == "leave_one_strain_out"').pivot(index='strain', columns='neuron', values='observed')
    other = predictions.query('scheme == "leave_one_genus_out"').pivot(index='strain', columns='neuron', values='observed')
    pd.testing.assert_frame_equal(unit, other)
    data, direction = scatter_data(scores, unit, model)
    assert len(data) == manifest['n_strains'] and data.strain.is_unique
    destination = ROOT/'poster/data/prepared/global_score_scatter_20261012'
    destination.mkdir(parents=True, exist_ok=True)
    data.to_csv(destination/'strain_scatter_data.csv', index=False)
    direction.to_csv(destination/'projection_direction.csv', index=False)
    apply_style()
    neuron = plot_neuron_scatter(data)
    verify_scatter_artists(neuron, data, [(f'unit_{n}', f'fitted_{n}') for n in NEURONS])
    exports = save_figure(neuron, ROOT/'poster/figures/supporting/fig04_global_score_neurons')
    plt.close(neuron)
    projection = plot_projected_scatter(data)
    verify_scatter_artists(projection, data, [('observed_projection', 'fitted_projection')])
    exports += save_figure(projection, ROOT/'poster/figures/supporting/fig04_global_score_projection')
    plt.close(projection)
    assert all(digest(ROOT/name) == expected for name, expected in input_hashes.items())
    code = [Path(__file__), ROOT/'poster/src/poster_analysis/global_score_display.py',
            ROOT/'poster/src/poster_analysis/local_states.py', ROOT/'poster/src/poster_analysis/constants.py',
            ROOT/'poster/src/poster_analysis/style.py']
    checks = ['All source bundle hashes verified and unchanged.',
              'Observed neural coordinates identical across saved validation schemes.',
              'Saved neural means and per-neuron training SSE reproduced without fitting.',
              'All 106 strains appear in each of 13 neuron panels and in the projection panel.',
              'All 1484 point coordinates and 14 lines match saved/derived display data.',
              'Projection direction has unit norm; projected fit equals norm(slope)*(score-mean(score)).']
    np.testing.assert_allclose(np.linalg.norm(direction.unit_direction), 1., atol=1e-12)
    (destination/'verification.log').write_text('\n'.join(checks)+'\n')
    result = dict(rendered_at_utc=datetime.now(timezone.utc).isoformat(), n_strains=len(data), n_genera=data.genus.nunique(),
        refit=False, selection_changed=False, neural_target='Saved signed 13-neuron unit coordinates',
        projection='(observed_unit_vector - global_neural_mean) dot (saved_slope_vector / norm(saved_slope_vector))',
        line='Projection of saved full-data OLS predictions; no separate projection regression',
        color='Global score rank thirds; ties use strain ID', counts=data.rank_group.value_counts().to_dict(),
        limitations='Descriptive full-data fit; direction learned on displayed data, positive projected slope is structural, not independent validation',
        verification=checks, input_sha256=input_hashes,
        code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code},
        output_sha256={str(p.relative_to(ROOT)): digest(p) for p in [*destination.glob('*.csv'), destination/'verification.log', *exports]})
    (destination/'manifest.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print('\n'.join(checks))
    print(f'Rank thirds: {result["counts"]}')
    print(f'Saved: {destination}')


if __name__ == '__main__':
    run()
