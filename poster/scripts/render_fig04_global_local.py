"""Combine the global overview and two poster genera from verified cache only."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'poster/src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from poster_analysis.constants import NEURONS
from poster_analysis.global_local_display import combined_display_data, plot_global_local, PANELS
from poster_analysis.local_states import GROUPS
from poster_analysis.provenance import digest,require_bundle
from poster_analysis.style import apply_style,save_figure


def render():
    global_cache=ROOT/'poster/data/prepared/global_score_scatter_20261012'
    local_cache=ROOT/'poster/data/prepared/local_states_unbinned'
    require_bundle(local_cache,ROOT)
    manifest=json.loads((global_cache/'manifest.json').read_text())
    for category in ['input_sha256','code_sha256','output_sha256']:
        for name,expected in manifest[category].items():
            if digest(ROOT/name)!=expected:
                raise ValueError(f'Changed global source: {name}')
    names=['strain_scores','neural_slopes','group_neural_means']
    paths=[global_cache/'manifest.json',global_cache/'strain_scatter_data.csv',local_cache/'manifest.json',
           *[local_cache/f'{name}.csv' for name in names]]
    inputs={str(p.relative_to(ROOT)):digest(p) for p in paths}
    global_scores=pd.read_csv(global_cache/'strain_scatter_data.csv')
    local_tables={name:pd.read_csv(local_cache/f'{name}.csv') for name in names}
    scores,heat=combined_display_data(global_scores,local_tables)
    apply_style()
    fig=plot_global_local(scores,heat)
    for k,panel in enumerate(PANELS):
        data=scores.loc[scores.panel.eq(panel)].sort_values(['chemical_score','strain'])
        ax,heat_ax=fig.axes[2*k:2*k+2]
        for group,collection in zip(GROUPS,ax.collections):
            expected=data.loc[data.rank_group.eq(group),['chemical_score','display_projection']]
            np.testing.assert_allclose(np.asarray(collection.get_offsets()),expected,atol=0,rtol=0)
        np.testing.assert_allclose(ax.lines[0].get_xdata(),data.chemical_score,atol=0,rtol=0)
        np.testing.assert_allclose(ax.lines[0].get_ydata(),data.display_prediction,atol=0,rtol=0)
        expected=heat.loc[heat.panel.eq(panel)].pivot(index='neuron',columns='rank_group',values='centered_mean').loc[NEURONS,GROUPS]
        np.testing.assert_allclose(heat_ax.collections[0].get_array().ravel(),expected.to_numpy().ravel(),atol=0,rtol=0)
    assert len({fig.axes[k].get_xlim() for k in [0,2,4]})==1
    assert len({fig.axes[k].get_ylim() for k in [0,2,4]})==1
    assert len({fig.axes[k].collections[0].get_clim() for k in [1,3,5]})==1
    output=ROOT/'poster/data/prepared/global_local_display_20261012'
    output.mkdir(parents=True,exist_ok=True)
    scores.to_csv(output/'scatter_data.csv',index=False)
    heat.to_csv(output/'heatmap_data.csv',index=False)
    exports=save_figure(fig,ROOT/'poster/figures/main/fig04_global_and_local_states')
    plt.close(fig)
    caption=('Global and within-genus chemical-neural configurations. Columns show all 106 strains, '
        'Bacteroides (29) and Bifidobacterium (11); the genus cohorts are subsets of the full cohort. '
        'Each panel retains its own saved chemical score, neural mean and unit-length 13-neuron slope direction. '
        'Top: observed centered unit vectors projected onto that panel\'s fitted direction, with projected saved OLS lines. '
        'Shared numerical limits do not imply identical chemical variables or projection directions. '
        'Blue/gray/orange denote score-rank thirds within each panel (36/35/35, 10/10/9, 4/4/3). '
        'Bottom: observed neuron means within thirds minus the corresponding panel mean, with a common color scale and no neuron z-scoring. '
        'Selection uses total 13-coordinate SSE globally and in Bifidobacterium, and ADF-minus-ASH in Bacteroides. '
        'No groups, regressions or neural representations were refitted. All displayed fits are descriptive; '
        'learned projection directions impose positive fitted slopes and do not establish out-of-sample prediction.\n')
    (output/'caption.txt').write_text(caption)
    assert all(digest(ROOT/name)==expected for name,expected in inputs.items())
    code=[Path(__file__),ROOT/'poster/src/poster_analysis/global_local_display.py',
          ROOT/'poster/src/poster_analysis/local_state_display.py',ROOT/'poster/src/poster_analysis/style.py',
          ROOT/'poster/src/poster_analysis/constants.py']
    result=dict(rendered_at_utc=datetime.now(timezone.utc).isoformat(),fits_executed=0,
        cohorts=[dict(panel=panel,n_strains=int(scores.panel.eq(panel).sum())) for panel in PANELS],
        shared_scatter_limits=True,shared_heatmap_scale=True,own_score_and_projection_per_panel=True,
        independent_cohorts=False,local_heatmap_values_preserved=True,
        verification='All 146 plotted point coordinates, three fitted lines and 117 heat cells verified against display tables',
        input_sha256=inputs,code_sha256={str(p.relative_to(ROOT)):digest(p) for p in code},
        output_sha256={str(p.relative_to(ROOT)):digest(p) for p in [*output.glob('*.csv'),output/'caption.txt',*exports]})
    (output/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['fits_executed','cohorts','verification']},indent=2))


if __name__=='__main__':
    render()
