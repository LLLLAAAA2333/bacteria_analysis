"""Combine global and within-genus saved displays; no fitting or selection."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from .constants import NEURONS
from .local_states import GENERA, GROUPS, GROUP_COLORS
from .local_state_display import projection_display_data

PANELS = ['All strains', *GENERA]


def combined_display_data(global_scores, local_tables):
    """Preserve each cohort's saved score, center, direction and rank thirds.

    The global cohort contains the two local cohorts; these are overlapping
    views, not independent samples or a single shared biological projection.
    """
    columns = ['strain', 'chemical_score', 'rank_group', 'display_projection',
               'display_prediction', *[f'unit_{n}' for n in NEURONS]]
    global_frame = global_scores.rename(columns={'observed_projection':'display_projection',
                                                 'fitted_projection':'display_prediction'})
    frames = [global_frame[columns].assign(panel='All strains')]
    local = projection_display_data(local_tables)
    for genus in GENERA:
        frames.append(local.loc[local.genus.eq(genus), columns].assign(panel=genus))
    scores = pd.concat(frames, ignore_index=True)
    heats = []
    for panel in PANELS:
        part = scores.loc[scores.panel.eq(panel)]
        if part.empty or not part.strain.is_unique:
            raise ValueError('Each panel requires unique saved strain IDs')
        values = part[[f'unit_{n}' for n in NEURONS]]
        center = values.mean().to_numpy()
        for group in GROUPS:
            mask = part.rank_group.eq(group)
            mean = values.loc[mask].mean().to_numpy()
            for j, neuron in enumerate(NEURONS):
                heats.append(dict(panel=panel, rank_group=group, neuron=neuron, n=int(mask.sum()),
                                  observed_mean=mean[j], panel_mean=center[j], centered_mean=mean[j]-center[j]))
    heat = pd.DataFrame(heats)
    # The two poster heatmaps keep their numerical values exactly (roundoff aside).
    for genus in GENERA:
        expected = local_tables['group_neural_means'].query('genus == @genus').pivot(
            index='neuron', columns='rank_group', values='centered_mean').loc[NEURONS, GROUPS]
        actual = heat.query('panel == @genus').pivot(
            index='neuron', columns='rank_group', values='centered_mean').loc[NEURONS, GROUPS]
        np.testing.assert_allclose(actual, expected, atol=1e-12)
    if not np.isfinite(scores[['chemical_score','display_projection','display_prediction']]).all().all():
        raise ValueError('Display coordinates must be finite')
    return scores, heat


def plot_global_local(scores, heat):
    """Three matched columns: global, Bacteroides, Bifidobacterium."""
    fig = plt.figure(figsize=(15.5, 8.6))
    fig.suptitle('Chemical–neural patterns across and within genera', y=.976, fontsize=17, weight='bold')
    lefts, width = [.07, .387, .704], .264
    x = scores.chemical_score
    pad = .07*(x.max()-x.min())
    xlim = (x.min()-pad, x.max()+pad)
    ylim = float(np.ceil(np.abs(scores[['display_projection','display_prediction']]).to_numpy().max()*1.08/.1)*.1)
    heatlim = float(np.ceil(heat.centered_mean.abs().max()/.05)*.05)
    for k, panel in enumerate(PANELS):
        part = scores.loc[scores.panel.eq(panel)].sort_values(['chemical_score','strain'])
        middle = lefts[k]+width/2
        fig.text(middle, .908, panel, ha='center', fontsize=15,
                 fontstyle='normal' if k==0 else 'italic')
        fig.text(middle, .871, f'{len(part)} strains', ha='center', fontsize=11, color='#4C5357')
        ax = fig.add_axes([lefts[k], .55, width, .27])
        for group in GROUPS:
            s = part.loc[part.rank_group.eq(group)]
            ax.scatter(s.chemical_score, s.display_projection, color=GROUP_COLORS[group],
                       s=32, alpha=.85, edgecolor='white', linewidth=.5, zorder=3)
        ax.plot(part.chemical_score, part.display_prediction, color='#51595D', lw=1.3, zorder=2)
        ax.axhline(0, color='#D6D9DB', lw=.6, zorder=1)
        ax.set(xlim=xlim, ylim=(-ylim,ylim), xlabel='Global score' if k==0 else 'Within-genus score')
        if k==0:
            ax.set_ylabel('Projection onto fitted\n13-neuron direction')
        ax.grid(axis='y', color='#ECEEF0', lw=.6)
        ax.text(-.12,1.015,'ABC'[k],transform=ax.transAxes,fontsize=14,weight='bold')

        ax = fig.add_axes([lefts[k], .164, width, .275])
        matrix = heat.loc[heat.panel.eq(panel)].pivot(index='neuron',columns='rank_group',values='centered_mean').loc[NEURONS,GROUPS]
        ax.pcolormesh(np.arange(4)-.5, np.arange(14)-.5, matrix.to_numpy(),
                      cmap='RdBu_r', vmin=-heatlim, vmax=heatlim)
        ax.set(xlim=(-.5,2.5), ylim=(12.5,-.5))
        ax.set_yticks(range(13), NEURONS if k==0 else ['']*13)
        counts = part.rank_group.value_counts()
        ax.set_xticks(range(3),[f'{group}\n(n = {counts[group]})' for group in GROUPS])
        for tick,group in zip(ax.get_xticklabels(),GROUPS):
            tick.set_color(GROUP_COLORS[group])
        ax.tick_params(length=0,pad=4)
        ax.text(-.12,1.02,'DEF'[k],transform=ax.transAxes,fontsize=14,weight='bold')
        ax.set_xticks(np.arange(-.5,3,1),minor=True)
        ax.set_yticks(np.arange(-.5,13,1),minor=True)
        ax.grid(which='minor',color='white',linewidth=.65)
        ax.tick_params(which='minor',length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.52,.465,'Observed neural deviations',ha='center',fontsize=12)
    fig.text(.52,.095,'Score rank thirds within each panel',ha='center',fontsize=10)
    cax = fig.add_axes([.37,.05,.30,.013])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(-heatlim,heatlim),cmap='RdBu_r'),cax=cax,
                      orientation='horizontal',ticks=[-heatlim,0,heatlim])
    cb.set_label('Observed unit coefficient − panel mean',fontsize=10,labelpad=3)
    cb.solids.set_rasterized(False)
    cb.outline.set_visible(False)
    return fig
