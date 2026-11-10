"""Render saved FIG04 results with a common readout; never fit a model.

Separate from the cached fitting module so a display change does not invalidate
the original fitting provenance. Notebook use: ``plot_main_projections(tables)``.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from .constants import NEURONS
from .local_states import GENERA, GROUPS, GROUP_COLORS


def projection_display_data(tables):
    """Return observed and predicted centered projections from saved parameters.

    Each genus retains its selected chemical state. Its own 13-coordinate slope
    vector defines the unit direction. Predictions are projected saved OLS
    predictions, not another regression on the displayed points.
    """
    frames = []
    for genus in GENERA:
        s = tables['strain_scores'].loc[lambda x: x.genus.eq(genus)].copy()
        m = tables['neural_slopes'].loc[lambda x: x.genus.eq(genus)].set_index('neuron')
        if s.empty or not s.strain.is_unique or not m.index.is_unique:
            raise ValueError('Expected unique strains and saved neuron models')
        m = m.loc[list(NEURONS)]
        y = s[[f'unit_{n}' for n in NEURONS]].to_numpy(float)
        beta = m.slope.to_numpy(float)
        norm = np.linalg.norm(beta)
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError('A nonzero finite saved slope is required for a projection')
        direction = beta / norm
        center = m.genus_mean.to_numpy(float)
        np.testing.assert_allclose(center, y.mean(axis=0), rtol=1e-12, atol=1e-12)
        prediction = m.intercept.to_numpy(float) + s.chemical_score.to_numpy(float)[:, None] * beta
        s['display_projection'] = (y - center) @ direction
        s['display_prediction'] = (prediction - center) @ direction
        s['display_readout'] = 'Projection onto fitted 13-neuron direction'
        np.testing.assert_allclose(s.display_projection, s.fitted_direction_projection,
                                   rtol=1e-12, atol=1e-12)
        if not np.isfinite(s[['chemical_score', 'display_projection', 'display_prediction']]).all().all():
            raise ValueError('All displayed values must be finite')
        frames.append(s)
    return pd.concat(frames, ignore_index=True)


def plot_main_projections(tables):
    """FIG04: same centered projection, limits and colors for both genera.

    Both directions are learned on the displayed data and are descriptive.
    Chemical selection objectives and all saved validation results stay fixed.
    """
    scores = projection_display_data(tables)
    heat_limit = float(np.ceil(tables['group_neural_means'].centered_mean.abs().max() / .05) * .05)
    y_limit = float(np.ceil(np.abs(scores[['display_projection', 'display_prediction']]).to_numpy().max() * 1.12 / .1) * .1)
    x = scores.chemical_score
    x_pad = (x.max() - x.min()) * .08
    fig = plt.figure(figsize=(12, 9))
    fig.suptitle('Local chemical states and neural response patterns', y=.973, fontsize=18, weight='bold')
    positions = [(.105, .54, .35, .26), (.60, .54, .35, .26)]
    heat_positions = [(.105, .153, .35, .285), (.60, .153, .35, .285)]
    for k, genus in enumerate(GENERA):
        s = scores.loc[scores.genus.eq(genus)].sort_values('chemical_score')
        members = tables['selected_members'].loc[lambda f: f.genus.eq(genus)]
        cx = positions[k][0] + positions[k][2] / 2
        fig.text(cx, .917, genus, ha='center', fontsize=16, fontstyle='italic')
        fig.text(cx, .885, f'{len(s)} strains · {s.species.nunique()} recorded species', ha='center', fontsize=11, color='#4C5357')
        fig.text(cx, .855, f'{len(members)} co-varying chemical annotations', ha='center', fontsize=11, color='#4C5357')
        ax = fig.add_axes(positions[k])
        for group in GROUPS:
            part = s.loc[s.rank_group.eq(group)]
            ax.scatter(part.chemical_score, part.display_projection, color=GROUP_COLORS[group], s=44,
                       edgecolor='white', linewidth=.6, zorder=3)
        ax.plot(s.chemical_score, s.display_prediction, color='#51595D', lw=1.25)
        ax.axhline(0, color='#D6D9DB', lw=.6)
        ax.set(xlabel='Chemical-state score', ylabel='Projection onto fitted\n13-neuron direction',
               xlim=(x.min() - x_pad, x.max() + x_pad), ylim=(-y_limit, y_limit))
        ax.text(-.22, 1.02, 'AB'[k], transform=ax.transAxes, fontsize=16, weight='bold')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#ECEEF0', lw=.55)
        ax = fig.add_axes(heat_positions[k])
        g = tables['group_neural_means'].loc[lambda f: f.genus.eq(genus)]
        matrix = g.pivot(index='neuron', columns='rank_group', values='centered_mean').loc[list(NEURONS), GROUPS]
        ax.pcolormesh(np.arange(4) - .5, np.arange(14) - .5, matrix.to_numpy(),
                      cmap='RdBu_r', vmin=-heat_limit, vmax=heat_limit)
        ax.set(xlim=(-.5, 2.5), ylim=(12.5, -.5))
        counts = s.rank_group.value_counts()
        ax.set_yticks(range(13), NEURONS)
        ax.set_xticks(range(3), [f'{group}\n(n = {counts[group]})' for group in GROUPS])
        for tick, group in zip(ax.get_xticklabels(), GROUPS):
            tick.set_color(GROUP_COLORS[group])
        ax.tick_params(length=0, pad=5)
        ax.set_title('Observed neural deviations', pad=11, fontsize=12)
        ax.set_xlabel('Chemical-state thirds', labelpad=8)
        ax.text(-.22, 1.02, 'CD'[k], transform=ax.transAxes, fontsize=16, weight='bold')
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 13, 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=.7)
        ax.tick_params(which='minor', length=0)
    cax = fig.add_axes([.365, .055, .30, .013])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(-heat_limit, heat_limit), cmap='RdBu_r'),
                      cax=cax, orientation='horizontal', ticks=[-heat_limit, 0, heat_limit])
    cb.set_label('Observed unit coefficient − genus mean', fontsize=10, labelpad=4)
    cb.solids.set_rasterized(False)
    cb.outline.set_visible(False)
    return fig


def plot_family_regression_schematic():
    """Hypothetical two-family example; coefficients are chosen, never fitted.

    P=(2,0), Q=(0,2); S=(F1+F2)/2. Score-only prediction is 0.4*S;
    family prediction is 0.3*F1+0.1*F2. These are not study results.
    """
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.6))
    fig.subplots_adjust(left=.07, right=.985, bottom=.20, top=.70, wspace=.48)
    fig.suptitle('Same score, different family composition', y=.98, fontsize=17, weight='bold')
    fig.text(.5, .90, 'Illustration only · hypothetical samples and coefficients',
             ha='center', fontsize=11, color='#596168')
    colors = ['#347FA3', '#C66B36']
    levels = np.array([[2., 0.], [0., 2.]])
    score = levels.mean(axis=1)
    width = .32
    for i, name in enumerate(['Sample P', 'Sample Q']):
        bars = axes[0].bar(np.arange(2) + (i - .5) * width, levels[i], width,
                           color=colors[i], label=name)
        axes[0].bar_label(bars, fmt='%.0f', padding=4, fontsize=11)
    axes[0].set(xticks=[0, 1], xticklabels=['Family 1', 'Family 2'],
                ylim=(0, 2.5), ylabel='Family level (standardized)', title='Family composition')
    axes[0].legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.17), ncol=2,
                   fontsize=10, handlelength=1.2, columnspacing=1)
    for ax, prediction, title in [(axes[1], .4 * score, 'Score-only prediction'),
                                  (axes[2], levels @ np.array([.3, .1]), 'Family-model prediction')]:
        bars = ax.bar([0, 1], prediction, width=.55, color=colors)
        ax.bar_label(bars, fmt='%.1f', padding=5, fontsize=12)
        ax.set(xticks=[0, 1], xticklabels=['P', 'Q'], ylim=(0, .8),
               ylabel='Predicted response (a.u.)', title=title)
        ax.set_yticks([0, .2, .4, .6, .8])
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#ECEEF0', lw=.6)
    return fig
