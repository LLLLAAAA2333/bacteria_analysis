"""Scatter views of the saved global score model; no fitting or selection.

The projection uses the full-data 13-neuron slope direction and global neural
mean. Both plots describe the fitted data, not held-out predictive performance.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .constants import NEURONS
from .local_states import GROUPS, GROUP_COLORS, rank_thirds


def scatter_data(scores, observed, model):
    """Align saved [strain, 13] unit targets with one score and 13 OLS lines."""
    if not all(f.index.is_unique for f in [scores, observed, model]):
        raise ValueError('Expected unique strain and neuron indices')
    if set(scores.index) != set(observed.index):
        raise ValueError('Score and neural strain sets must match')
    frame = scores.copy()
    observed, model = observed.loc[frame.index, NEURONS], model.loc[NEURONS]
    x, y = frame.chemical_score.to_numpy(float), observed.to_numpy(float)
    beta, intercept = model.slope.to_numpy(float), model.intercept.to_numpy(float)
    center = model.training_mean.to_numpy(float)
    if not all(np.isfinite(a).all() for a in [x, y, beta, intercept, center]):
        raise ValueError('Finite saved scores, targets and parameters are required')
    norm = np.linalg.norm(beta)
    if norm <= 1e-12:
        raise ValueError('A nonzero slope vector is required for projection')
    np.testing.assert_allclose(np.linalg.norm(y, axis=1), 1., atol=1e-12)
    np.testing.assert_allclose(center, y.mean(axis=0), atol=1e-12)
    fitted = intercept + x[:, None] * beta
    np.testing.assert_allclose(np.sum((y - fitted)**2, axis=0), model.sse_model, atol=1e-12)
    np.testing.assert_allclose(intercept + x.mean()*beta, center, atol=1e-12)
    frame['rank_group'] = rank_thirds(frame.chemical_score).rank_group
    direction = beta / norm
    for j, neuron in enumerate(NEURONS):
        frame[f'unit_{neuron}'] = y[:, j]
        frame[f'fitted_{neuron}'] = fitted[:, j]
    frame['observed_projection'] = (y - center) @ direction
    frame['fitted_projection'] = (fitted - center) @ direction
    np.testing.assert_allclose(frame.fitted_projection, norm * (x - x.mean()), atol=1e-12)
    parameters = pd.DataFrame(dict(neuron=NEURONS, slope=beta, unit_direction=direction,
                                   neural_center=center, slope_vector_norm=norm))
    return frame.sort_values(['chemical_score', 'strain']), parameters


def _points(ax, data, column, size):
    for group in GROUPS:
        part = data.loc[data.rank_group.eq(group)]
        ax.scatter(part.chemical_score, part[column], color=GROUP_COLORS[group],
                   s=size, alpha=.8, edgecolor='white', linewidth=.45, zorder=3)


def _legend(data):
    counts = data.rank_group.value_counts()
    return [Line2D([0], [0], marker='o', linestyle='none', color=GROUP_COLORS[group],
                   label=f'{group} (n = {counts[group]})', markersize=6) for group in GROUPS]


def plot_neuron_scatter(data):
    """All strains and all neurons, shared score scale and separate y limits."""
    fig, axes = plt.subplots(3, 5, figsize=(16, 9), sharex=True, layout='constrained')
    for neuron, ax in zip(NEURONS, axes.flat):
        ax.axhline(0, color='#CDD1D3', lw=.7, zorder=1)
        _points(ax, data, f'unit_{neuron}', 25)
        ax.plot(data.chemical_score, data[f'fitted_{neuron}'], color='#51595D', lw=1.3, zorder=2)
        ax.set_title(neuron, fontsize=12)
        ax.grid(axis='y', color='#ECEEF0', lw=.6)
        ax.tick_params(labelsize=9, labelbottom=True)
        ax.margins(x=.06, y=.12)
    for ax in list(axes.flat)[len(NEURONS):]:
        ax.set_axis_off()
    axes[2, 3].legend(handles=_legend(data), title='Score rank thirds', loc='center', frameon=False)
    fig.suptitle(f'All strains | Observed coordinates and saved linear fits | n = {len(data)}', fontsize=16)
    fig.supxlabel('Unified chemical score')
    fig.supylabel('Observed unit coefficient')
    return fig


def plot_projected_scatter(data):
    """Globally centered observed vectors projected on the saved unit slope."""
    fig, ax = plt.subplots(figsize=(7.2, 5.5), layout='constrained')
    ax.axhline(0, color='#CDD1D3', lw=.7, zorder=1)
    _points(ax, data, 'observed_projection', 40)
    ax.plot(data.chemical_score, data.fitted_projection, color='#51595D', lw=1.4, zorder=2)
    ax.set(xlabel='Unified chemical score', ylabel='Projection onto fitted\n13-neuron direction')
    ax.set_title(f'All strains | Fitted-direction projection\n{len(data)} strains · {data.genus.nunique()} genera', fontsize=13, pad=12)
    ax.grid(axis='y', color='#ECEEF0', lw=.6)
    ax.margins(x=.06, y=.10)
    ax.legend(handles=_legend(data), title='Score rank thirds', loc='upper left', frameon=False, fontsize=9, title_fontsize=9)
    return fig
