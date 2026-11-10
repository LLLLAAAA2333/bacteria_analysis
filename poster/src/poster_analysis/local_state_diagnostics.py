"""Notebook-callable inspections of saved FIG04 scores and OLS coefficients.

These functions do not discover states or fit models. Responses are signed,
row-unit-normalized template coefficients, not raw calcium measurements.
"""
import numpy as np
import matplotlib.pyplot as plt

from .constants import NEURONS
from .local_states import GROUPS, GROUP_COLORS


def plot_score_neurons(tables, genus, *, residuals=False):
    """Plot all saved strains against their selected score, one panel per neuron.

    ``tables`` contains the FIG04 ``strain_scores`` and ``neural_slopes``
    DataFrames. Each panel uses its own y limits, in unchanged unit-coordinate
    units; x limits are shared within a genus. The optional residual view shows
    observed minus saved OLS prediction. Neither view establishes linearity or
    estimates out-of-sample performance after full-data state selection.
    """
    scores = tables['strain_scores']
    scores = scores.loc[scores.genus.eq(genus)].sort_values(['chemical_score', 'strain'])
    models = tables['neural_slopes']
    models = models.loc[models.genus.eq(genus)].set_index('neuron')
    if scores.empty or not scores.strain.is_unique or not models.index.is_unique:
        raise ValueError('Expected nonempty, unique saved strains and neuron models')
    models = models.loc[list(NEURONS)]
    x = scores.chemical_score.to_numpy(float)
    observed = scores[[f'unit_{neuron}' for neuron in NEURONS]].to_numpy(float)
    prediction = (models.intercept.to_numpy(float)[None, :]
                  + x[:, None] * models.slope.to_numpy(float)[None, :])
    if not all(np.isfinite(v).all() for v in (x, observed, prediction)):
        raise ValueError('Scores, responses and saved predictions must be finite')
    if not scores.rank_group.isin(GROUPS).all():
        raise ValueError('Unknown chemical-score rank group')

    fig, axes = plt.subplots(3, 5, figsize=(14, 8), sharex=True,
                             layout='constrained')
    values = observed - prediction if residuals else observed
    for j, (neuron, ax) in enumerate(zip(NEURONS, axes.flat)):
        ax.axhline(0, color='#CDD1D3', lw=.7, zorder=1)
        for group in GROUPS:
            mask = scores.rank_group.eq(group).to_numpy()
            ax.scatter(x[mask], values[mask, j], s=34, alpha=.8,
                       color=GROUP_COLORS[group], edgecolor='white',
                       linewidth=.5, zorder=3)
        if not residuals:
            ax.plot(x, prediction[:, j], color='#51595D', lw=1.2, zorder=2)
        ax.set_title(neuron, fontsize=12)
        ax.grid(axis='y', color='#ECEEF0', lw=.6)
        ax.tick_params(labelsize=9, labelbottom=True)
        ax.margins(x=.08, y=.15)
    for ax in list(axes.flat)[len(NEURONS):]:
        ax.set_visible(False)
    title = 'Residuals from saved linear fits' if residuals else 'Observed coordinates and saved linear fits'
    fig.suptitle(f'{genus} | {title} | n = {len(scores)} strains', fontsize=15)
    fig.supxlabel('Chemical-state score')
    fig.supylabel('Observed − fitted unit coefficient' if residuals else 'Observed unit coefficient')
    return fig
