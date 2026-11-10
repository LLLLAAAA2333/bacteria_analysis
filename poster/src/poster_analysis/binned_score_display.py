"""Observed response summaries across fixed equal-count chemical-score bins."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .constants import NEURONS


def binned_neural_means(frame, n_bins=5):
    """Return bin membership, boundaries, and observed neuron summaries.

    Color values subtract each neuron's all-strain mean, retaining a or u
    units. SD and quartiles describe within-bin variation, not confidence
    intervals. Bins depend only on chemical score; no model prediction is read.
    """
    columns = [f'observed_{n}' for n in NEURONS]
    frame = frame.sort_values(['chemical_score', 'strain']).reset_index(drop=True)
    if not frame.strain.is_unique or len(frame) < 2*n_bins:
        raise ValueError('Require unique strains and at least two observations per requested bin')
    if not np.isfinite(frame[['chemical_score', *columns]].to_numpy()).all():
        raise ValueError('Finite observed neural coefficients and scores are required')
    labels, edges = pd.qcut(frame.chemical_score, q=n_bins, labels=False, retbins=True)
    membership = frame[['strain', 'chemical_score']].assign(score_bin=labels+1)
    overall = frame[columns].mean()
    rows, bins = [], []
    for label in range(n_bins):
        mask = labels.eq(label)
        part = frame.loc[mask]
        if len(part) < 2:
            raise ValueError('Too few strains in a score bin; do not conceal sparse coverage')
        common = dict(score_bin=label+1, n_strains=len(part), score_median=part.chemical_score.median(),
            score_min=part.chemical_score.min(), score_max=part.chemical_score.max(),
            lower_edge=edges[label], upper_edge=edges[label+1])
        bins.append(common)
        for neuron in NEURONS:
            values = part[f'observed_{neuron}']
            baseline = float(overall[f'observed_{neuron}'])
            rows.append(dict(**common, neuron=neuron, mean=float(values.mean()), overall_mean=baseline,
                mean_deviation=float(values.mean()-baseline), median=float(values.median()),
                sample_sd=float(values.std(ddof=1)), q25=float(values.quantile(.25)), q75=float(values.quantile(.75))))
    summary = pd.DataFrame(rows)
    # Centering must preserve the original observations' overall mean.
    weighted = (summary.mean_deviation*summary.n_strains).groupby(summary.neuron).sum()
    np.testing.assert_allclose(weighted, 0., atol=1e-12)
    assert len(membership) == summary.groupby('score_bin').n_strains.first().sum()
    return membership, pd.DataFrame(bins), summary


def neuron_trend_order(table):
    """Order all neurons by descending Spearman trend across the score bins.

    This is a descriptive display order, not an association test. Constant
    patterns retain an undefined rho and sort last; ties use the fixed panel
    order. No neuron is selected or removed.
    """
    rows = []
    for original_rank, neuron in enumerate(NEURONS):
        part = table.loc[table.neuron.eq(neuron)].sort_values('score_bin')
        values = part.mean_deviation
        rho = values.corr(part.score_median, method='spearman') if values.nunique() > 1 else np.nan
        rows.append(dict(neuron=neuron, spearman_rho=rho, original_rank=original_rank+1))
    order = pd.DataFrame(rows).sort_values(['spearman_rho', 'original_rank'], ascending=[False, True], na_position='last')
    order = order.reset_index(drop=True)
    order['row_rank'] = np.arange(1, len(order)+1)
    return order


def plot_binned_neural_means(tables, bins, neuron_orders=None):
    """All 13 neurons for the supplied a and/or u tables, without rescaling."""
    targets = [target for target in ['a', 'u'] if target in tables]
    if not targets or set(tables) != set(targets):
        raise ValueError('Supply amplitude a and/or unit-response u summary tables')
    width = (5.8 if len(bins) <= 5 else 8.6) if len(targets) == 1 else (10.8 if len(bins) <= 5 else 15.5)
    fig, axes = plt.subplots(1, len(targets), figsize=(width, 6.4), squeeze=False, layout='constrained')
    axes = axes[0]
    artists = []
    titles = {'a': 'Response amplitude (a)', 'u': 'Neural configuration (u)'}
    for ax, target in zip(axes, targets):
        order = list(NEURONS if neuron_orders is None else neuron_orders[target])
        if len(order) != len(NEURONS) or set(order) != set(NEURONS):
            raise ValueError('Display order must retain each of the 13 neurons exactly once')
        matrix = tables[target].pivot(index='neuron', columns='score_bin', values='mean_deviation').loc[
            order, bins.score_bin].to_numpy()
        limit = max(float(np.abs(matrix).max()), 1e-12)
        artist = ax.imshow(matrix, cmap='RdBu_r', vmin=-limit, vmax=limit,
                           aspect='auto', interpolation='nearest')
        labels = [f'{r.score_median:.2f}\n(n={int(r.n_strains)})' for r in bins.itertuples(index=False)]
        ax.set(xticks=np.arange(len(bins)), xticklabels=labels,
               yticks=np.arange(len(order)), yticklabels=order,
               xlabel='Global chemical score (bin median)', title=titles[target] if len(targets) > 1 else '')
        ax.tick_params(axis='x', labelsize=9, length=0, pad=6)
        ax.tick_params(axis='y', length=0)
        colorbar = fig.colorbar(artist, ax=ax, fraction=.05, pad=.035)
        colorbar.set_label('Mean deviation (ΔF/F₀)' if target == 'a' else 'Mean deviation (unit coefficient)', fontsize=10)
        colorbar.ax.tick_params(labelsize=9)
        artists.append(artist)
    title = 'Mean neural deviations across chemical-score bins' if neuron_orders is None else 'Neural deviations ordered by chemical-score trend'
    if targets == ['a']:
        title = 'Neural amplitude across chemical-score bins'
    fig.suptitle(title, fontsize=14, weight='bold')
    return fig, axes, artists
