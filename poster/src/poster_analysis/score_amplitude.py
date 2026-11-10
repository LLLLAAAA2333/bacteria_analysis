"""Amplitude-target checks using the existing global-score folds and rules.

Targets are strain x neuron tables. a retains signed template coefficients in
delta F/F0; u is normalized within strain. No target scaling is done here.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .constants import NEURONS
from .global_score import genus_controls, summarize_predictions
from .local_states import fit_ols


def refit_saved_scores(x, targets, context, selections, chemical_parameters):
    """Refit targets using each old TRAINING fold's saved chemical score.

    The full-cohort four-member formula is deliberately not used in these
    folds. Test target values enter only the exported observed column.
    """
    if not (x.index.equals(targets.index) and x.index.equals(context.index)):
        raise ValueError('Chemical, neural and context rows must be aligned')
    predictions, neural, means = [], [], []
    for fold in selections.itertuples(index=False):
        train, test = json.loads(fold.train_ids_json), json.loads(fold.test_ids_json)
        if set(train) & set(test) or set(train) | set(test) != set(x.index):
            raise ValueError('Saved fold is not a complete disjoint partition')
        if fold.scheme == 'leave_one_genus_out':
            if set(context.loc[train, 'genus']) & set(context.loc[test, 'genus']):
                raise ValueError('A held-out genus is present in training')
        common = dict(scheme=fold.scheme, fold_id=fold.fold_id)
        cp = chemical_parameters.loc[
            chemical_parameters.scheme.eq(fold.scheme)
            & chemical_parameters.fold_id.eq(fold.fold_id)
        ].set_index('annotation')
        np.testing.assert_allclose(cp['mean'], x.loc[train, cp.index].mean(), atol=1e-12)
        np.testing.assert_allclose(cp.sd, x.loc[train, cp.index].std(ddof=1), atol=1e-12)
        members = cp.weight.dropna().index
        if len(members):
            score = ((x[members] - cp.loc[members, 'mean']) / cp.loc[members, 'sd']) @ cp.loc[members, 'weight']
        else:
            score = pd.Series(0., index=x.index)
        model = fit_ols(score.loc[train], targets.loc[train])
        control = genus_controls(score.loc[train], targets.loc[train], context.loc[train, 'genus'],
                                 score.loc[test], context.loc[test, 'genus'])
        fitted = model.intercept.to_numpy() + score.loc[test].to_numpy()[:, None] * model.slope.to_numpy()
        low, high = score.loc[train].min(), score.loc[train].max()
        for k, strain in enumerate(test):
            for j, neuron in enumerate(targets.columns):
                predictions.append(dict(**common, strain=strain, genus=context.loc[strain, 'genus'],
                    neuron=neuron, observed=targets.loc[strain, neuron], chemical_score=score.loc[strain],
                    known_genus=bool(control['known_genus'][k]),
                    outside_training_score_range=bool(score.loc[strain] < low or score.loc[strain] > high),
                    training_mean=model.loc[neuron, 'genus_mean'], score_linear=fitted[k, j],
                    genus_mean=control['genus_mean'][k, j], genus_score=control['genus_score'][k, j]))
        for j, neuron in enumerate(targets.columns):
            row = model.loc[neuron]
            neural.append(dict(**common, neuron=neuron, intercept=row.intercept, slope=row.slope,
                training_mean=row.genus_mean, within_genus_slope=control['slope'][j]))
            for genus in control['score_means'].index:
                means.append(dict(**common, genus=genus, neuron=neuron,
                    score_mean=control['score_means'].loc[genus],
                    neural_mean=control['neural_means'].loc[genus, neuron]))
    result = dict(predictions=pd.DataFrame(predictions), neural_parameters=pd.DataFrame(neural),
                  genus_training_means=pd.DataFrame(means), selections=selections.copy(),
                  chemical_parameters=chemical_parameters.copy())
    result['performance'], result['genus_performance'] = summarize_predictions(result['predictions'])
    return result


def verify_folds(result, x, targets, context):
    """Rebuild predictions and compare OLS to an independent least-squares solve."""
    pred = result['predictions']
    if pred.duplicated(['scheme', 'strain', 'neuron']).any():
        raise ValueError('Duplicate held-out observation')
    checks = []
    for fold in result['selections'].itertuples(index=False):
        train, test = json.loads(fold.train_ids_json), json.loads(fold.test_ids_json)
        assert set(train).isdisjoint(test) and set(train) | set(test) == set(x.index)
        if fold.scheme == 'leave_one_genus_out':
            assert set(context.loc[train, 'genus']).isdisjoint(context.loc[test, 'genus'])
        cp = result['chemical_parameters'].loc[lambda d:
            d.scheme.eq(fold.scheme) & d.fold_id.eq(fold.fold_id)].dropna(subset=['weight']).set_index('annotation')
        score = ((x[cp.index] - cp['mean']) / cp.sd) @ cp.weight if len(cp) else pd.Series(0., index=x.index)
        nm = result['neural_parameters'].loc[lambda d:
            d.scheme.eq(fold.scheme) & d.fold_id.eq(fold.fold_id)].set_index('neuron').loc[targets.columns]
        expected = nm.intercept.to_numpy() + score.loc[test].to_numpy()[:, None] * nm.slope.to_numpy()
        design = np.column_stack([np.ones(len(train)), score.loc[train]])
        independent = np.column_stack([np.ones(len(test)), score.loc[test]]) @ np.linalg.lstsq(
            design, targets.loc[train].to_numpy(), rcond=None)[0]
        part = pred.loc[pred.scheme.eq(fold.scheme) & pred.fold_id.eq(fold.fold_id)]
        actual = part.pivot(index='strain', columns='neuron', values='score_linear').loc[test, targets.columns].to_numpy()
        observed = part.pivot(index='strain', columns='neuron', values='observed').loc[test, targets.columns]
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(actual, independent, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(observed, targets.loc[test], atol=1e-12)
        np.testing.assert_allclose(nm.training_mean, targets.loc[train].mean(), atol=1e-12)
        np.testing.assert_allclose(part.groupby('strain').chemical_score.first().loc[test], score.loc[test], atol=1e-12)
        checks.append(dict(scheme=fold.scheme, fold_id=fold.fold_id,
            reconstruction_error=float(np.max(np.abs(actual - expected))),
            independent_ols_error=float(np.max(np.abs(actual - independent)))))
    for _, part in pred.groupby('scheme'):
        assert len(part) == len(targets) * targets.shape[1]
        assert set(part.strain) == set(targets.index)
    return pd.DataFrame(checks)


def projection_data(scores, targets, model):
    """Observed and fitted projections for either a or u; preserve every value."""
    target = targets.loc[scores.index, NEURONS]
    model = model.loc[NEURONS]
    y, x = target.to_numpy(), scores.chemical_score.to_numpy()
    beta, alpha = model.slope.to_numpy(), model.intercept.to_numpy()
    norm = np.linalg.norm(beta)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError('Projection requires a finite, nonzero fitted direction')
    center, direction = y.mean(axis=0), beta / norm
    fitted = alpha + x[:, None] * beta
    np.testing.assert_allclose(alpha + x.mean() * beta, center, atol=1e-12)
    np.testing.assert_allclose(np.sum((y - fitted)**2, axis=0), model.sse_model, atol=1e-12)
    frame = scores.copy()
    frame.index.name = None
    frame['strain'] = frame.index
    frame['observed_projection'] = (y - center) @ direction
    frame['fitted_projection'] = (fitted - center) @ direction
    np.testing.assert_allclose(frame.fitted_projection, norm * (x - x.mean()), atol=1e-12)
    for j, neuron in enumerate(NEURONS):
        frame[f'observed_{neuron}'] = y[:, j]
        frame[f'fitted_{neuron}'] = fitted[:, j]
    parameters = pd.DataFrame(dict(neuron=NEURONS, neural_center=center,
                                   unit_direction=direction, slope=beta, intercept=alpha))
    frame = frame.sort_values(['chemical_score', 'strain']).reset_index(drop=True)
    frame['column_rank'] = np.arange(1, len(frame) + 1)
    return frame, parameters


def plot_score_heatmap(frame, target, score_label):
    """One descriptive projection and the complete 13 x strain observation map."""
    if target not in {'u', 'a'}:
        raise ValueError('Expected a or u target')
    fig = plt.figure(figsize=(11.2, 7.5), layout='constrained')
    grid = fig.add_gridspec(2, 2, width_ratios=[1, .025], height_ratios=[1, 1.2], hspace=.17)
    scatter, heat = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])
    cax = fig.add_subplot(grid[1, 1])
    scatter.scatter(frame.chemical_score, frame.observed_projection, s=27, color='#70858F',
                    edgecolor='white', linewidth=.4, alpha=.85, zorder=3)
    scatter.plot(frame.chemical_score, frame.fitted_projection, color='#35464F', lw=1.4)
    scatter.axhline(0, color='#D6DDE0', lw=.7, zorder=0)
    scatter.set(xlabel=score_label,
                ylabel='Neural projection' if target == 'u' else 'Neural projection (ΔF/F₀)')
    scatter.margins(x=.05, y=.1)
    scatter.grid(axis='y', color='#EDF0F2', lw=.6)
    matrix = frame[[f'observed_{n}' for n in NEURONS]].to_numpy().T
    limit = max(float(np.max(np.abs(matrix))), 1e-12)
    im = heat.imshow(matrix, cmap='RdBu_r', vmin=-limit, vmax=limit,
                     aspect='auto', interpolation='nearest')
    ticks = np.unique(np.r_[0, np.arange(24, len(frame), 25), len(frame)-1])
    heat.set(yticks=np.arange(len(NEURONS)), yticklabels=NEURONS,
             xticks=ticks, xticklabels=ticks+1, xlabel='Strains ordered by chemical score')
    heat.tick_params(axis='y', length=0)
    colorbar = fig.colorbar(im, cax=cax)
    colorbar.set_label('Unit coefficient' if target == 'u' else 'Signed coefficient (ΔF/F₀)')
    for ax, letter in [(scatter, 'A'), (heat, 'B')]:
        ax.text(-.065, 1.02, letter, transform=ax.transAxes, fontsize=14, weight='bold')
    title = 'Neural configuration' if target == 'u' else 'Neural response amplitude'
    fig.suptitle(f'{title} | All {len(frame)} strains', fontsize=15, weight='bold')
    return fig, scatter, heat, im


def plot_error_comparison(performance):
    """Compare gains relative to each target's own training-mean baseline."""
    fig, ax = plt.subplots(figsize=(10.2, 4.5), layout='constrained')
    conditions = [('leave_one_strain_out', 'strain_equal'),
                  ('leave_one_genus_out', 'strain_equal'),
                  ('leave_one_genus_out', 'genus_equal')]
    styles = [('u_original', 'u: original score', '#347FA3', -.18),
              ('a_same_score', 'a: same score', '#C66B36', 0.),
              ('a_selected', 'a: selected for amplitude', '#68845C', .18)]
    for variant, label, color, offset in styles:
        block = performance.loc[performance.variant.eq(variant) & performance.scope.eq('all_strains')
                                & performance.neuron.eq('all13') & performance.model.eq('score_linear')]
        values = [float(block.loc[block.scheme.eq(s) & block.weighting.eq(w), 'improvement_over_mean'].iloc[0])*100
                  for s, w in conditions]
        ax.scatter(values, np.arange(3)+offset, s=45, color=color, label=label)
    ax.axvline(0, color='#9AA4AA', lw=.8)
    ax.set(yticks=np.arange(3), yticklabels=['Strain held out\nEqual strain weight',
        'Genus held out\nEqual strain weight', 'Genus held out\nEqual genus weight'],
        xlabel='Error reduction vs target-specific mean (%)',
        title='Does the chemical score predict response amplitude?')
    ax.invert_yaxis()
    ax.margins(x=.15, y=.2)
    ax.legend(frameon=False, loc='best', fontsize=9)
    return fig
