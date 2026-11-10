"""Paired, nested leaveout comparison of a score and its constituent families.

Neural targets are fixed saved unit coordinates. Only chemistry and regression
are trained inside folds. This is not end-to-end validation from raw responses.
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .constants import NEURONS
from .local_states import select_state
from .chemical_axes import transform_axes

LAMBDAS = np.logspace(-4, 4, 17)
SCHEMES = ['leave_one_strain_out', 'leave_one_recorded_species_out']
OBJECTIVES = {'Bacteroides': 'adf_minus_ash', 'Bifidobacterium': 'all13'}
MODELS = ['score_ols', 'score_ridge', 'family_ridge', 'training_mean']


def family_features(log_frame, metadata, selected):
    """Within-family mean of annotation z values, using fitted training scales.

    Averaging these family columns exactly recovers the current selected score.
    No additional chemicals or heldout statistics enter this transformation.
    """
    state, axes = selected['state_id'], selected['axes']
    if state is None:
        return pd.DataFrame(index=log_frame.index)
    members = axes['module_members'][state]
    z = (log_frame[members] - axes['means'][members]) / axes['scales'][members]
    return z.T.groupby(metadata.loc[members, 'family'], sort=True).mean().T


def ridge_path(train, responses, test, lambdas=LAMBDAS):
    """Train-standardized multioutput Ridge, with an unpenalized intercept.

    Objective: ||Y - intercept - Z B||_F^2 / n + lambda ||B||_F^2.
    Family (or score) SD uses ddof=1. Outputs stay in original unit-coordinate
    units: no neuron scaling, clipping, or normalization of predictions.
    Returns predictions [lambda, test strain, neuron] plus fitted parameters.
    """
    x, y, t = map(lambda a: np.asarray(a, float), (train, responses, test))
    lam = np.asarray(lambdas, float)
    if x.ndim != 2 or y.ndim != 2 or t.ndim != 2 or len(x) != len(y) or x.shape[1] != t.shape[1]:
        raise ValueError('Expected aligned 2-D feature and neural arrays')
    if len(x) < 2 or not all(np.isfinite(a).all() for a in (x, y, t, lam)) or np.any(lam <= 0):
        raise ValueError('At least two finite training rows and positive lambdas required')
    mean, sd, ymean = x.mean(axis=0), x.std(axis=0, ddof=1), y.mean(axis=0)
    active = sd > 1e-12
    scale = np.where(active, sd, 1.)
    z, ztest = (x - mean) / scale, (t - mean) / scale
    z[:, ~active] = 0.
    ztest[:, ~active] = 0.
    if x.shape[1]:
        u, d, vt = np.linalg.svd(z, full_matrices=False)
        shrink = d[None, :] / (d[None, :] ** 2 + len(x) * lam[:, None])
        coefficients = np.einsum('pk,lk,kj->lpj', vt.T, shrink, u.T @ (y - ymean))
    else:
        coefficients = np.zeros((len(lam), 0, y.shape[1]))
    original_coefficients = coefficients / scale[None, :, None]
    intercepts = ymean - np.einsum('p,lpj->lj', mean, original_coefficients)
    predictions = np.einsum('tp,lpj->ltj', t, original_coefficients) + intercepts[:, None, :]
    return dict(predictions=predictions, coefficients=original_coefficients,
                intercepts=intercepts, feature_mean=mean, feature_sd=sd)


def inner_splits(ids, context, scheme):
    labels = pd.Series(ids, index=ids) if scheme == SCHEMES[0] else context.loc[ids, 'species']
    if labels.isna().any() or labels.nunique() < 2:
        raise ValueError('Nested leaveout requires at least two complete groups')
    for label in sorted(labels.unique()):
        train, test = labels.index[labels.ne(label)].tolist(), labels.index[labels.eq(label)].tolist()
        if len(train) < 2:
            raise ValueError('Too few training strains in an inner split')
        yield str(label), train, test


def fit_comparison_fold(x, metadata, y, context, train_ids, test_ids, *, objective,
                        scheme, lambdas=LAMBDAS, cache=None):
    """Fit one outer fold. Test neural values are never read in this function."""
    train_ids, test_ids = list(train_ids), list(test_ids)
    if set(train_ids) & set(test_ids):
        raise ValueError('Outer training and test strains overlap')
    cache = {} if cache is None else cache
    lam = np.asarray(lambdas, float)

    def prepare(ids):
        key = (objective, tuple(ids))
        if key not in cache:
            selected = select_state(x.loc[ids], metadata, y.loc[ids], objective=objective)
            family = family_features(x.loc[ids], metadata, selected)
            if family.shape[1]:
                np.testing.assert_allclose(family.mean(axis=1), selected['score'], atol=1e-12)
            cache[key] = selected, family
        return cache[key]

    losses = {name: np.zeros(len(lam)) for name in ['score_ridge', 'family_ridge']}
    audit, n_values = [], 0
    for label, itrain, ival in inner_splits(train_ids, context, scheme):
        assert not (set(itrain) | set(ival)) & set(test_ids)
        selected, train_family = prepare(itrain)
        val_family = family_features(x.loc[ival], metadata, selected)
        val_scores = transform_axes(x.loc[ival], selected['axes'])
        val_score = val_scores[selected['state_id']] if selected['state_id'] else pd.Series(0., index=ival)
        designs = {
            'family_ridge': (train_family, val_family),
            'score_ridge': (selected['score'].to_frame(), val_score.to_frame()),
        }
        # Validation responses are accessed only after selection/transformation.
        observed = y.loc[ival].to_numpy()
        for name, (a, b) in designs.items():
            predictions = ridge_path(a, y.loc[itrain], b, lam)['predictions']
            losses[name] += np.sum((predictions - observed[None]) ** 2, axis=(1, 2))
        n_values += observed.size
        audit.append(dict(inner_fold=label, train_ids_json=json.dumps(itrain),
                          validation_ids_json=json.dumps(ival), state_id=selected['state_id'],
                          members_json=json.dumps(sorted(selected['axes']['module_members'].get(selected['state_id'], []))),
                          mean_fallback=selected['mean_fallback']))
    selected, train_family = prepare(train_ids)
    test_family = family_features(x.loc[test_ids], metadata, selected)
    score_frame = transform_axes(x.loc[test_ids], selected['axes'])
    test_score = score_frame[selected['state_id']] if selected['state_id'] else pd.Series(0., index=test_ids)
    model = selected['model'].loc[y.columns]
    predictions = dict(score_ols=model.intercept.to_numpy() + test_score.to_numpy()[:, None] * model.slope.to_numpy(),
                       training_mean=np.tile(y.loc[train_ids].mean().to_numpy(), (len(test_ids), 1)))
    chosen, fitted_ridge, loss_rows = {}, {}, []
    for name, (a, b) in {
        'score_ridge': (selected['score'].to_frame(), test_score.to_frame()),
        'family_ridge': (train_family, test_family),
    }.items():
        mse = losses[name] / n_values
        # Numeric ties select stronger regularization, specified before fitting.
        minimum = mse.min()
        index = np.flatnonzero(mse <= minimum + 1e-12 * max(1., abs(minimum)))[-1]
        chosen[name] = float(lam[index])
        fitted = ridge_path(a, y.loc[train_ids], b, [lam[index]])
        predictions[name] = fitted['predictions'][0]
        fitted_ridge[name] = dict(**fitted, features=a.columns.tolist())
        loss_rows.extend(dict(model=name, lambda_=float(value), inner_mse=float(error), selected=i == index)
                         for i, (value, error) in enumerate(zip(lam, mse)))
    return dict(predictions=predictions, selected=selected, lambdas=chosen,
                ridge=fitted_ridge, inner_losses=loss_rows, inner_audit=audit,
                test_score=test_score, family_columns=train_family.columns.tolist())


def compare_models(x, metadata, y, context, saved_folds, *, lambdas=LAMBDAS, progress=None):
    """Reuse exact existing folds and selected-state rules for both genera.

    The additional score-Ridge control separates shrinkage benefits from the
    extra flexibility of assigning different coefficients to different families.
    """
    predictions, selections, inner_losses, inner_audit, parameters = [], [], [], [], []
    caches = {g: {} for g in OBJECTIVES}
    for i, row in enumerate(saved_folds.itertuples(index=False)):
        if OBJECTIVES.get(row.genus) != row.objective:
            raise ValueError('Use the current main score objective for each genus')
        train, test = json.loads(row.train_ids_json), json.loads(row.test_ids_json)
        expected_ids = set(context.index[context.genus.eq(row.genus)])
        if set(train) | set(test) != expected_ids or len(train) != row.n_train or len(test) != row.n_test:
            raise ValueError('Saved fold does not partition the specified genus')
        fold = fit_comparison_fold(x, metadata, y, context, train, test,
                                   objective=row.objective, scheme=row.scheme, lambdas=lambdas,
                                   cache=caches[row.genus])
        selected = fold['selected']
        members = sorted(selected['axes']['module_members'].get(selected['state_id'], []))
        if members != sorted(json.loads(row.members_json)):
            raise ValueError('Current score selection does not reproduce its saved fold')
        common = dict(genus=row.genus, objective=row.objective, scheme=row.scheme, fold_id=row.fold_id)
        selections.append(dict(**common, train_ids_json=row.train_ids_json, test_ids_json=row.test_ids_json,
            n_train=len(train), n_test=len(test), state_id=selected['state_id'], members_json=json.dumps(members),
            n_families=len(fold['family_columns']), families_json=json.dumps(fold['family_columns']),
            lambda_score_ridge=fold['lambdas']['score_ridge'], lambda_family_ridge=fold['lambdas']['family_ridge'],
            mean_fallback=selected['mean_fallback']))
        for k, strain in enumerate(test):
            for j, neuron in enumerate(y.columns):
                predictions.append(dict(**common, strain=strain, neuron=neuron, observed=float(y.loc[strain, neuron]),
                    chemical_score=float(fold['test_score'].loc[strain]),
                    **{name: float(value[k, j]) for name, value in fold['predictions'].items()}))
        inner_losses.extend(dict(**common, **r) for r in fold['inner_losses'])
        inner_audit.extend(dict(**common, **r) for r in fold['inner_audit'])
        for name, fitted in fold['ridge'].items():
            for j, neuron in enumerate(y.columns):
                for k, feature in enumerate(fitted['features']):
                    parameters.append(dict(**common, model=name, neuron=neuron, feature=feature,
                        coefficient=float(fitted['coefficients'][0, k, j]), intercept=float(fitted['intercepts'][0, j]),
                        training_feature_mean=float(fitted['feature_mean'][k]), training_feature_sd=float(fitted['feature_sd'][k])))
        if progress and ((i + 1) % 5 == 0 or i + 1 == len(saved_folds)):
            progress(f'{i+1}/{len(saved_folds)} outer folds completed: {row.genus}, {row.scheme}')
    result = dict(predictions=pd.DataFrame(predictions), selections=pd.DataFrame(selections),
                  inner_losses=pd.DataFrame(inner_losses), inner_audit=pd.DataFrame(inner_audit),
                  parameters=pd.DataFrame(parameters))
    result['performance'] = summarize_predictions(result['predictions'])
    return result


def summarize_predictions(predictions):
    keys = ['genus', 'scheme', 'strain', 'neuron']
    if predictions.duplicated(keys).any():
        raise ValueError('Each strain-neuron must be held out exactly once per scheme')
    rows = []
    for (genus, scheme), block in predictions.groupby(['genus', 'scheme']):
        for neuron, data in [('all13', block), *list(block.groupby('neuron'))]:
            sses = {name: float(np.sum((data.observed - data[name]) ** 2)) for name in MODELS}
            for name, sse in sses.items():
                rows.append(dict(genus=genus, scheme=scheme, neuron=neuron, model=name,
                    n_strains=data.strain.nunique(), n_values=len(data), sse=sse,
                    mse=sse / len(data), rmse=np.sqrt(sse / len(data)),
                    sse_improvement_over_score=1 - sse / sses['score_ols'] if sses['score_ols'] else np.nan,
                    sse_improvement_over_score_ridge=1 - sse / sses['score_ridge'] if sses['score_ridge'] else np.nan,
                    sse_improvement_over_mean=1 - sse / sses['training_mean'] if sses['training_mean'] else np.nan))
    return pd.DataFrame(rows)


def plot_prediction_errors(performance):
    """Paired heldout RMSE, all neurons, same x scale in all four panels."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.98, top=.86, bottom=.09, wspace=.19, hspace=.22)
    fig.suptitle('Do separate families improve neural prediction?', y=.98, fontsize=17, weight='bold')
    styles = {'score_ols': ('#347FA3', 'o', 'Score'),
              'family_ridge': ('#C66B36', 'o', 'Families + Ridge'),
              'score_ridge': ('#737C82', '^', 'Score + Ridge (control)')}
    legend = [Line2D([0], [0], color=c, marker=m, linestyle='none', label=label, markersize=6)
              for c, m, label in styles.values()]
    fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5, .947), ncol=3, frameon=False)
    limit = performance.loc[performance.neuron.ne('all13') & performance.model.isin(styles), 'rmse'].max() * 1.08
    for row, scheme in enumerate(SCHEMES):
        for col, genus in enumerate(OBJECTIVES):
            ax = axes[row, col]
            data = performance.loc[performance.genus.eq(genus) & performance.scheme.eq(scheme)]
            values = data.pivot(index='neuron', columns='model', values='rmse').loc[list(NEURONS)]
            pos = np.arange(len(NEURONS))
            ax.hlines(pos, np.minimum(values.score_ols, values.family_ridge),
                      np.maximum(values.score_ols, values.family_ridge), color='#CCD0D3', lw=1.1)
            for name, (color, marker, label) in styles.items():
                ax.scatter(values[name], pos, c=color, marker=marker, s=34 if name != 'score_ridge' else 25,
                           linewidths=.6, edgecolors='white', zorder=3)
            ax.set(yticks=pos, yticklabels=NEURONS, xlim=(0, limit), ylim=(12.6, -.6))
            ax.tick_params(axis='y', length=0, labelleft=True)
            ax.tick_params(axis='x', labelbottom=True)
            ax.grid(axis='x', color='#ECEEF0', lw=.6)
            title = 'Leave one strain out' if row == 0 else 'Leave one recorded species out'
            ax.set_title(f'{genus}\n{title}', fontsize=12, pad=10)
            if row == 1:
                ax.set_xlabel('Held-out RMSE (unit coefficient; lower is better)')
    return fig
