"""Paired linear/quadratic predictions from the same fold-local chemical score.

Targets are saved unit neural coordinates. Curvature alone is penalized, with
one lambda per neuron selected in nested CV. No raw responses are refitted.
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .constants import NEURONS
from .local_states import select_state
from .chemical_axes import transform_axes
from .family_prediction import SCHEMES, OBJECTIVES, inner_splits

LAMBDAS = np.array([0., .01, .1, 1., 10., 100., np.inf])
MODELS = ['score_linear', 'score_quadratic', 'quadratic_unpenalized', 'training_mean']


def curvature_path(train_score, responses, test_score, lambdas=LAMBDAS):
    """Return [lambda, test strain, neuron] predictions in unit coordinates.

    q is the residual of standardized score squared on [1, standardized score],
    scaled to training RMS=1. Minimize SSE/n + lambda*gamma**2. Intercept and
    linear slope are unpenalized. Infinity gives the exact OLS line.
    """
    x, y, t, lam = [np.asarray(a, float) for a in (train_score, responses, test_score, lambdas)]
    if x.ndim != 1 or t.ndim != 1 or y.ndim != 2 or len(x) != len(y) or len(x) < 2:
        raise ValueError('Expected aligned score [strain] and response [strain, neuron] arrays')
    if not all(np.isfinite(a).all() for a in (x, y, t)) or lam.ndim != 1 or not len(lam):
        raise ValueError('Finite observations and a nonempty lambda vector are required')
    if np.isnan(lam).any() or np.any(lam < 0):
        raise ValueError('Lambdas must be nonnegative, with positive infinity allowed')
    mean, sd, ymean = x.mean(), x.std(ddof=1), y.mean(axis=0)
    dx, dy = x - mean, y - ymean
    xx = dx @ dx
    slope = dx @ dy / xx if xx > 1e-24 else np.zeros(y.shape[1])
    intercept = ymean - mean * slope
    linear_train = intercept + x[:, None] * slope
    linear_test = intercept + t[:, None] * slope
    projection, rms = np.zeros(2), 0.
    q, qt = np.zeros(len(x)), np.zeros(len(t))
    if sd > 1e-12:
        z, zt = dx / sd, (t - mean) / sd
        design = np.column_stack([np.ones(len(x)), z])
        projection = np.linalg.lstsq(design, z**2, rcond=None)[0]
        residual = z**2 - design @ projection
        rms = np.sqrt(np.mean(residual**2))
        if rms > 1e-12:
            q = residual / rms
            qt = (zt**2 - projection[0] - zt * projection[1]) / rms
    available = rms > 1e-12
    gamma_ols = q @ (y - linear_train) / len(x)
    gammas = gamma_ols[None, :] / (1 + lam[:, None])
    predictions = linear_test[None] + qt[None, :, None] * gammas[:, None, :]
    return dict(predictions=predictions, linear_prediction=linear_test,
                gamma=gammas, intercept=intercept, slope=slope,
                score_mean=float(mean), score_sd=float(sd), q_projection=projection,
                q_rms=float(rms), curvature_available=bool(available), test_q=qt)


def select_lambdas(mse, lambdas=LAMBDAS):
    """One choice per neuron; numerical ties favor stronger curvature shrinkage."""
    mse, lam = np.asarray(mse, float), np.asarray(lambdas, float)
    if mse.ndim != 2 or len(mse) != len(lam) or not np.isfinite(mse).all():
        raise ValueError('Expected finite [lambda, neuron] inner MSE')
    minimum = mse.min(axis=0)
    tied = mse <= minimum[None] + 1e-12 * np.maximum(1., np.abs(minimum))[None]
    return np.argmax(np.where(tied, lam[:, None], -np.inf), axis=0)


def fit_comparison_fold(x, metadata, y, context, train_ids, test_ids, *, objective,
                        scheme, lambdas=LAMBDAS, cache=None):
    """Fit one outer fold without reading outer test responses."""
    train_ids, test_ids = list(train_ids), list(test_ids)
    if set(train_ids) & set(test_ids):
        raise ValueError('Outer training and test strains overlap')
    cache = {} if cache is None else cache

    def prepare(ids):
        key = (objective, tuple(ids))
        if key not in cache:
            cache[key] = select_state(x.loc[ids], metadata, y.loc[ids], objective=objective)
        return cache[key]

    def transform(ids, selected):
        scores = transform_axes(x.loc[ids], selected['axes'])
        return scores[selected['state_id']] if selected['state_id'] else pd.Series(0., index=ids)

    losses, count, audit = np.zeros((len(lambdas), y.shape[1])), 0, []
    for label, itrain, ival in inner_splits(train_ids, context, scheme):
        assert not (set(itrain) | set(ival)) & set(test_ids)
        selected = prepare(itrain)
        fit = curvature_path(selected['score'], y.loc[itrain], transform(ival, selected), lambdas)
        losses += np.sum((fit['predictions'] - y.loc[ival].to_numpy()[None])**2, axis=1)
        count += len(ival)
        audit.append(dict(inner_fold=label, train_ids_json=json.dumps(itrain),
                          validation_ids_json=json.dumps(ival), state_id=selected['state_id'],
                          members_json=json.dumps(sorted(selected['axes']['module_members'].get(selected['state_id'], []))),
                          curvature_available=fit['curvature_available'], mean_fallback=selected['mean_fallback']))
    mse = losses / count
    indices = select_lambdas(mse, lambdas)
    selected = prepare(train_ids)
    test_score = transform(test_ids, selected)
    fit = curvature_path(selected['score'], y.loc[train_ids], test_score, lambdas)
    old_line = selected['model'].loc[y.columns]
    np.testing.assert_allclose(fit['linear_prediction'],
        old_line.intercept.to_numpy() + test_score.to_numpy()[:, None] * old_line.slope.to_numpy(), atol=1e-12)
    predictions = dict(score_linear=fit['linear_prediction'],
        score_quadratic=fit['predictions'][indices, :, np.arange(y.shape[1])].T,
        quadratic_unpenalized=curvature_path(selected['score'], y.loc[train_ids], test_score, [0.])['predictions'][0],
        training_mean=np.tile(y.loc[train_ids].mean().to_numpy(), (len(test_ids), 1)))
    loss_rows = [dict(neuron=neuron, lambda_=float(lam), inner_mse=float(mse[i, j]), selected=i == indices[j])
                 for j, neuron in enumerate(y.columns) for i, lam in enumerate(lambdas)]
    return dict(predictions=predictions, selected=selected, fit=fit, indices=indices,
                lambdas=np.asarray(lambdas)[indices], inner_losses=loss_rows,
                inner_audit=audit, test_score=test_score)


def compare_models(x, metadata, y, context, saved_folds, *, lambdas=LAMBDAS, progress=None):
    """Reuse original outer folds and score-selection objectives without edits."""
    predictions, selections, inner_losses, inner_audit, parameters = [], [], [], [], []
    caches = {g: {} for g in OBJECTIVES}
    for i, row in enumerate(saved_folds.itertuples(index=False)):
        if OBJECTIVES.get(row.genus) != row.objective or row.scheme not in SCHEMES:
            raise ValueError('Use the current main score objective and existing leaveout schemes')
        train, test = json.loads(row.train_ids_json), json.loads(row.test_ids_json)
        if (set(train) | set(test) != set(context.index[context.genus.eq(row.genus)])
                or len(train) != row.n_train or len(test) != row.n_test):
            raise ValueError('Saved fold does not partition the specified genus')
        fold = fit_comparison_fold(x, metadata, y, context, train, test, objective=row.objective,
                                  scheme=row.scheme, lambdas=lambdas, cache=caches[row.genus])
        selected, fit = fold['selected'], fold['fit']
        members = sorted(selected['axes']['module_members'].get(selected['state_id'], []))
        if members != sorted(json.loads(row.members_json)):
            raise ValueError('Score selection does not reproduce saved members')
        common = dict(genus=row.genus, objective=row.objective, scheme=row.scheme, fold_id=row.fold_id)
        lower, upper = float(selected['score'].min()), float(selected['score'].max())
        selections.append(dict(**common, train_ids_json=row.train_ids_json, test_ids_json=row.test_ids_json,
            n_train=len(train), n_test=len(test), state_id=selected['state_id'], members_json=json.dumps(members),
            training_score_min=lower, training_score_max=upper, mean_fallback=selected['mean_fallback'],
            curvature_available=fit['curvature_available']))
        for k, strain in enumerate(test):
            score = float(fold['test_score'].loc[strain])
            for j, neuron in enumerate(y.columns):
                predictions.append(dict(**common, strain=strain, neuron=neuron, observed=float(y.loc[strain, neuron]),
                    chemical_score=score, outside_training_score_range=score < lower or score > upper,
                    lambda_=float(fold['lambdas'][j]),
                    **{name: float(value[k, j]) for name, value in fold['predictions'].items()}))
        for j, neuron in enumerate(y.columns):
            parameters.append(dict(**common, neuron=neuron, lambda_=float(fold['lambdas'][j]),
                intercept=float(fit['intercept'][j]), slope=float(fit['slope'][j]),
                gamma=float(fit['gamma'][fold['indices'][j], j]),
                score_mean=fit['score_mean'], score_sd=fit['score_sd'], q_rms=fit['q_rms'],
                q_projection_intercept=float(fit['q_projection'][0]), q_projection_slope=float(fit['q_projection'][1]),
                curvature_available=fit['curvature_available']))
        inner_losses.extend(dict(**common, **r) for r in fold['inner_losses'])
        inner_audit.extend(dict(**common, **r) for r in fold['inner_audit'])
        if progress and ((i + 1) % 5 == 0 or i + 1 == len(saved_folds)):
            progress(f'{i+1}/{len(saved_folds)} outer folds completed: {row.genus}, {row.scheme}')
    result = dict(predictions=pd.DataFrame(predictions), selections=pd.DataFrame(selections),
                  inner_losses=pd.DataFrame(inner_losses), inner_audit=pd.DataFrame(inner_audit),
                  parameters=pd.DataFrame(parameters))
    result['performance'] = summarize_predictions(result['predictions'])
    return result


def summarize_predictions(predictions):
    if predictions.duplicated(['genus', 'scheme', 'strain', 'neuron']).any():
        raise ValueError('Each strain-neuron must be held out exactly once per scheme')
    rows = []
    for (genus, scheme), block in predictions.groupby(['genus', 'scheme']):
        for neuron, data in [('all13', block), *list(block.groupby('neuron'))]:
            sses = {name: float(np.sum((data.observed - data[name])**2)) for name in MODELS}
            for name, sse in sses.items():
                rows.append(dict(genus=genus, scheme=scheme, neuron=neuron, model=name,
                    n_strains=data.strain.nunique(), n_values=len(data), sse=sse,
                    mse=sse / len(data), rmse=np.sqrt(sse / len(data)),
                    sse_change_from_linear=sse / sses['score_linear'] - 1 if sses['score_linear'] else np.nan))
    return pd.DataFrame(rows)


def plot_prediction_errors(performance):
    """All 13 neurons, identical scales and visual encoding across both genera."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.98, top=.86, bottom=.09, wspace=.19, hspace=.22)
    fig.suptitle('Does curvature improve neural prediction?', y=.98, fontsize=17, weight='bold')
    styles = {'score_linear': ('#347FA3', 'o', 'Linear'),
              'score_quadratic': ('#C66B36', 'D', 'Quadratic (inner-CV)')}
    fig.legend(handles=[Line2D([0], [0], color=c, marker=m, linestyle='none', label=label, markersize=6)
               for c, m, label in styles.values()], loc='upper center', bbox_to_anchor=(.5, .947), ncol=2, frameon=False)
    limit = performance.loc[performance.neuron.ne('all13') & performance.model.isin(styles), 'rmse'].max() * 1.08
    for row, scheme in enumerate(SCHEMES):
        for col, genus in enumerate(OBJECTIVES):
            ax = axes[row, col]
            data = performance.loc[performance.genus.eq(genus) & performance.scheme.eq(scheme)]
            values = data.pivot(index='neuron', columns='model', values='rmse').loc[list(NEURONS)]
            pos = np.arange(len(NEURONS))
            ax.hlines(pos, np.minimum(values.score_linear, values.score_quadratic),
                      np.maximum(values.score_linear, values.score_quadratic), color='#CCD0D3', lw=1.1)
            for name, (color, marker, _) in styles.items():
                ax.scatter(values[name], pos, c=color, marker=marker, s=34, linewidths=.6,
                           edgecolors='white', zorder=3)
            ax.set(yticks=pos, yticklabels=NEURONS, xlim=(0, limit), ylim=(12.6, -.6))
            ax.tick_params(axis='y', length=0, labelleft=True)
            ax.tick_params(axis='x', labelbottom=True)
            ax.grid(axis='x', color='#ECEEF0', lw=.6)
            title = 'Leave one strain out' if row == 0 else 'Leave one recorded species out'
            ax.set_title(f'{genus}\n{title}', fontsize=12, pad=10)
            if row == 1:
                ax.set_xlabel('Held-out RMSE (unit coefficient; lower is better)')
    return fig
