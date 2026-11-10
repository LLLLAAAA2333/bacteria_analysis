"""One chemical score across all eligible strains; genus-aware evaluation.

Inputs are saved log2 concentrations and 13-dimensional unit neural targets.
Discovery and regression are training-only. Genus controls use the SAME score,
with no separate chemistry search and no predictions for unseen genus levels.
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .chemical_axes import transform_axes
from .local_states import select_state

SCHEMES = ['leave_one_strain_out', 'leave_one_genus_out']
MODELS = ['training_mean', 'score_linear', 'genus_mean', 'genus_score']


def eligible_inputs(x, coefficients, context):
    """Audit every input ID; exclude missing/nonfinite values rather than impute."""
    for frame in [x, coefficients, context]:
        if not frame.index.is_unique:
            raise ValueError('Source strain indices must be unique')
    ids = sorted(set(x.index) | set(coefficients.index) | set(context.index))
    rows = []
    for strain in ids:
        reasons = []
        if strain not in x.index:
            reasons.append('missing_chemistry')
        elif not np.isfinite(x.loc[strain].to_numpy(float)).all():
            reasons.append('nonfinite_chemistry')
        if strain not in coefficients.index:
            reasons.append('missing_neural')
        else:
            vector = coefficients.loc[strain].to_numpy(float)
            if not np.isfinite(vector).all():
                reasons.append('nonfinite_neural')
            elif np.linalg.norm(vector) <= 1e-12:
                reasons.append('zero_neural_norm')
        genus = context.loc[strain, 'genus'] if strain in context.index else None
        if pd.isna(genus) or not str(genus).strip():
            reasons.append('missing_genus')
        rows.append(dict(strain=strain, genus=genus, included=not reasons,
                         exclusion_reason=';'.join(reasons)))
    audit = pd.DataFrame(rows)
    keep = audit.loc[audit.included, 'strain'].tolist()
    y = coefficients.loc[keep].copy()
    y = y.div(np.linalg.norm(y, axis=1), axis=0)
    return x.loc[keep].copy(), y, context.loc[keep].copy(), audit


def genus_controls(score, responses, genus, test_score, test_genus):
    """Genus intercepts + one within-genus slope per neuron.

    Returns NaN for a test genus absent in training. Such rows must not enter
    a genus-control comparison or silently fall back to a global intercept.
    """
    if not (score.index.equals(responses.index) and genus.index.equals(score.index)):
        raise ValueError('Training score, targets and genus must be aligned')
    if not test_score.index.equals(test_genus.index):
        raise ValueError('Test score and genus must be aligned')
    sx, sy = score.groupby(genus).mean(), responses.groupby(genus).mean()
    dx = score - genus.map(sx)
    dy = responses.to_numpy() - sy.loc[genus].to_numpy()
    xx = float(dx @ dx)
    slope = dx.to_numpy() @ dy / xx if xx > 1e-24 else np.zeros(responses.shape[1])
    known = test_genus.isin(sx.index).to_numpy()
    means = np.full((len(test_score), responses.shape[1]), np.nan)
    predicted = means.copy()
    if known.any():
        labels = test_genus.iloc[np.flatnonzero(known)]
        means[known] = sy.loc[labels].to_numpy()
        ds = test_score.to_numpy()[known] - sx.loc[labels].to_numpy()
        predicted[known] = means[known] + ds[:, None] * slope
    return dict(genus_mean=means, genus_score=predicted, known_genus=known,
                slope=slope, score_means=sx, neural_means=sy, within_score_ss=xx)


def validation_splits(ids, genus, scheme):
    if scheme not in SCHEMES:
        raise ValueError('Unknown leaveout scheme')
    labels = pd.Series(ids, index=ids) if scheme == SCHEMES[0] else genus.loc[ids]
    for label in sorted(labels.unique()):
        train = labels.index[labels.ne(label)].tolist()
        test = labels.index[labels.eq(label)].tolist()
        if len(train) < 2:
            raise ValueError('At least two training strains are required')
        yield str(label), train, test


def fit_fold(x, metadata, y, genus, train_ids, test_ids):
    """All learning reads training responses only, including group selection."""
    train_ids, test_ids = list(train_ids), list(test_ids)
    if set(train_ids) & set(test_ids):
        raise ValueError('Train/test overlap')
    selected = select_state(x.loc[train_ids], metadata, y.loc[train_ids], objective='all13')
    frame = transform_axes(x.loc[test_ids], selected['axes'])
    score = frame[selected['state_id']] if selected['state_id'] else pd.Series(0., index=test_ids)
    model = selected['model'].loc[y.columns]
    control = genus_controls(selected['score'], y.loc[train_ids], genus.loc[train_ids], score, genus.loc[test_ids])
    predictions = dict(training_mean=np.tile(y.loc[train_ids].mean().to_numpy(), (len(test_ids), 1)),
        score_linear=model.intercept.to_numpy() + score.to_numpy()[:, None] * model.slope.to_numpy(),
        genus_mean=control['genus_mean'], genus_score=control['genus_score'])
    return dict(selected=selected, test_score=score, controls=control, predictions=predictions)


def run_validation(x, metadata, y, context, progress=None):
    """Leave one strain and one entire recorded genus out; no inner tuning."""
    if not (x.index.equals(y.index) and x.index.equals(context.index)):
        raise ValueError('Input rows must be aligned')
    ids, genus = x.index.tolist(), context.genus
    predictions, selections, chemical, neural, intercepts, candidates = [], [], [], [], [], []
    total = len(ids) + genus.nunique()
    count = 0
    for scheme in SCHEMES:
        for fold_id, train, test in validation_splits(ids, genus, scheme):
            fold = fit_fold(x, metadata, y, genus, train, test)
            selected, axes, control = fold['selected'], fold['selected']['axes'], fold['controls']
            members = axes['module_members'].get(selected['state_id'], [])
            weights = axes['score_weights'].get(selected['state_id'], pd.Series(dtype=float))
            common = dict(scheme=scheme, fold_id=fold_id)
            low, high = selected['score'].min(), selected['score'].max()
            selections.append(dict(**common, train_ids_json=json.dumps(train), test_ids_json=json.dumps(test),
                n_train=len(train), n_test=len(test), state_id=selected['state_id'],
                members_json=json.dumps(sorted(members)), n_annotations=len(members),
                n_families=metadata.loc[members, 'family'].nunique(), n_candidates=len(selected['candidates']),
                mean_fallback=selected['mean_fallback'], training_score_min=low, training_score_max=high))
            for k, strain in enumerate(test):
                score = float(fold['test_score'].loc[strain])
                for j, neuron in enumerate(y.columns):
                    predictions.append(dict(**common, strain=strain, genus=genus.loc[strain], neuron=neuron,
                        observed=float(y.loc[strain, neuron]), chemical_score=score,
                        known_genus=bool(control['known_genus'][k]), outside_training_score_range=score < low or score > high,
                        **{name: float(value[k, j]) for name, value in fold['predictions'].items()}))
            for feature in x.columns:
                chemical.append(dict(**common, annotation=feature, mean=axes['means'][feature],
                    sd=axes['scales'][feature], weight=weights.get(feature, np.nan)))
            for j, neuron in enumerate(y.columns):
                row = selected['model'].loc[neuron]
                neural.append(dict(**common, neuron=neuron, intercept=row.intercept, slope=row.slope,
                    training_mean=float(y.loc[train, neuron].mean()), within_genus_slope=float(control['slope'][j])))
                for g in control['score_means'].index:
                    intercepts.append(dict(**common, genus=g, neuron=neuron,
                        score_mean=control['score_means'].loc[g], neural_mean=control['neural_means'].loc[g, neuron]))
            candidates.extend(dict(**common, **row) for row in selected['candidates'].to_dict('records'))
            count += 1
            if progress and (count % 20 == 0 or count == total):
                progress(f'{count}/{total} folds completed ({scheme})')
    result = dict(predictions=pd.DataFrame(predictions), selections=pd.DataFrame(selections),
                  chemical_parameters=pd.DataFrame(chemical), neural_parameters=pd.DataFrame(neural),
                  genus_training_means=pd.DataFrame(intercepts), candidates=pd.DataFrame(candidates))
    result['performance'], result['genus_performance'] = summarize_predictions(result['predictions'])
    return result


def summarize_predictions(predictions):
    """Use complete paired subsets and report strain- and genus-equal errors."""
    if predictions.duplicated(['scheme', 'strain', 'neuron']).any():
        raise ValueError('Each strain-neuron must appear once per scheme')
    rows, genus_rows = [], []
    for scheme, block in predictions.groupby('scheme'):
        subsets = [('all_strains', block, MODELS[:2])]
        if scheme == SCHEMES[0]:
            subsets.append(('known_genus', block.loc[block.known_genus], MODELS))
        for scope, data, models in subsets:
            if data.empty:
                continue
            if not np.isfinite(data[['observed', *models]].to_numpy()).all():
                raise ValueError('Missing predictions in an evaluated paired subset')
            for neuron, part in [('all13', data), *list(data.groupby('neuron'))]:
                errors = part[models].sub(part.observed, axis=0).pow(2)
                genus_mse = errors.groupby(part.genus).mean()
                for weighting, mse in [('strain_equal', errors.mean()), ('genus_equal', genus_mse.mean())]:
                    for model in models:
                        rows.append(dict(scheme=scheme, scope=scope, weighting=weighting, neuron=neuron, model=model,
                            n_strains=part.strain.nunique(), n_genera=part.genus.nunique(), n_values=len(part),
                            mse=mse[model], rmse=np.sqrt(mse[model]),
                            improvement_over_mean=1 - mse[model] / mse['training_mean'] if mse['training_mean'] else np.nan,
                            improvement_over_genus=1 - mse[model] / mse['genus_mean'] if 'genus_mean' in models and mse['genus_mean'] else np.nan))
            for g, part in data.groupby('genus'):
                for neuron, sub in [('all13', part), *list(part.groupby('neuron'))]:
                    errors = {model: float(np.mean((sub[model] - sub.observed)**2)) for model in models}
                    for model in models:
                        genus_rows.append(dict(scheme=scheme, scope=scope, genus=g, neuron=neuron, model=model,
                            n_strains=sub.strain.nunique(), n_values=len(sub), mse=errors[model], rmse=np.sqrt(errors[model]),
                            improvement_over_mean=1 - errors[model] / errors['training_mean'] if errors['training_mean'] else np.nan,
                            improvement_over_genus=1 - errors[model] / errors['genus_mean'] if 'genus_mean' in models and errors['genus_mean'] else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(genus_rows)


def full_data_description(x, metadata, y, context):
    """Descriptive final score and exact within/between cross-product identity."""
    selected = select_state(x, metadata, y, objective='all13')
    score, genus = selected['score'], context.genus
    control = genus_controls(score, y, genus, score, genus)
    sx = genus.map(control['score_means'])
    sy = control['neural_means'].loc[genus].to_numpy()
    dx, dy = score.to_numpy() - score.mean(), y.to_numpy() - y.mean().to_numpy()
    wx, wy = score.to_numpy() - sx.to_numpy(), y.to_numpy() - sy
    bx, by = sx.to_numpy() - score.mean(), sy - y.mean().to_numpy()
    total, within, between = dx @ dy, wx @ wy, bx @ by
    np.testing.assert_allclose(total, within + between, atol=1e-12)
    scores = context.copy()
    scores['chemical_score'] = score
    scores['genus_score_mean'] = sx
    scores['within_genus_score'] = wx
    model = selected['model']
    predicted = model.intercept.to_numpy() + score.to_numpy()[:, None] * model.slope.to_numpy()
    base_sse, linear_sse = np.sum(dy**2), np.sum((y.to_numpy()-predicted)**2)
    genus_sse, adjusted_sse = np.sum(wy**2), np.sum((y.to_numpy()-control['genus_score'])**2)
    desc = dict(n_strains=len(x), n_genera=genus.nunique(), state_id=selected['state_id'],
        n_candidates=len(selected['candidates']),
        n_annotations=len(selected['axes']['module_members'].get(selected['state_id'], [])),
        n_families=metadata.loc[selected['axes']['module_members'].get(selected['state_id'], []), 'family'].nunique(),
        score_total_ss=float(dx @ dx), score_within_genus_ss=float(wx @ wx), score_between_genus_ss=float(bx @ bx),
        score_between_genus_variance_fraction=float(bx @ bx / (dx @ dx)) if dx @ dx else np.nan,
        apparent_score_r2=float(1-linear_sse/base_sse), apparent_genus_r2=float(1-genus_sse/base_sse),
        apparent_genus_plus_score_r2=float(1-adjusted_sse/base_sse),
        apparent_score_partial_r2_after_genus=float(1-adjusted_sse/genus_sse))
    decomposition = pd.DataFrame(dict(neuron=y.columns, cross_product_total=total,
        cross_product_within=within, cross_product_between=between,
        pooled_slope=model.slope.to_numpy(), within_genus_slope=control['slope']))
    return selected, scores, decomposition, pd.DataFrame([desc])


def plot_summary(performance):
    """Two concise questions; point estimates with paired prediction baselines."""
    data = performance.loc[performance.neuron.eq('all13')]
    n_all = int(data.loc[data.scope.eq('all_strains'), 'n_strains'].iloc[0])
    n_genera = int(data.loc[data.scope.eq('all_strains'), 'n_genera'].iloc[0])
    n_known = int(data.loc[data.scope.eq('known_genus'), 'n_strains'].iloc[0])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), sharex=True)
    fig.subplots_adjust(left=.20, right=.98, bottom=.17, top=.72, wspace=.72)
    fig.suptitle('Can one chemical score predict neural configuration?', y=.97, fontsize=16, weight='bold')
    fig.legend(handles=[Line2D([0], [0], color='#8D969B', marker='o', linestyle='none', label='Training mean'),
                        Line2D([0], [0], color='#347FA3', marker='o', linestyle='none', label='Score')],
               loc='upper center', bbox_to_anchor=(.5,.895), ncol=2, frameon=False)
    left_rows = [(SCHEMES[0], 'strain_equal', f'New strain\n{n_all} strains'),
                 (SCHEMES[1], 'strain_equal', f'New genus\n{n_all} strains'),
                 (SCHEMES[1], 'genus_equal', f'New genus\n{n_genera} genera, equal weight')]
    all_values = []
    for i, (scheme, weighting, _) in enumerate(left_rows):
        part = data.loc[data.scope.eq('all_strains') & data.scheme.eq(scheme) & data.weighting.eq(weighting)].set_index('model')
        a, b = part.loc['training_mean', 'rmse'], part.loc['score_linear', 'rmse']
        axes[0].plot([a, b], [i, i], color='#CAD0D3', lw=1.5, zorder=1)
        axes[0].scatter([a, b], [i, i], color=['#8D969B', '#347FA3'], s=48, edgecolors='white', lw=.6, zorder=2)
        all_values.extend([a, b])
    axes[0].set(yticks=range(3), yticklabels=[r[2] for r in left_rows], ylim=(2.5,-.5))
    axes[0].set_title('Across all samples', fontsize=13, pad=14)
    part = data.loc[data.scope.eq('known_genus') & data.scheme.eq(SCHEMES[0]) & data.weighting.eq('strain_equal')].set_index('model')
    labels = ['Training mean', 'Score', 'Genus only', 'Genus + score']
    values = [part.loc[m, 'rmse'] for m in MODELS]
    axes[1].scatter(values, range(4), c=['#8D969B','#347FA3','#8B775B','#C66B36'], s=48, edgecolors='white', lw=.6, zorder=2)
    axes[1].plot(values[2:], [2,3], color='#CAD0D3', lw=1.2, zorder=1)
    axes[1].set(yticks=range(4), yticklabels=labels, ylim=(3.6,-.6))
    axes[1].set_title(f'Beyond genus identity\n{n_known} strains with genus peers', fontsize=13, pad=14)
    all_values.extend(values)
    lower, upper = min(all_values), max(all_values)
    margin = max((upper-lower)*.30, .006)
    for ax in axes:
        ax.set_xlim(max(0, lower-margin), upper+margin)
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='x', color='#ECEEF0', lw=.6)
    fig.supxlabel('Held-out RMSE (unit coefficient; lower is better)', y=.035, fontsize=11)
    return fig
