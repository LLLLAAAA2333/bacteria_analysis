"""All fixed chemical families versus signed, unnormalized neural amplitudes.

No family or annotation is selected, reweighted, or oriented with neural data.
Functions accept aligned DataFrames and can be called from a Notebook.
"""
import json

import numpy as np
import pandas as pd

from .independent_global_score import transform_global_score

GLOBAL = '__GLOBAL__'


def fit_separate_scores(scores, amplitudes):
    """Separate intercept + one-score OLS models, not a joint family model.

    scores: [strain, family or global]; amplitudes: [strain, neuron], ΔF/F₀.
    Slopes: [score, neuron], ΔF/F₀ per original score unit. Amplitudes are
    never normalized. Constant predictors raise rather than being dropped.
    """
    if not scores.index.equals(amplitudes.index):
        raise ValueError('Score and amplitude strain indices must align exactly')
    x, y = scores.to_numpy(float), amplitudes.to_numpy(float)
    if len(x) < 3 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('At least three finite, aligned samples are required')
    dx, dy = x - x.mean(0), y - y.mean(0)
    ss = np.sum(dx * dx, axis=0)
    if np.any(ss <= 1e-24):
        raise ValueError('A family score has zero training variance')
    cross = dx.T @ dy
    slope = cross / ss[:, None]
    intercept = y.mean(0) - x.mean(0)[:, None] * slope
    covariance = cross / (len(x) - 1)
    sd = np.sqrt(ss / (len(x) - 1))
    yss = np.sum(dy * dy, axis=0)
    r = np.divide(cross, np.sqrt(ss[:, None] * yss),
                  out=np.zeros_like(cross), where=yss[None, :] > 1e-24)
    parameters = pd.DataFrame({
        'score': np.repeat(scores.columns, y.shape[1]),
        'neuron': np.tile(amplitudes.columns, x.shape[1]),
        'intercept': intercept.ravel(), 'slope': slope.ravel(),
        'score_sd': np.repeat(sd, y.shape[1]),
        'slope_per_score_sd': (slope * sd[:, None]).ravel(),
        'covariance': covariance.ravel(), 'pearson_r': r.ravel(),
        'training_r2': (r * r).ravel(),
    })
    summary = pd.DataFrame({'score': scores.columns, 'score_sd': sd,
        'training_r2_all13': np.sum(cross * cross / ss[:, None], axis=1) / yss.sum()})
    return dict(slopes=slope, intercepts=intercept,
                parameters=parameters, summary=summary)


def cancellation_decomposition(family_scores, amplitudes):
    """Exact signed covariance decomposition of the existing equal mean.

    c[f,j] = Cov(family score f, amplitude j); Cov(global,j) = mean_f c[f,j].
    Ratios describe the observed covariance geometry, not variance explained,
    causal antagonism, or the predictive gain achievable by changing weights.
    """
    fitted = fit_separate_scores(family_scores, amplitudes)
    c = fitted['parameters'].covariance.to_numpy().reshape(
        family_scores.shape[1], amplitudes.shape[1])
    positive = np.maximum(c, 0).mean(0)
    negative = np.minimum(c, 0).mean(0)
    gross = positive - negative
    net = c.mean(0)
    direct = ((family_scores.mean(axis=1) - family_scores.mean(axis=1).mean())
              .to_numpy() @ (amplitudes - amplitudes.mean()).to_numpy()
              / (len(amplitudes) - 1))
    np.testing.assert_allclose(net, direct, atol=1e-14)
    retained = np.divide(np.abs(net), gross, out=np.zeros_like(net), where=gross > 0)
    neurons = pd.DataFrame({'neuron': amplitudes.columns,
        'positive_contribution': positive, 'negative_contribution': negative,
        'net_covariance': net, 'absolute_contribution': gross,
        'absolute_net_fraction': retained, 'opposing_fraction': 1 - retained,
        'n_positive': (c > 0).sum(0), 'n_negative': (c < 0).sum(0)})
    norms = np.linalg.norm(c, axis=1)
    dot = c @ c.T
    cosine = np.divide(dot, norms[:, None] * norms[None, :],
                       out=np.zeros_like(dot), where=norms[:, None] * norms[None, :] > 0)
    upper = np.triu_indices(len(c), 1)
    chemical_cov = family_scores.cov().to_numpy()
    chemical_corr = family_scores.corr().to_numpy()
    diagonal_variance = np.trace(chemical_cov) / len(c) ** 2
    actual_variance = family_scores.mean(axis=1).var(ddof=1)
    diagonal_neural = np.sum(c * c) / len(c) ** 2
    net_neural = float(net @ net)
    summary = dict(
        vector_net_fraction=float(np.linalg.norm(net) / norms.mean()),
        negative_direction_pair_fraction=float(np.mean(cosine[upper] < 0)),
        squared_net_covariance=net_neural,
        diagonal_squared_covariance=float(diagonal_neural),
        cross_family_squared_covariance=float(net_neural - diagonal_neural),
        global_score_variance=float(actual_variance),
        uncorrelated_family_reference_variance=float(diagonal_variance),
        cross_family_score_variance=float(actual_variance - diagonal_variance),
        mean_family_pair_correlation=float(chemical_corr[upper].mean()),
        identity_max_error=float(np.max(np.abs(net - direct))),
    )
    return dict(neurons=neurons, summary=summary,
                direction_cosine=pd.DataFrame(cosine, index=family_scores.columns,
                                              columns=family_scores.columns))


def validate_all_families(log2, amplitudes, context, folds, chemical_parameters,
                         score_names, progress=None):
    """Reuse fixed chemical-only scales and the exact existing 135 folds.

    Every family is fitted separately. No held-out neural value enters a fit.
    Arrays preserve all predictions: [scheme, strain, score, neuron]; baselines
    [scheme, strain, neuron]; slopes/intercepts [fold, score, neuron].
    """
    if not log2.index.equals(amplitudes.index) or not context.index.equals(log2.index):
        raise ValueError('All strain indices must align exactly')
    schemes = list(dict.fromkeys(folds.scheme))
    shape = (len(schemes), len(log2), len(score_names), amplitudes.shape[1])
    predictions = np.full(shape, np.nan)
    baseline = np.full((len(schemes), len(log2), amplitudes.shape[1]), np.nan)
    slopes = np.full((len(folds), len(score_names), amplitudes.shape[1]), np.nan)
    intercepts = np.full_like(slopes, np.nan)
    coverage = np.zeros((len(schemes), len(log2)), int)
    audit, max_lstsq_error = [], 0.
    for i, row in enumerate(folds.itertuples(index=False)):
        train, test = json.loads(row.train_ids_json), json.loads(row.test_ids_json)
        if set(train) & set(test) or set(train) | set(test) != set(log2.index):
            raise ValueError('Saved fold must partition all strains without overlap')
        cp = chemical_parameters.loc[chemical_parameters.scheme.eq(row.scheme)
            & chemical_parameters.fold_id.eq(row.fold_id)].set_index('annotation')
        if set(cp.index) != set(log2.columns):
            raise ValueError('A fold does not retain every QC annotation')
        np.testing.assert_allclose(cp['mean'], log2.loc[train, cp.index].mean(), atol=1e-12)
        np.testing.assert_allclose(cp.sd, log2.loc[train, cp.index].std(ddof=1), atol=1e-12)
        train_global, train_family, _ = transform_global_score(log2.loc[train], cp)
        test_global, test_family, _ = transform_global_score(log2.loc[test], cp)
        train_scores = train_family.assign(**{GLOBAL: train_global}).loc[:, score_names]
        test_scores = test_family.assign(**{GLOBAL: test_global}).loc[:, score_names]
        fitted = fit_separate_scores(train_scores, amplitudes.loc[train])
        values = (test_scores.to_numpy()[:, :, None] * fitted['slopes'][None]
                  + fitted['intercepts'][None])
        # Independent least-squares check: three chemically ordered families
        # and global, fixed before viewing neural results, in every fold.
        for k in [0, (len(score_names) - 1) // 2, len(score_names) - 2, len(score_names) - 1]:
            design = np.column_stack([np.ones(len(train)), train_scores.iloc[:, k]])
            coef = np.linalg.lstsq(design, amplitudes.loc[train], rcond=None)[0]
            check = np.column_stack([np.ones(len(test)), test_scores.iloc[:, k]]) @ coef
            max_lstsq_error = max(max_lstsq_error, float(np.max(np.abs(check - values[:, k]))))
        si = schemes.index(row.scheme)
        ti = log2.index.get_indexer(test)
        predictions[si, ti] = values
        baseline[si, ti] = amplitudes.loc[train].mean().to_numpy()
        slopes[i], intercepts[i] = fitted['slopes'], fitted['intercepts']
        coverage[si, ti] += 1
        audit.append(dict(scheme=row.scheme, fold_id=row.fold_id,
            n_train=len(train), n_test=len(test), n_annotations=len(cp),
            n_families=train_family.shape[1], train_ids_json=row.train_ids_json,
            test_ids_json=row.test_ids_json))
        if progress and ((i + 1) % 25 == 0 or i + 1 == len(folds)):
            progress(f'{i+1}/{len(folds)} fixed folds; all families retained')
    np.testing.assert_array_equal(coverage, np.ones_like(coverage))
    assert np.isfinite(predictions).all() and max_lstsq_error < 1e-11
    errors = (predictions - amplitudes.to_numpy()[None, :, None, :]) ** 2
    base_errors = (baseline - amplitudes.to_numpy()[None, :, :]) ** 2
    rows = []
    counts = context.genus.value_counts()
    for si, scheme in enumerate(schemes):
        for weighting, weights in [('strain_equal', np.ones(len(log2))),
                                    ('genus_equal', 1 / context.genus.map(counts).to_numpy())]:
            model_sse = np.einsum('i,ipj->pj', weights, errors[si])
            mean_sse = np.einsum('i,ij->j', weights, base_errors[si])
            for neuron, mse, bse in [('all13', model_sse.sum(1), mean_sse.sum()),
                *[(n, model_sse[:, j], mean_sse[j]) for j, n in enumerate(amplitudes.columns)]]:
                rows.extend(dict(score=s, scheme=scheme, weighting=weighting, neuron=neuron,
                    model_sse=float(e), baseline_sse=float(bse),
                    improvement_over_mean=float(1 - e / bse))
                    for s, e in zip(score_names, mse))
    return dict(predictions=predictions, baseline=baseline, slopes=slopes,
        intercepts=intercepts, performance=pd.DataFrame(rows), audit=pd.DataFrame(audit),
        schemes=np.asarray(schemes), strains=log2.index.to_numpy(dtype=str),
        scores=np.asarray(score_names), neurons=amplitudes.columns.to_numpy(dtype=str),
        max_lstsq_error=max_lstsq_error)
