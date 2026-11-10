"""Focused amino-class decoding using already fitted source-training features.

Pure functions for notebook use; no I/O or analysis runs on import. Chemical
units are log2 reported concentration or differences of mean log2 values.
"""
import numpy as np
import pandas as pd

from .neural_chemical_followup import LAMBDAS, ridge_path, choose_penalties
from .neural_decoding import balanced_weights
from .chemical_neural_plssvd import correlation


AMINO_CLASS = 'Amino acids, peptides, and analogues'


def amino_targets(log2, metadata):
    """Return fixed aggregate and all amino-family level/relative targets.

    The current metadata contain no families crossing the amino-class boundary;
    reject mixed membership rather than silently changing the original index.
    """
    m = metadata.loc[log2.columns].copy()
    m['is_amino'] = m.SubClass.fillna('').str.strip().eq(AMINO_CLASS)
    boundary = m.groupby('family').is_amino.agg(['any', 'all'])
    if (boundary['any'] != boundary['all']).any():
        raise ValueError('Mixed-class measurement families require an explicit index rule')
    family = log2.T.groupby(m.family, sort=True).mean().T
    members = m.reset_index().rename(columns={m.index.name or 'index': 'annotation'})
    labels = members.groupby('family').annotation.agg(lambda values: ' / '.join(values))
    amino = boundary.index[boundary['all']].tolist()
    other = boundary.index[~boundary['any']].tolist()
    if not amino or not other or not np.isfinite(family.to_numpy()).all():
        raise ValueError('Finite, nonempty amino and comparison family panels required')
    overall = family.mean(axis=1)
    a, o = family[amino].mean(axis=1), family[other].mean(axis=1)
    values = dict(amino_relative=a-overall, amino_level=a, other_level=o, overall=overall)
    definitions = [dict(target=name, kind='aggregate', family='', label=name)
                   for name in values]
    for f in amino:
        for kind, value in [('level', family[f]), ('relative', family[f]-overall)]:
            key = kind+'::'+f
            values[key] = value
            definitions.append(dict(target=key, kind=kind, family=f, label=labels[f]))
    result = pd.DataFrame(values, index=log2.index)
    q = pd.Series(-1./len(family.columns), index=family.columns, name='target_weight')
    q.loc[amino] += 1./len(amino)
    np.testing.assert_allclose(family@q, result.amino_relative, atol=1e-12)
    np.testing.assert_allclose(len(other)/len(family.columns)*(a-o), result.amino_relative, atol=1e-12)
    description = pd.DataFrame({'label': labels.reindex(family.columns),
        'is_amino': boundary['all'].reindex(family.columns), 'target_weight': q})
    description.index.name = 'family'
    return dict(values=result, definitions=pd.DataFrame(definitions),
                family_log=family, family_metadata=description, members=members)


def fit_known_genus(train_targets, genus, outer_features, test_ids,
                    inner_splits, feature_cache, columns, *,
                    exclude_slope_genus=None, lambdas=LAMBDAS):
    """Fit/tune known-genus prediction without accepting outer test targets.

    train_targets.index is the complete source-training set. feature_cache is
    keyed by sorted inner-template-training IDs, not slope-training IDs. The
    optional excluded genus supplies its training intercept but contributes
    neither targets nor rows to slope fitting/penalty selection. All other
    genera's inner validation rows need a training genus peer.
    """
    train = train_targets.index.tolist()
    test_ids, columns = list(test_ids), list(columns)
    if not columns or not train_targets.index.is_unique or set(train)&set(test_ids):
        raise ValueError('Nonempty predictors and disjoint unique train/test IDs required')
    if not set(genus.loc[test_ids]).issubset(set(genus.loc[train])):
        raise ValueError('Every evaluated genus needs source-training peers')
    if not np.isfinite(train_targets.to_numpy()).all():
        raise ValueError('Training targets must be finite')
    penalty = np.asarray(lambdas, float)
    losses = np.zeros((len(penalty), train_targets.shape[1]))
    coverage, audit = [], []
    for split in inner_splits:
        original_train, original_test = list(split['train']), list(split['test'])
        if (set(original_train)&set(original_test)
                or set(original_train)|set(original_test) != set(train)):
            raise ValueError('Every inner split must partition the outer training set')
        feature_key = tuple(sorted(original_train))
        x = feature_cache[feature_key].loc[:, columns]
        slope_train = [s for s in original_train if genus[s] != exclude_slope_genus]
        valid = [s for s in original_test if genus[s] != exclude_slope_genus
                 and genus[s] in set(genus.loc[slope_train])]
        audit.append(dict(inner_fold=split['fold'], template_train_ids=original_train,
                          slope_train_ids=slope_train, validation_ids=valid))
        if not valid:
            continue
        if len(slope_train) < 2:
            raise ValueError('Fewer than two slope-training rows')
        fit = ridge_path(x.loc[slope_train], train_targets.loc[slope_train], x.loc[valid],
            penalty, train_genus=genus.loc[slope_train], test_genus=genus.loc[valid])
        losses += ((fit['prediction']-train_targets.loc[valid].to_numpy()[None])**2).sum(axis=1)
        coverage.extend(valid)
    if not coverage or len(set(coverage)) != len(coverage):
        raise ValueError('Nonempty, unique inner validation coverage required')
    chosen = choose_penalties(losses)
    slope_train = [s for s in train if genus[s] != exclude_slope_genus]
    x = outer_features.loc[:, columns]
    # A training-row probe obtains coefficients without requiring the excluded
    # target genus to have a fitted intercept in the slope-training population.
    probe = slope_train[:1]
    path = ridge_path(x.loc[slope_train], train_targets.loc[slope_train], x.loc[probe],
        penalty, train_genus=genus.loc[slope_train], test_genus=genus.loc[probe])
    coefficient = path['coefficient'][chosen, :, np.arange(train_targets.shape[1])].T
    training_x_mean = x.loc[train].groupby(genus.loc[train]).mean()
    training_y_mean = train_targets.groupby(genus.loc[train]).mean()
    center_x = training_x_mean.loc[genus.loc[test_ids]].to_numpy()
    baseline = training_y_mean.loc[genus.loc[test_ids]].to_numpy()
    increment = (x.loc[test_ids].to_numpy()-center_x)@coefficient
    prediction = baseline+increment
    intercept = baseline-center_x@coefficient
    slope_x = x.loc[slope_train]
    slope_y = train_targets.loc[slope_train]
    within_x = slope_x-slope_x.groupby(genus.loc[slope_train]).transform('mean')
    within_y = slope_y-slope_y.groupby(genus.loc[slope_train]).transform('mean')
    return dict(prediction=prediction, baseline=baseline, increment=increment,
        coefficient=coefficient, intercept=intercept, center_x=center_x,
        feature_scale=path['feature_scale'], within_x_sd=np.sqrt((within_x**2).mean()).to_numpy(),
        within_y_sd=np.sqrt((within_y**2).mean()).to_numpy(), chosen_lambda=penalty[chosen],
        inner_losses=losses, inner_selected=chosen, n_inner_validation=len(coverage),
        inner_audit=audit, train_ids=train, slope_train_ids=slope_train, test_ids=test_ids,
        columns=columns, target_names=train_targets.columns.tolist(),
        excluded_slope_genus=exclude_slope_genus)


def error_allocation(contributions, observed_delta):
    """Symmetric exact allocation of a linear increment's squared-error gain."""
    c, d = np.asarray(contributions, float), np.asarray(observed_delta, float)
    if c.ndim != 2 or d.shape != (len(c),) or not np.isfinite(c).all() or not np.isfinite(d).all():
        raise ValueError('Finite per-sample contributions and target deviations required')
    p = c.sum(axis=1)
    allocation = c*(2*d-p)[:, None]
    np.testing.assert_allclose(allocation.sum(axis=1), d**2-(d-p)**2, atol=1e-12)
    return allocation


def chemical_alignment(family_residuals, weights, predicted_delta, observed_delta):
    """Exact signed cross-product terms for a fixed neural increment.

    Residuals are centered on training-genus means, not held-out means, so these
    are alignment moments rather than ordinary centered sample covariances.
    """
    r, q, p, d = map(np.asarray, (family_residuals, weights, predicted_delta, observed_delta))
    np.testing.assert_allclose(r@q, d, atol=1e-12)
    contributions = r*q[None]*p[:, None]
    np.testing.assert_allclose(contributions.sum(axis=1), d*p, atol=1e-12)
    return contributions


def performance(predictions, keys=('model', 'target')):
    """Aggregate error and incremental alignment with explicit weighting."""
    def metrics(part, weights):
        observed = part.observed.to_numpy()
        predicted = part.predicted.to_numpy()
        baseline = part.baseline.to_numpy()
        d, p = observed-baseline, predicted-baseline
        mse, bmse = weights@((observed-predicted)**2), weights@(d**2)
        denom = weights@(p**2)
        return dict(n=len(part), n_genera=part.genus.nunique(), n_sources=part.source_group.nunique(),
            mse=float(mse), baseline_mse=float(bmse), rmse=float(np.sqrt(mse)),
            baseline_rmse=float(np.sqrt(bmse)), gain=float(1-mse/bmse) if bmse>0 else np.nan,
            incremental_r=correlation(d, p) if len(part)>=3 else np.nan,
            incremental_alignment=float(weights@(d*p)/denom) if denom>1e-20 else np.nan,
            squared_error_improvement=float(weights@(d**2-(d-p)**2)))
    all_rows, source_rows, genus_rows = [], [], []
    for labels, part in predictions.groupby(list(keys), sort=False):
        if not isinstance(labels, tuple):
            labels = (labels,)
        common = dict(zip(keys, labels))
        for weighting in ['strain_equal', 'source_equal', 'genus_equal']:
            weight = np.full(len(part), 1/len(part)) if weighting=='strain_equal' else balanced_weights(
                part.source_group if weighting=='source_equal' else part.genus)
            all_rows.append(dict(**common, weighting=weighting, **metrics(part, weight)))
        for field, rows in [('source_group', source_rows), ('genus', genus_rows)]:
            for label, subset in part.groupby(field, sort=True):
                rows.append(dict(**common, **{field: label},
                                 **metrics(subset, np.full(len(subset), 1/len(subset)))))
    return pd.DataFrame(all_rows), pd.DataFrame(source_rows), pd.DataFrame(genus_rows)
