"""Notebook-callable diagnostics and source-separated chemical decoding.

Inputs are saved log2 concentrations, metadata and condition x neuron x 40
one-second mean responses. Importing this module performs no work or file I/O.
"""
import json

import numpy as np
import pandas as pd

from .chemical_neural_plssvd import correlation
from .neural_decoding import balanced_weights, overlap_audit
from .pls_fold_response import fold_amplitudes
from .preparation import aggregate_strains


LAMBDAS = np.r_[np.logspace(-4, 4, 9), np.inf]
REPRESENTATIONS = ('config_norm', 'screened_amplitude', 'unscreened_amplitude',
                   'epoch_means')
CLASS_NAMES = {
    'Amino acids, peptides, and analogues': 'amino',
    'Fatty acids and conjugates': 'fatty',
    'Carbohydrates and carbohydrate conjugates': 'carbohydrate',
}


def chemical_indices(log2, metadata, *, minimum_families=5):
    """Fixed metadata-defined linear indices, no neural data or fitted scales.

    First average annotations within a measurement family, then families within
    a class. Relative indices subtract the overall family-equal log2 level;
    they are contrasts, not molar fractions. Returns values, explicit annotation
    weights, target definitions and complete membership.
    """
    if (not log2.columns.is_unique or not log2.index.is_unique
            or not np.isfinite(log2.to_numpy(float)).all()):
        raise ValueError('Unique finite strain x annotation log2 table required')
    meta = metadata.loc[log2.columns].copy()
    if meta.family.isna().any():
        raise ValueError('Every annotation needs a measurement family')
    labels = meta.SubClass.fillna('').str.strip()
    counts = meta.groupby(labels).family.nunique()
    classes = sorted(k for k in counts.index
                     if k.lower() not in ('', 'na', 'nan')
                     and counts[k] >= minimum_families)
    weights = pd.DataFrame(index=log2.columns)

    def index_weights(selected):
        selected = meta.loc[selected]
        sizes = selected.groupby('family').family.transform('size')
        result = pd.Series(0., index=meta.index)
        result.loc[selected.index] = 1. / (selected.family.nunique()*sizes)
        return result

    weights['overall'] = index_weights(meta.index)
    definitions = [dict(target='overall', endpoint='primary', kind='level',
                        chemical_class='All measured families',
                        n_families=meta.family.nunique(), n_annotations=len(meta))]
    membership = []
    for i, name in enumerate(classes, 1):
        key = CLASS_NAMES.get(name, f'class_{i}')
        selected = meta.index[labels.eq(name)]
        weights[key+'_level'] = index_weights(selected)
        weights[key+'_relative'] = weights[key+'_level']-weights.overall
        for suffix, endpoint in [('level', 'secondary'), ('relative', 'primary')]:
            definitions.append(dict(target=key+'_'+suffix, endpoint=endpoint,
                kind=suffix, chemical_class=name, n_families=meta.loc[selected].family.nunique(),
                n_annotations=len(selected)))
        membership.extend(dict(chemical_class=name, annotation=a, family=meta.loc[a, 'family'])
                          for a in selected)
    return dict(values=log2 @ weights, weights=weights,
                definitions=pd.DataFrame(definitions), membership=pd.DataFrame(membership))


def covariance_partition(frame, group='genus'):
    """Exact within/between decomposition in one fixed x/y coordinate system.

    Covariance fractions divide cross-products, not explained variances; they
    can lie outside [0,1] when the two terms have opposite signs.
    """
    if frame[group].isna().any() or not np.isfinite(frame[['x', 'y']]).all().all():
        raise ValueError('Finite coordinates and complete group labels required')
    z = frame[['x', 'y']]-frame[['x', 'y']].mean()
    centers = frame.groupby(group)[['x', 'y']].transform('mean')
    within = frame[['x', 'y']]-centers
    between = centers-frame[['x', 'y']].mean()
    out = dict(n=len(frame), n_groups=frame[group].nunique(),
               n_within_rows=int(frame[group].map(frame[group].value_counts()).ge(2).sum()))
    for label, values in [('total', z), ('within', within), ('between', between)]:
        x, y = values.to_numpy().T
        out[label+'_xy'] = float(x@y)
        out[label+'_xx'] = float(x@x)
        out[label+'_yy'] = float(y@y)
        denom = np.sqrt((x@x)*(y@y))
        out[label+'_r'] = float(x@y/denom) if denom > 1e-20 else np.nan
    for product in ['xy', 'xx', 'yy']:
        error = out['total_'+product]-out['within_'+product]-out['between_'+product]
        if abs(error) > 1e-10*max(1., abs(out['total_'+product])):
            raise AssertionError('Covariance decomposition failed')
        denom = out['total_'+product]
        for label in ['within', 'between']:
            out[label+'_'+product+'_fraction'] = out[label+'_'+product]/denom if abs(denom)>1e-20 else np.nan
    residuals = frame.copy()
    residuals[['x', 'y']] = within
    return out, residuals


def residual_coordinates(frame, groups):
    """Descriptive residuals after joint group intercepts, with rank recorded."""
    design = pd.concat([pd.Series(1., index=frame.index, name='intercept'),
        *[pd.get_dummies(frame[g], prefix=g, dtype=float) for g in groups]], axis=1)
    coef, _, rank, _ = np.linalg.lstsq(design.to_numpy(), frame[['x', 'y']].to_numpy(), rcond=None)
    residual = frame[['x', 'y']].to_numpy()-design.to_numpy()@coef
    return dict(pearson_r=correlation(residual[:, 0], residual[:, 1]),
                design_rank=int(rank), residual_df=len(frame)-int(rank),
                residuals=pd.DataFrame(residual, index=frame.index, columns=['x', 'y']))


def common_chemical_direction(state, reference_sd):
    """Express a saved PLS direction on a shared annotation-z coordinate basis."""
    p = state['chemical_parameters']
    return pd.Series(state['family_weight'].reindex(p.family).to_numpy(), index=p.index
                     ) / p.family_size / p.sd * reference_sd.reindex(p.index)


def cosine(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/denom) if denom > 1e-20 else np.nan


def mean_epoch_features(arrays, strain_order):
    """Unscreened means in 0–9, 10–19, 20–39 s; equal dates within strain."""
    means, counts = np.asarray(arrays['means'], float), np.asarray(arrays['counts'])
    conditions, cells = np.asarray(arrays['conditions'], str), np.asarray(arrays['cells'], str)
    if means.shape != (*counts.shape, 40) or len(cells) != means.shape[1]:
        raise ValueError('Expected condition x neuron x 40 response means')
    windows = [('on_0_10', 0, 10), ('early_off_10_20', 10, 20), ('late_off_20_40', 20, 40)]
    columns = [f'{cell}__{name}' for cell in cells for name, _, _ in windows]
    features = np.stack([means[:, :, a:b].mean(axis=2) for _, a, b in windows], axis=2)
    features[counts < 2] = np.nan
    values, ids = aggregate_strains(features.reshape(len(means), -1), conditions)
    result = pd.DataFrame(values, index=ids, columns=columns).loc[strain_order]
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError('Requested temporal features have missing observations')
    return result


def neural_feature_sets(arrays, train_strains, strain_order, *, epochs=None):
    """Train temporal templates and return all four frozen feature definitions.

    Arrays are existing condition means in Delta F/F0. Templates are learned
    from training strains only; unscreened projections use the identical
    templates as screened projections. Mean epochs do not need model fitting.
    """
    fitted = fold_amplitudes(arrays, train_strains, strain_order)
    screened = fitted['amplitude']
    norm = np.linalg.norm(screened.to_numpy(), axis=1)
    if np.any(norm <= 1e-8):
        raise ValueError('Undefined screened unit configuration')
    config = screened.div(norm, axis=0).rename(columns=lambda c: c+'__unit')
    config['coefficient_norm'] = norm
    means = np.asarray(arrays['means'], float)
    templates = fitted['templates'].to_numpy()
    coefficients = np.einsum('cnt,nt->cn', means, templates)/np.sum(templates**2, axis=1)
    coefficients[np.asarray(arrays['counts']) < 2] = np.nan
    values, ids = aggregate_strains(coefficients, np.asarray(arrays['conditions'], str))
    unscreened = pd.DataFrame(values, index=ids, columns=screened.columns).loc[strain_order]
    if not np.isfinite(unscreened.to_numpy()).all():
        raise ValueError('Unscreened amplitude observations missing')
    if epochs is None:
        epochs = mean_epoch_features(arrays, strain_order)
    return dict(features=dict(config_norm=config, screened_amplitude=screened,
        unscreened_amplitude=unscreened, epoch_means=epochs), templates=fitted['templates'],
        template_audit=fitted['audit'])


def ridge_path(x, y, test_x, lambdas=LAMBDAS, *, train_genus=None, test_genus=None):
    """Mean-loss Ridge; optional unpenalized genus intercepts.

    Returns predictions and raw-unit coefficients/intercepts. Feature scales
    use training rows only. Chemical targets retain fixed log2-index units.
    No test chemical values are accepted by this function.
    """
    x, y, test_x = [np.asarray(v, float) for v in (x, y, test_x)]
    lam = np.asarray(lambdas, float)
    if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 2
            or test_x.ndim != 2 or test_x.shape[1] != x.shape[1]
            or not all(np.isfinite(v).all() for v in (x, y, test_x))
            or np.any(np.isnan(lam)) or np.any(lam <= 0)):
        raise ValueError('Aligned finite matrices and positive penalties required')
    xm, xs = x.mean(axis=0), x.std(axis=0, ddof=0)
    xs = np.where(xs <= 1e-8, 1., xs)
    ym = y.mean(axis=0)
    if train_genus is None:
        zx, zy = (x-xm)/xs, y-ym
        base_x = np.broadcast_to(xm, test_x.shape)
        base_y = np.broadcast_to(ym, (len(test_x), y.shape[1]))
    else:
        train_genus, test_genus = np.asarray(train_genus), np.asarray(test_genus)
        if len(train_genus) != len(x) or len(test_genus) != len(test_x):
            raise ValueError('Genus labels must align with input rows')
        mx = {g: x[train_genus == g].mean(axis=0) for g in np.unique(train_genus)}
        my = {g: y[train_genus == g].mean(axis=0) for g in np.unique(train_genus)}
        if not set(test_genus).issubset(mx):
            raise ValueError('A held-out genus needs a training representative')
        zx = np.stack([x[i]-mx[g] for i, g in enumerate(train_genus)])/xs
        zy = np.stack([y[i]-my[g] for i, g in enumerate(train_genus)])
        base_x = np.stack([mx[g] for g in test_genus])
        base_y = np.stack([my[g] for g in test_genus])
    eigen, vectors = np.linalg.eigh(zx.T@zx/len(x))
    inverse = 1./(np.maximum(eigen, 0.)[None, :]+lam[:, None])
    rhs = vectors.T@(zx.T@zy/len(x))
    coefficient = np.einsum('pk,lk,kj->lpj', vectors, inverse, rhs)/xs[None, :, None]
    intercept = base_y[None]-np.einsum('tp,lpj->ltj', base_x, coefficient)
    prediction = np.einsum('tp,lpj->ltj', test_x, coefficient)+intercept
    return dict(prediction=prediction, coefficient=coefficient, intercept=intercept,
                baseline=np.array(base_y), feature_mean=xm, feature_scale=xs)


def choose_penalties(losses):
    """Per-target minimization with a numerical tie favoring larger lambda."""
    minimum = losses.min(axis=0)
    eligible = losses <= minimum[None]+1e-12*np.maximum(1., np.abs(minimum))[None]
    return np.array([np.flatnonzero(eligible[:, j])[-1] for j in range(losses.shape[1])])


def decode_source_groups(arrays, targets, cohort, assignments, membership, *,
                         lambdas=LAMBDAS, progress=None):
    """Nested source CV for fixed targets, with training-only neural templates.

    all_strains uses a training global-mean baseline. seen_genus uses training
    genus means and shared within-genus neural slopes on its matched subset.
    Returns complete predictions, states, tuning and inner/outer split audits.
    """
    ids = targets.index
    if not ids.equals(cohort.index) or not ids.equals(assignments.index):
        raise ValueError('Targets, cohort and source assignments must align')
    genus, source = cohort.genus.to_numpy(), assignments.source_group.to_numpy()
    groups = sorted(set(source))
    if len(groups) < 3:
        raise ValueError('Nested source CV requires at least three source groups')
    animals = membership.groupby('sample_id').animal_id.agg(set)
    dates = membership.groupby('sample_id').date.agg(set)
    animal_sets, date_sets = [animals[i] for i in ids], [dates[i] for i in ids]
    y, lam = targets.to_numpy(float), np.asarray(lambdas, float)
    epochs = mean_epoch_features(arrays, ids)
    cache, states, split_rows, tuning_rows, prediction_rows, parameter_rows = {}, {}, [], [], [], []

    def representation(train):
        key = tuple(sorted(ids[train]))
        if key not in cache:
            fit = neural_feature_sets(arrays, list(key), ids, epochs=epochs)
            fit['feature_fit_id'] = f'F{len(cache)+1:03d}'
            fit['train_ids'] = list(key)
            cache[key] = fit
        return cache[key]

    def audit(train, test, outer, inner):
        overlap = overlap_audit(train, test, animal_sets, date_sets)
        if overlap['n_shared_animals'] or overlap['n_shared_dates'] or set(train)&set(test):
            raise AssertionError('Source leakage in nested split')
        split_rows.append(dict(outer_fold=outer, inner_fold=inner, n_train=len(train),
            n_test=len(test), train_ids_json=json.dumps(ids[train].tolist()),
            test_ids_json=json.dumps(ids[test].tolist()),
            n_seen_genus_test=int(np.isin(genus[test], genus[train]).sum()), **overlap))

    for outer in groups:
        train, test = np.flatnonzero(source != outer), np.flatnonzero(source == outer)
        audit(train, test, outer, 'outer')
        losses = {(task, name): np.zeros((len(lam), y.shape[1]))
                  for task in ['all_strains', 'seen_genus'] for name in REPRESENTATIONS}
        coverage = {'all_strains': 0, 'seen_genus': 0}
        for inner in sorted(set(source[train])):
            itr = train[source[train] != inner]
            val = train[source[train] == inner]
            audit(itr, val, outer, inner)
            neural = representation(itr)
            for task in coverage:
                selected = val if task == 'all_strains' else val[np.isin(genus[val], genus[itr])]
                coverage[task] += len(selected)
                if not len(selected):
                    continue
                kwargs = {} if task == 'all_strains' else dict(train_genus=genus[itr], test_genus=genus[selected])
                for name in REPRESENTATIONS:
                    x = neural['features'][name].to_numpy()
                    fitted = ridge_path(x[itr], y[itr], x[selected], lam, **kwargs)
                    losses[task, name] += np.sum((fitted['prediction']-y[selected][None])**2, axis=1)
        neural = representation(train)
        for task in coverage:
            selected = test if task == 'all_strains' else test[np.isin(genus[test], genus[train])]
            if not len(selected):
                continue
            if coverage[task] == 0:
                raise ValueError(f'{outer}: no inner validation for {task}')
            kwargs = {} if task == 'all_strains' else dict(train_genus=genus[train], test_genus=genus[selected])
            for name in REPRESENTATIONS:
                chosen = choose_penalties(losses[task, name])
                xframe = neural['features'][name]
                x = xframe.to_numpy()
                fitted = ridge_path(x[train], y[train], x[selected], lam, **kwargs)
                js = np.arange(y.shape[1])
                prediction = fitted['prediction'][chosen, :, js].T
                coefficient = fitted['coefficient'][chosen, :, js].T
                intercept = fitted['intercept'][chosen, :, js].T
                parameter_id = f'M{len(states)+1:03d}'
                states[parameter_id] = dict(coefficient=coefficient, intercept=intercept,
                    feature_mean=fitted['feature_mean'], feature_scale=fitted['feature_scale'],
                    chosen_lambda=lam[chosen], feature_fit_id=neural['feature_fit_id'],
                    feature_names=xframe.columns.tolist(), train_ids=ids[train].tolist(),
                    test_ids=ids[selected].tolist(), target_names=targets.columns.tolist())
                np.testing.assert_allclose(x[selected]@coefficient+intercept, prediction, atol=1e-10)
                parameter_rows.append(dict(parameter_id=parameter_id, task=task,
                    representation=name, outer_fold=outer, feature_fit_id=neural['feature_fit_id'],
                    n_train=len(train), n_test=len(selected), n_features=x.shape[1]))
                for j, target in enumerate(targets.columns):
                    for k, penalty in enumerate(lam):
                        tuning_rows.append(dict(outer_fold=outer, task=task, representation=name,
                            target=target, lambda_=penalty, inner_sse=losses[task, name][k, j],
                            n_inner_validation=coverage[task], selected=k == chosen[j]))
                    for r, index in enumerate(selected):
                        prediction_rows.append(dict(strain=ids[index], genus=genus[index],
                            source_group=outer, task=task, representation=name, target=target,
                            observed=y[index, j], predicted=prediction[r, j],
                            baseline=fitted['baseline'][r, j], lambda_=lam[chosen[j]],
                            parameter_id=parameter_id))
        if progress:
            progress(f'Finished {outer}: {len(train)} training, {len(test)} held out; '
                     f'{np.isin(genus[test], genus[train]).sum()} with a training genus peer')
    return dict(predictions=pd.DataFrame(prediction_rows), states=states,
                parameters=pd.DataFrame(parameter_rows), tuning=pd.DataFrame(tuning_rows),
                splits=pd.DataFrame(split_rows), feature_fits=list(cache.values()))


def prediction_summary(predictions):
    """Pooled fixed-unit errors, with strain/source/genus weighting explicit."""
    rows, folds = [], []
    keys = ['task', 'representation', 'target']

    def metrics(frame, weights):
        error = (frame.predicted-frame.observed).to_numpy()**2
        baseline = (frame.baseline-frame.observed).to_numpy()**2
        mse, bmse = float(weights@error), float(weights@baseline)
        return dict(n=len(frame), n_sources=frame.source_group.nunique(),
            n_genera=frame.genus.nunique(), mse=mse, baseline_mse=bmse,
            rmse=np.sqrt(mse), baseline_rmse=np.sqrt(bmse),
            gain=1.-mse/bmse if bmse > 0 else np.nan,
            pearson_r=correlation(frame.observed.to_numpy(), frame.predicted.to_numpy()))

    for values, part in predictions.groupby(keys, sort=False):
        common = dict(zip(keys, values))
        for weighting in ['strain_equal', 'source_equal', 'genus_equal']:
            w = (np.full(len(part), 1./len(part)) if weighting == 'strain_equal'
                 else balanced_weights(part.source_group if weighting == 'source_equal' else part.genus))
            rows.append(dict(**common, weighting=weighting, **metrics(part, w)))
        for fold, subset in part.groupby('source_group'):
            folds.append(dict(**common, source_group=fold,
                              **metrics(subset, np.full(len(subset), 1./len(subset)))))
    return pd.DataFrame(rows), pd.DataFrame(folds)
