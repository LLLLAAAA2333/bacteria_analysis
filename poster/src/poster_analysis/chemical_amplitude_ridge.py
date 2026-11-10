"""All-family chemistry predicts raw signed amplitude, with nested genus CV.

No computation or writes run on import. Targets are never normalized. Chemical
scales are fitted separately in every training fold; families are never selected
or re-standardized. The outer-fold API deliberately accepts no test targets.
"""
import json

import numpy as np
import pandas as pd

from .chemical_pca_comparison import fit_family_pca, transform_family_pca
from .independent_global_score import fit_global_score, transform_global_score
from .neural_decoding import leaveout_splits, overlap_audit, purge_shared_animals


LAMBDAS = np.r_[np.logspace(-4, 4, 9), np.inf]
SCHEMES = ('leave_one_genus_out', 'leave_one_genus_out_no_shared_animals')
MODELS = ('training_mean', 'global', 'PC1', 'PC2', 'ridge')
AXES = ('global', 'PC1', 'PC2')


def ridge_path(x, y, test_x, lambdas=LAMBDAS):
    """Minimize mean raw SSE + λ||B||², with an unpenalized intercept.

    Arrays: x[n,p], y[n,13], test_x[t,p]. No predictor or target SD scaling
    is added here. Returns coefficients[L,p,13], intercepts[L,13] and
    predictions[L,t,13]. Infinite λ is exactly the training-mean predictor.
    """
    x, y, test_x = (np.asarray(v, dtype=float) for v in (x, y, test_x))
    lam = np.asarray(lambdas, dtype=float)
    if (x.ndim != 2 or y.ndim != 2 or test_x.ndim != 2 or len(x) < 2
            or len(y) != len(x) or x.shape[1] != test_x.shape[1]):
        raise ValueError('Aligned two-dimensional training/test matrices required')
    if (not all(np.isfinite(v).all() for v in (x, y, test_x))
            or lam.ndim != 1 or not len(lam) or np.any(np.isnan(lam))
            or np.any(lam <= 0) or np.any(np.diff(lam) <= 0)):
        raise ValueError('Finite data and increasing positive penalties required')
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    u, singular, vt = np.linalg.svd(x - xm, full_matrices=False)
    factors = singular[None] / (singular[None] ** 2 + len(x) * lam[:, None])
    coefficient = np.einsum('pk,lk,kj->lpj', vt.T, factors, u.T @ (y - ym))
    intercept = ym[None] - np.einsum('p,lpj->lj', xm, coefficient)
    prediction = np.einsum('tp,lpj->ltj', test_x, coefficient) + intercept[:, None]
    return dict(coefficient=coefficient, intercept=intercept, prediction=prediction)


def fit_outer_fold(log_train, amplitudes, metadata, genus, log_test, animals,
                   dates, *, purge=False, lambdas=LAMBDAS):
    """Nested selection and outer fit; no held-out neural target is accepted.

    log_train: n×annotations log2 chemistry; amplitudes: n×neurons raw a;
    genus/animals/dates: aligned length n. log_test is chemistry only.
    Inner selection pools raw error equally over strains and coordinates.
    """
    if (not log_train.index.equals(amplitudes.index)
            or len(genus) != len(log_train) or len(animals) != len(log_train)
            or len(dates) != len(log_train) or len(set(genus)) < 3):
        raise ValueError('Aligned training data and at least three genera required')
    y, ids = amplitudes.to_numpy(float), log_train.index.to_numpy()
    if not np.isfinite(y).all():
        raise ValueError('Finite raw amplitude required without imputation')
    lam = np.asarray(lambdas, dtype=float)
    loss = np.zeros(len(lam))
    seen = np.zeros(len(ids), dtype=int)
    audits, losses, means, scales = [], [], [], []
    for label, original, val in leaveout_splits(genus):
        train = purge_shared_animals(original, val, animals) if purge else original
        if len(train) < 3:
            raise ValueError(f'Inner genus {label} leaves fewer than three training strains')
        chemical = fit_global_score(log_train.iloc[train], metadata)
        _, val_family, _ = transform_global_score(log_train.iloc[val], chemical['parameters'])
        fitted = ridge_path(chemical['family_scores'], y[train], val_family, lam)
        fold_sse = np.sum((fitted['prediction'] - y[val][None]) ** 2, axis=(1, 2))
        loss += fold_sse
        seen[val] += 1
        record = dict(inner_fold=label, n_train=len(train), n_validation=len(val),
            n_purged=len(original) - len(train),
            train_ids_json=json.dumps(ids[train].tolist()),
            validation_ids_json=json.dumps(ids[val].tolist()),
            purged_ids_json=json.dumps(ids[np.setdiff1d(original, train)].tolist()),
            min_annotation_sd=float(chemical['parameters'].sd.min()),
            **overlap_audit(train, val, animals, dates))
        if purge and record['n_shared_animals']:
            raise AssertionError('Shared animal remained in inner training')
        audits.append(record)
        losses.append(fold_sse)
        means.append(chemical['parameters']['mean'].to_numpy())
        scales.append(chemical['parameters'].sd.to_numpy())
    if not np.all(seen == 1):
        raise AssertionError('Every outer training strain must be validated once')
    mse = loss / y.size
    chosen = np.flatnonzero(mse <= mse.min() + 1e-12 * max(1., abs(mse.min())))[-1]
    chemical = fit_global_score(log_train, metadata)
    test_global, test_family, _ = transform_global_score(log_test, chemical['parameters'])
    ridge = ridge_path(chemical['family_scores'], y, test_family, [lam[chosen]])
    pca = fit_family_pca(chemical['family_scores'])
    pc_test = transform_family_pca(test_family, pca['parameters'])
    train_axes = pca['scores'].assign(global_score=chemical['score'])
    test_axes = pc_test.assign(global_score=test_global)
    predictions = {'training_mean': np.broadcast_to(y.mean(axis=0), (len(log_test), y.shape[1])),
                   'ridge': ridge['prediction'][0]}
    control_intercept, control_slope = [], []
    for axis in AXES:
        key = 'global_score' if axis == 'global' else axis
        design = np.c_[np.ones(len(ids)), train_axes[key]]
        intercept, slope = np.linalg.lstsq(design, y, rcond=None)[0]
        predictions[axis] = intercept + test_axes[key].to_numpy()[:, None] * slope
        control_intercept.append(intercept)
        control_slope.append(slope)
    parameters = dict(coefficient=ridge['coefficient'][0], intercept=ridge['intercept'][0],
        chemical_mean=chemical['parameters']['mean'].to_numpy(),
        chemical_sd=chemical['parameters'].sd.to_numpy(),
        training_mean=y.mean(axis=0),
        pca_mean=pca['parameters'].family_mean.to_numpy(),
        pca_loading=pca['parameters'][['PC1', 'PC2']].to_numpy(),
        control_intercept=np.asarray(control_intercept), control_slope=np.asarray(control_slope))
    tuning = pd.DataFrame(dict(lambda_=lam, inner_sse=loss, inner_mse=mse,
        selected=np.arange(len(lam)) == chosen, n_inner_validation=len(ids)))
    return dict(predictions=predictions, parameters=parameters, tuning=tuning,
        lambda_selected=float(lam[chosen]), inner_audit=pd.DataFrame(audits),
        inner_sse=np.asarray(losses), inner_chemical_mean=np.asarray(means),
        inner_chemical_sd=np.asarray(scales), family_names=chemical['family_scores'].columns.tolist())


def run_validation(log2, amplitudes, metadata, genus, animals, dates, progress=None,
                   lambdas=LAMBDAS):
    """Ordinary and animal-purged nested LOGO, retaining every strain/target."""
    if not log2.index.equals(genus.index) or not log2.index.equals(amplitudes.index):
        raise ValueError('Chemical, neural and genus strain indices must match')
    ids, neurons, groups = log2.index.to_numpy(), amplitudes.columns.to_numpy(), genus.to_numpy()
    frames, folds, tuning, inner, inner_losses = [], [], [], [], []
    outer_arrays, inner_means, inner_sds = {}, [], []
    n_inner = 0
    for scheme in SCHEMES:
        purged = scheme == SCHEMES[1]
        for label, original, test in leaveout_splits(groups):
            train = purge_shared_animals(original, test, animals) if purged else original
            parameter_row = len(folds)
            common = dict(scheme=scheme, fold_id=label, parameter_row=parameter_row)
            audit = dict(**common, n_train=len(train), n_test=len(test),
                n_train_genera=len(set(groups[train])), n_purged=len(original) - len(train),
                train_ids_json=json.dumps(ids[train].tolist()),
                test_ids_json=json.dumps(ids[test].tolist()),
                purged_ids_json=json.dumps(ids[np.setdiff1d(original, train)].tolist()),
                **overlap_audit(train, test, animals, dates))
            if purged and audit['n_shared_animals']:
                raise AssertionError('Shared animal remained in outer training')
            fit = fit_outer_fold(log2.iloc[train], amplitudes.iloc[train], metadata,
                groups[train], log2.iloc[test], [animals[i] for i in train],
                [dates[i] for i in train], purge=purged, lambdas=lambdas)
            audit['lambda_selected'] = fit['lambda_selected']
            folds.append(audit)
            tuning.append(fit['tuning'].assign(**common))
            ia = fit['inner_audit'].assign(**common)
            ia['inner_parameter_row'] = np.arange(n_inner, n_inner + len(ia))
            il = pd.DataFrame(fit['inner_sse'], columns=[f'lambda_{i}_sse' for i in range(len(lambdas))])
            il['inner_parameter_row'] = ia.inner_parameter_row.to_numpy()
            inner.append(ia)
            inner_losses.append(il)
            inner_means.append(fit['inner_chemical_mean'])
            inner_sds.append(fit['inner_chemical_sd'])
            n_inner += len(ia)
            for key, value in fit['parameters'].items():
                outer_arrays.setdefault(key, []).append(value)
            part = pd.DataFrame(dict(strain=np.repeat(ids[test], len(neurons)),
                genus=np.repeat(groups[test], len(neurons)), neuron=np.tile(neurons, len(test)),
                observed=amplitudes.iloc[test].to_numpy().ravel(), **common))
            for model in MODELS:
                part[model] = fit['predictions'][model].ravel()
            frames.append(part)
            if progress:
                progress(f'{len(folds)}/{2 * genus.nunique()}: {scheme}, {label}, '
                         f'n_train={len(train)}, lambda={fit["lambda_selected"]:g}')
    predictions = pd.concat(frames, ignore_index=True)
    for scheme, frame in predictions.groupby('scheme'):
        counts = frame.groupby(['strain', 'neuron']).size()
        if len(counts) != len(ids) * len(neurons) or not counts.eq(1).all():
            raise AssertionError(f'Incomplete/duplicate outer predictions: {scheme}')
    arrays = {key: np.stack(values) for key, values in outer_arrays.items()}
    arrays.update(inner_chemical_mean=np.concatenate(inner_means),
        inner_chemical_sd=np.concatenate(inner_sds), annotation_names=log2.columns.to_numpy(str),
        family_names=np.asarray(fit['family_names'], dtype=str), neuron_names=neurons.astype(str),
        lambda_grid=np.asarray(lambdas))
    return dict(predictions=predictions, folds=pd.DataFrame(folds),
        tuning=pd.concat(tuning, ignore_index=True), inner_audit=pd.concat(inner, ignore_index=True),
        inner_losses=pd.concat(inner_losses, ignore_index=True), parameters=arrays)


def summarize_predictions(predictions):
    """Ratios of pooled raw errors, with full neuron/genus/strain contributions."""
    overall, detail = [], {'neuron': [], 'genus': [], 'strain': []}
    for scheme, frame in predictions.groupby('scheme', sort=False):
        strain_genus = frame[['strain', 'genus']].drop_duplicates().set_index('strain').genus
        counts = strain_genus.value_counts()
        weights = {'strain_equal': np.full(len(frame), 1. / len(strain_genus)),
            'genus_equal': (1. / (len(counts) * frame.genus.map(counts))).to_numpy()}
        base = (frame.observed - frame.training_mean) ** 2
        for model in MODELS:
            error = (frame.observed - frame[model]) ** 2
            for name, w in weights.items():
                sse, mean_sse = float(w @ error), float(w @ base)
                overall.append(dict(scheme=scheme, model=model, weighting=name,
                    n_strains=len(strain_genus), n_genera=len(counts),
                    n_neurons=frame.neuron.nunique(), weighted_sse=sse,
                    weighted_baseline_sse=mean_sse, mse=sse / frame.neuron.nunique(),
                    gain_over_mean=1. - sse / mean_sse if mean_sse > 0 else np.nan))
            errors = frame[['strain', 'genus', 'neuron']].assign(
                sse=error.to_numpy(), baseline_sse=base.to_numpy(),
                benefit=(base - error).to_numpy())
            for level in detail:
                by = ['strain', 'genus'] if level == 'strain' else [level]
                group = errors.groupby(by, sort=False)[['sse', 'baseline_sse', 'benefit']].sum().reset_index()
                group['gain_over_mean'] = 1. - group.sse / group.baseline_sse.replace(0., np.nan)
                group['fraction_pooled_baseline_sse'] = group.baseline_sse / base.sum()
                group['benefit_over_pooled_baseline_sse'] = group.benefit / base.sum()
                detail[level].append(group.assign(scheme=scheme, model=model))
    return dict(overall=pd.DataFrame(overall), **{
        level + '_performance': pd.concat(parts, ignore_index=True) for level, parts in detail.items()})
