"""Nested, per-neuron linear/RBF Ridge comparisons on raw amplitude.

Chemical definitions and source separation match chemical_amplitude_ridge.
No writes or fitting on import; no held-out neural targets enter fold fitting.
"""
import json

import numpy as np
import pandas as pd

from .chemical_amplitude_ridge import LAMBDAS, SCHEMES, ridge_path
from .independent_global_score import fit_global_score, transform_global_score
from .neural_decoding import leaveout_splits, overlap_audit, purge_shared_animals

WIDTH_MULTIPLIERS = np.array([.1, 1., 10.])
MODELS = ('training_mean', 'ridge_shared', 'ridge_per_neuron', 'rbf_ridge')


def squared_distances(x, other):
    """Squared Euclidean distances, retaining every family coordinate."""
    x, other = np.asarray(x, float), np.asarray(other, float)
    return np.maximum((x*x).sum(axis=1)[:, None] + (other*other).sum(axis=1)[None]
                      - 2. * x @ other.T, 0.)


def choose_parameters(mse, lambdas, multipliers=None):
    """One index per neuron; ties favor larger λ, then a broader RBF kernel."""
    mse, lam = np.asarray(mse, float), np.asarray(lambdas, float)
    mult = np.zeros(len(lam)) if multipliers is None else np.asarray(multipliers, float)
    if (mse.ndim != 2 or mse.shape[0] != len(lam) or mult.shape != lam.shape
            or not np.isfinite(mse).all() or np.isnan(lam).any() or np.any(lam <= 0)
            or not np.isfinite(mult).all()):
        raise ValueError('Finite candidate x neuron losses and positive penalties required')
    choices = []
    for loss in mse.T:
        eligible = np.flatnonzero(loss <= loss.min() + 1e-12 * max(1., abs(loss.min())))
        choices.append(max(eligible, key=lambda i: (lam[i], -mult[i])))
    return np.asarray(choices, dtype=int)


def rbf_path(x, y, test_x, lambdas=LAMBDAS, multipliers=WIDTH_MULTIPLIERS):
    """Centered-kernel Ridge paths with an unpenalized intercept.

    x[n,family], y[n,neuron], test_x[t,family]. The distance scale uses x only.
    The RKHS objective is mean raw squared error + λ||f||². Return finite
    width/penalty pairs followed by one exact training-mean candidate.
    """
    x, y, test_x = (np.asarray(v, float) for v in (x, y, test_x))
    lam, mult = np.asarray(lambdas, float), np.asarray(multipliers, float)
    if (x.ndim != 2 or y.ndim != 2 or test_x.ndim != 2 or len(x) < 3
            or len(x) != len(y) or x.shape[1] != test_x.shape[1]
            or not all(np.isfinite(v).all() for v in (x, y, test_x))):
        raise ValueError('At least three aligned finite training rows required')
    if (lam.ndim != 1 or not len(lam) or np.isnan(lam).any() or np.any(lam <= 0)
            or np.any(np.diff(lam) <= 0) or not np.isinf(lam[-1])
            or mult.ndim != 1 or not len(mult) or not np.isfinite(mult).all()
            or np.any(mult <= 0) or np.any(np.diff(mult) <= 0)):
        raise ValueError('Increasing positive λ (ending in infinity) and widths required')
    distances = squared_distances(x, x)
    upper = distances[np.triu_indices(len(x), k=1)]
    positive = upper[upper > 1e-12]
    if not len(positive):
        raise ValueError('Training chemistry has no positive pairwise distance')
    median = float(np.median(positive))
    test_distances, ymean = squared_distances(test_x, x), y.mean(axis=0)
    predictions, duals, candidate_lam, candidate_mult, kernel_index = [], [], [], [], []
    column_means, grand_means = [], []
    for g, multiplier in enumerate(mult):
        kernel = np.exp(-multiplier / median * distances)
        column_mean, grand_mean = kernel.mean(axis=0), float(kernel.mean())
        centered = kernel - column_mean[None] - column_mean[:, None] + grand_mean
        cross = np.exp(-multiplier / median * test_distances)
        cross_centered = cross - cross.mean(axis=1)[:, None] - column_mean[None] + grand_mean
        eigenvalues, vectors = np.linalg.eigh(centered)
        if eigenvalues.min() < -1e-8:
            raise ValueError('Centered RBF kernel is not positive semidefinite')
        inverse = 1. / (np.maximum(eigenvalues, 0.)[None] + len(x) * lam[:-1, None])
        dual = np.einsum('ik,lk,kj->lij', vectors, inverse, vectors.T @ (y - ymean))
        prediction = np.einsum('ti,lij->ltj', cross_centered, dual) + ymean
        predictions.extend(prediction)
        duals.extend(dual)
        candidate_lam.extend(lam[:-1])
        candidate_mult.extend([multiplier] * (len(lam) - 1))
        kernel_index.extend([g] * (len(lam) - 1))
        column_means.append(column_mean)
        grand_means.append(grand_mean)
    predictions.append(np.broadcast_to(ymean, (len(test_x), y.shape[1])))
    duals.append(np.zeros_like(y))
    candidate_lam.append(np.inf)
    candidate_mult.append(mult[0])
    kernel_index.append(0)
    return dict(prediction=np.stack(predictions), dual=np.stack(duals),
        lambdas=np.asarray(candidate_lam), multipliers=np.asarray(candidate_mult),
        kernel_index=np.asarray(kernel_index), column_mean=np.asarray(column_means),
        grand_mean=np.asarray(grand_means), gamma=mult / median, median_squared_distance=median)


def fit_outer_fold(log_train, amplitudes, metadata, genus, log_test, animals, dates,
                   *, purge=False, lambdas=LAMBDAS, multipliers=WIDTH_MULTIPLIERS):
    """Per-neuron tuning inside one outer fold; no outer test response argument."""
    if (not log_train.index.equals(amplitudes.index) or set(log_train.index) & set(log_test.index)
            or len(genus) != len(log_train) or len(animals) != len(log_train)
            or len(dates) != len(log_train) or len(set(genus)) < 3):
        raise ValueError('Aligned training data, distinct test IDs and at least three genera required')
    y, ids, neurons = amplitudes.to_numpy(float), log_train.index.to_numpy(), amplitudes.columns
    linear_losses, kernel_losses, audits, means, sds, distance_scales = [], [], [], [], [], []
    seen = np.zeros(len(ids), int)
    for label, original, val in leaveout_splits(genus):
        train = purge_shared_animals(original, val, animals) if purge else original
        if len(train) < 3:
            raise ValueError(f'Inner genus {label}: fewer than three training strains')
        chemical = fit_global_score(log_train.iloc[train], metadata)
        _, validation, _ = transform_global_score(log_train.iloc[val], chemical['parameters'])
        x = chemical['family_scores'].to_numpy()
        linear = ridge_path(x, y[train], validation, lambdas)
        kernel = rbf_path(x, y[train], validation, lambdas, multipliers)
        linear_losses.append(((linear['prediction'] - y[val][None])**2).sum(axis=1))
        kernel_losses.append(((kernel['prediction'] - y[val][None])**2).sum(axis=1))
        seen[val] += 1
        audit = dict(inner_fold=label, n_train=len(train), n_validation=len(val),
            n_purged=len(original) - len(train), train_ids_json=json.dumps(ids[train].tolist()),
            validation_ids_json=json.dumps(ids[val].tolist()),
            purged_ids_json=json.dumps(ids[np.setdiff1d(original, train)].tolist()),
            **overlap_audit(train, val, animals, dates))
        if purge and audit['n_shared_animals']:
            raise AssertionError('Shared animal in inner training')
        audits.append(audit)
        means.append(chemical['parameters']['mean'].to_numpy())
        sds.append(chemical['parameters'].sd.to_numpy())
        distance_scales.append(kernel['median_squared_distance'])
    if not np.all(seen == 1):
        raise AssertionError('Incomplete inner validation coverage')
    linear_mse = np.sum(linear_losses, axis=0) / len(ids)
    kernel_mse = np.sum(kernel_losses, axis=0) / len(ids)
    linear_choice = choose_parameters(linear_mse, lambdas)
    shared_choice = choose_parameters(linear_mse.mean(axis=1)[:, None], lambdas)[0]
    kernel_choice = choose_parameters(kernel_mse, kernel['lambdas'], kernel['multipliers'])
    chemical = fit_global_score(log_train, metadata)
    _, test_family, _ = transform_global_score(log_test, chemical['parameters'])
    x = chemical['family_scores'].to_numpy()
    linear = ridge_path(x, y, test_family, lambdas)
    kernel = rbf_path(x, y, test_family, lambdas, multipliers)
    q = len(neurons)
    coefficient = np.stack([linear['coefficient'][linear_choice[j], :, j] for j in range(q)], axis=1)
    intercept = linear['intercept'][linear_choice, np.arange(q)]
    dual = np.stack([kernel['dual'][kernel_choice[j], :, j] for j in range(q)], axis=1)
    chosen_kernels = kernel['kernel_index'][kernel_choice]
    prediction = dict(training_mean=np.broadcast_to(y.mean(axis=0), (len(log_test), q)),
        ridge_shared=linear['prediction'][shared_choice],
        ridge_per_neuron=test_family.to_numpy() @ coefficient + intercept,
        rbf_ridge=np.stack([kernel['prediction'][kernel_choice[j], :, j] for j in range(q)], axis=1))
    parameters = dict(chemical_mean=chemical['parameters']['mean'].to_numpy(),
        chemical_sd=chemical['parameters'].sd.to_numpy(), train_family=x, training_mean=y.mean(axis=0),
        ridge_shared_coefficient=linear['coefficient'][shared_choice],
        ridge_shared_intercept=linear['intercept'][shared_choice],
        ridge_per_neuron_coefficient=coefficient, ridge_per_neuron_intercept=intercept,
        rbf_dual=dual, rbf_gamma=kernel['gamma'][chosen_kernels],
        rbf_column_mean=kernel['column_mean'][chosen_kernels].T,
        rbf_grand_mean=kernel['grand_mean'][chosen_kernels],
        rbf_median_squared_distance=np.asarray(kernel['median_squared_distance']))
    tuning, selection = [], []
    for name, losses, penalties, widths, chosen in [
            ('ridge_per_neuron', linear_mse, np.asarray(lambdas), np.zeros(len(lambdas)), linear_choice),
            ('rbf_ridge', kernel_mse, kernel['lambdas'], kernel['multipliers'], kernel_choice)]:
        for j, neuron in enumerate(neurons):
            selection.append(dict(model=name, neuron=neuron, candidate_index=int(chosen[j]),
                lambda_=float(penalties[chosen[j]]), gamma_multiplier=float(widths[chosen[j]]),
                inner_mse=float(losses[chosen[j], j])))
            for k in range(len(penalties)):
                tuning.append(dict(model=name, neuron=neuron, candidate_index=k, lambda_=float(penalties[k]),
                    gamma_multiplier=float(widths[k]), inner_mse=float(losses[k, j]), selected=k == chosen[j]))
    return dict(predictions=prediction, parameters=parameters, tuning=pd.DataFrame(tuning),
        selection=pd.DataFrame(selection), shared_lambda=float(np.asarray(lambdas)[shared_choice]),
        inner_audit=pd.DataFrame(audits), inner_linear_sse=np.asarray(linear_losses),
        inner_rbf_sse=np.asarray(kernel_losses), inner_chemical_mean=np.asarray(means),
        inner_chemical_sd=np.asarray(sds), inner_distance_scale=np.asarray(distance_scales),
        family_names=chemical['family_scores'].columns.to_numpy(str),
        rbf_candidate_lambda=kernel['lambdas'], rbf_candidate_multiplier=kernel['multipliers'])


def run_comparison(log2, amplitudes, metadata, genus, animals, dates, saved_folds,
                   progress=None, lambdas=LAMBDAS, multipliers=WIDTH_MULTIPLIERS):
    """Reuse and verify the saved outer splits; reconstruct all nested splits."""
    if not log2.index.equals(amplitudes.index) or not log2.index.equals(genus.index):
        raise ValueError('Chemical, neural and genus strain indices must match')
    ids, neurons = log2.index, amplitudes.columns
    folds, predictions, tuning, selection, audits = [], [], [], [], []
    parameters, inner_arrays = {}, {k: [] for k in ['inner_linear_sse', 'inner_rbf_sse',
        'inner_chemical_mean', 'inner_chemical_sd', 'inner_distance_scale']}
    n_inner = 0
    for k, row in enumerate(saved_folds.itertuples(index=False)):
        if row.scheme not in SCHEMES or row.parameter_row != k:
            raise ValueError('Unexpected reference fold order or scheme')
        train, test = json.loads(row.train_ids_json), json.loads(row.test_ids_json)
        original = np.flatnonzero(genus.to_numpy() != row.fold_id)
        expected_test = np.flatnonzero(genus.to_numpy() == row.fold_id)
        purged = row.scheme == SCHEMES[1]
        expected_train = purge_shared_animals(original, expected_test, animals) if purged else original
        if train != ids[expected_train].tolist() or test != ids[expected_test].tolist():
            raise ValueError('Reference fold differs from the fixed source-isolation rule')
        train_rows = ids.get_indexer(train)
        fit = fit_outer_fold(log2.loc[train], amplitudes.loc[train], metadata,
            genus.loc[train].to_numpy(), log2.loc[test], [animals[i] for i in train_rows],
            [dates[i] for i in train_rows], purge=purged, lambdas=lambdas, multipliers=multipliers)
        common = dict(scheme=row.scheme, fold_id=row.fold_id, parameter_row=k)
        folds.append(dict(**row._asdict(), shared_lambda=fit['shared_lambda']))
        part = pd.DataFrame(dict(strain=np.repeat(test, len(neurons)),
            genus=np.repeat(genus.loc[test].to_numpy(), len(neurons)), neuron=np.tile(neurons, len(test)),
            observed=amplitudes.loc[test].to_numpy().ravel(), **common))
        for model in MODELS:
            part[model] = fit['predictions'][model].ravel()
        predictions.append(part)
        tuning.append(fit['tuning'].assign(**common))
        selection.append(fit['selection'].assign(**common))
        inner = fit['inner_audit'].assign(**common)
        inner['inner_parameter_row'] = np.arange(n_inner, n_inner + len(inner))
        n_inner += len(inner)
        audits.append(inner)
        for name, value in fit['parameters'].items():
            parameters[f'f{k:03d}_{name}'] = value
        for name in inner_arrays:
            inner_arrays[name].append(fit[name])
        if progress:
            progress(f'{k+1}/{len(saved_folds)}: {row.scheme}, {row.fold_id}')
    parameters.update(annotation_names=log2.columns.to_numpy(str), family_names=fit['family_names'],
        neuron_names=neurons.to_numpy(str), lambda_grid=np.asarray(lambdas),
        rbf_candidate_lambda=fit['rbf_candidate_lambda'],
        rbf_candidate_multiplier=fit['rbf_candidate_multiplier'])
    return dict(predictions=pd.concat(predictions, ignore_index=True), folds=pd.DataFrame(folds),
        tuning=pd.concat(tuning, ignore_index=True), selection=pd.concat(selection, ignore_index=True),
        inner_audit=pd.concat(audits, ignore_index=True), parameters=parameters,
        inner_parameters={name: np.concatenate(values) for name, values in inner_arrays.items()})


def summarize_predictions(predictions):
    """Pooled raw SSE comparisons, plus all neuron/genus/strain contributions."""
    overall, details = [], {level: [] for level in ['neuron', 'genus', 'strain']}
    for scheme, frame in predictions.groupby('scheme', sort=False):
        if frame.duplicated(['strain', 'neuron']).any():
            raise ValueError('Duplicate outer predictions')
        groups = frame[['strain', 'genus']].drop_duplicates().genus.value_counts()
        n_strains, n_neurons = frame.strain.nunique(), frame.neuron.nunique()
        base = ((frame.observed - frame.training_mean)**2).to_numpy()
        shared = ((frame.observed - frame.ridge_shared)**2).to_numpy()
        weights = {'strain_equal': np.full(len(frame), 1. / n_strains),
            'genus_equal': (1. / (len(groups) * frame.genus.map(groups))).to_numpy()}
        for model in MODELS:
            error = ((frame.observed - frame[model])**2).to_numpy()
            for weighting, w in weights.items():
                sse, baseline, reference = float(w @ error), float(w @ base), float(w @ shared)
                overall.append(dict(scheme=scheme, model=model, weighting=weighting,
                    n_strains=n_strains, n_neurons=n_neurons, weighted_sse=sse,
                    weighted_baseline_sse=baseline, mse=sse/n_neurons,
                    gain_over_mean=1. - sse/baseline, gain_over_shared=1. - sse/reference))
            errors = frame[['strain', 'genus', 'neuron']].assign(sse=error,
                baseline_sse=base, shared_sse=shared, benefit=base-error, benefit_over_shared=shared-error)
            for level in details:
                by = ['strain', 'genus'] if level == 'strain' else [level]
                values = errors.groupby(by, sort=False)[['sse', 'baseline_sse', 'shared_sse',
                    'benefit', 'benefit_over_shared']].sum().reset_index()
                values['gain_over_mean'] = 1. - values.sse/values.baseline_sse.replace(0., np.nan)
                values['gain_over_shared'] = 1. - values.sse/values.shared_sse.replace(0., np.nan)
                values['benefit_over_pooled_baseline_sse'] = values.benefit/base.sum()
                details[level].append(values.assign(scheme=scheme, model=model))
    return dict(overall=pd.DataFrame(overall), **{level+'_performance': pd.concat(parts, ignore_index=True)
                                                for level, parts in details.items()})
