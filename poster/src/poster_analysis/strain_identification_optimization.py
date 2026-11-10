"""Nested, animal-grouped optimization of existing single-source responses.

Notebook-callable functions; import has no side effects. Curves have dimensions
record × neuron × 40 seconds, in ΔF/F₀. Missing whole-neuron curves remain NaN.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import RidgeClassifier

from . import strain_identification as si

SEED = 20261108
FEATURE_DIMS = dict(bins10=52, bins5=104, bins2=260, bins5_unit=104,
                    basis2=26, basis3=39, basis5=65)
SELECTORS = ('nested_all', 'nested_binned', 'nested_lowrank',
             'nested_meanfill', 'nested_observed')


def candidate_grid():
    methods = [('lda', 'auto'), ('lda', .5), ('lda', .9),
               ('ridge', 1.), ('ridge', 10.), ('ridge', 100.),
               ('observed', 'auto'), ('observed', .5), ('observed', .9)]
    return [dict(candidate=f'{feature}__{method}_{parameter}', feature=feature,
                 method=method, parameter=parameter, n_features=dimensions,
                 order=i * len(methods) + j)
            for i, (feature, dimensions) in enumerate(FEATURE_DIMS.items())
            for j, (method, parameter) in enumerate(methods)]


def inner_splits(meta, train, seed=SEED, n_splits=3):
    """Assign whole training animals to folds, balanced separately per date."""
    train = np.asarray(train, int)
    tm = meta.iloc[train]
    rng = np.random.default_rng(seed)
    assignments = {}
    for _, day in tm.groupby('date', sort=True):
        animals = np.array(sorted(day.animal_id.unique()))
        assert len(animals) >= n_splits
        rng.shuffle(animals)
        assignments.update({animal: i % n_splits for i, animal in enumerate(animals)})
    folds = tm.animal_id.map(assignments).to_numpy()
    for fold in range(n_splits):
        fit, validation = train[folds != fold], train[folds == fold]
        si.split_audit(meta, fit, validation)
        yield fold, fit, validation


def fit_time_bases(raw, meta, train, max_rank=5):
    """Uncentred SVD of train-only condition means, balanced by source/date."""
    groups = meta.iloc[np.asarray(train, int)].groupby(['sample_id', 'date'], sort=True)
    labels, means = [], []
    for (source, _), group in groups:
        labels.append(source)
        means.append(si.finite_mean(raw[group.index.to_numpy()]))
    means, labels = np.stack(means), np.array(labels)
    bases = np.zeros((raw.shape[1], max_rank, raw.shape[2]))
    eigenvalues = np.zeros((raw.shape[1], max_rank))
    for neuron in range(raw.shape[1]):
        valid = np.isfinite(means[:, neuron]).all(axis=1)
        if not valid.any():
            continue
        sources, counts = np.unique(labels[valid], return_counts=True)
        count = dict(zip(sources, counts))
        weight = np.array([1 / count[s] / len(sources) for s in labels[valid]])
        matrix = means[valid, neuron] * np.sqrt(weight[:, None])
        _, singular, vh = np.linalg.svd(matrix, full_matrices=False)
        rank = min(max_rank, len(singular))
        vectors = vh[:rank].copy()
        sign = np.sign(vectors[np.arange(rank), np.abs(vectors).argmax(axis=1)])
        vectors *= sign[:, None]
        bases[neuron, :rank] = vectors
        eigenvalues[neuron, :rank] = singular[:rank] ** 2
    return bases, eigenvalues


def feature_bundle(raw, bases):
    """Label-free transformation; no cohort statistics are computed here."""
    n, neurons, seconds = raw.shape
    assert seconds == 40
    out = {f'bins{width}': raw.reshape(n, neurons, 40 // width, width)
           .mean(axis=-1).reshape(n, -1) for width in (10, 5, 2)}
    rms = np.sqrt(si.finite_mean((raw ** 2).reshape(n, -1), axis=1))
    denominator = np.where(np.isfinite(rms) & (rms > 1e-12), rms, 1.)
    out['bins5_unit'] = out['bins5'] / denominator[:, None]
    projections = np.einsum('nct,crt->ncr', raw, bases)
    for rank in (2, 3, 5):
        out[f'basis{rank}'] = projections[:, :, :rank].reshape(n, -1)
    return out


def fit_model(x, labels, spec):
    """All preprocessing moments come from these training observations."""
    labels = np.asarray(labels, str)
    z, mean, scale = si.training_transform(np.asarray(x, float), labels)
    classes = np.unique(labels)
    if spec['method'] == 'ridge':
        estimator = RidgeClassifier(alpha=float(spec['parameter']), class_weight='balanced',
                                    solver='cholesky')
    else:
        estimator = LinearDiscriminantAnalysis(solver='lsqr', shrinkage=spec['parameter'],
                                               priors=np.full(len(classes), 1 / len(classes)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        estimator.fit(np.nan_to_num(z, nan=0.), labels)
    assert np.array_equal(estimator.classes_, classes)
    state = dict(spec=spec, classes=classes, mean=mean, scale=scale, estimator=estimator,
                 warnings=sorted(set(str(w.message) for w in caught)))
    if spec['method'] == 'observed':
        covariance = estimator.covariance_.copy()
        jitter = 1e-9 * max(float(np.trace(covariance) / len(covariance)), 1.)
        covariance.flat[::len(covariance) + 1] += jitter
        state['covariance'] = covariance
        state['centroids'] = estimator.means_
        state['jitter'] = jitter
    return state


def score_model(state, x):
    z = (np.asarray(x, float) - state['mean']) / state['scale']
    if state['spec']['method'] != 'observed':
        scores = state['estimator'].decision_function(np.nan_to_num(z, nan=0.))
        return np.c_[-scores, scores] if scores.ndim == 1 else scores
    valid = np.isfinite(z)
    masks, inverse = np.unique(valid, axis=0, return_inverse=True)
    scores = np.zeros((len(x), len(state['classes'])))
    for i, mask in enumerate(masks):
        if not mask.any():  # Equal priors and no measurements: an explicit tie.
            continue
        rows = np.flatnonzero(inverse == i)
        means = state['centroids'][:, mask]
        covariance = state['covariance'][np.ix_(mask, mask)]
        coefficients = solve(covariance, means.T, assume_a='pos', check_finite=False)
        scores[rows] = z[rows][:, mask] @ coefficients - .5 * np.sum(means * coefficients.T, axis=1)
    return scores


def macro_weights(meta):
    counts = meta.groupby(['sample_id', 'date']).size()
    dates = meta.groupby('sample_id').date.nunique()
    return np.array([1 / (counts.loc[(s, d)] * dates[s] * len(dates))
                     for s, d in zip(meta.sample_id, meta.date)])


def select_candidates(grid, accuracy):
    """Predefined selectors; a held-out score is never an argument."""
    selection = {}
    for selector in SELECTORS:
        eligible = [i for i, spec in enumerate(grid) if
                    (selector != 'nested_binned' or spec['feature'].startswith('bins')) and
                    (selector != 'nested_lowrank' or spec['feature'].startswith('basis')) and
                    (selector != 'nested_meanfill' or spec['method'] != 'observed') and
                    (selector != 'nested_observed' or spec['method'] == 'observed')]
        best = max(accuracy[i] for i in eligible)
        tied = [i for i in eligible if abs(accuracy[i] - best) <= 1e-12]
        selection[selector] = min(tied, key=lambda i: (grid[i]['n_features'], grid[i]['order']))
    return selection


def tune_training(raw, meta, train, seed=SEED):
    """Threefold grouped inner CV. Fits only on subsets of `train`."""
    train = np.asarray(train, int)
    grid = candidate_grid()
    position = {record: i for i, record in enumerate(train)}
    correct = np.full((len(train), len(grid)), np.nan)
    audits, warning_rows = [], []
    for fold, fit, validation in inner_splits(meta, train, seed):
        audits.append(dict(inner_fold=fold, **si.split_audit(meta, fit, validation)))
        bases, _ = fit_time_bases(raw, meta, fit)
        tf, vf = feature_bundle(raw[fit], bases), feature_bundle(raw[validation], bases)
        rows = [position[r] for r in validation]
        for j, spec in enumerate(grid):
            state = fit_model(tf[spec['feature']], meta.iloc[fit].sample_id, spec)
            scores = score_model(state, vf[spec['feature']])
            winners = np.isclose(scores, scores.max(axis=1)[:, None], rtol=0, atol=1e-10)
            indices = np.searchsorted(state['classes'], meta.iloc[validation].sample_id)
            correct[rows, j] = winners[np.arange(len(rows)), indices] / winners.sum(axis=1)
            warning_rows.extend(dict(inner_fold=fold, candidate=spec['candidate'], warning=w)
                                for w in state['warnings'])
    assert np.isfinite(correct).all()
    accuracy = macro_weights(meta.iloc[train]) @ correct
    return select_candidates(grid, accuracy), accuracy, correct, audits, warning_rows


def fit_selected(raw, meta, train, selected):
    """Refit selected specifications on the whole outer training fold."""
    grid = candidate_grid()
    bases, eigenvalues = fit_time_bases(raw, meta, train)
    tf = feature_bundle(raw[train], bases)
    states = {i: fit_model(tf[grid[i]['feature']], meta.iloc[train].sample_id, grid[i])
              for i in sorted(set(selected.values()))}
    return bases, eigenvalues, states
