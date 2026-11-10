"""Identify known culture sources in held-out whole animals.

Functions are notebook-callable. Importing this module performs no analysis.
Input curves are saved animal means, in ΔF/F₀, with shape observation × neuron
× 40 one-second samples. Missing whole-neuron traces are NaN, never zero.
"""
from itertools import combinations
from pathlib import Path
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from .preparation import fit_representation, NEURONS


SEED = 20261106
NEURON_ORDER = list(NEURONS)
MAIN_MODELS = {
    'amplitude_centroid': ('amplitude', 'centroid'),
    'amplitude_lda': ('amplitude', 'lda'),
    'amplitude_logistic': ('amplitude', 'logistic'),
    'amplitude_svm': ('amplitude', 'svm'),
    'amplitude_forest': ('amplitude', 'forest'),
    'unit_centroid': ('unit', 'centroid'),
    'unit_lda': ('unit', 'lda'),
    'timebins_lda': ('timebins', 'lda'),
    'timebins_logistic': ('timebins', 'logistic'),
    'magnitude_centroid': ('magnitude', 'centroid'),
    'mask_logistic': ('mask', 'logistic'),
    'mask_forest': ('mask', 'forest'),
    'amplitude_mask_logistic': ('amplitude_mask', 'logistic'),
    'common2_lda': ('common2', 'lda'),
}
CURVE_MODELS = {k: MAIN_MODELS[k] for k in (
    'amplitude_centroid', 'amplitude_lda', 'amplitude_logistic',
    'amplitude_svm', 'amplitude_forest', 'unit_lda', 'timebins_lda',
    'magnitude_centroid', 'mask_logistic')}
TRANSFER_MODELS = {k: MAIN_MODELS[k] for k in (
    'amplitude_centroid', 'amplitude_lda', 'amplitude_logistic',
    'amplitude_svm', 'amplitude_forest', 'mask_logistic')}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def finite_mean(values, axis=0):
    """Mean of observed entries; no warnings and no zero for absent entries."""
    finite = np.isfinite(values)
    n = finite.sum(axis=axis)
    total = np.where(finite, values, 0.).sum(axis=axis)
    return np.divide(total, n, out=np.full_like(total, np.nan, dtype=float), where=n > 0)


def load_inputs(root):
    root = Path(root)
    curve_path = root / 'reports/population/exploration_20260929/tables/animal_curves.parquet'
    metric_path = root / 'reports/population/exploration_20260929/tables/animal_metrics.csv'
    genus_path = root / 'analysis/explorations/pls_cross_validation_20261027/source_assignments.csv'
    keys = ['sample_id', 'date', 'worm_key', 'neuron_class']
    frame = pd.read_parquet(curve_path).reset_index()
    metrics = pd.read_csv(metric_path, dtype={k: str for k in keys})
    for key in keys:
        frame[key] = frame[key].astype(str)
    assert not frame.duplicated(keys).any()
    assert set(map(tuple, frame[keys].to_numpy())) == set(map(tuple, metrics[keys].to_numpy()))
    assert set(frame.neuron_class) == set(NEURON_ORDER)
    meta = (frame[keys[:3]].drop_duplicates().sort_values(['date', 'worm_key', 'sample_id'])
            .reset_index(drop=True))
    meta['record_id'] = np.arange(len(meta))
    meta['animal_id'] = meta.date + '|' + meta.worm_key
    genus = pd.read_csv(genus_path).set_index('strain').genus
    meta['genus'] = meta.sample_id.map(genus)
    assert meta.genus.notna().all()
    index = {tuple(row): i for i, row in enumerate(meta[keys[:3]].to_numpy())}
    cells = {c: j for j, c in enumerate(NEURON_ORDER)}
    raw = np.full((len(meta), len(cells), 40), np.nan)
    ii = np.array([index[tuple(row)] for row in frame[keys[:3]].to_numpy()])
    jj = frame.neuron_class.map(cells).to_numpy()
    values = frame[[str(t) for t in range(40)]].to_numpy(float)
    assert np.isfinite(values).all()
    raw[ii, jj] = values
    meta['n_neurons'] = np.isfinite(raw).all(axis=2).sum(axis=1)
    trial_counts = metrics.groupby(keys[:3]).n_trials.median()
    meta['median_trials_per_neuron'] = [trial_counts.loc[tuple(row)] for row in meta[keys[:3]].to_numpy()]
    # All animals at a date measured exactly that date's panel. This enables
    # fixed-budget comparisons without label-dependent train/test reassignment.
    for _, day in meta.groupby('date'):
        panels = day.groupby('animal_id').sample_id.agg(lambda x: tuple(sorted(x)))
        assert panels.nunique() == 1
    paths = dict(animal_curves=curve_path, animal_metrics=metric_path, genera=genus_path)
    return raw, meta, {k: {'path': str(p), 'sha256': sha256(p)} for k, p in paths.items()}


def split_audit(meta, train, test, *, require_dates=False):
    train, test = np.asarray(train, int), np.asarray(test, int)
    tm, vm = meta.iloc[train], meta.iloc[test]
    shared_animals = set(tm.animal_id) & set(vm.animal_id)
    shared_dates = set(tm.date) & set(vm.date)
    assert not shared_animals, 'An animal crosses training and test'
    assert not (require_dates and shared_dates), 'A date crosses training and test'
    assert set(vm.sample_id) <= set(tm.sample_id), 'Test identity absent from training'
    assert not set(train) & set(test)
    return dict(n_train_records=len(train), n_test_records=len(test),
                n_train_animals=tm.animal_id.nunique(), n_test_animals=vm.animal_id.nunique(),
                n_train_classes=tm.sample_id.nunique(), n_test_classes=vm.sample_id.nunique(),
                n_shared_animals=len(shared_animals), n_shared_dates=len(shared_dates),
                train_records=json.dumps(train.tolist()), test_records=json.dumps(test.tolist()),
                train_animals=json.dumps(sorted(tm.animal_id.unique())),
                test_animals=json.dumps(sorted(vm.animal_id.unique())))


def fit_templates(raw, meta, train):
    """Only `train` records enter temporal learning, including SNR selection."""
    train = np.asarray(train, int)
    tm = meta.iloc[train]
    animals = sorted(tm.animal_id.unique())
    conditions = sorted(set(zip(tm.sample_id, tm.date)))
    ai, ci = ({a: i for i, a in enumerate(animals)},
              {c: i for i, c in enumerate(conditions)})
    slab = np.full((len(animals), len(conditions), raw.shape[1], 40), np.nan)
    for row, values in zip(tm.itertuples(), raw[train]):
        slab[ai[row.animal_id], ci[(row.sample_id, row.date)]] = values
    result = fit_representation(slab, None, [s for s, _ in conditions],
                                threshold=.5, min_animals=2, bin_seconds=1)
    return result['templates'], dict(
        identified=result['template_identified'].tolist(),
        n_retained_conditions=result['template_n_conditions'].tolist(),
        n_training_animals=len(animals), n_training_conditions=len(conditions))


def make_features(raw, templates):
    """No source labels, dates, or test-cohort statistics are accepted."""
    observed = np.isfinite(raw).all(axis=2)
    denom = np.nansum(templates ** 2, axis=1)
    amp = np.einsum('nct,ct->nc', raw, templates)
    amp = np.divide(amp, denom, out=np.full_like(amp, np.nan), where=denom > 0)
    norm = np.sqrt(np.nansum(amp ** 2, axis=1))
    unit = np.divide(amp, norm[:, None], out=np.zeros_like(amp), where=norm[:, None] > 1e-12)
    unit[~np.isfinite(amp)] = np.nan
    magnitude = np.sqrt(finite_mean(amp ** 2, axis=1))[:, None]
    bins = raw.reshape(len(raw), raw.shape[1], 8, 5).mean(axis=-1).reshape(len(raw), -1)
    common = [NEURON_ORDER.index(c) for c in ('ASH', 'ASJ')]
    return dict(amplitude=amp, unit=unit, magnitude=magnitude, timebins=bins,
                mask=observed.astype(float), amplitude_mask=np.c_[amp, observed],
                common2=amp[:, common])


def training_transform(x, labels):
    """Equal total weight per training class; moments on observed coordinates."""
    classes, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    w = 1. / counts[inverse]
    valid = np.isfinite(x)
    mass = (valid * w[:, None]).sum(axis=0)
    mean = np.divide((np.where(valid, x, 0.) * w[:, None]).sum(axis=0), mass,
                     out=np.zeros(x.shape[1]), where=mass > 0)
    variance = np.divide((np.where(valid, x - mean, 0.) ** 2 * w[:, None]).sum(axis=0), mass,
                         out=np.zeros(x.shape[1]), where=mass > 0)
    scale = np.sqrt(np.maximum(variance, 0.))
    scale[scale < 1e-8] = 1.
    z = (x - mean) / scale
    return z, mean, scale


def fit_classifier(x, labels, method, seed=SEED):
    labels = np.asarray(labels, str)
    z, mean, scale = training_transform(np.asarray(x, float), labels)
    classes = np.unique(labels)
    state = dict(method=method, mean=mean, scale=scale, classes=classes)
    if method == 'centroid':
        means = np.stack([finite_mean(z[labels == c]) for c in classes])
        state['centroids'] = np.nan_to_num(means, nan=0.)
        return state
    models = {
        'lda': lambda: LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto',
                                                   priors=np.repeat(1 / len(classes), len(classes))),
        'logistic': lambda: LogisticRegression(C=1., solver='lbfgs', max_iter=2500,
                                                tol=1e-6, class_weight='balanced'),
        'svm': lambda: SVC(C=1., gamma='scale', kernel='rbf', class_weight='balanced',
                           decision_function_shape='ovr'),
        'forest': lambda: RandomForestClassifier(n_estimators=300, max_features='sqrt',
                         class_weight='balanced_subsample', n_jobs=1, random_state=seed),
    }
    estimator = models[method]()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        estimator.fit(np.nan_to_num(z, nan=0.), labels)
    state['warnings'] = sorted(set(str(w.message) for w in caught))
    state['estimator'] = estimator
    assert np.array_equal(estimator.classes_, classes)
    return state


def classifier_scores(state, x):
    z = (np.asarray(x, float) - state['mean']) / state['scale']
    valid = np.isfinite(z)
    zz = np.nan_to_num(z, nan=0.)
    if state['method'] == 'centroid':
        c = state['centroids']
        # The same observed coordinate set and denominator apply to ALL classes.
        square = (zz ** 2).sum(axis=1)[:, None] - 2 * zz @ c.T + valid @ (c ** 2).T
        return -square / np.maximum(valid.sum(axis=1)[:, None], 1)
    est = state['estimator']
    if state['method'] == 'forest':
        return est.predict_proba(zz)
    score = est.decision_function(zz)
    return np.c_[-score, score] if score.ndim == 1 else score


def rank_scores(scores, classes, labels):
    """Fractional scores under uniform tie breaking, with explicit tied winners."""
    scores = np.asarray(scores, float)
    classes, labels = np.asarray(classes, str), np.asarray(labels, str)
    assert scores.shape == (len(labels), len(classes))
    assert not np.isnan(scores).any()
    pos = {c: i for i, c in enumerate(classes)}
    target = scores[np.arange(len(labels)), [pos[c] for c in labels]]
    assert np.isfinite(target).all()
    equal = np.isclose(scores, target[:, None], rtol=0, atol=1e-10)
    better = ((scores > target[:, None]) & ~equal).sum(axis=1)
    tied = equal.sum(axis=1)
    winners = np.isclose(scores, scores.max(axis=1)[:, None], rtol=0, atol=1e-10)
    top1 = np.where(better == 0, 1. / tied, 0.)
    top5 = np.clip(5 - better, 0, tied) / tied
    rr = np.array([np.mean(1. / np.arange(b + 1, b + t + 1)) for b, t in zip(better, tied)])
    return pd.DataFrame(dict(correct=top1, top5=top5, reciprocal_rank=rr,
        true_rank=better + (tied + 1) / 2, n_top_ties=winners.sum(axis=1),
        predicted=['|'.join(classes[row]) for row in winners]))


def evaluate_scores(scores, classes, labels, test_meta, train_meta, *, within_date=True):
    out = pd.concat([test_meta.reset_index(drop=True), rank_scores(scores, classes, labels)], axis=1)
    out['n_candidates'] = len(classes)
    if within_date:
        permitted = train_meta.groupby('date').sample_id.agg(set).to_dict()
        restricted = scores.copy()
        n = []
        for i, date in enumerate(test_meta.date):
            keep = np.array([c in permitted[date] for c in classes])
            assert labels[i] in permitted[date]
            restricted[i, ~keep] = -np.inf
            n.append(int(keep.sum()))
        rank = rank_scores(restricted, classes, labels)
        for c in ('correct', 'top5', 'reciprocal_rank', 'predicted'):
            out['within_date_' + c] = rank[c].to_numpy()
        out['within_date_candidates'] = n
        out['date_only_chance'] = 1 / np.asarray(n)
    return out


def date_only_scores(train_meta, test_meta, classes):
    permitted = train_meta.groupby('date').sample_id.agg(set).to_dict()
    return np.array([[0. if c in permitted[d] else -1. for c in classes] for d in test_meta.date])


def animal_splits(meta):
    for animal in sorted(meta.animal_id.unique()):
        test = np.flatnonzero(meta.animal_id.eq(animal))
        train = np.flatnonzero(~meta.animal_id.eq(animal))
        yield animal, train, test


def budget_splits(meta, repeats=60, seed=SEED):
    rng = np.random.default_rng(seed)
    animals_by_date = meta.groupby('date').animal_id.agg(lambda x: sorted(set(x)))
    for repeat in range(repeats):
        training = set()
        for animals in animals_by_date:
            assert len(animals) >= 4
            training.update(rng.choice(animals, size=2, replace=False))
        train = np.flatnonzero(meta.animal_id.isin(training))
        test = np.flatnonzero(~meta.animal_id.isin(training))
        yield repeat, train, test


def aggregate_test_animals(raw, meta, test, max_m=5):
    """All distinct-animal combinations; never average different dates/sources."""
    groups, values = [], []
    tm = meta.iloc[test]
    for (source, date), condition in tm.groupby(['sample_id', 'date'], sort=True):
        ids = condition.index.to_numpy()
        assert condition.animal_id.is_unique
        for m in range(1, min(max_m, len(ids)) + 1):
            for take in combinations(ids, m):
                take = np.array(take, int)
                mean = finite_mean(raw[take])
                values.append(mean)
                groups.append(dict(sample_id=source, date=date, genus=condition.genus.iloc[0],
                    m=m, max_test_animals=len(ids), record_ids=','.join(map(str, take)),
                    animal_ids=';'.join(meta.iloc[take].animal_id),
                    n_neurons=int(np.isfinite(mean).all(axis=1).sum())))
    return np.stack(values), pd.DataFrame(groups)


def summarize_predictions(predictions, keys=('scheme', 'model')):
    """Dates equal within source, sources equal; repeats remain separate."""
    keys = list(keys)
    columns = [c for c in ('correct', 'top5', 'reciprocal_rank', 'within_date_correct',
                           'within_date_top5', 'within_date_reciprocal_rank',
                           'date_only_chance') if c in predictions]
    condition = predictions.groupby(keys + ['sample_id', 'date'])[columns].mean()
    source = condition.groupby(keys + ['sample_id']).mean()
    result = source.groupby(keys).mean().reset_index()
    coverage = predictions.groupby(keys).agg(n_strains=('sample_id', 'nunique'),
        n_dates=('date', 'nunique'), n_predictions=('sample_id', 'size'),
        n_candidates=('n_candidates', 'first')).reset_index()
    micro = predictions.groupby(keys).correct.mean().rename('micro_accuracy').reset_index()
    return result.merge(coverage, on=keys).merge(micro, on=keys)


def confusion_matrix(predictions, classes):
    """Row normalized, dates equal within source; ties contribute fractionally."""
    classes = list(classes)
    index = {c: i for i, c in enumerate(classes)}
    counts = predictions.groupby(['sample_id', 'date']).size()
    n_dates = predictions.groupby('sample_id').date.nunique()
    matrix = np.zeros((len(classes), len(classes)))
    for row in predictions.itertuples():
        winners = row.predicted.split('|')
        weight = 1 / (counts.loc[(row.sample_id, row.date)] * n_dates[row.sample_id] * len(winners))
        for prediction in winners:
            matrix[index[row.sample_id], index[prediction]] += weight
    return pd.DataFrame(matrix, index=pd.Index(classes, name='true_strain'), columns=classes)
