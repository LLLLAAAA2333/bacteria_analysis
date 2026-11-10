"""One shared chemical/raw-amplitude axis, with no computation on import.

Fits use training data only. All annotation/family/neuron coordinates are kept;
the neural matrix is centered, never SD-scaled or normalized per strain.
Functions are directly callable from an existing notebook.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cross_decomposition import PLSSVD

from .independent_global_score import fit_global_score, transform_global_score
from .neural_decoding import overlap_audit, purge_shared_animals


def validation_blocks(genus, animals, dates, *, n_blocks=4,
                      min_test=15, min_test_genera=2, min_train=40):
    """Lock metadata-only genus blocks and their ordinary/purged source audit.

    Largest genera are assigned first to the least populated block, with ties
    resolved by genus count then block number. Reserve enough final genera to
    meet min_test_genera in every block. No chemistry or response is accepted.
    Infeasible training sets remain in the audit and must not be fitted.
    """
    if (not genus.index.is_unique or genus.isna().any()
            or len(genus) != len(animals) or len(genus) != len(dates)):
        raise ValueError('Aligned, unique strain metadata required')
    counts = genus.value_counts()
    if len(counts) < n_blocks * min_test_genera:
        raise ValueError('Too few intact genera for the requested test blocks')
    order = sorted(counts.index, key=lambda g: (-int(counts[g]), str(g)))
    blocks, sizes = [[] for _ in range(n_blocks)], [0] * n_blocks
    for j, g in enumerate(order):
        need = sum(max(0, min_test_genera-len(b)) for b in blocks)
        candidates = list(range(n_blocks))
        if len(order)-j == need:
            candidates = [k for k in candidates if len(blocks[k]) < min_test_genera]
        k = min(candidates, key=lambda k: (sizes[k], len(blocks[k]), k))
        blocks[k].append(g)
        sizes[k] += int(counts[g])
    assignment = pd.Series(index=genus.index, dtype='int64', name='block')
    rows, ids = [], genus.index.to_numpy()
    for k, labels in enumerate(blocks, start=1):
        test = np.flatnonzero(genus.isin(labels))
        original = np.flatnonzero(~genus.isin(labels))
        assignment.iloc[test] = k
        for scheme in ['ordinary', 'animal_purged']:
            train = (purge_shared_animals(original, test, animals)
                     if scheme == 'animal_purged' else original)
            reasons = []
            if len(test) < min_test:
                reasons.append('too_few_test_strains')
            if len(labels) < min_test_genera:
                reasons.append('too_few_test_genera')
            if len(train) < min_train:
                reasons.append('too_few_training_strains')
            audit = overlap_audit(train, test, animals, dates)
            if scheme == 'animal_purged' and audit['n_shared_animals']:
                raise AssertionError('Source purging left a shared animal')
            rows.append(dict(scheme=scheme, block=k, n_train=len(train),
                n_test=len(test), n_test_genera=len(labels),
                n_train_genera=genus.iloc[train].nunique(),
                n_purged=len(original)-len(train),
                status='infeasible' if reasons else 'eligible',
                reason=';'.join(reasons), test_genera_json=json.dumps(labels),
                train_ids_json=json.dumps(ids[train].tolist()),
                test_ids_json=json.dumps(ids[test].tolist()),
                purged_ids_json=json.dumps(ids[np.setdiff1d(original, train)].tolist()),
                **audit))
    assignments = pd.DataFrame({'genus': genus, 'block': assignment.astype(int)})
    assignments.index.name = 'strain'
    return assignments, pd.DataFrame(rows)


def _aligned(log2, amplitudes):
    if (not log2.index.equals(amplitudes.index) or not log2.index.is_unique
            or not amplitudes.columns.is_unique
            or not np.isfinite(amplitudes.to_numpy(float)).all()):
        raise ValueError('Aligned finite raw neural amplitudes required')


def fit_axes(log_train, amplitude_train, metadata):
    """Fit one pair: log chemistry[n,m], raw amplitude[n,q], fixed metadata.

    Annotation scales and both centers are training-only. No held-out input is
    accepted. Returns labelled, reconstructable state rather than a pickle.
    """
    _aligned(log_train, amplitude_train)
    chemical = fit_global_score(log_train, metadata)
    family = chemical['family_scores']
    a = amplitude_train.to_numpy(float)
    model = PLSSVD(n_components=1, scale=False).fit(family.to_numpy(), a)
    w, v = model.x_weights_[:, 0].copy(), model.y_weights_[:, 0].copy()
    if w[np.argmax(np.abs(w))] < 0:
        w, v = -w, -v
    fm, am = family.mean(axis=0), amplitude_train.mean(axis=0)
    x, y = (family.to_numpy()-fm.to_numpy()) @ w, (a-am.to_numpy()) @ v
    if np.dot(x, x) <= 0 or np.dot(y, y) <= 0:
        raise ValueError('A training projection has no variation')
    return dict(chemical_parameters=chemical['parameters'].copy(),
        family_mean=fm, neural_mean=am,
        family_weight=pd.Series(w, index=family.columns, name='weight'),
        neural_weight=pd.Series(v, index=amplitude_train.columns, name='weight'),
        gamma=float(np.dot(x, y)/np.dot(x, x)),
        training_covariance=float(np.dot(x, y)/(len(x)-1)))


def project_axes(log2, amplitudes, state):
    """Read x and observed y using frozen state; no refitting/renormalization."""
    _aligned(log2, amplitudes)
    neurons = state['neural_weight'].index
    if set(amplitudes.columns) != set(neurons):
        raise ValueError('Every fitted neural coordinate must be present')
    _, family, _ = transform_global_score(log2, state['chemical_parameters'])
    x = ((family-state['family_mean']) @ state['family_weight']).to_numpy()
    y = ((amplitudes.loc[:, neurons]-state['neural_mean'])
         @ state['neural_weight']).to_numpy()
    return pd.DataFrame(dict(x=x, y=y, predicted_y=state['gamma']*x), index=log2.index)


def correlation(x, y):
    """Pearson coefficient only, with explicit NaN for a constant projection."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 1 or y.shape != x.shape or not np.isfinite([x, y]).all():
        raise ValueError('Two aligned finite one-dimensional arrays required')
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float('nan')
    xc, yc = x-x.mean(), y-y.mean()
    return float(np.dot(xc, yc)/(np.linalg.norm(xc)*np.linalg.norm(yc)))


def projection_metrics(scores):
    """Within-one-fixed-axis-pair metrics; never pool cross-fold coordinates."""
    x, y, pred = (scores[c].to_numpy(float) for c in ['x', 'y', 'predicted_y'])
    sse, baseline = float(np.sum((y-pred)**2)), float(np.sum(y**2))
    return dict(n=len(x), pearson_r=correlation(x, y),
        spearman_rho=correlation(rankdata(x), rankdata(y)),
        rmse=float(np.sqrt(sse/len(x))),
        baseline_rmse=float(np.sqrt(baseline/len(x))),
        projection_gain=1.-sse/baseline if baseline > 0 else float('nan'),
        sse=sse, baseline_sse=baseline,
        n_unique_x=len(np.unique(x)), n_unique_y=len(np.unique(y)))


def annotation_direction(state):
    """Chemical direction in common original log2-annotation coordinates."""
    p = state['chemical_parameters']
    return (p.family.map(state['family_weight'])/(p.family_size*p.sd)).rename('theta')


def direction_similarity(state, reference):
    """Sign-invariant descriptive stability; never alters projected scores."""
    values = {}
    for name, a, b in [
        ('chemical_abs_cosine', annotation_direction(state), annotation_direction(reference)),
        ('neural_abs_cosine', state['neural_weight'], reference['neural_weight'])]:
        av, bv = a.to_numpy(), b.loc[a.index].to_numpy()
        values[name] = float(abs(np.dot(av, bv))/(np.linalg.norm(av)*np.linalg.norm(bv)))
    return values
