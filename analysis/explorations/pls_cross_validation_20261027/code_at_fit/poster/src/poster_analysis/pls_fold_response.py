"""Refit unbinned neural time templates inside a PLS training fold.

Inputs are already saved strain/date means [condition, neuron, 40 samples],
counts and SNR from ``representation_arrays.npz``. The per-condition SNR gate
is fixed; no raw fluorescence, file access, or calculation runs on import.
The weighting, RMS/sign convention and equal-date aggregation match
``preparation.fit_representation(..., bin_seconds=1)``.
"""
import numpy as np
import pandas as pd

from .preparation import aggregate_strains


def fold_amplitudes(arrays, train_strains, strain_order, *, threshold=.5,
                    min_animals=2):
    """Learn training-only templates and project all requested strains.

    ``train_strains`` must be a nonempty subset of ``strain_order``. All dates
    of a strain enter the same partition. The saved gate (counts >= 2 and
    SNR >= .5 by default) is local to each condition; it is applied identically
    in both partitions. Each retained training strain has equal total weight,
    shared equally among its retained dates, separately for each neuron.

    Returned amplitude values are signed Delta F/F0 coefficients. Templates
    have RMS=1 and their largest-absolute sample positive. Eligible gate
    failures are zero; missing/limited observations remain NaN until finite
    equal-date averaging. Undefined training templates or missing final
    strain/neuron amplitudes raise rather than drop features or impute data.
    """
    means = np.asarray(arrays['means'], dtype=float)
    counts = np.asarray(arrays['counts'])
    snr = np.asarray(arrays['snr'], dtype=float)
    conditions = np.asarray(arrays['conditions'], dtype=str)
    cells = np.asarray(arrays['cells'], dtype=str)
    train, order = list(train_strains), list(strain_order)
    if (means.ndim != 3 or means.shape[-1] != 40
            or counts.shape != means.shape[:2] or snr.shape != counts.shape
            or conditions.shape != (len(means), 2)
            or cells.shape != (means.shape[1],) or len(set(cells)) != len(cells)):
        raise ValueError('Expected aligned condition x neuron x 40 saved arrays')
    if (not order or len(set(order)) != len(order) or not train
            or len(set(train)) != len(train) or not set(train).issubset(order)):
        raise ValueError('Unique requested strains and nonempty training subset required')
    if (len(set(map(tuple, conditions))) != len(conditions)
            or not set(order).issubset(conditions[:, 0])):
        raise ValueError('Unique strain/date conditions must cover every requested strain')
    if (min_animals < 2 or int(min_animals) != min_animals
            or not np.isfinite(threshold) or threshold < 0):
        raise ValueError('Require min_animals >= 2 and nonnegative finite threshold')
    if (np.isinf(means).any() or np.any(counts < 0)
            or not np.isfinite(counts).all() or np.any(counts != counts.astype(int))):
        raise ValueError('Invalid saved means or animal counts')

    included = np.isin(conditions[:, 0], order)
    means, counts, snr, conditions = (v[included] for v in
                                    [means, counts, snr, conditions])
    strain_ids = conditions[:, 0]
    is_train = np.isin(strain_ids, train)
    eligible = counts >= min_animals
    passed = eligible & (snr >= threshold)
    if not np.isfinite(means[passed]).all():
        raise ValueError('Every retained condition requires 40 finite samples')
    coefficients = np.full(counts.shape, np.nan)
    coefficients[eligible & ~passed] = 0.
    templates = np.empty((len(cells), means.shape[-1]))
    records = []
    for c, cell in enumerate(cells):
        selected_rows = np.flatnonzero(is_train & passed[:, c])
        if not len(selected_rows):
            raise ValueError(f'No retained training conditions for neuron {cell}')
        selected = means[selected_rows, c]
        unique, inverse, date_counts = np.unique(
            strain_ids[selected_rows], return_inverse=True, return_counts=True)
        weights = 1. / (len(unique) * date_counts[inverse])
        _, singular_values, vt = np.linalg.svd(np.sqrt(weights[:, None]) * selected,
                                               full_matrices=False)
        if singular_values[0] <= 0:
            raise ValueError(f'Unidentified training template for neuron {cell}')
        template = vt[0] / np.sqrt(np.mean(vt[0] ** 2))
        peak = int(np.argmax(np.abs(template)))
        if template[peak] < 0:
            template = -template
        templates[c] = template
        retained = passed[:, c]
        coefficients[retained, c] = (means[retained, c] @ template
                                      / np.dot(template, template))
        records.append(dict(neuron=cell, n_train_conditions=len(selected_rows),
                            n_train_strains=len(unique),
                            leading_singular_value=float(singular_values[0]),
                            peak_sample_index=peak,
                            peak_value=float(template[peak]),
                            template_rms=float(np.sqrt(np.mean(template**2)))))
    aggregated, names = aggregate_strains(coefficients, conditions)
    amplitude = pd.DataFrame(aggregated, index=pd.Index(names, name='strain'),
                             columns=pd.Index(cells, name='neuron')).loc[order]
    if not np.isfinite(amplitude.to_numpy()).all():
        raise ValueError('Some requested strain/neuron amplitudes remain missing')
    condition_index = pd.MultiIndex.from_arrays(conditions.T, names=['strain', 'date'])
    return dict(amplitude=amplitude,
                templates=pd.DataFrame(templates, index=pd.Index(cells, name='neuron'),
                                       columns=pd.Index(range(means.shape[-1]), name='sample_index')),
                audit=pd.DataFrame(records),
                condition_coefficients=pd.DataFrame(coefficients, index=condition_index,
                                                    columns=pd.Index(cells, name='neuron')))
