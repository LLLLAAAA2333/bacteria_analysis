"""Compare temporal resolutions on the same untouched animal-mean targets.

All arrays use the reviewed 0–39 s samples (animal × condition × cell × 40).
Only template-fit resolution differs; SNR is always computed before binning.
No fitting or file writes occur on import. Error summaries are descriptive:
animals recur across conditions and leave-one-animal-out training sets overlap.
"""
import numpy as np
import pandas as pd

from .preparation import fit_representation

ERROR_COLUMNS = ['mse_1s', 'mse_5s', 'mse_zero', 'mse_1s_minus_5s']


def fit_binning_pair(raw, strain_ids, threshold=.5, min_animals=2):
    """Uncentred weighted rank-1 fits at 1 s and 5 s using identical raw gates.

    Coefficients project training condition means on their own fitted template.
    Below-gate predictions are zero; missing/limited support remains NaN.
    Prestimulus SD is not needed: it never participates in this SNR gate.
    """
    fits = {seconds: fit_representation(raw, None, strain_ids, threshold=threshold,
                                        min_animals=min_animals, bin_seconds=seconds)
            for seconds in (1, 5)}
    for key in ['counts', 'eligible', 'snr', 'template_n_conditions']:
        np.testing.assert_allclose(fits[1][key], fits[5][key], equal_nan=True,
                                   rtol=0, atol=0, err_msg=f'Different raw gates: {key}')
    return fits


def template_comparison_tables(fits, cells):
    """RMS-normalized curves and sign-aligned shape metrics on the 40-point grid.

    Align the 1-s template to the repeated 5-s template by their dot product.
    This sign is for display only; neither fit nor its predictions is changed.
    Cosine and RMS difference compare shapes, not goodness of fit to the data.
    """
    h1, h5 = fits[1]['templates'], fits[5]['templates']
    if h1.shape != (len(cells), 40) or h5.shape != (len(cells), 8):
        raise ValueError('Require cell × 40 and cell × 8 templates')
    curves, metrics = [], []
    for c, cell in enumerate(cells):
        expanded = np.repeat(h5[c], 5)
        defined = np.isfinite(h1[c]).all() and np.isfinite(expanded).all()
        sign = -1 if defined and np.dot(h1[c], expanded) < 0 else 1
        aligned = sign * h1[c]
        curves.extend(dict(cell=cell, time_s=t, bin_index=t // 5,
                           template_1s=aligned[t], template_5s=expanded[t],
                           display_sign_1s=sign) for t in range(40))
        metrics.append(dict(
            cell=cell, identified_1s=bool(fits[1]['template_identified'][c]),
            identified_5s=bool(fits[5]['template_identified'][c]),
            n_retained_conditions=int(fits[1]['template_n_conditions'][c]),
            display_sign_1s=sign,
            shape_cosine=float(np.dot(aligned, expanded) /
                               (np.linalg.norm(aligned) * np.linalg.norm(expanded)))
            if defined else np.nan,
            shape_rms_difference=float(np.sqrt(np.mean((aligned - expanded) ** 2)))
            if defined else np.nan,
        ))
    return pd.DataFrame(curves), pd.DataFrame(metrics)


def heldout_binning_fold(raw, strain_ids, held_index, threshold=.5, min_animals=2):
    """Remove one whole animal from every condition/cell before both fits.

    The coefficient is estimated from remaining animals, never the test curve.
    Expand each 5-s predicted bin into five identical values (no interpolation).
    Score only complete 40-point targets with both finite predictions and at
    least ``min_animals`` remaining in that condition/cell. Gate failures with
    adequate coverage are included, with both predictions zero.
    """
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 4 or not 0 <= held_index < len(raw):
        raise ValueError('Require animal × condition × cell × 40 and a valid held index')
    train = np.arange(len(raw)) != held_index
    fits = fit_binning_pair(raw[train], strain_ids, threshold, min_animals)
    actual = raw[held_index]
    predictions = {1: fits[1]['reconstruction'],
                   5: np.repeat(fits[5]['reconstruction'], 5, axis=-1)}
    observed = np.isfinite(actual).all(axis=-1)
    enough = fits[1]['counts'] >= min_animals
    finite = {seconds: np.isfinite(prediction).all(axis=-1)
              for seconds, prediction in predictions.items()}
    scored = observed & enough & finite[1] & finite[5]
    reason = np.full(observed.shape, 'missing_target', dtype='U32')
    reason[observed & ~enough] = 'limited_training_animals'
    reason[observed & enough & ~finite[1]] = 'prediction_1s_unavailable'
    reason[observed & enough & finite[1] & ~finite[5]] = 'prediction_5s_unavailable'
    reason[scored] = 'scored'
    return dict(fits=fits, actual=actual, predictions=predictions,
                score_mask=scored, score_reason=reason)


def run_binning_loao(raw, animals, conditions, cells, threshold=.5, min_animals=2,
                     progress=None):
    """One paired error row per observed animal × condition × neuron.

    MSE averages the same 40 untouched 1-s samples, in (ΔF/F₀)². Unscored
    observations retain their coverage/status and an explicit exclusion reason.
    ``animals`` must identify acquisition-block + animal, matching the raw axis.
    """
    raw = np.asarray(raw, dtype=float)
    conditions = np.asarray(conditions, dtype=str)
    if (raw.shape != (len(animals), len(conditions), len(cells), 40)
            or conditions.shape != (len(conditions), 2)
            or len(set(animals)) != len(animals)
            or len(set(cells)) != len(cells)
            or len(set(map(tuple, conditions))) != len(conditions)):
        raise ValueError('Require unique labels matching animal × condition × cell × 40')
    rows = []
    for i, animal in enumerate(animals):
        fold = heldout_binning_fold(raw, conditions[:, 0], i, threshold, min_animals)
        fits, actual = fold['fits'], fold['actual']
        for k, c in np.argwhere(np.isfinite(actual).all(axis=-1)):
            scored = bool(fold['score_mask'][k, c])
            errors = {f'mse_{seconds}s': float(np.mean(
                (actual[k, c] - fold['predictions'][seconds][k, c]) ** 2))
                if scored else np.nan for seconds in (1, 5)}
            rows.append(dict(
                animal_id=animal, sample_id=conditions[k, 0], block=conditions[k, 1],
                cell=cells[c], n_train=int(fits[1]['counts'][k, c]),
                train_snr=fits[1]['snr'][k, c],
                train_status_1s=str(fits[1]['status'][k, c]),
                train_status_5s=str(fits[5]['status'][k, c]),
                coefficient_1s=fits[1]['coefficients'][k, c],
                coefficient_5s=fits[5]['coefficients'][k, c],
                scored=scored, score_reason=str(fold['score_reason'][k, c]),
                mse_zero=float(np.mean(actual[k, c] ** 2)) if scored else np.nan,
                **errors, mse_1s_minus_5s=errors['mse_1s'] - errors['mse_5s'],
            ))
        if progress is not None and (i == 0 or (i + 1) % 10 == 0 or i + 1 == len(animals)):
            progress(f'Binning comparison: held out {i + 1}/{len(animals)} animals')
    if not rows:
        raise ValueError('No complete observed targets for the binning comparison')
    return pd.DataFrame(rows)


def summarize_binning_errors(errors):
    """Equal animals → blocks → strains, with neuron-specific coverage.

    Both methods use exactly the same scored rows at every aggregation stage.
    No uncertainty interval treats the overlapping folds as independent.
    """
    scored = errors.loc[errors.scored]
    conditions = scored.groupby(['sample_id', 'block', 'cell'])[ERROR_COLUMNS].mean().reset_index()
    strains = conditions.groupby(['sample_id', 'cell'])[ERROR_COLUMNS].mean().reset_index()
    cells = strains.groupby('cell')[ERROR_COLUMNS].mean()
    support = errors.groupby('cell').agg(n_observed=('scored', 'size'), n_scored=('scored', 'sum'))
    support['n_unscored'] = support.n_observed - support.n_scored
    support['n_conditions'] = conditions.groupby('cell').size().reindex(support.index, fill_value=0)
    support['n_strains'] = strains.groupby('cell').size().reindex(support.index, fill_value=0)
    support['n_animals'] = scored.groupby('cell').animal_id.nunique().reindex(support.index, fill_value=0)
    cells = support.join(cells)
    return dict(conditions=conditions, strains=strains, cells=cells)
