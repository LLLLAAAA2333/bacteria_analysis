"""Random-subset stability of a fixed chemical interpretation.

Uniform strain sampling without replacement within each draw. Score values,
target identities and broad-abundance controls are frozen before sampling.
Quantiles summarize variation over subsets of this finite cohort, not CIs.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def rank_associations(score, targets, controls):
    """Return raw and partial Spearman arrays for n strains by k targets.

    controls[:, j] is the saved B with target j's measurement family excluded.
    Ranks are recomputed within the subset; concentrations/B centers are not.
    """
    s = np.asarray(score, float)
    y, b = np.asarray(targets, float), np.asarray(controls, float)
    if s.ndim != 1 or y.ndim != 2 or b.shape != y.shape or len(s) != len(y):
        raise ValueError('Require score [n], targets [n,k] and controls [n,k]')
    if len(s) < 4 or not all(np.isfinite(v).all() for v in [s,y,b]):
        raise ValueError('Require at least four complete, finite strains')
    k = y.shape[1]
    ranks = rankdata(np.column_stack([s, y, b]), axis=0, method='average')
    ranks -= ranks.mean(axis=0)
    lengths = np.linalg.norm(ranks, axis=0)
    scaled = np.divide(ranks, lengths, out=np.full_like(ranks, np.nan), where=lengths>1e-12)
    sx, yy, bb = scaled[:,0], scaled[:,1:k+1], scaled[:,k+1:]
    raw = sx @ yy
    sb = sx @ bb
    yb = np.sum(yy*bb, axis=0)
    denominator = np.sqrt(np.maximum(0, (1-sb*sb)*(1-yb*yb)))
    adjusted = np.divide(raw-sb*yb, denominator, out=np.full(k, np.nan), where=denominator>1e-12)
    return raw, adjusted


def random_subset_check(score, targets, controls, expected_signs,
                        sizes=(27,53,80), n_draws=5000, seed=20261016):
    """Return baseline, per-draw results/IDs, marginal and joint summaries.

    expected_signs is fixed from the interpretation being checked, not relearned
    in each draw. Undefined correlations count as not preserving a direction;
    they remain NaN in the results and are excluded only from quantiles.
    """
    if not score.index.is_unique or not targets.columns.is_unique:
        raise ValueError('Unique strain and feature IDs required')
    if not (score.index.equals(targets.index) and score.index.equals(controls.index)
            and targets.columns.equals(controls.columns)):
        raise ValueError('Score, target and control identities must be aligned')
    sizes = tuple(sizes)
    if len(set(sizes)) != len(sizes) or any(int(n)!=n or n<4 or n>len(score) for n in sizes):
        raise ValueError('Unique integer sample sizes between 4 and cohort size required')
    if not isinstance(n_draws, int) or n_draws < 1:
        raise ValueError('Positive integer n_draws required')
    expected = pd.Series(expected_signs).reindex(targets.columns)
    if not expected.isin([-1,1]).all():
        raise ValueError('Require a fixed +1 or -1 direction for every target')
    s,y,b = score.to_numpy(float),targets.to_numpy(float),controls.to_numpy(float)
    baseline_arrays = rank_associations(s,y,b)
    baseline = pd.DataFrame({'feature':targets.columns,'expected_sign':expected.to_numpy(),
                             'raw_rho':baseline_arrays[0],'adjusted_rho':baseline_arrays[1]})
    rng = np.random.default_rng(seed)
    result_frames, sample_rows, summaries, joint_rows = [],[],[],[]
    for n in sizes:
        raw,adjusted = np.empty((n_draws,y.shape[1])),np.empty((n_draws,y.shape[1]))
        for draw in range(n_draws):
            ix = np.sort(rng.choice(len(s), size=n, replace=False))
            raw[draw],adjusted[draw] = rank_associations(s[ix],y[ix],b[ix])
            sample_rows.append(dict(sample_size=n,draw=draw,
                                    strain_ids_json=json.dumps(score.index[ix].tolist())))
        frame = pd.DataFrame({'sample_size':n,'draw':np.arange(n_draws)})
        for kind,values in [('raw',raw),('adjusted',adjusted)]:
            matches = values*expected.to_numpy() > 0
            joint_rows.append(dict(sample_size=n,method=kind,n_draws=n_draws,
                all_six_directions_preserved=int(matches.all(axis=1).sum()),
                all_six_fraction=float(matches.all(axis=1).mean()),
                all_positive_features_fraction=float(matches[:,expected.to_numpy()>0].all(axis=1).mean()),
                all_negative_features_fraction=float(matches[:,expected.to_numpy()<0].all(axis=1).mean())))
            for j,name in enumerate(targets.columns):
                v = values[:,j]
                q = np.nanquantile(v,[.025,.5,.975])
                summaries.append(dict(sample_size=n,method=kind,feature=name,n_draws=n_draws,
                    expected_sign=int(expected.iloc[j]),n_finite=int(np.isfinite(v).sum()),
                    direction_preserved_count=int(matches[:,j].sum()),
                    direction_preserved_fraction=float(matches[:,j].mean()),
                    rho_q025=q[0],rho_median=q[1],rho_q975=q[2]))
                frame[f'{kind}__{name}'] = v
        result_frames.append(frame)
    return dict(baseline=baseline,draw_correlations=pd.concat(result_frames,ignore_index=True),
                draw_samples=pd.DataFrame(sample_rows),summary=pd.DataFrame(summaries),
                joint_stability=pd.DataFrame(joint_rows))
