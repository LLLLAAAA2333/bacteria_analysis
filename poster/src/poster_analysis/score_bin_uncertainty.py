"""Conditional genus-cluster bootstrap for existing Figure 4A bin means.

Scores, bins, neural centering and the neural projection direction are fixed.
No regression, chemistry normalization, feature selection or projection is fit.
"""
import numpy as np
import pandas as pd


def genus_bootstrap_bin_means(data, membership, *, n_boot=20000,
                              confidence=.95, seed=20261017):
    """Resample whole genera, retaining all their strains and fixed score bins.

    data: unique strain, genus, chemical_score, observed_projection (ΔF/F₀).
    membership: the saved unique strain-to-score_bin mapping, no new binning.
    Each replicate draws G genera with replacement from all G observed genera.
    A repeated genus repeats all its strains; each bin's estimate remains a
    pooled strain mean, not an equal-genus mean. Replicates lacking any sample
    in a particular bin are NaN for that bin and are counted in the summary.

    Percentile intervals condition on the saved scores, bins and learned
    projection. They are pointwise mean intervals, not prediction intervals
    for individual strains or validation of the fitted projection direction.
    """
    if not isinstance(n_boot, int) or n_boot < 2 or not 0 < confidence < 1:
        raise ValueError('Require at least two bootstrap replicates and 0 < confidence < 1')
    if not data.strain.is_unique or not membership.strain.is_unique:
        raise ValueError('Strain labels must be unique')
    if set(data.strain) != set(membership.strain):
        raise ValueError('Saved bins must contain every displayed strain exactly once')
    if data.genus.isna().any() or data.genus.astype(str).str.strip().eq('').any():
        raise ValueError('Every strain requires a genus')
    if not np.isfinite(data[['chemical_score', 'observed_projection']].to_numpy()).all():
        raise ValueError('Finite chemical scores and amplitude projections are required')
    if membership.score_bin.isna().any():
        raise ValueError('Every strain requires a fixed bin')
    if 'chemical_score' in membership:
        np.testing.assert_allclose(membership.set_index('strain').loc[data.strain, 'chemical_score'],
                                   data.chemical_score, atol=1e-12)
    frame = data[['strain', 'genus', 'chemical_score', 'observed_projection']].merge(
        membership[['strain', 'score_bin']], on='strain', validate='one_to_one')
    genera = pd.Index(sorted(frame.genus.unique()), name='genus')
    bins = pd.Index(sorted(frame.score_bin.unique()), name='score_bin')
    if len(genera) < 2:
        raise ValueError('At least two genera are required for cluster resampling')
    counts = np.zeros((len(genera), len(bins)), dtype=np.int64)
    sums = np.zeros(counts.shape, dtype=float)
    gi, bi = genera.get_indexer(frame.genus), bins.get_indexer(frame.score_bin)
    np.add.at(counts, (gi, bi), 1)
    np.add.at(sums, (gi, bi), frame.observed_projection.to_numpy())
    rng = np.random.default_rng(seed)
    multiplicities = rng.multinomial(len(genera), np.full(len(genera), 1/len(genera)), size=n_boot)
    denominator = multiplicities @ counts
    numerator = multiplicities @ sums
    boot = np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan),
                     where=denominator > 0)
    alpha = (1-confidence)/2
    limits = np.nanquantile(boot, [alpha, 1-alpha], axis=0)
    rows = []
    for k, label in enumerate(bins):
        part = frame.loc[frame.score_bin.eq(label)]
        valid = np.isfinite(boot[:, k])
        if valid.sum() < 2:
            raise ValueError('Too few nonempty replicates for a bin')
        rows.append(dict(score_bin=int(label), n_strains=len(part), n_genera=part.genus.nunique(),
            score_median=float(part.chemical_score.median()),
            score_mean=float(part.chemical_score.mean()),
            mean_projection=float(part.observed_projection.mean()),
            within_bin_sd=float(part.observed_projection.std(ddof=1)),
            ci_lower=float(limits[0, k]), ci_upper=float(limits[1, k]),
            bootstrap_se=float(np.nanstd(boot[:, k], ddof=1)),
            n_boot_valid=int(valid.sum()), n_boot_empty=int((~valid).sum()),
            confidence=float(confidence)))
    summary = pd.DataFrame(rows)
    np.testing.assert_allclose(summary.mean_projection,
        sums.sum(axis=0)/counts.sum(axis=0), atol=1e-14)
    return dict(summary=summary, resampled_means=boot,
        genus_multiplicities=multiplicities, genera=genera.to_numpy(dtype=str),
        score_bins=bins.to_numpy(), count_matrix=counts, sum_matrix=sums)


def overlay_bin_means(ax, summary):
    """Add exact pointwise intervals and connected means at true bin medians."""
    color = '#C66B36'
    x = summary.score_median.to_numpy()
    lower, upper = summary.ci_lower.to_numpy(), summary.ci_upper.to_numpy()
    # Intervals are drawn at their midpoint independently of the point estimate;
    # no assumption that a percentile interval contains its observed mean.
    interval = ax.errorbar(x, (lower+upper)/2, yerr=(upper-lower)/2,
        fmt='none', ecolor=color, elinewidth=1.3, capsize=3.2, capthick=1.1,
        alpha=.9, zorder=5)
    line, = ax.plot(x, summary.mean_projection, '-o', color=color, lw=1.5,
        ms=5.8, markeredgecolor='white', markeredgewidth=.7, zorder=6,
        label='Bin mean (95% interval)')
    return line, interval
