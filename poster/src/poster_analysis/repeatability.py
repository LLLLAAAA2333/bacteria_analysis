"""Refit and visualize versioned whole-animal split and held-out results."""
from pathlib import Path

from scipy.stats import rankdata
from .preparation import aggregate_strains, fit_representation
from .provenance import require_bundle
from .paths import find_repo_root

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

COLORS = {"same": "#D95D67", "different": "#5386CB"}


def load_repeatability_data(report):
    """Return saved similarity/support matrices and matched validation tables."""
    require_bundle(report, find_repo_root(report))
    tables = Path(report) / "tables"
    split = pd.read_csv(tables / "split_filtered_cosine.csv", index_col=0)
    split = split.loc[split.index, split.index]
    values = split.to_numpy(float)
    if not split.index.is_unique or not np.allclose(values, values.T, equal_nan=True, atol=1e-12):
        raise ValueError("Split matrix must have unique IDs and symmetric similarities")
    support = pd.read_csv(tables / "split_filtered_valid_splits.csv", index_col=0).loc[split.index, split.index]
    if not np.array_equal(np.isfinite(values), support.to_numpy() > 0):
        raise ValueError("Saved split support does not identify finite similarities")
    return dict(split=split, support=support,
                sample_order=pd.read_csv(tables / "figure_row_order.csv")["strain"].tolist(),
                control_pairs=pd.read_csv(tables / "split_control_pairs.csv"),
                loao_errors=pd.read_csv(tables / "loao_errors.csv"),
                loao_cells=pd.read_csv(tables / "loao_cell_summary.csv").set_index("cell"))


def extract_distributions(similarity):
    """One saved split-average per stimulus or unique pair; omit undefined values."""
    values = np.asarray(similarity, float)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("Similarity must be square")
    if not np.allclose(values, values.T, equal_nan=True, atol=1e-12):
        raise ValueError("Unique-pair extraction requires symmetric similarities")
    same = np.diag(values)
    different = values[np.triu_indices(len(values), 1)]
    return dict(same=same[np.isfinite(same)], different=different[np.isfinite(different)],
                undefined_same=int((~np.isfinite(same)).sum()),
                undefined_different=int((~np.isfinite(different)).sum()))


def histogram_summary(values, bins):
    """Finite count, mean, density; reject bins that silently discard finite tails."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("No finite values")
    counts, _ = np.histogram(values, bins=bins)
    if counts.sum() != len(values):
        raise ValueError("Histogram bins exclude finite observations")
    density = counts / (len(values) * np.diff(bins))
    return dict(n=len(values), mean=float(values.mean()), median=float(np.median(values)),
                counts=counts, density=density)


def plot_repeatability(same, different, bins=None):
    """Poster panel: two separately normalized empirical distributions, full tails."""
    bins = np.arange(-1., 1.0001, .05) if bins is None else np.asarray(bins)
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    for values, key, label in [(different, "different", "Different stimuli"), (same, "same", "Same stimulus")]:
        summary = histogram_summary(values, bins)
        ax.stairs(summary["density"], bins, fill=True, alpha=.28, color=COLORS[key])
        ax.stairs(summary["density"], bins, lw=1.4, color=COLORS[key],
                  label=f"{label} (n = {summary['n']:,}; mean = {summary['mean']:.2f})")
        ax.axvline(summary["mean"], color=COLORS[key], ls=(0, (4, 3)), lw=1.4)
    ax.set(xlim=(-1, 1), ylim=(0, None), xlabel="Cross-half cosine similarity", ylabel="Density")
    ax.spines[["top", "right"]].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], frameon=False, fontsize=9, loc="upper left")
    return fig


def plot_similarity_matrix(similarity, sample_order):
    """Supporting view; preserve undefined pairs in gray and saved atlas row order."""
    values = similarity.loc[sample_order, sample_order].to_numpy(float)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#DCDCDC")
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    image = ax.imshow(values, cmap=cmap, norm=TwoSlopeNorm(vmin=-.5, vcenter=0, vmax=1),
                      interpolation="nearest", rasterized=True)
    ax.set(xticks=[], yticks=[], xlabel="Bacterial stimuli (fixed profile order)",
           ylabel="Bacterial stimuli (fixed profile order)")
    extend = "min" if np.nanmin(values) < -.5 else "neither"
    fig.colorbar(image, ax=ax, shrink=.8, extend=extend).set_label("Cross-half cosine similarity")
    return fig


def aggregate_heldout_errors(errors):
    """Equal held-out animals → available blocks → strains within each neuron."""
    columns = ["mse_filtered", "mse_unfiltered", "mse_zero"]
    scored = errors.loc[errors["scored"].eq(True)]
    conditions = scored.groupby(["sample_id", "block", "cell"])[columns].mean()
    strains = conditions.groupby(["sample_id", "cell"])[columns].mean()
    return strains.groupby("cell")[columns].mean()


# Pure algorithm adapted from the reviewed individual_comparisons.py (20261002).
# 40-point fits/targets, explicit replayed partitions and persisted fold arrays.
METHODS = ("filtered", "unfiltered", "raw")
MIN_SHARED = 4


def _profiles(values):
    x = np.asarray(values, dtype=float)
    if x.ndim == 2:
        x = x[..., None]
    if x.ndim != 3 or np.isinf(x).any():
        raise ValueError("Expected finite-or-NaN sample × cell [× time] profiles")
    return x


def split_cosine(half_a, half_b, min_shared=MIN_SHARED, support=None):
    """Symmetric cross-half cosine on four-profile complete shared cells.

support optionally restricts sample × cell support further (e.g. identical
support for controls). Undefined directions invalidate their symmetric pair.
Zero norm remains undefined, including a pair of entirely suppressed profiles.
"""
    a, b = _profiles(half_a), _profiles(half_b)
    if a.shape != b.shape or min_shared < 1:
        raise ValueError("Half profiles must have equal shape and positive coverage")
    complete = np.isfinite(a).all(axis=2) & np.isfinite(b).all(axis=2)
    if support is not None:
        if np.shape(support) != complete.shape:
            raise ValueError("support must be sample × cell")
        complete &= np.asarray(support, dtype=bool)
    shared = complete[:, None, :] & complete[None, :, :]
    n_shared = shared.sum(axis=2)
    az, bz = np.nan_to_num(a, nan=0.), np.nan_to_num(b, nan=0.)
    dot = np.einsum("ict,jct,ijc->ij", az, bz, shared, optimize=True)
    a_energy, b_energy = (az * az).sum(axis=2), (bz * bz).sum(axis=2)
    norm_a = np.einsum("ic,ijc->ij", a_energy, shared)
    norm_b = np.einsum("jc,ijc->ij", b_energy, shared)
    denominator = np.sqrt(norm_a * norm_b)
    valid = (n_shared >= min_shared) & (denominator > 1e-12)
    directional = np.divide(dot, denominator, out=np.full(dot.shape, np.nan), where=valid)
    symmetric = (directional + directional.T) / 2
    return np.clip(symmetric, -1., 1.), n_shared


def cosine_matrix(profiles, min_shared=MIN_SHARED):
    """Cosine of profiles, preserving undefined zero-norm and missing pairs."""
    return split_cosine(profiles, profiles, min_shared=min_shared)


def _raw_means(raw, min_animals):
    bins = raw
    counts = np.isfinite(bins).all(axis=-1).sum(axis=0)
    means = np.divide(np.nansum(bins, axis=0), counts[..., None],
                      out=np.full(bins.shape[1:], np.nan), where=counts[..., None] > 0)
    return np.where((counts >= min_animals)[..., None], means, np.nan)


def _aggregate(values, conditions, expected=None):
    result, strains = aggregate_strains(values, conditions)
    if expected is not None and list(strains) != list(expected):
        raise ValueError("Inconsistent strain order across representations")
    return np.asarray(result, float), list(strains)


def _partition_animals(animals, rng):
    """Balance global animal identities within date; never split per strain."""
    dates = np.array([str(animal).split("|", 1)[0] for animal in animals])
    left = np.zeros(len(animals), dtype=bool)
    for date in np.unique(dates):
        positions = rng.permutation(np.flatnonzero(dates == date))
        n_left = len(positions) // 2
        if len(positions) % 2:
            n_left += int(rng.integers(0, 2))
        left[positions[:n_left]] = True
    if not left.any() or left.all():
        raise ValueError("Cannot form two nonempty animal halves")
    return left


def _accumulate(accumulator, values, coverage):
    finite = np.isfinite(values)
    accumulator["sum"] += np.where(finite, values, 0.)
    accumulator["n"] += finite
    accumulator["coverage"] += np.where(finite, coverage, 0)


def _finish(accumulator):
    n = accumulator["n"]
    mean = np.divide(accumulator["sum"], n, out=np.full(n.shape, np.nan), where=n > 0)
    coverage = np.divide(accumulator["coverage"], n, out=np.full(n.shape, np.nan), where=n > 0)
    return mean, n, coverage


def _correlations(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    good = np.isfinite(a) & np.isfinite(b)
    a, b = a[good], b[good]
    out = {"n_pairs": int(len(a)), "pearson": None, "spearman": None}
    if len(a) >= 3 and np.ptp(a) > 0 and np.ptp(b) > 0:
        out.update(pearson=float(np.corrcoef(a, b)[0, 1]),
                   spearman=float(np.corrcoef(rankdata(a), rankdata(b))[0, 1]))
    return out


def _matrix_csv(path, matrix, strains):
    pd.DataFrame(matrix, index=pd.Index(strains, name="sample_id"), columns=strains).to_csv(path)


def _finite_mean(x):
    x = np.asarray(x, float)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else None


def _fit(data, indices=None, threshold=.5, min_animals=2):
    """Fit from complete animal slabs, without trial-level reliability inputs."""
    take = slice(None) if indices is None else indices
    baseline = data.get("baseline_sd")
    return fit_representation(
        data["raw"][take], baseline[take] if baseline is not None else None,
        [str(s) for s, _ in data["conditions"]], threshold=threshold,
        min_animals=min_animals, bin_seconds=1)


def run_split_comparison(data, tables, repeats=100, seed=20261002, progress=None,
                         primary_threshold=.5, assignments=None):
    raw = data["raw"]
    conditions, animals = data["conditions"], data["animals"]
    strain_ids = [str(s) for s, _ in conditions]
    _, strains = _aggregate(_raw_means(raw, 2), conditions)
    size = (len(strains), len(strains))
    def empty():
        return {"sum": np.zeros(size), "n": np.zeros(size, dtype=int), "coverage": np.zeros(size)}
    accumulators = {method: empty() for method in METHODS}
    paired = {method: empty() for method in METHODS}
    rng, partitions, diagnostics = np.random.default_rng(seed), [], []
    for repeat in range(repeats):
        generated = _partition_animals(animals, rng)
        if assignments is None:
            left = generated
        else:
            group = assignments.loc[assignments.split.eq(repeat)].set_index('animal_id')
            if not group.index.is_unique or set(group.index) != set(animals) or not group.half.isin(['A', 'B']).all():
                raise ValueError('Invalid whole-animal partition identities')
            left = group.loc[animals, 'half'].eq('A').to_numpy()
            if not np.array_equal(left, generated):
                raise ValueError('Historical partitions differ from the documented seed and RNG call order')
        for i, animal in enumerate(animals):
            partitions.append({"split": repeat, "animal_id": animal, "half": "A" if left[i] else "B"})
        halves = {}
        for name, mask in (("A", left), ("B", ~left)):
            fits = {"filtered": _fit(data, mask, threshold=primary_threshold, min_animals=2),
                    "unfiltered": _fit(data, mask, threshold=None, min_animals=2)}
            np.savez_compressed(tables / f'split_{repeat:03d}_{name}_training.npz',
                animal_ids=np.asarray(animals)[mask], cells=np.asarray(data['cells']),
                conditions=np.asarray(conditions),
                **{f'{method}_{key}': fit[key] for method, fit in fits.items()
                   for key in ['snr', 'counts', 'templates', 'coefficients', 'status']})
            values = {method: fit["reconstruction"] for method, fit in fits.items()}
            values["raw"] = _raw_means(raw[mask], 2)
            halves[name] = {method: _aggregate(value, conditions, strains)[0] for method, value in values.items()}
            for method, profiles in halves[name].items():
                valid = np.isfinite(profiles).all(axis=2)
                norms = np.nansum(profiles * profiles, axis=(1, 2))
                adequate = valid.sum(axis=1) >= MIN_SHARED
                for j, strain in enumerate(strains):
                    diagnostics.append({"split": repeat, "half": name, "method": method,
                                        "sample_id": strain, "n_complete_cells": int(valid[j].sum()),
                                        "adequate_coverage": bool(adequate[j]),
                                        "all_zero": bool(adequate[j] and norms[j] <= 1e-24)})
        common = np.logical_and.reduce([np.isfinite(halves[half][method]).all(axis=2)
                                        for half in ("A", "B") for method in METHODS])
        comparisons = {}
        for method in METHODS:
            similarity, shared = split_cosine(halves["A"][method], halves["B"][method])
            _accumulate(accumulators[method], similarity, shared)
            comparisons[method] = split_cosine(halves["A"][method], halves["B"][method], support=common)
        valid_all = np.logical_and.reduce([np.isfinite(comparisons[method][0]) for method in METHODS])
        for method, (similarity, shared) in comparisons.items():
            _accumulate(paired[method], np.where(valid_all, similarity, np.nan), shared)
        if progress is not None and ((repeat + 1) % 10 == 0 or repeat == 0):
            progress(f"Independent animal halves: {repeat + 1}/{repeats}")
    facts, paired_values = {}, {}
    for method in METHODS:
        mean, count, shared = _finish(accumulators[method])
        common_mean, common_count, common_shared = _finish(paired[method])
        for field, matrix in (("cosine", mean), ("valid_splits", count), ("shared_cells", shared),
                              ("paired_cosine", common_mean), ("paired_valid_splits", common_count),
                              ("paired_shared_cells", common_shared)):
            _matrix_csv(tables / f"split_{method}_{field}.csv", matrix, strains)
        paired_values[method] = common_mean
        facts[method] = {"diagonal_mean": _finite_mean(np.diag(mean)),
                         "n_valid_diagonal": int(np.isfinite(np.diag(mean)).sum()),
                         "paired_diagonal_mean": _finite_mean(np.diag(common_mean)),
                         "n_valid_paired_diagonal": int(np.isfinite(np.diag(common_mean)).sum())}
    pd.DataFrame(partitions).to_csv(tables / "split_animal_assignments.csv", index=False)
    diag = pd.DataFrame(diagnostics)
    diag.to_csv(tables / "split_profile_status.csv", index=False)
    for method in METHODS:
        selected = diag.loc[diag.method.eq(method)]
        n_adequate = int(selected.adequate_coverage.sum())
        n_zero = int(selected.all_zero.sum())
        facts[method].update(n_profile_halves=len(selected), n_adequate_profile_halves=n_adequate,
                             n_all_zero_profile_halves=n_zero,
                             all_zero_fraction_of_adequate=n_zero / n_adequate if n_adequate else None)
    diag.groupby(["method", "sample_id"]).agg(
        n_halves=("split", "size"), n_adequate=("adequate_coverage", "sum"), n_all_zero=("all_zero", "sum")
    ).reset_index().to_csv(tables / "split_profile_status_summary.csv", index=False)
    rows = []
    for i in range(len(strains)):
        for j in range(i, len(strains)):
            rows.append({"strain_a": strains[i], "strain_b": strains[j], "diagonal": i == j,
                         **{method: paired_values[method][i, j] for method in METHODS}})
    pd.DataFrame(rows).to_csv(tables / "split_control_pairs.csv", index=False)
    facts.update(repeats=int(repeats), seed=int(seed), n_strains=len(strains),
                 primary_threshold=float(primary_threshold), min_training_animals=2,
                 note="Independent half processing; repeated suppressed zeros do not establish biological repeatability")
    return facts


def heldout_fold(raw, baseline_sd, strain_ids, held_index, primary_threshold=.5):
    """Fit on other animals; held-out targets are never gated or imputed."""
    train = np.arange(len(raw)) != held_index
    noise = baseline_sd[train] if baseline_sd is not None else None
    filtered = fit_representation(raw[train], noise, strain_ids,
                                   threshold=primary_threshold, min_animals=2, bin_seconds=1)
    unfiltered = fit_representation(raw[train], noise, strain_ids, threshold=None, min_animals=2, bin_seconds=1)
    actual = raw[held_index].copy()
    mask = (np.isfinite(actual).all(axis=-1)
            & np.isfinite(filtered["reconstruction"]).all(axis=-1)
            & np.isfinite(unfiltered["reconstruction"]).all(axis=-1)
            & (filtered["counts"] >= 2) & (unfiltered["counts"] >= 2))
    return {"filtered_fit": filtered, "unfiltered_fit": unfiltered, "actual": actual, "score_mask": mask,
            "score_reason": np.where(mask, 'scored', np.where(filtered['counts'] < 2,
                                       'limited_training_animals', 'prediction_unavailable'))}


def _error_summary(frame, keys):
    errors = ["mse_filtered", "mse_unfiltered", "mse_zero"]
    means = frame.groupby(keys, observed=True)[errors].mean().reset_index()
    means["gain_vs_zero"] = means.mse_zero - means.mse_filtered
    means["gain_vs_unfiltered"] = means.mse_unfiltered - means.mse_filtered
    return means


def run_loao_comparison(data, tables, progress=None, primary_threshold=.5):
    raw, noise, conditions = data["raw"], data["baseline_sd"], data["conditions"]
    strain_ids = [s for s, _ in conditions]
    rows = []
    for i, animal in enumerate(data["animals"]):
        fold = heldout_fold(raw, noise, strain_ids, i, primary_threshold=primary_threshold)
        filtered, unfiltered, actual = fold["filtered_fit"], fold["unfiltered_fit"], fold["actual"]
        np.savez_compressed(tables / f'loao_{i:03d}_training.npz',
            held_animal=np.asarray(animal), cells=np.asarray(data['cells']), conditions=np.asarray(conditions),
            **{f'{method}_{key}': fit[key] for method, fit in [('filtered', filtered), ('unfiltered', unfiltered)]
               for key in ['snr', 'counts', 'templates', 'coefficients', 'reconstruction', 'status']})
        eligible = np.isfinite(actual).all(axis=-1)
        for k, c in np.argwhere(eligible):
            scored = bool(fold["score_mask"][k, c])
            row = {"animal_id": animal, "sample_id": conditions[k][0], "block": conditions[k][1],
                   "cell": data["cells"][c], "n_train": int(filtered["counts"][k, c]),
                   "train_status": str(filtered["status"][k, c]), "scored": scored,
                   "score_reason": str(fold["score_reason"][k,c]),
                   "mse_zero": float(np.mean(actual[k, c] ** 2)) if scored else np.nan,
                   "mse_filtered": float(np.mean((actual[k, c] - filtered["reconstruction"][k, c]) ** 2)) if scored else np.nan,
                   "mse_unfiltered": float(np.mean((actual[k, c] - unfiltered["reconstruction"][k, c]) ** 2)) if scored else np.nan}
            rows.append(row)
        if progress is not None and ((i + 1) % 25 == 0 or i == 0):
            progress(f"Animal-held-out raw-target check: {i + 1}/{len(raw)}")
    frame = pd.DataFrame(rows)
    frame.to_csv(tables / "loao_errors.csv", index=False)
    scored = frame.loc[frame.scored].copy()
    if scored.empty:
        return {"n_scored": 0, "n_observed": len(frame), "primary_threshold": float(primary_threshold)}
    condition = _error_summary(scored, ["sample_id", "block", "cell"])
    condition = condition.merge(scored.groupby(["sample_id", "block", "cell"]).size().rename("n_scored_animals").reset_index())
    condition.to_csv(tables / "loao_condition_summary.csv", index=False)
    # Avoid giving strains with more blocks or animals larger cell-summary weight.
    strain = _error_summary(condition, ["sample_id", "cell"])
    cell = _error_summary(strain, ["cell"])
    cell.to_csv(tables / "loao_cell_summary.csv", index=False)
    _error_summary(scored, ["animal_id", "cell"]).to_csv(tables / "loao_animal_summary.csv", index=False)
    status_condition = _error_summary(scored, ["sample_id", "block", "cell", "train_status"])
    status_strain = _error_summary(status_condition, ["sample_id", "cell", "train_status"])
    status = _error_summary(status_strain, ["cell", "train_status"])
    status = status.merge(scored.groupby(["cell", "train_status"]).size().rename("n_scored_observations").reset_index())
    status.to_csv(tables / "loao_status_summary.csv", index=False)
    overall = {column: float(cell[column].mean()) for column in
               ("mse_filtered", "mse_unfiltered", "mse_zero", "gain_vs_zero", "gain_vs_unfiltered")}
    return {"n_scored": len(scored), "n_observed": len(frame), "n_animals_scored": int(scored.animal_id.nunique()),
            "primary_threshold": float(primary_threshold), "min_training_animals": 2,
            "overall_equal_cells_strains_blocks": overall,
            "note": "Untouched held-out 40-point one-second targets; common finite support for gated, unfiltered and zero predictions"}
