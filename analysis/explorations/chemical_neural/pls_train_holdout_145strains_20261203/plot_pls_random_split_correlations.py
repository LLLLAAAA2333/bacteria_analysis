"""Plot signed PLS score correlations across 100 random strain splits.

From the repository root, run:
    pixi run python analysis/explorations/chemical_neural/pls_train_holdout_145strains_20261203/plot_pls_random_split_correlations.py

The inputs are the same 145 strains, 154 chemical measurements mapped to
141 groups, and unit-length signed neural responses on the fixed templates.
One output row is one split. Each split learns its own pair of PLS axes.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit
from threadpoolctl import threadpool_limits

from plot_pls_train_holdout import PROJECT, load_inputs
from poster_analysis.chemical_neural_plssvd import correlation, fit_axes, project_axes

OUTPUT = PROJECT / "output/pls_random_split_correlations_145strains"
STEM = "pls_random_split_correlations"


def split_correlations(log2, unit, metadata, *, n_test=37):
    partitions = ShuffleSplit(n_splits=100, test_size=n_test, random_state=20261027)
    results = []
    with threadpool_limits(limits=1):
        for split_id, (train, test) in enumerate(partitions.split(log2), start=1):
            state = fit_axes(log2.iloc[train], unit.iloc[train], metadata)
            observed = project_axes(log2, unit, state)
            training = observed.iloc[train]
            testing = observed.iloc[test]
            results.append((split_id, correlation(training.x, training.y),
                            correlation(testing.x, testing.y)))
    return pd.DataFrame(results, columns=["split_id", "train_r", "test_r"])


def vertical_offsets(x_pt, separation_pt):
    """Place each point as close to its row center as adjacent markers allow."""
    order = np.argsort(x_pt, kind="stable")
    offsets = np.zeros(len(order))
    for step, current in enumerate(order):
        previous = order[:step]
        dx = x_pt[current] - x_pt[previous]
        nearby = dx < separation_pt
        prior_y = offsets[previous[nearby]]
        clearance = np.sqrt(separation_pt**2 - dx[nearby]**2)
        # Each neighbor excludes an interval. Try the center and interval ends.
        candidates = np.r_[0.0, prior_y - clearance, prior_y + clearance]
        free = (np.abs(candidates[:, None] - prior_y) + 1e-9 >= clearance).all(axis=1)
        valid = candidates[free]
        offsets[current] = valid[np.argmin(np.abs(valid))]
    return offsets


def draw_correlations(results, *, n_train=108, n_test=37, output=OUTPUT):
    ink = "#252B32"
    rows = [
        ("train_r", f"Train ({n_train} strains)", 0.73, "#8E969F", "#424A53"),
        ("test_r", f"Test ({n_test} strains)", 0.29, "#174775", "#174775"),
    ]
    all_r = results[["train_r", "test_r"]].to_numpy()
    if not np.isfinite(all_r).all():
        raise ValueError("Both Pearson correlations must be defined for every split")
    left, right = min(0.0, all_r.min()), max(0.0, all_r.max())
    padding = 0.043 * (right - left)

    with plt.rc_context({"font.family": ["Arial", "DejaVu Sans"], "svg.fonttype": "none",
                         "svg.hashsalt": STEM, "axes.labelcolor": ink, "text.color": ink}):
        fig, ax = plt.subplots(figsize=(8.7, 3.35), facecolor="white")
        fig.subplots_adjust(left=0.232, right=0.972, bottom=0.246, top=0.956)
        ax.set(xlim=(left - padding, right + padding), ylim=(0, 1),
               xlabel="PLS score correlation (Pearson r)")
        ax.xaxis.label.set_size(16)
        ax.xaxis.labelpad = 11
        ax.axvline(0, color="#B6BEC7", lw=0.9, zorder=0, gid="zero-reference")

        axis_box = ax.get_position()
        width_pt = axis_box.width * fig.get_figwidth() * 72
        height_pt = axis_box.height * fig.get_figheight() * 72
        marker_area = 14.4  # pt², at the size of the exported figure
        for column, _, center, color, median_color in rows:
            values = results[column].to_numpy()
            x_pt = values * width_pt / np.ptp(ax.get_xlim())
            offsets = vertical_offsets(x_pt, separation_pt=np.sqrt(marker_area) + 0.42)
            y = center + offsets / height_pt
            ax.scatter(values, y, s=marker_area, color=color, linewidths=0,
                       zorder=2, gid=f"{column}-points")
            median_top = y.min() - 4.5 / height_pt
            ax.vlines(np.median(values), median_top - 12 / height_pt, median_top,
                      color=median_color, lw=2.0, zorder=3, gid=f"{column}-median")

        ax.set_yticks([row[2] for row in rows], labels=[row[1] for row in rows])
        ax.tick_params(axis="y", length=0, pad=13, labelsize=14, labelcolor=ink)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=9, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(axis="x", length=4, width=0.8, color="#59636E",
                       labelsize=12, labelcolor=ink, pad=5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set(color="#59636E", linewidth=0.85)

        fig.savefig(output / f"{STEM}.png", dpi=300)
        fig.savefig(output / f"{STEM}.svg", metadata={"Date": None})
        plt.close(fig)


def main(*, n_test=37, output=OUTPUT):
    log2, unit, metadata = load_inputs()
    results = split_correlations(log2, unit, metadata, n_test=n_test)
    output.mkdir(parents=True, exist_ok=True)
    draw_correlations(results, n_train=len(log2) - n_test, n_test=n_test, output=output)
    results.to_csv(output / f"{STEM}.csv", index=False)
    summary = results[["train_r", "test_r"]].quantile([0.05, 0.5, 0.95], interpolation="linear")
    print(summary.to_string(float_format="{:+.9f}".format))


if __name__ == "__main__":
    main()
