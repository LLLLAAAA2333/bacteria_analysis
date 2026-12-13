"""Render the three report figures whose neural observation is a stimulus trial."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

BLUE, COBALT, RUST = "#294b73", "#315ea2", "#a5512c"
SHADES = LinearSegmentedColormap.from_list("trial_counts", ["#fafbfe", "#91abd0", "#142f53"])
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
    "axes.labelcolor":"#333333", "axes.edgecolor":"#aaaaaa", "axes.spines.top":False,
    "axes.spines.right":False, "axes.linewidth":.65, "xtick.color":"#404040",
    "ytick.color":"#404040", "xtick.labelsize":9, "ytick.labelsize":9,
    "legend.frameon":False, "savefig.facecolor":"white", "figure.facecolor":"white",
}


def save(fig, directory, stem):
    fig.savefig(directory / f"{stem}.png", dpi=245, bbox_inches="tight", pad_inches=.10)
    plt.close(fig)


def response_figure(root, directory, output):
    original = root / "reports/examples/sample_comparison_draft_20261001/chemical_scatter_values.csv"
    features = pd.read_csv(original).query("report_state == 'joint_reported'")
    data = pd.read_csv(directory / "a231_a232_trial_means.csv")
    fig, axes = plt.subplots(1, 3, figsize=(8.1, 2.65), layout="constrained")
    ax = axes[0]
    ax.scatter(features.a_log2fc, features.b_log2fc, s=11, c=BLUE, alpha=.48, lw=0)
    points = features[["a_log2fc", "b_log2fc"]].to_numpy()
    limits = (points.min()-.3, points.max()+.3)
    ax.plot(limits, limits, ls="--", lw=.9, c="#858585")
    ax.set(xlim=limits, ylim=limits, xlabel="A231 (log₂ fold change)", ylabel="A232 (log₂ fold change)",
           title=f"Chemistry · {len(features)} annotations")
    ax.set_aspect("equal")
    for ax, cell in zip(axes[1:], ("AWA", "AWB")):
        ax.axvspan(0, 10, color="#eeeeee", zorder=0)
        ax.axhline(0, color="#bcbcbc", lw=.7)
        for source, color in (("A231", COBALT), ("A232", RUST)):
            series = data[(data.neuron == cell) & (data.strain == source)].sort_values("time_s")
            assert len(series) == 40 and series.n_trials.nunique() == 1
            n = int(series.n_trials.iloc[0])
            ax.plot(series.time_s, series.mean_dff, color=color, lw=1.7, label=f"{source} (n = {n} trials)")
            ax.fill_between(series.time_s, series.mean_dff - series.sem_dff,
                            series.mean_dff + series.sem_dff, color=color, alpha=.16, lw=0)
        ax.set(title=cell, xlabel="Time (s)", xlim=(0,39), xticks=[0,10,20,30])
        # Reserve top space for both source-specific denominators, away from the time series.
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + .34*(hi-lo))
        ax.legend(loc="upper right", fontsize=8.3, handlelength=1.1, labelspacing=.25, borderaxespad=.08)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    axes[1].set_ylabel("Calcium response (ΔF/F₀)")
    save(fig, output, "a231_a232_trials")


def show_counts(ax, matrix, max_count, rows, small=False):
    values = matrix.to_numpy(dtype=int)
    im = ax.imshow(values, vmin=0, vmax=max_count, cmap=SHADES, aspect="auto", interpolation="nearest")
    ax.set(xticks=range(len(matrix.columns)), xticklabels=matrix.columns,
           yticks=range(len(matrix)), yticklabels=rows, xlabel="Predicted source")
    ax.tick_params(length=0, pad=3)
    ax.tick_params(axis="x", labelrotation=45)
    for i in range(len(matrix.index)):
        ax.add_patch(Rectangle((i-.49,i-.49),.98,.98,fill=False,edgecolor=BLUE,lw=.85))
    for (i,j), n in np.ndenumerate(values):
        if n:
            ax.text(j,i,str(n),ha="center",va="center",fontsize=10 if small else 8.7,
                    color="white" if n/max_count>.70 else "#0b0b0b")
    for spine in ax.spines.values(): spine.set_visible(False)
    return im


def first_date_figure(directory, output):
    matrix = pd.read_csv(directory / "first_date_trial_confusion.csv", index_col=0)
    total = int(matrix.to_numpy().sum())
    fig, ax = plt.subplots(figsize=(6.75,4.25),layout="constrained")
    rows = [f"{source} ({n})" for source,n in matrix.sum(axis=1).items()]
    im = show_counts(ax, matrix, matrix.to_numpy().max(), rows)
    ax.set_title(f"First recording date · n = {total} trials", pad=8)
    ax.set_ylabel("True source (trials)")
    cb = fig.colorbar(im, ax=ax, pad=.025, aspect=23, shrink=.82)
    cb.set_label("Test trials")
    cb.ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    save(fig, output, "first_date_trials")


def six_source_figure(directory, output):
    outcomes = pd.read_csv(directory / "six_sources_trial_predictions.csv")
    sources = sorted(outcomes.sample_id.unique())
    matrices = []
    for name in ["six_strains_animal", "six_strains_date"]:
        p = outcomes[outcomes.scheme == name]
        matrices.append(pd.crosstab(p.sample_id, p.predicted).reindex(index=sources,columns=sources,fill_value=0))
    np.testing.assert_array_equal(matrices[0].sum(axis=1),matrices[1].sum(axis=1))
    vmax = max(m.to_numpy().max() for m in matrices)
    fig, axes = plt.subplots(1,2, figsize=(7.2,3.15), layout="constrained")
    for ax, title, matrix in zip(axes, ["New animal","New recording date"], matrices):
        total = int(matrix.to_numpy().sum())
        show_counts(ax, matrix, vmax, sources, small=True)
        ax.set_title(f"{title}\nn = {total} trials")
    axes[0].set_ylabel("True source")
    save(fig, output, "six_sources_trials")


def make_figures(root, directory, output):
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        response_figure(root, directory, output)
        first_date_figure(directory, output)
        six_source_figure(directory, output)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    make_figures(root, here, root / "reports/chemical_work_report_trials_20261201/figures")
