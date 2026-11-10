"""Plot the fixed saved evaluation tables, with no fitting or score selection."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from evaluate_predictions import MODEL_LABELS, TARGETS


OUT = Path(__file__).resolve().parent
COLORS = {
    "genus_mean": "#92979D", "adf": "#00897B", "all_neurons": "#425E99",
    "partner": "#B07836", "partner_adf": "#00897B",
}
PRIMARY = ["adf", "all_neurons"]
CONDITIONAL = ["partner", "partner_adf"]
TARGET_ORDER = ["M", "C"]
CMAP = LinearSegmentedColormap.from_list("chemical_teal", ["#F2F7F7", "#A6CFC9", "#176B68"])


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "normal",
        "axes.labelsize": 10.5, "axes.labelcolor": "#303840",
        "text.color": "#20282D", "xtick.color": "#505961", "ytick.color": "#505961",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9BA3A9", "axes.linewidth": 0.7,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "legend.frameon": False, "legend.fontsize": 9,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "lines.linewidth": 1.9,
    })


def save(fig, name, supporting=False):
    folder = OUT / ("supporting_figures" if supporting else "figures")
    folder.mkdir(exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(folder / f"{name}.{extension}", dpi=230, bbox_inches="tight", pad_inches=0.13)
    plt.close(fig)


def heading(fig, title, subtitle):
    fig.suptitle(title, x=0.075, y=0.995, ha="left", fontsize=16, weight="normal")
    fig.text(0.075, 0.949, subtitle, ha="left", va="top", color="#58626B", fontsize=10)


def confusion_figure(confusion, models, supporting=False):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.4))
    fig.subplots_adjust(left=0.16, right=0.86, bottom=0.08, top=0.87, hspace=0.35, wspace=0.24)
    heading(fig, "High / low chemical prediction" if not supporting else "High / low prediction with the partner chemical",
            "52 source-held-out strains · Cutoff: training-genus mean")
    for row, target in enumerate(TARGET_ORDER):
        for col, model in enumerate(models):
            ax = axes[row, col]
            block = confusion.loc[confusion.target.eq(target) & confusion.model.eq(model)]
            counts = block.pivot(index="observed_class", columns="predicted_class", values="count").to_numpy()
            fractions = block.pivot(index="observed_class", columns="predicted_class", values="row_fraction").to_numpy()
            display = ax.imshow(fractions, vmin=0, vmax=1, cmap=CMAP)
            for y in range(2):
                for x in range(2):
                    ax.text(x, y, f"{counts[y, x]}\n{fractions[y, x]:.0%}", ha="center", va="center",
                            fontsize=14, linespacing=1.5, color="white" if fractions[y, x] > 0.64 else "#253F42")
            ax.set_xticks([0, 1], ["At / below", "Above"])
            ax.set_yticks([0, 1], ["At / below", "Above"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel(f"{TARGETS[target][0]}\nObserved" if col == 0 else "Observed")
            ax.set_title(MODEL_LABELS[model], pad=9)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(length=0)
            ax.set_xticks([0.5], minor=True)
            ax.set_yticks([0.5], minor=True)
            ax.grid(which="minor", color="white", linewidth=2)
            ax.tick_params(which="minor", length=0)
    cax = fig.add_axes([0.9, 0.28, 0.018, 0.40])
    colorbar = fig.colorbar(display, cax=cax, ticks=[0, .25, .5, .75, 1])
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(1))
    colorbar.set_label("Within-row fraction", labelpad=10)
    colorbar.outline.set_visible(False)
    save(fig, "conditional_confusion_matrices" if supporting else "confusion_matrices", supporting)


def roc_pr_figure(curves, metrics, models, supporting=False):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.2))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.085, top=0.865, hspace=0.42, wspace=0.30)
    heading(fig, "Ranking chemical levels from neural responses" if not supporting else "Ranking with the partner chemical available",
            "52 source-held-out strains · Positive: above training-genus mean")
    for row, target in enumerate(TARGET_ORDER):
        for col, kind in enumerate(["ROC", "PR"]):
            ax = axes[row, col]
            for model in models:
                c = curves.loc[curves.target.eq(target) & curves.model.eq(model) & curves.curve.eq(kind)]
                m = metrics.loc[metrics.target.eq(target) & metrics.model.eq(model)].iloc[0]
                key, metric_label = ("roc_auc", "AUC") if kind == "ROC" else ("average_precision", "AP")
                label = f"{MODEL_LABELS[model]}  {metric_label} {m[key]:.3f}"
                if kind == "ROC":
                    ax.plot(c.x, c.y, color=COLORS[model], label=label, zorder=3)
                    operating = [1 - m.specificity, m.sensitivity]
                else:
                    ax.step(c.x, c.y, where="post", color=COLORS[model], label=label, zorder=3)
                    operating = [m.sensitivity, m.precision]
                ax.plot(*operating, "o", color=COLORS[model], ms=6, markeredgecolor="white", markeredgewidth=0.8, zorder=4)
            if kind == "ROC":
                ax.plot([0, 1], [0, 1], "--", color="#A5ABB1", lw=1.1, zorder=1)
                ax.set_xlabel("False-positive rate")
                ax.set_ylabel("True-positive rate")
                ax.legend(loc="lower right")
            else:
                ax.axhline(m.prevalence, color="#A5ABB1", lw=1.1, ls="--", zorder=1,
                           label=f"Prevalence  {m.prevalence:.3f}")
                ax.set_xlabel("Recall")
                ax.set_ylabel("Precision")
                ax.legend(loc="lower left")
            ax.set_title(f"{TARGETS[target][0]} · {kind}", loc="left", pad=10)
            ax.set(xlim=(-0.02, 1.02), ylim=(-0.025, 1.025))
            ax.set_xticks([0, .25, .5, .75, 1])
            ax.set_yticks([0, .25, .5, .75, 1])
    fig.text(0.98, 0.017, "Circles: fixed zero cutoff", ha="right", color="#58626B", fontsize=9)
    save(fig, "conditional_roc_pr_curves" if supporting else "roc_pr_curves", supporting)


def regression_figure(predictions, metrics):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.2))
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.10, top=0.86, hspace=0.42, wspace=0.28)
    heading(fig, "How well are continuous chemical levels predicted?",
            "52 source-held-out strains · Deviations from training-genus mean")
    for row, target in enumerate(TARGET_ORDER):
        data = predictions.loc[predictions.target.eq(target) & predictions.model.isin(PRIMARY)]
        bounds = np.array([data.observed_margin.min(), data.observed_margin.max(), data.score.min(), data.score.max()])
        lower, upper = bounds.min(), bounds.max()
        padding = (upper - lower) * .07
        limits = [lower - padding, upper + padding]
        for col, model in enumerate(PRIMARY):
            ax = axes[row, col]
            d = data.loc[data.model.eq(model)]
            m = metrics.loc[metrics.target.eq(target) & metrics.model.eq(model)].iloc[0]
            ax.plot(limits, limits, color="#A5ABB1", lw=1, ls="--", zorder=1)
            ax.axhline(0, color="#E3E6E8", lw=.8, zorder=0)
            ax.axvline(0, color="#E3E6E8", lw=.8, zorder=0)
            ax.scatter(d.observed_margin, d.score, color=COLORS[model], s=34, alpha=.78,
                       edgecolors="white", linewidths=.5, zorder=3, label=f"RMSE {m.rmse:.3f}")
            ax.set(xlim=limits, ylim=limits)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"{TARGETS[target][0]} · {MODEL_LABELS[model]}", loc="left", pad=10, fontsize=11)
            ax.set_xlabel("Observed deviation (log2)")
            ax.set_ylabel("Predicted deviation (log2)")
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.legend(loc="upper left", handletextpad=.35)
    save(fig, "regression_predictions")


def error_figure(ecdf):
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4.55))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.16, top=0.77, wspace=0.28)
    # Compact header spacing for the shorter figure.
    fig.suptitle("Absolute prediction error", x=.075, y=.99, ha="left", fontsize=16, weight="normal")
    fig.text(.075, .90, "52 source-held-out strains · Curves further left have smaller errors", color="#58626B", fontsize=10)
    for ax, target in zip(axes, TARGET_ORDER):
        for model in ["genus_mean", *PRIMARY]:
            d = ecdf.loc[ecdf.target.eq(target) & ecdf.model.eq(model)]
            ax.step(np.r_[0, d.absolute_error], np.r_[0, d.fraction], where="post", label=MODEL_LABELS[model],
                    color=COLORS[model], ls="--" if model == "genus_mean" else "-")
        ax.set_title(TARGETS[target][0], loc="left", pad=10)
        ax.set_xlabel("Absolute error (log2)")
        ax.set_ylabel("Fraction of strains")
        ax.set_xlim(left=0)
        ax.set_ylim(0, 1.025)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.legend(loc="lower right")
    save(fig, "error_ecdf")


def main():
    style()
    metrics = pd.read_csv(OUT / "metrics_overall.csv")
    confusion = pd.read_csv(OUT / "confusion_matrices.csv")
    curves = pd.read_csv(OUT / "curve_coordinates.csv")
    predictions = pd.read_csv(OUT / "per_strain_predictions.csv")
    ecdf = pd.read_csv(OUT / "error_ecdf.csv")
    confusion_figure(confusion, PRIMARY)
    roc_pr_figure(curves, metrics, PRIMARY)
    regression_figure(predictions, metrics)
    error_figure(ecdf)
    confusion_figure(confusion, CONDITIONAL, supporting=True)
    roc_pr_figure(curves, metrics, CONDITIONAL, supporting=True)
    print("Saved 4 main figures and 2 supporting figures, each as PNG/PDF/SVG.")


if __name__ == "__main__":
    main()
