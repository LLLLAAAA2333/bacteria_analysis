"""Plot the 145-way confusion matrix from the saved whole-worm LDA predictions."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "output/sample_identification_lda_145strains"
STEM = "sample_confusion_matrix"


def confusion_counts(predictions):
    ids = sorted(predictions.true_sample_id.unique())
    assert len(ids) == 145 and predictions.predicted_sample_id.isin(ids).all()
    counts = pd.crosstab(predictions.true_sample_id, predictions.predicted_sample_id)
    counts = counts.reindex(index=ids, columns=ids, fill_value=0)
    assert counts.to_numpy().sum() == len(predictions)
    assert np.trace(counts.to_numpy()) == predictions.correct.sum()
    return counts


def draw(counts, output):
    values = counts.to_numpy()
    maximum = int(values.max())
    colors = LinearSegmentedColormap.from_list("trial_counts", ["#FFFFFF", "#224A73"])
    style = {
        "font.family": ["Arial", "DejaVu Sans", "sans-serif"],
        "font.size": 11,
        "axes.labelcolor": "#202C38",
        "axes.edgecolor": "#8B98A5",
        "xtick.color": "#526171",
        "ytick.color": "#526171",
    }
    with plt.rc_context(style):
        fig = plt.figure(figsize=(8.3, 7.65))
        ax = fig.add_axes([.135, .113, .762, .827])
        scale = fig.add_axes([.908, .113, .020, .827])
        image = ax.imshow(values, interpolation="nearest", cmap=colors,
                          norm=PowerNorm(gamma=.5, vmin=0, vmax=maximum))
        ticks = np.arange(0, len(counts), 12)
        ax.set_xticks(ticks, counts.index[ticks])
        ax.set_yticks(ticks, counts.index[ticks])
        ax.set_xlabel("Predicted sample ID", labelpad=10)
        ax.set_ylabel("True sample ID", labelpad=10)
        ax.set_title("Sample confusion matrix", loc="left", fontsize=16, weight="bold", pad=11)
        ax.tick_params(length=3.2, width=.7, labelsize=9.2)
        color_ticks = sorted({0, 1, 5, 10, maximum} & set(range(maximum + 1)))
        colorbar = fig.colorbar(image, cax=scale, ticks=color_ticks)
        colorbar.set_label("Trials", labelpad=7)
        colorbar.ax.tick_params(length=3.2, width=.7, labelsize=9.2)
        caption = (
            f"Counts for {int(values.sum()):,} individual held-out stimuli. Rows are true sample IDs and columns "
            f"are predicted sample IDs, both ordered by sample ID. The diagonal contains "
            f"{int(np.trace(values)):,} correct predictions. Color encodes square-root-scaled trial counts."
        )
        fig.savefig(output, dpi=300, facecolor="white", metadata={"Description": caption})
        plt.close(fig)


if __name__ == "__main__":
    predictions = pd.read_csv(OUTPUT / "trial_predictions.csv")
    counts = confusion_counts(predictions)
    counts.to_csv(OUTPUT / f"{STEM}.csv")
    draw(counts, OUTPUT / f"{STEM}.png")
