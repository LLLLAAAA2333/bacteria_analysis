"""Plot overall stimulus-level accuracy from the saved stratified ten-fold predictions."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "output/sample_identification_lda_145strains_stratified_10fold"


def main():
    trials = pd.read_csv(OUTPUT / "trial_predictions.csv")
    n_trials = len(trials)
    n_samples = trials["true_sample_id"].nunique()
    if trials.duplicated(["date", "worm_key", "segment_index"]).any():
        raise ValueError("Expected one held-out prediction per stimulus.")
    if not trials["n_candidate_samples"].eq(n_samples).all():
        raise ValueError("The uniform reference requires the same full candidate set size on every trial.")

    n_correct = int(trials["true_sample_id"].eq(trials["predicted_sample_id"]).sum())
    accuracy = 100 * n_correct / n_trials
    chance = 100 / n_samples
    caption = (
        f"Stimulus-level {trials['fold'].nunique()}-fold accuracy for exact bacterial sample identification. "
        f"Shrinkage LDA correctly identified {n_correct:,} of {n_trials:,} held-out stimuli "
        f"({accuracy:.2f}%). Uniform guessing among {n_samples} candidate IDs has an expected "
        f"accuracy of {chance:.2f}%."
    )
    rows = [
        (1, "Shrinkage LDA", f"{n_correct:,} / {n_trials:,} stimuli", accuracy, f"{accuracy:.1f}%", "#224A73"),
        (0, "Uniform guess", f"1 in {n_samples} IDs", chance, f"{chance:.2f}%", "#526171"),
    ]
    style = {
        "font.family": ["Arial", "DejaVu Sans", "sans-serif"],
        "font.size": 11,
        "svg.fonttype": "none",
        "svg.hashsalt": "sample_accuracy_vs_chance",
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(5.8, 1.85))
        fig.subplots_adjust(left=0.28, right=0.965, bottom=0.31, top=0.97)
        for y, name, detail, value, label, color in rows:
            ax.barh(y, 100, height=0.35, color="#EDF1F4", linewidth=0)
            ax.barh(y, value, height=0.35, color=color, linewidth=0)
            ax.text(value + 1.55, y, label, color=color, va="center", fontweight="bold")
            ax.text(-0.04, y + 0.13, name, transform=ax.get_yaxis_transform(),
                    ha="right", va="center", color="#202C38", fontweight="bold")
            ax.text(-0.04, y - 0.17, detail, transform=ax.get_yaxis_transform(),
                    ha="right", va="center", color="#526171", fontsize=9)

        ax.set(xlim=(0, 100), ylim=(-0.42, 1.45), yticks=[], xticks=[0, 25, 50, 75, 100])
        ax.set_xlabel("Correct identification (%)", color="#202C38", labelpad=5)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#A4AEB7")
        ax.tick_params(axis="x", length=3, colors="#526171", labelsize=9)

        stem = OUTPUT / "sample_accuracy_vs_chance"
        fig.savefig(stem.with_suffix(".png"), dpi=300, metadata={"Description": caption})
        fig.savefig(stem.with_suffix(".svg"), metadata={"Description": caption, "Date": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
