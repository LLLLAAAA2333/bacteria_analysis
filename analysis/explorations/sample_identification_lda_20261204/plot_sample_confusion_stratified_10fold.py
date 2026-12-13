"""Fit a 145-way LDA with sample-stratified, shuffled stimulus folds.

From the repository root, run `pixi run --locked python
analysis/explorations/sample_identification_lda_20261204/plot_sample_confusion_stratified_10fold.py`.
Each stimulus uses the existing 13 neuron classes × 37 time points (0–36 s).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from plot_sample_confusion import confusion_counts
from plot_sample_identification import (
    MODEL,
    N_SAMPLES,
    ROOT,
    TRIAL,
    fit_model,
    load_inputs,
    rank_predictions,
    score_model,
)


N_TRIALS = 3736
OUTPUT = ROOT / "output/sample_identification_lda_145strains_stratified_10fold"
STEM = "sample_confusion_matrix"


def stratified_predictions(trials, waveforms):
    """Hold out stimuli by position in the date/worm/segment-sorted table."""
    usable = trials.loc[trials.n_observed_coordinates.gt(0)].sort_values(TRIAL)
    if len(usable) != N_TRIALS or usable.duplicated(TRIAL).any():
        raise ValueError(f"Expected {N_TRIALS} unique usable stimuli, found {len(usable)} rows")
    waveforms = waveforms[usable.index.to_numpy()]
    labels = usable.strain.to_numpy()
    candidate_ids = np.unique(labels)
    if len(candidate_ids) != N_SAMPLES:
        raise ValueError(f"Expected {N_SAMPLES} sample IDs, found {len(candidate_ids)}")

    splitter = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    seen = np.zeros(len(usable), dtype=int)
    predictions = []
    fit_warnings = set()
    coverage_columns = ["n_observed_neuron_classes", "n_observed_coordinates"]

    with threadpool_limits(limits=1, user_api="blas"):
        for fold, (train_rows, test_rows) in enumerate(splitter.split(waveforms, labels), start=1):
            # As in the original LDA, select nonconstant coordinates on the training fold.
            train_x = waveforms[train_rows]
            observed = np.isfinite(train_x)
            minimum = np.min(train_x, axis=0, where=observed, initial=np.inf)
            maximum = np.max(train_x, axis=0, where=observed, initial=-np.inf)
            columns = maximum - minimum > 1e-8
            test_x = waveforms[test_rows][:, columns]
            n_score_coordinates = np.isfinite(test_x).sum(axis=1)
            if not n_score_coordinates.all():
                raise ValueError(f"Fold {fold} has stimuli with no usable scoring coordinates")

            state = fit_model(train_x[:, columns], labels[train_rows], MODEL)
            np.testing.assert_array_equal(
                state["classes"], candidate_ids, err_msg=f"Fold {fold} candidate library differs"
            )
            ranked = rank_predictions(score_model(state, test_x), state["classes"], labels[test_rows])

            test = usable.iloc[test_rows]
            result = test[TRIAL].copy()
            result["fold"] = fold
            result["true_sample_id"] = labels[test_rows]
            result["predicted_sample_id"] = ranked.predicted.to_numpy()
            result["correct"] = ranked.correct.to_numpy()
            result[coverage_columns] = test[coverage_columns]
            result["n_candidate_samples"] = len(state["classes"])
            result["n_training_trials"] = len(train_rows)
            result["n_fit_coordinates"] = int(columns.sum())
            result["n_score_coordinates"] = n_score_coordinates
            result["n_lda_top_ties"] = ranked.n_top_ties.to_numpy()
            predictions.append(result)
            fit_warnings.update(state["warnings"])
            seen[test_rows] += 1

    np.testing.assert_array_equal(seen, np.ones_like(seen), err_msg="Each stimulus must be tested once")
    for message in sorted(fit_warnings):
        print(f"LDA fit warning: {message}")
    return pd.concat(predictions, verify_integrity=True).sort_values(TRIAL).reset_index(drop=True)


def draw_confusion(counts, output):
    values = counts.to_numpy()
    hits = np.diag(values)
    hit_rates = 100 * hits / values.sum(axis=1)
    rows = np.arange(len(counts))
    maximum = int(values.max())
    ink, gray, navy = "#202C38", "#526171", "#224A73"
    colors = LinearSegmentedColormap.from_list("stimulus_counts", ["#FFFFFF", navy])
    caption = (
        f"Out-of-fold predictions for {values.sum():,} stimuli from ten shuffled folds stratified by true "
        "sample ID (seed 42). Rows are true IDs and columns are predicted IDs. Color encodes counts on a "
        "square-root scale. The hit rate is the diagonal count divided by the corresponding row total. "
        f"The LDA predicted {hits.sum():,} IDs correctly ({100 * hits.sum() / values.sum():.2f}%). "
        f"Uniform guessing among {len(counts)} samples yields {100 / len(counts):.2f}%."
    )
    style = {
        "font.family": ["Arial", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "axes.edgecolor": "#8B98A5",
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "xtick.color": gray,
        "ytick.color": gray,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        fig_width, fig_height = 14.1, 13.25
        fig = plt.figure(figsize=(fig_width, fig_height))
        left, bottom = 0.60 / fig_width, 0.67 / fig_height
        matrix_size, label_size = 11.7, 5.1
        matrix_width, matrix_height = matrix_size / fig_width, matrix_size / fig_height
        ax = fig.add_axes([left, bottom, matrix_width, matrix_height])
        rates = fig.add_axes([12.49 / fig_width, bottom, 1.35 / fig_width, matrix_height], sharey=ax)
        scale = fig.add_axes([10.9 / fig_width, 12.81 / fig_height, 1.40 / fig_width, 0.105 / fig_height])

        image = ax.imshow(values, interpolation="nearest", cmap=colors,
                          norm=PowerNorm(gamma=0.5, vmin=0, vmax=maximum))
        ax.set_xticks(rows, counts.columns, rotation=90)
        ax.set_yticks(rows, counts.index, va="center")
        ax.tick_params(length=0, pad=2.5, labelsize=label_size)
        ax.set_xlabel("Predicted sample ID", labelpad=7)
        ax.set_ylabel("True sample ID", labelpad=7)
        ax.set_title("Sample confusion matrix", loc="left", fontsize=16, weight="bold", pad=16)

        rates.set(xlim=(0, 144), xticks=[0, 50, 100])
        rates.xaxis.grid(True, color="#E5EBF0", linewidth=0.6)
        rates.set_axisbelow(True)
        rates.barh(rows, hit_rates, height=0.69, color="#7594B1", linewidth=0)
        for row, rate in zip(rows, hit_rates):
            rates.text(144, row, f"{rate:.1f}", ha="right", va="center", fontsize=label_size, color=ink)
        rates.set_title("Hit rate (%)", loc="left", fontsize=9.5, pad=7)
        rates.tick_params(axis="x", length=0, labelsize=7)
        rates.tick_params(axis="y", left=False, labelleft=False)
        for spine in rates.spines.values():
            spine.set_visible(False)

        color_ticks = sorted({0, 1, 5, 10, maximum} & set(range(maximum + 1)))
        colorbar = fig.colorbar(image, cax=scale, orientation="horizontal", ticks=color_ticks)
        colorbar.ax.set_title("Stimuli", loc="left", fontsize=8, pad=4)
        colorbar.ax.tick_params(length=2, pad=2, labelsize=7)

        fig.savefig(output / f"{STEM}.png", dpi=300, metadata={"Description": caption})
        fig.savefig(output / f"{STEM}.pdf", dpi=300,
                    metadata={"Title": "Sample confusion matrix", "Subject": caption})
        plt.close(fig)


def main():
    trials, waveforms, _ = load_inputs(ROOT)
    predictions = stratified_predictions(trials, waveforms)
    counts = confusion_counts(predictions)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(OUTPUT / "trial_predictions.csv", index=False)
    counts.to_csv(OUTPUT / f"{STEM}.csv")
    draw_confusion(counts, OUTPUT)

    n_correct = int(predictions.correct.sum())
    print(f"{n_correct:,}/{len(predictions):,} correct ({100 * n_correct / len(predictions):.2f}%). "
          f"Uniform guess: {100 / N_SAMPLES:.2f}%.")
    print(f"{len(predictions):,} unique test stimuli across {predictions.fold.nunique()} folds. "
          f"{predictions.n_lda_top_ties.gt(1).sum()} trials tied for the highest LDA score.")
    print(OUTPUT)


if __name__ == "__main__":
    main()
