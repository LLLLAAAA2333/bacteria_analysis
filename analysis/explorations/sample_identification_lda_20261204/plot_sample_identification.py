"""Evaluate exact sample identification with one LDA per held-out worm.

From the repository root, run with `pixi run python
analysis/explorations/sample_identification_lda_20261204/plot_sample_identification.py`.
Outputs go to output/sample_identification_lda_145strains.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "species_recall_within_genus_20261204"))

from plot_species_recall import MODEL, TRIAL, WORM, fit_model, load_inputs, rank_predictions, score_model


N_SAMPLES = 145
FIGURE_STEM = "sample_identification_lda"


def leave_worm_out(trials, waveforms):
    """Use the pooled sample library and give every usable stimulus one prediction."""
    candidate_ids = np.sort(trials.strain.unique())
    if len(candidate_ids) != N_SAMPLES:
        raise ValueError(f"Expected {N_SAMPLES} sample IDs, found {len(candidate_ids)}")
    usable = trials.loc[trials.n_observed_coordinates.gt(0)]
    coverage_columns = ["n_observed_neuron_classes", "n_observed_coordinates"]
    predictions = []
    fit_warnings = set()
    with threadpool_limits(limits=1, user_api="blas"):
        for animal, test in usable.groupby(WORM):
            train = usable.drop(index=test.index)
            missing = np.setdiff1d(candidate_ids, train.strain.unique())
            if missing.size:
                raise ValueError(f"Holding out {animal} removed training IDs {missing.tolist()}")

            # Use the same training-only coordinate filter as the genus-restricted LDA.
            train_x = waveforms[train.index]
            observed = np.isfinite(train_x)
            minimum = np.min(train_x, axis=0, where=observed, initial=np.inf)
            maximum = np.max(train_x, axis=0, where=observed, initial=-np.inf)
            columns = maximum - minimum > 1e-8
            test_x = waveforms[test.index][:, columns]
            n_score_coordinates = np.isfinite(test_x).sum(axis=1)
            if not n_score_coordinates.all():
                raise ValueError(f"Some stimuli of {animal} have no usable scoring coordinates")

            state = fit_model(train_x[:, columns], train.strain, MODEL)
            if not np.array_equal(state["classes"], candidate_ids):
                raise ValueError(f"LDA candidates differ from the full sample library for {animal}")
            ranked = rank_predictions(score_model(state, test_x), state["classes"], test.strain)
            result = test[TRIAL].copy()
            result["true_sample_id"] = test.strain
            result["predicted_sample_id"] = ranked.predicted.to_numpy()
            result["correct"] = ranked.correct.to_numpy()
            result[coverage_columns] = test[coverage_columns]
            result["n_candidate_samples"] = len(state["classes"])
            result["n_training_trials"] = len(train)
            result["n_fit_coordinates"] = int(columns.sum())
            result["n_score_coordinates"] = n_score_coordinates
            result["n_lda_top_ties"] = ranked.n_top_ties.to_numpy()
            predictions.append(result)
            fit_warnings.update(state["warnings"])

    scored = pd.concat(predictions).sort_index()
    assert scored.index.is_unique and scored.index.equals(usable.index)
    assert not scored.duplicated(TRIAL).any()
    for message in sorted(fit_warnings):
        print(f"LDA fit warning: {message}")
    return scored


def summarize_samples(scored):
    samples = scored.groupby("true_sample_id").correct.agg(n_test_trials="size", n_correct="sum")
    samples = samples.rename_axis("sample_id").reset_index()
    assert len(samples) == N_SAMPLES
    samples["recall_pct"] = 100 * samples.n_correct / samples.n_test_trials
    samples = samples.sort_values(["recall_pct", "sample_id"]).reset_index(drop=True)
    samples.insert(0, "rank", np.arange(1, len(samples) + 1))
    return samples


def draw_figure(samples, caption, output):
    navy, ink, gray, rust = "#224A73", "#202C38", "#526171", "#A76639"
    style = {
        "font.family": ["Arial", "DejaVu Sans", "sans-serif"],
        "font.size": 12,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#8B98A5",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": gray,
        "ytick.color": gray,
        "svg.fonttype": "none",
        "svg.hashsalt": FIGURE_STEM,
        "savefig.facecolor": "white",
    }
    n_correct, n_trials = samples.n_correct.sum(), samples.n_test_trials.sum()
    accuracy = 100 * n_correct / n_trials
    chance = 100 / len(samples)
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(9.8, 5.5))
        fig.subplots_adjust(left=.112, right=.964, bottom=.147, top=.854)
        fig.text(.112, .925, "Exact sample identification", color=ink, fontsize=18, weight="bold", va="center")
        fig.text(.964, .925, f"{n_correct:,}/{n_trials:,} correct ({accuracy:.2f}%)",
                 color=ink, fontsize=13.1, ha="right", va="center")

        ax.set(xlim=(-1, len(samples) + 2), ylim=(0, 100), xticks=[1, 25, 50, 75, 100, 125, len(samples)],
               yticks=np.arange(0, 101, 20), xlabel="Sample rank", ylabel="Correct identifications (%)")
        ax.xaxis.labelpad = 9
        ax.yaxis.labelpad = 10
        ax.tick_params(length=3.8, width=.75, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5EBF0", linewidth=.7)
        ax.axhline(chance, color=rust, linewidth=1.1, dashes=(4, 2.6), label=f"Uniform guess ({chance:.2f}%)")
        ax.plot(samples["rank"], samples.recall_pct, linestyle="none", marker="o", markersize=3.5,
                markerfacecolor=navy, markeredgewidth=0, clip_on=False, zorder=3)
        ax.legend(loc="upper left", frameon=False, fontsize=11.5, labelcolor=gray, handlelength=2.5)

        fig.savefig(output / f"{FIGURE_STEM}.png", dpi=300, metadata={"Description": caption})
        fig.savefig(output / f"{FIGURE_STEM}.svg", metadata={"Description": caption, "Date": None})
        plt.close(fig)


def main():
    trials, waveforms, _ = load_inputs(ROOT)
    scored = leave_worm_out(trials, waveforms)
    samples = summarize_samples(scored)
    n_correct = int(scored.correct.sum())
    n_worms = len(scored[WORM].drop_duplicates())
    n_recognized = int(samples.n_correct.gt(0).sum())
    caption = (
        f"Exact sample identification for {len(samples)} bacterial samples. LDA with automatic shrinkage "
        "and equal class priors was fitted once per held-out worm using every usable trial from the other worms. "
        "Input was 0–36 s ΔF/F₀ at 1-s intervals in 13 neuron classes. Missing training values were handled using "
        "training-fold means, and held-out scores used observed coordinates only. All 145 sample IDs were "
        f"candidates in each fold. The LDA predicted {n_correct:,} of {len(scored):,} trials correctly "
        f"({100 * n_correct / len(scored):.2f}%) across {n_worms} worms. Each point is the percentage of correct "
        "trials for one sample, ordered from lowest to highest. A total of "
        f"{n_recognized} samples had at least one correct prediction. The dashed line shows the uniform-guess "
        f"rate of {100 / len(samples):.2f}%."
    )
    output = ROOT / "output/sample_identification_lda_145strains"
    output.mkdir(parents=True, exist_ok=True)
    draw_figure(samples, caption, output)
    scored.to_csv(output / "trial_predictions.csv", index=False)
    samples.to_csv(output / "sample_recall.csv", index=False, float_format="%.10g")
    print(caption)
    print(f"{len(trials) - len(scored)} stimuli excluded by QC. "
          f"{scored.n_lda_top_ties.gt(1).sum()} trials tied for the highest LDA score.")
    print(f"Fold coordinate counts: {scored.n_fit_coordinates.min()}–{scored.n_fit_coordinates.max()}. "
          f"Per-trial scoring coordinate counts: {scored.n_score_coordinates.min()}–{scored.n_score_coordinates.max()}.")


if __name__ == "__main__":
    main()
