"""Plot single-stimulus species recall with whole-worm holdout.

From the repository root, run with `pixi run python
analysis/explorations/species_recall_within_genus_20261204/plot_species_recall.py`.
The outputs go to output/species_recall_within_genus_145strains. The input
features are ΔF/F₀, sampled at seconds 0 through 36 after stimulus onset.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "poster/src"))

from poster_analysis.constants import NEURONS
from poster_analysis.strain_trial_methods import fit_model, rank_predictions, score_model


RECORDINGS = (
    "data/106bac.parquet",
    "data/20261123_new/20260624_named_long.parquet",
    "data/20261123_new/20260710_named_long.parquet",
    "data/20261123_new/20260731_named_long.parquet",
    "data/20261123_new/20261123_named_long_v2.parquet",
)
TAXONOMY = "data/GM300_bacteria_species_summary.xlsx"
WORM = ["date", "worm_key"]
TRIAL = [*WORM, "segment_index"]
SIDE = [*TRIAL, "neuron"]
SECONDS = np.arange(37)
SIGNAL = "delta_F_over_F0"
BILATERAL = {neuron + side: neuron for neuron in NEURONS[:9] for side in ("L", "R")}
QC_FLAGS = ["interval_qc", "n_seg_qc", "baseline_qc", "f0_fit_status"]
MODEL = dict(family="observed_lda", feature="full", params={"shrinkage": "auto"})
FIGURE_STEM = "species_recall_within_genus"


def read_recording(path):
    """Use the reviewed pointwise pooling of unambiguous, QC-passing channels."""
    legacy = path.name == "106bac.parquet"
    aliases = ({"stim_name": "stimulus", "time_point": "time_index", "start_time": "onset"}
               if legacy else {"batch_id": "date", "stimulus_onset_index": "onset",
                               "digital_id": "track_id"})
    columns = ["worm_key", "segment_index", "neuron", SIGNAL, *aliases]
    columns += ["date"] if legacy else [
        "stimulus", "time_index", "time_s", "output_sampling_rate_hz", "id_source", *QC_FLAGS]
    frame = pd.read_parquet(path, columns=columns).rename(columns=aliases)
    if not legacy and not (frame.output_sampling_rate_hz.eq(1).all()
                           and frame.time_s.eq(frame.time_index).all()):
        raise ValueError(f"Unexpected time grid in {path.name}")
    frame[WORM] = frame[WORM].astype(str)
    frame["strain"] = frame.stimulus.str.extract(r"^(A\d{3}) stationary$", expand=False)
    assert not legacy or frame.strain.notna().all()
    frame = frame.dropna(subset=["strain"]).copy()
    trials = frame[[*TRIAL, "strain"]].drop_duplicates()
    assert not trials.duplicated(TRIAL).any()
    frame["neuron"] = frame.neuron.astype(str)
    frame["neuron_class"] = frame.neuron.replace(BILATERAL)
    frame = frame.loc[frame.neuron_class.isin(NEURONS)].copy()
    frame["relative_s"] = frame.time_index - frame.onset
    keep = np.isfinite(frame[SIGNAL]) & frame.relative_s.between(SECONDS[0], SECONDS[-1])
    if legacy:
        assert not frame.duplicated([*SIDE, "relative_s"]).any()
    else:
        assert not frame.duplicated([*TRIAL, "track_id", "relative_s"]).any()
        channels = frame[[*SIDE, "track_id"]].drop_duplicates()
        duplicates = channels.loc[channels.duplicated(SIDE, keep=False), SIDE].drop_duplicates()
        duplicate_label = pd.MultiIndex.from_frame(frame[SIDE]).isin(pd.MultiIndex.from_frame(duplicates))
        awc_subtype = frame.neuron.isin(["AWCON", "AWCOFF"])
        # A duplicate side is ambiguous. Manually assigned AWC labels name subtypes,
        # so two tracks of the same AWC subtype contribute to its pointwise mean.
        assert frame.loc[duplicate_label & awc_subtype, "id_source"].eq("manual").all()
        keep &= frame[QC_FLAGS].eq("ok").all(axis=1)
        keep &= ~(duplicate_label & ~awc_subtype)
    sample_keys = [*TRIAL, "neuron_class", "relative_s"]
    good = frame.loc[keep, [*sample_keys, SIGNAL]].copy()
    good[SIGNAL] = good[SIGNAL].astype("float64")
    points = good.groupby(sample_keys, observed=True)[SIGNAL]
    assert points.size().le(2).all()
    curves = points.mean().unstack("relative_s").reindex(columns=SECONDS)
    return trials, curves


def load_inputs(root):
    recordings = [read_recording(root / path) for path in RECORDINGS]
    trials = pd.concat([trials for trials, _ in recordings]).sort_values(TRIAL).reset_index(drop=True)
    assert not trials.duplicated(TRIAL).any()
    taxonomy = pd.read_excel(root / TAXONOMY, sheet_name="Axxx_species_mapping",
                             usecols=["AID", "genus_clean", "species_clean", "QC_flag"])
    taxonomy = taxonomy.set_index("AID", verify_integrity=True).rename(
        columns={"genus_clean": "genus", "species_clean": "true_species", "QC_flag": "true_taxonomy_qc_flag"})
    trials = trials.join(taxonomy, on="strain", validate="many_to_one")
    assert trials[["genus", "true_species"]].notna().all().all()
    trials["animal_id"] = trials.date + "|" + trials.worm_key

    curves = pd.concat([curves for _, curves in recordings], verify_integrity=True)
    trial_rows = pd.MultiIndex.from_frame(trials[TRIAL]).get_indexer(curves.index.droplevel("neuron_class"))
    neuron_columns = pd.Index(NEURONS).get_indexer(curves.index.get_level_values("neuron_class"))
    assert (trial_rows >= 0).all() and (neuron_columns >= 0).all()
    raw = np.full((len(trials), len(NEURONS), len(SECONDS)), np.nan)
    raw[trial_rows, neuron_columns] = curves.to_numpy(float)
    trials["n_observed_neuron_classes"] = np.isfinite(raw).any(axis=2).sum(axis=1)
    trials["n_observed_coordinates"] = np.isfinite(raw).sum(axis=(1, 2))
    return trials, raw.reshape(len(trials), -1), taxonomy


def leave_worm_out(candidates, x, taxonomy):
    """One prediction per usable stimulus, with fold-level candidate and date audits."""
    usable = candidates.loc[candidates.n_observed_coordinates.gt(0)]
    predictions = []
    with threadpool_limits(limits=1, user_api="blas"):
        for genus, pool in usable.groupby("genus"):
            for animal, test in pool.groupby("animal_id"):
                train = pool.loc[pool.animal_id.ne(animal)]
                assert not set(train.animal_id) & set(test.animal_id)
                train_x = x[train.index]
                observed = np.isfinite(train_x)
                train_min = np.min(train_x, axis=0, where=observed, initial=np.inf)
                train_max = np.max(train_x, axis=0, where=observed, initial=-np.inf)
                coordinates = train_max - train_min > 1e-8
                test_x = x[test.index][:, coordinates]
                assert np.isfinite(test_x).any(axis=1).all()
                assert train.strain.nunique() > 1 and test.strain.isin(train.strain).all()
                state = fit_model(train_x[:, coordinates], train.strain, MODEL)
                strains = state["classes"]
                species = sorted(taxonomy.loc[strains, "true_species"].unique())
                ranked = rank_predictions(score_model(state, test_x), strains, test.strain)

                # Count individual stimuli from the same training fold and date.
                same_day = train.loc[train.date.eq(test.date.iloc[0])]
                frequencies = same_day.groupby("true_species", sort=True).size()
                if frequencies.empty:
                    raise ValueError(f"No same-date training trials for {genus}, {animal}")
                modes = frequencies.index[frequencies.eq(frequencies.max())]

                result = test.rename(columns={"strain": "true_strain"}).copy()
                result["predicted_strain"] = ranked.predicted.to_numpy()
                result["predicted_species"] = result.predicted_strain.map(taxonomy.true_species)
                result["predicted_taxonomy_qc_flag"] = result.predicted_strain.map(taxonomy.true_taxonomy_qc_flag)
                result["species_correct"] = result.true_species.eq(result.predicted_species).astype(int)
                result["n_lda_top_ties"] = ranked.n_top_ties.to_numpy()
                result["n_fit_coordinates"] = np.count_nonzero(coordinates)
                result["n_candidate_strains"] = len(strains)
                result["n_candidate_species"] = len(species)
                result["candidate_strains"] = " | ".join(strains)
                result["candidate_species"] = " | ".join(species)
                result["uniform_guess_pct"] = 100 / len(species)
                result["date_baseline_species"] = modes[0]
                result["date_baseline_correct"] = result.true_species.eq(modes[0]).astype(int)
                result["n_date_train_trials"] = len(same_day)
                result["n_date_train_worms"] = same_day.animal_id.nunique()
                result["date_baseline_modal_species"] = " | ".join(modes)
                predictions.append(result)

    scored = pd.concat(predictions).sort_index()
    assert scored.index.is_unique and scored.index.equals(usable.index)
    return scored


def summarize_species(scored, candidates):
    strata = ["genus", "true_species"]
    # The per-trial CSV retains the actual training candidate sets in every fold.
    folds = scored.drop_duplicates(["genus", "animal_id"])
    differing_sets = folds.groupby("genus").candidate_species.nunique().gt(1)
    print(f"Checked {len(folds)} genus-by-worm fits. Genera with changing species sets: "
          f"{differing_sets[differing_sets].index.tolist()}")
    by_species = scored.groupby(strata)
    assert by_species.n_candidate_species.nunique().eq(1).all(), "Candidate count varies within a species"
    species = by_species.agg(
        n_candidate_species=("n_candidate_species", "first"), n_test_worms=("animal_id", "nunique"),
        n_test_trials=("species_correct", "size"), n_correct=("species_correct", "sum"),
        uniform_guess_pct=("uniform_guess_pct", "mean"), n_date_baseline_correct=("date_baseline_correct", "sum"),
    )
    species["n_candidate_trials_before_qc"] = candidates.groupby(strata).size()
    species["recall_pct"] = 100 * species.n_correct / species.n_test_trials
    species["date_baseline_recall_pct"] = 100 * species.n_date_baseline_correct / species.n_test_trials
    species["above_uniform_guess"] = species.n_correct * species.n_candidate_species > species.n_test_trials
    columns = ["n_candidate_species", "n_test_worms", "n_test_trials", "n_correct", "recall_pct",
               "uniform_guess_pct", "above_uniform_guess", "n_candidate_trials_before_qc",
               "n_date_baseline_correct", "date_baseline_recall_pct"]
    return species[columns].reset_index().sort_values(["n_candidate_species", "genus", "true_species"])


def spread_points(ax, recalls):
    """Place markers center-out, in physical units, without changing their y values."""
    ax.figure.canvas.draw()
    xy = ax.transData.transform([(0, 0), (1, 1)])
    dx, dy = (9.0 * ax.figure.dpi / 72) / (xy[1] - xy[0])
    placed = []
    offsets = pd.Series(index=recalls.index, dtype=float)
    slots = sorted(range(-len(recalls), len(recalls) + 1), key=abs)
    for row, recall in recalls.sort_values(kind="stable").items():
        occupied = {slot for slot, y in placed if recall - y < dy}
        slot = next(slot for slot in slots if slot not in occupied)
        placed.append((slot, recall))
        offsets.loc[row] = slot * dx
    return offsets


def draw_figure(species, caption, output):
    navy, gray = "#224A73", "#6D7680"
    style = {
        "font.family": ["Arial", "DejaVu Sans", "sans-serif"], "font.size": 12, "axes.labelsize": 14,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#697581",
        "axes.labelcolor": "#1D2733", "xtick.color": "#36414D", "ytick.color": "#36414D",
        "svg.fonttype": "none", "svg.hashsalt": FIGURE_STEM, "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(7.8, 4.8))
        fig.subplots_adjust(left=.129, right=.969, bottom=.165, top=.872)
        groups = species.groupby("n_candidate_species", sort=True)
        counts = list(groups.groups)
        ax.set(xlim=(-.5, len(counts) - .5), ylim=(-4, 104),
               xticks=np.arange(len(counts)), xticklabels=counts, yticks=np.arange(0, 101, 25),
               xlabel="Candidate species within genus", ylabel="Species recall (%)")
        ax.xaxis.labelpad = 10
        ax.yaxis.labelpad = 9
        ax.tick_params(length=3.5, width=.75, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E4E9EE", lw=.7)
        legend = [
            Line2D([], [], color=navy, marker="o", markersize=6.3, ls="none", label="Species"),
            Line2D([], [], color=gray, linewidth=2, solid_capstyle="round", label="Uniform guess"),
        ]
        ax.legend(handles=legend, loc="lower left", bbox_to_anchor=(0, 1.024), ncol=2,
                  frameon=False, handlelength=1.5, columnspacing=1.6, borderaxespad=0, fontsize=11)
        for column, (n_candidates, group) in enumerate(groups):
            chance = group.uniform_guess_pct.to_numpy()
            np.testing.assert_allclose(chance, 100 / n_candidates)
            ax.plot([column - .30, column + .30], [chance[0]] * 2, color=gray,
                    linewidth=2, solid_capstyle="round", zorder=2)
            offsets = spread_points(ax, group.recall_pct)
            assert offsets.abs().max() < .45
            species.loc[group.index, "plot_x_offset"] = offsets
            ax.scatter(column + offsets, group.recall_pct, s=49, color=navy,
                       edgecolors="white", linewidths=.65, zorder=3)
        fig.savefig(output / f"{FIGURE_STEM}.png", dpi=300, metadata={"Description": caption})
        fig.savefig(output / f"{FIGURE_STEM}.svg", metadata={"Description": caption, "Date": None})
        plt.close(fig)


def main():
    trials, x, taxonomy = load_inputs(ROOT)
    genus_sizes = trials.groupby("genus").true_species.nunique()
    candidates = trials.loc[trials.genus.map(genus_sizes).ge(2)]
    scored = leave_worm_out(candidates, x, taxonomy)
    species = summarize_species(scored, candidates)
    n_test, n_correct = len(scored), int(scored.species_correct.sum())
    n_worms, n_genera = scored.animal_id.nunique(), scored.genus.nunique()
    base_correct = int(scored.date_baseline_correct.sum())
    caption = (
        f"Single-stimulus species identification with known genus. Each point shows the recall of one "
        f"species from a library of {trials.strain.nunique()} strains recorded over {trials.date.nunique()} days. "
        f"Within each genus, LDA with automatic shrinkage used 1-s ΔF/F₀ readings at 0–36 s from 13 neuron classes to rank "
        f"strains, using only observed test coordinates. All trials from the test worm were held out together. "
        f"True and predicted strains were scored by species. The analysis covers {n_test:,} of {len(candidates):,} "
        f"candidate trials from {n_worms} worms, {len(species)} species and {n_genera} genera. Gray bars show "
        f"the expected recall from guessing uniformly among the candidate species in the training fold. "
        f"On the same test trials, the recording-date baseline chose the most frequent species among "
        f"QC-passing, same-date, same-genus training trials (alphabetical ties) and scored {base_correct:,}/{n_test:,} "
        f"({100 * base_correct / n_test:.1f}%), with {species.date_baseline_recall_pct.mean():.1f}% mean species recall."
    )
    output = ROOT / "output/species_recall_within_genus_145strains"
    output.mkdir(parents=True, exist_ok=True)
    draw_figure(species, caption, output)
    scored.to_csv(output / "trial_predictions.csv", index=False)
    species.rename(columns={"true_species": "species_clean"}).to_csv(output / "species_recall.csv", index=False)
    print(f"{trials.strain.nunique()} strains, {trials.date.nunique()} dates, {trials.animal_id.nunique()} worms, "
          f"{len(trials):,} bacterial trials before QC")
    print(f"LDA: {n_correct:,}/{n_test:,} correct ({100 * n_correct / n_test:.2f}%), "
          f"{species.recall_pct.mean():.2f}% mean species recall, "
          f"{species.above_uniform_guess.sum()}/{len(species)} species above uniform guess")
    print("Excluded candidate trials by date:", candidates.loc[~candidates.index.isin(scored.index)].date.value_counts().to_dict())
    print(caption)


if __name__ == "__main__":
    main()
