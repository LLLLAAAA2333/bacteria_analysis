"""Render the prespecified first fold and export observed scores in all four folds.

From the repository root, run:
    pixi run python analysis/explorations/chemical_neural/pls_train_holdout_145strains_20261203/plot_pls_train_holdout.py

The chemical fan supplies the fixed compound list and workbook location. The
original PLS analysis supplies the annotation-to-measurement-group mapping.
Neural scores use signed amplitudes on the fixed templates from 106 strains.
Each export row gives one strain's scores on that fold's training-fitted axes.
"""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT / "poster/src"))

from poster_analysis.chemical_neural_plssvd import correlation, fit_axes, project_axes
from poster_analysis.chemical_neural_unit_comparison import unit_response
from poster_analysis.constants import NEURONS

CHEMICAL_PANEL = Path(__file__).with_name("figure_inputs.json")
AMPLITUDES = PROJECT / "output/phylogeny_neural_measured/strain_amplitudes.csv"
MAPPING = PROJECT / "analysis/explorations/chemical_neural_plssvd_unit_comparison_20261018/feature_metadata.csv"
OUTPUT = PROJECT / "output/pls_train_holdout_145strains"
SEED = 20261027
DISPLAY_FOLD = 1
X = "chemical_pls_score"
Y = "neural_pls_score"


def load_inputs():
    panel = json.loads(CHEMICAL_PANEL.read_text(encoding="utf-8"))
    compounds = panel["compounds"]
    value = "signed_amplitude_delta_f_over_f0"
    recorded = pd.read_csv(AMPLITUDES, usecols=["strain", "neuron_class", value],
                           float_precision="round_trip")
    amplitude = recorded.pivot(index="strain", columns="neuron_class", values=value).sort_index()
    strains = amplitude.index
    if (len(strains) != 145 or set(strains) != set(panel["input_strain_order"])
            or set(amplitude.columns) != set(NEURONS)):
        raise ValueError("Expected the same 145 strains in both inputs and all 13 neuron classes")
    unit, _ = unit_response(amplitude.loc[:, NEURONS])

    workbook, sheet = panel["concentration_source"].rsplit(" / ", 1)
    raw = pd.read_excel(PROJECT / workbook, sheet_name=sheet, usecols=["name", *strains])
    raw["name"] = raw["name"].str.strip()
    concentration = raw.set_index("name", verify_integrity=True).loc[compounds, strains].T.astype(float)
    if (len(set(compounds)) != 154 or not np.isfinite(concentration.to_numpy()).all()
            or not concentration.gt(0).all().all()):
        raise ValueError("Expected 154 unique compounds with positive finite concentrations in all strains")
    metadata = pd.read_csv(MAPPING, usecols=["annotation", "family"], index_col="annotation").loc[compounds]
    if not metadata.index.is_unique or metadata.family.isna().any() or metadata.family.nunique() != 141:
        raise ValueError("Expected a complete mapping of 154 compounds to 141 measurement groups")
    return np.log2(concentration), unit, metadata


def score_folds(log2, unit, metadata):
    partitions = KFold(n_splits=4, shuffle=True, random_state=SEED)
    fold_scores = []
    with threadpool_limits(limits=1):
        for fold, (train, test) in enumerate(partitions.split(log2), start=1):
            state = fit_axes(log2.iloc[train], unit.iloc[train], metadata)
            projected = project_axes(log2, unit, state)
            scores = projected[["x", "y"]].rename(columns={"x": X, "y": Y}).copy()
            scores.index.name = "strain"
            scores.insert(0, "fold", fold)
            scores.insert(1, "split", "training")
            scores.loc[log2.index[test], "split"] = "held_out"
            fold_scores.append(scores.reset_index())
            if fold == DISPLAY_FOLD:
                displayed_slope = state["gamma"]
    return pd.concat(fold_scores, ignore_index=True), displayed_slope


def draw_fold(scores, slope):
    training = scores.loc[scores.split.eq("training")]
    held = scores.loc[scores.split.eq("held_out")]
    ink = "#252B32"

    with plt.rc_context({"font.family": ["Arial", "DejaVu Sans"], "svg.fonttype": "none",
                         "svg.hashsalt": "pls-train-holdout-145", "axes.labelcolor": ink,
                         "axes.labelsize": 17, "axes.labelpad": 9, "text.color": ink}):
        fig, ax = plt.subplots(figsize=(7.4, 5.0), facecolor="white")
        fig.subplots_adjust(left=0.143, right=0.972, bottom=0.151, top=0.964)
        ax.scatter(training[X], training[Y], s=23, color="#C3C8CD", linewidths=0,
                   zorder=1, gid="training-points", label=f"Training ({len(training)})")
        line_x = np.array([training[X].min(), training[X].max()])
        ax.plot(line_x, slope * line_x, color="#777E86", lw=1.15, zorder=2, gid="training-fit")
        ax.scatter(held[X], held[Y], s=42, color="#174775", edgecolors="white", linewidths=0.55,
                   zorder=3, gid="held-out-points", label=f"Held out ({len(held)})")

        ax.set(xlabel="Chemical PLS score", ylabel="Neural PLS score")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set(color="#59636E", linewidth=0.85)
        ax.tick_params(length=4, width=0.8, color="#59636E", labelcolor=ink, labelsize=12, pad=5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.margins(x=0.052, y=0.078)
        ax.legend(loc="upper left", frameon=False, fontsize=13, handletextpad=0.35)

        stem = OUTPUT / f"pls_train_holdout_fold{DISPLAY_FOLD}"
        fig.savefig(stem.with_suffix(".png"), dpi=300)
        fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
        plt.close(fig)


def main():
    scores, slope = score_folds(*load_inputs())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUTPUT / "pls_scores_by_fold.csv", index=False)
    draw_fold(scores.loc[scores.fold.eq(DISPLAY_FOLD)], slope)
    for (fold, split), group in scores.groupby(["fold", "split"], sort=False):
        print(f"Fold {fold}, {split} (n={len(group)}): Pearson r = {correlation(group[X], group[Y]):+.9f}")


if __name__ == "__main__":
    main()
