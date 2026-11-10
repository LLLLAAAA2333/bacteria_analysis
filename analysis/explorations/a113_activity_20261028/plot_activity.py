"""Plot reviewed A113 animal-mean curves, without SNR screening or refitting.

Run from the repository root with .pixi/envs/default/bin/python, or import
plot_activity in a notebook. Input curves are trial-averaged within animal;
the displayed mean and sample SD give each animal equal weight.
"""
from pathlib import Path
import hashlib
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "poster" / "src"))
from poster_analysis.constants import NEURONS

SOURCE = ROOT / "reports/population/exploration_20260929/tables/animal_curves.parquet"
METRICS = ROOT / "poster/data/prepared/responses_unbinned/tables/condition_metrics.csv"
OUTPUT = Path(__file__).resolve().parent
STRAIN = "A113"
TIMES = np.arange(-5, 40)


def plot_activity(curves, *, share_y=True):
    """Input: animal rows indexed by neuron_class; 45 columns (-5..39 s).

    Draw all observed animals, their equal-animal mean and ±1 sample SD.
    share_y=True preserves the same ΔF/F0 scale across all neuron panels.
    """
    fig, axes = plt.subplots(3, 5, figsize=(15.5, 8.8), sharex=True,
                             sharey=share_y)
    panels = axes.ravel()
    summaries = []
    limits = []
    for cell in NEURONS:
        values = curves.xs(cell, level="neuron_class")[list(map(str, TIMES))].to_numpy(float)
        if len(values) < 2 or not np.isfinite(values).all():
            raise ValueError(f"Need at least two complete observed curves: {cell}")
        mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
        summaries.append((cell, values, mean, sd))
        limits.extend([values.min(), values.max(), (mean-sd).min(), (mean+sd).max()])
    lower, upper = min(limits), max(limits)
    margin = .06 * (upper-lower)
    for ax, (cell, values, mean, sd) in zip(panels, summaries):
        ax.axvspan(0, 10, color="#E7C66A", alpha=.15, zorder=0)
        ax.axhline(0, color="#B4BCC2", linewidth=.65, zorder=0)
        ax.axvline(10, color="#A6A6A6", linestyle="--", linewidth=.7, zorder=0)
        ax.fill_between(TIMES, mean-sd, mean+sd, color="#39799C", alpha=.19,
                        linewidth=0, zorder=1)
        ax.plot(TIMES, values.T, color="#929BA2", alpha=.65, linewidth=.75,
                zorder=2)
        ax.plot(TIMES, mean, color="#145F86", linewidth=2.0, zorder=3)
        ax.set_title(f"{cell}  |  n = {len(values)}", fontsize=11, loc="left", pad=5)
        ax.set_xlim(-5, 40)
        ax.set_xticks([0, 10, 20, 30, 40])
        if share_y:
            ax.set_ylim(lower-margin, upper+margin)
        ax.tick_params(axis="both", labelsize=9, length=3)
        # Each visible panel keeps its scale readable, including the last row.
        ax.tick_params(labelleft=True, labelbottom=True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#A6AEB4")
    for ax in panels[len(NEURONS):]:
        ax.axis("off")
    handles = [Line2D([0], [0], color="#929BA2", lw=1, label="Individual animal"),
               Line2D([0], [0], color="#145F86", lw=2, label="Mean"),
               Patch(facecolor="#39799C", alpha=.19, label="Mean ± 1 SD"),
               Patch(facecolor="#E7C66A", alpha=.25, label="Stimulus (0–10 s)")]
    panels[13].legend(handles=handles, loc="center left", frameon=False,
                      fontsize=11, labelspacing=1.1)
    fig.suptitle("A113 | Mean response and animal-to-animal variation", fontsize=16,
                 x=.06, ha="left", y=.985)
    fig.supxlabel("Time from stimulus onset (s)", fontsize=12, y=.015)
    fig.supylabel("ΔF/F₀", fontsize=13, x=.012)
    fig.subplots_adjust(left=.065, right=.99, top=.92, bottom=.075,
                        wspace=.29, hspace=.45)
    return fig, summaries


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    curves = pd.read_parquet(SOURCE).xs(STRAIN, level="sample_id", drop_level=False)
    dates = curves.index.get_level_values("date").unique().tolist()
    if len(dates) != 1:
        raise ValueError("This equal-animal display requires a single recording date")
    if curves.index.has_duplicates:
        raise ValueError("Repeated animal × neuron identities")
    curves.to_csv(OUTPUT / "a113_animal_curves.csv")
    summary_rows = []
    for share_y, name in [(True, "a113_mean_sd"), (False, "a113_mean_sd_local_scale")]:
        fig, summaries = plot_activity(curves, share_y=share_y)
        for suffix in ["png", "pdf", "svg"]:
            fig.savefig(OUTPUT / f"{name}.{suffix}", dpi=180, facecolor="white")
        plt.close(fig)
        if share_y:
            for cell, values, mean, sd in summaries:
                summary_rows.extend(dict(strain=STRAIN, date=dates[0], neuron=cell,
                                         time_s=int(t), n_animals=len(values),
                                         mean=float(m), sd=float(s))
                                    for t, m, s in zip(TIMES, mean, sd))
    pd.DataFrame(summary_rows).to_csv(OUTPUT / "a113_mean_sd.csv", index=False)
    metrics = pd.read_csv(METRICS)
    selected_metrics = metrics.loc[metrics.strain.eq(STRAIN)].copy()
    selected_metrics.to_csv(OUTPUT / "a113_existing_condition_metrics.csv", index=False)
    parameters = dict(strain=STRAIN, recording_date=dates[0],
                      time_s=TIMES.tolist(), units="delta_F_over_F0",
                      sampling_interval_s=1, stimulus_s=[0, 10],
                      n_animals=int(curves.index.get_level_values("worm_key").nunique()),
                      mean="Equal observed animals; each input curve is an existing within-animal trial mean",
                      variability="Sample SD across animal-mean curves, ddof=1; not SEM",
                      snr_screening=False, smoothing=False, missing_imputation=False,
                      source_files={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in [SOURCE, METRICS]},
                      code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUTPUT / "parameters.json").write_text(json.dumps(parameters, indent=2)+"\n")
    print(selected_metrics[["cell", "n_animals", "snr", "status"]].to_string(index=False))
    print("Saved A113 figures and mean/SD tables to", OUTPUT)


if __name__ == "__main__":
    main()
