"""Summarize repetition by strain and neuron class, then draw the meeting figure.

From the project root:
    pixi run python analysis/explorations/response_timing_recurrence_20261203/plot_neuron_repeatability.py

The input is reports/response_template_recurrence/adjacent_pairs.csv, written by
plot_response_template_recurrence.py. Its pairs are already matched by recording
day, worm, strain and tracked cell. Anatomical classes are assigned after pairing.
"""

import numpy as np
import pandas as pd

from plot_response_template_recurrence import CELL_TO_CLASS, CLASSES, DETECTED, ROOT
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


STRATUM = ["neuron_class", "strain"]
INPUT = "reports/response_template_recurrence/adjacent_pairs.csv"


def strain_neuron_metrics(pairs):
    pairs = pairs.assign(neuron_class=pairs["neuron"].map(CELL_TO_CLASS))
    if pairs["neuron_class"].isna().any():
        raise ValueError("Pair table contains a cell without a known neuron class")
    earlier_detected = pairs.loc[pairs["eligible"]].copy()
    earlier_detected["again"] = earlier_detected["next_response_status"].isin(DETECTED)
    redetection = earlier_detected.groupby(STRATUM)["again"].agg(
        redetection_pairs="size", redetected_pairs="sum", redetection_rate="mean",
    )

    matched = pairs.loc[
        pairs["amplitude_eligible"] & pairs["response_status"].eq("template_match")
        & pairs["next_response_status"].eq("template_match")
        & pairs["a"].mul(pairs["next_a"]).gt(0)
    ].copy()
    amplitudes = matched[["a", "next_a"]].abs()
    matched["amplitude_ratio"] = amplitudes.min(axis=1) / amplitudes.max(axis=1)
    # shift_difference_s was set only for two confirmed, same-sign timings.
    shapes = matched.groupby(STRATUM).agg(
        amplitude_pairs=("amplitude_ratio", "size"),
        amplitude_ratio=("amplitude_ratio", "median"),
        timed_pairs=("shift_difference_s", "count"),
        shift_difference_s=("shift_difference_s", "median"),
    )
    # A strain can have measured timing coverage of zero and a missing time median.
    shapes["timed_fraction"] = shapes["timed_pairs"] / shapes["amplitude_pairs"]
    return redetection.join(shapes, how="outer").sort_index()


def class_summary(strata):
    per_neuron = strata.groupby(level="neuron_class")
    redetection = per_neuron["redetection_rate"]
    summary = per_neuron.agg(
        redetection_n=("redetection_rate", "count"),
        redetection_median=("redetection_rate", "median"),
        amplitude_n=("amplitude_ratio", "count"),
        amplitude_median=("amplitude_ratio", "median"),
        shift_n=("shift_difference_s", "count"),
        shift_median_s=("shift_difference_s", "median"),
        timed_mean=("timed_fraction", "mean"),
    )
    summary["redetection_q25"] = redetection.quantile(0.25)
    summary["redetection_q75"] = redetection.quantile(0.75)
    return summary.reindex(CLASSES).sort_values(
        "redetection_median", ascending=False, kind="stable",
    )


def plot_summary(summary):
    ink, dot, muted = "#233743", "#153F5A", "#526979"
    interval = "#7697AD"
    fig = plt.figure(figsize=(12.8, 6.4), facecolor="white")
    bottom, height = 0.16, 0.705
    plot_left, plot_width = 0.221, 0.355
    neuron_x, strain_x = 0.054, 0.159
    ratio_x, ratio_n_x = 0.651, 0.726
    shift_x, timed_x, shift_n_x = 0.798, 0.873, 0.953

    rows = fig.add_axes([0, bottom, 1, height], frameon=False)
    rows.set(xlim=(0, 1), ylim=(len(summary) - 0.5, -0.5))
    rows.set_axis_off()
    for i in range(0, len(summary), 2):
        rows.axhspan(i - 0.5, i + 0.5, xmin=0.039, xmax=0.971, color="#F3F6F8", linewidth=0)
    for i, (neuron, values) in enumerate(summary.iterrows()):
        rows.text(neuron_x, i, neuron, va="center", size=12, weight="bold", color=ink)
        if values.redetection_n > 0:
            rows.text(strain_x, i, f"{values.redetection_n:.0f}", size=11.5, ha="center",
                      va="center", color=muted)
        if pd.notna(values.amplitude_median):
            rows.text(ratio_x, i, f"{values.amplitude_median:.0%}", size=12, weight="bold",
                      ha="center", va="center", color=ink)
            rows.text(ratio_n_x, i, f"n={values.amplitude_n:.0f}", size=10.5, ha="center",
                      va="center", color=muted)
        if pd.notna(values.shift_median_s):
            seconds = f"{values.shift_median_s:.2f}".rstrip("0").rstrip(".")
            rows.text(shift_x, i, f"{seconds} s", size=12, weight="bold",
                      ha="center", va="center", color=ink)
            rows.text(shift_n_x, i, f"n={values.shift_n:.0f}", size=10.5, ha="center",
                      va="center", color=muted)
        if pd.notna(values.timed_mean):
            rows.text(timed_x, i, f"{values.timed_mean:.0%}", size=10.8, ha="center",
                      va="center", color=muted)

    main = fig.add_axes([plot_left, bottom, plot_width, height], sharey=rows, facecolor="none")
    main.spines[["top", "right", "left"]].set_visible(False)
    main.spines["bottom"].set_color("#82929C")
    main.spines["bottom"].set_linewidth(0.8)
    main.set(xlim=(0, 100), xticks=np.arange(0, 101, 25), yticks=[])
    main.set_axisbelow(True)
    main.grid(axis="x", linewidth=0.8, color="#DCE4E9")
    main.tick_params(axis="x", colors=ink, labelsize=11.5, length=3.2)
    y = np.arange(len(summary))
    main.hlines(y, 100 * summary["redetection_q25"], 100 * summary["redetection_q75"],
                color=interval, linewidth=3, zorder=2)
    main.scatter(100 * summary["redetection_median"], y, s=42, color=dot,
                 edgecolors="white", linewidths=0.7, zorder=3)

    head_y, sub_y = 0.944, 0.902
    for x, label, anchor in [
        (neuron_x, "Neuron", "left"), (strain_x, "Strains", "center"),
        (plot_left, "Re-detection (%)", "left"), (0.617, "Amplitude ratio", "left"),
        (0.768, "Shift difference", "left"),
    ]:
        fig.text(x, head_y, label, ha=anchor, va="center", size=14,
                 weight="bold", color=ink)
    fig.text(0.617, sub_y, "Weaker / stronger", va="center", size=10.6, color=muted)
    fig.text(timed_x, sub_y, "Timed", ha="center", va="center", size=10.6, color=muted)

    handles = [
        Line2D([], [], color=dot, marker="o", markersize=6, linestyle="none", label="Median"),
        Line2D([], [], color=interval, linewidth=3, label="25th–75th percentile"),
    ]
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=(plot_left + plot_width / 2, 0.026),
               frameon=False, ncols=2, handlelength=2, columnspacing=1.6,
               fontsize=11, labelcolor=ink)
    return fig


def main():
    pairs = pd.read_csv(ROOT / INPUT, dtype={"date": str, "cell_id": str})
    strata = strain_neuron_metrics(pairs)
    summary = class_summary(strata)
    audit_dir = ROOT / "reports/neuron_repeatability"
    audit_dir.mkdir(parents=True, exist_ok=True)
    strata.to_csv(audit_dir / "strain_neuron_metrics.csv")
    directory = ROOT / "output/neuron_repeatability"
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / "neuron_repeatability"
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "neuron_repeatability", "savefig.bbox": None}):
        fig = plot_summary(summary)
        fig.savefig(stem.with_suffix(".png"), dpi=300)
        fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
        fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
        plt.close(fig)
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
