"""Reproduce the three-panel repeated-stimulus figure from the repository root.

    pixi run python analysis/explorations/response_timing_recurrence_20261203/plot_response_template_recurrence.py

Inputs are the five recorded Parquets used by plot_response_timing_recurrence.py
and the saved poster 1-s templates. Outputs go to output/response_template_recurrence
and trial/pair audits to reports/response_template_recurrence.
"""

from pathlib import Path
from textwrap import fill

import numpy as np
import pandas as pd

from bacteria_analysis.response_structure_data import BILATERAL, CLASSES
from plot_response_timing_recurrence import (
    ROOT, BASELINE, AMPLITUDE_FLOOR, LAST_RESPONSE_S, NOISE_MULTIPLIER,
    PREFERRED_DATE, REPEATS, SESSION, SMOOTH_POINTS, TRACE, build_occurrences,
    detect_responses, load_recordings, pair_in_stimulus_order, recurrence,
)
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


TEMPLATE_TABLE = Path("poster/data/prepared/responses_unbinned/tables/templates.csv")
TEMPLATE_TIMES = np.arange(40)
RECORD_TIMES = np.arange(-5, 40)
MAX_SHIFT_S = 5  # Half of the nominal 10-s stimulus; 1-s recording grid.
# Prefer zero, then smaller absolute shifts, when the objective is tied.
SHIFTS = np.array([0, *[lag for k in range(1, MAX_SHIFT_S + 1) for lag in (-k, k)]])
FIT_TIMES = TEMPLATE_TIMES[MAX_SHIFT_S:-MAX_SHIFT_S]
MIN_EXPLAINED_ENERGY = 0.50
EXAMPLE_DELAY_S = 2
EXAMPLE_AMPLITUDE_DROP = 0.05
READOUT_DELTA_S = 2
AMPLITUDE_LINEAR_WIDTH = 0.2
AMPLITUDE_BINS = 76
DETECTED = ("template_match", "template_mismatch")
CELL_TO_CLASS = {**{name: name for name in CLASSES},
                 **{side: name for name, sides in BILATERAL.items() for side in sides}}


def load_templates(root):
    source = pd.read_csv(root / TEMPLATE_TABLE)
    templates = source.pivot(index="cell", columns="time_s", values="template").sort_index(axis=1)
    if (set(templates.index) != set(CLASSES) or not source["identified"].eq(True).all()
            or not np.array_equal(templates.columns, TEMPLATE_TIMES)):
        raise ValueError("Expected the 13 identified poster templates on the original 0–39 s grid")
    values = templates.to_numpy()
    largest = values[np.arange(len(values)), np.abs(values).argmax(axis=1)]
    if not np.allclose(np.mean(values ** 2, axis=1), 1.0) or (largest <= 0).any():
        raise ValueError("Poster template scale or polarity has changed")
    return templates


def project_shifts(values, template, baseline_var):
    """Fit every candidate to the same unaltered observations.

    This is the origin-constrained projection in strain_identification.make_features
    applied to each shifted template on the common overlap. The full template's
    polarity and RMS scale are kept.
    """
    design = template[FIT_TIMES[None, :] - SHIFTS[:, None]]
    template_energy = np.sum(design ** 2, axis=1)
    dot = values @ design.T
    coefficients = dot / template_energy
    trace_energy = np.sum(values ** 2, axis=1)
    rss = np.maximum(0, trace_energy[:, None] - dot * coefficients)
    best = rss.argmin(axis=1)
    rows = np.arange(len(values))
    best_rss = rss[rows, best]
    explained = np.divide(trace_energy - best_rss, trace_energy,
                          out=np.zeros_like(trace_energy), where=trace_energy > 0)
    # Compare competing shifts at the noise scale. Conditional on a candidate
    # shift, only its amplitude is fitted on the common window.
    tolerance = np.maximum(best_rss / (len(FIT_TIMES) - 1), baseline_var)
    tolerance += 8 * np.finfo(float).eps * trace_energy  # Round-off in the RSS difference.
    near = rss - best_rss[:, None] <= tolerance[:, None]
    return {
        "a": coefficients[rows, best],
        "tau_s": SHIFTS[best],
        "explained_energy": explained,
        "residual_rms": np.sqrt(best_rss / len(FIT_TIMES)),
        "near_shifts": near.sum(axis=1),
    }


def fit_trials(raw, qc, cells, templates):
    # Map cell labels to classes for the fit and retain the original tracked IDs
    # for the repeat sequence. No averaging across physical cells or trials.
    cell_keys = [*SESSION, "cell_id"]
    metadata = raw.index.to_frame(index=False).merge(
        cells[[*cell_keys, "neuron_class"]], on=cell_keys, how="left",
        validate="many_to_one",
    )
    modeled = metadata["neuron_class"].notna().to_numpy()
    raw = raw.loc[modeled]
    events = detect_responses(raw, qc.loc[raw.index]).set_index(TRACE)
    finite = np.isfinite(raw.reindex(columns=FIT_TIMES).to_numpy()).all(axis=1)
    events.loc[events["record_status"].eq("usable") & ~finite, "record_status"] = "incomplete"
    usable = events["record_status"].eq("usable")
    fitted = events[["record_status", "threshold"]].copy()
    fitted["baseline_sd"] = raw[BASELINE].std(axis=1).where(usable)
    classes = metadata.loc[modeled, "neuron_class"].to_numpy()
    for name, template in templates.iterrows():
        selected = usable.to_numpy() & (classes == name)
        variance = fitted.loc[selected, "baseline_sd"].to_numpy() ** 2
        estimates = project_shifts(raw.loc[selected, FIT_TIMES].to_numpy(), template.to_numpy(), variance)
        for key, column in estimates.items():
            fitted.loc[selected, key] = column

    detected = usable & events["sign"].abs().eq(1)
    matched = fitted["explained_energy"].ge(MIN_EXPLAINED_ENERGY)
    boundary = fitted["tau_s"].abs().eq(MAX_SHIFT_S)
    ambiguous = fitted["near_shifts"].gt(1)
    fitted["response_status"] = np.select(
        [~usable, ~detected, ~matched],
        ["unusable", "not_detected", "template_mismatch"], default="template_match",
    )
    fitted["tau_status"] = np.select(
        [~usable, ~detected, ~matched, boundary, ambiguous],
        ["unusable", "not_detected", "template_mismatch", "boundary", "ambiguous"],
        default="confirmed",
    )
    return fitted.reset_index()


def classify_pairs(occurrences):
    fields = ["record_status", "response_status", "a", "tau_s", "tau_status"]
    pairs = pair_in_stimulus_order(occurrences, fields)
    same_run = pairs["sequence_run"].eq(pairs["next_sequence_run"])
    usable = pairs["record_status"].eq("usable") & pairs["next_record_status"].eq("usable")
    pairs["amplitude_eligible"] = same_run & usable
    first_detected = pairs["response_status"].isin(DETECTED)
    next_detected = pairs["next_response_status"].isin(DETECTED)
    pairs["eligible"] = pairs["amplitude_eligible"] & first_detected
    both_confirmed = pairs["tau_status"].eq("confirmed") & pairs["next_tau_status"].eq("confirmed")
    same_sign = np.sign(pairs["a"]).eq(np.sign(pairs["next_a"]))
    confirmed_repeat = pairs["eligible"] & next_detected & both_confirmed & same_sign
    pairs["shift_change_s"] = pairs["next_tau_s"].sub(pairs["tau_s"]).where(
        pairs["eligible"] & next_detected & both_confirmed
    )
    pairs["shift_difference_s"] = pairs["shift_change_s"].abs().where(confirmed_repeat)
    pairs["timing_outcome"] = np.select(
        [~same_run, ~usable, ~first_detected, ~next_detected, ~both_confirmed, confirmed_repeat],
        ["unverified_order", "unusable_record", "first_not_detected", "next_not_detected",
         "uncertain_shift", "confirmed_same_sign"],
        default="confirmed_opposite_sign",
    )
    return pairs.drop(columns=["sequence_run", "next_sequence_run"])


def choose_example(occurrences, raw, templates):
    """The first fully measured quartet showing weakening, delay and a poor fit."""
    ranked = occurrences.assign(preferred=occurrences["date"].ne(PREFERRED_DATE))
    keys = ["preferred", *REPEATS[:-1], "neuron", "cell_id", "sequence_run"]
    for _, group in ranked.groupby(keys, sort=True):
        for start in range(len(group) - 3):
            four = group.iloc[start:start + 4]
            if (not four["record_status"].eq("usable").all()
                    or not four["response_status"].eq("template_mismatch").any()):
                continue
            confirmed = four["tau_status"].eq("confirmed").to_numpy()
            a = four["a"].to_numpy()
            tau = four["tau_s"].to_numpy()
            illustrative = (
                confirmed[:-1] & confirmed[1:] & (np.sign(a[:-1]) == np.sign(a[1:]))
                & (np.diff(tau) >= EXAMPLE_DELAY_S)
                & (-np.diff(np.abs(a)) >= EXAMPLE_AMPLITUDE_DROP)
            )
            if illustrative.any():
                observed = raw.loc[pd.MultiIndex.from_frame(four[TRACE]), RECORD_TIMES]
                if np.isfinite(observed.to_numpy()).all():
                    template = templates.loc[four["neuron_class"].iloc[0]].to_numpy()
                    fit = a[:, None] * template[FIT_TIMES[None, :] - tau.astype(int)[:, None]]
                    return four, observed, fit
    raise ValueError("No fully recorded quartet meets the example selection rule")


def analyze(root):
    templates = load_templates(root)
    trials, cells, raw, qc = load_recordings(root)
    cells["neuron_class"] = cells["neuron"].map(CELL_TO_CLASS)
    modeled_cells = cells.dropna(subset=["neuron_class"])
    fits = fit_trials(raw, qc, modeled_cells, templates)
    occurrences = build_occurrences(trials, modeled_cells, fits)
    pairs = classify_pairs(occurrences)
    rates = recurrence(pairs, last_delta_s=2 * MAX_SHIFT_S, difference_col="shift_difference_s")
    example, observed, example_fit = choose_example(occurrences, raw, templates)
    return trials, occurrences, pairs, rates, example, observed, example_fit


def equal_strain_weights(paired):
    counts = paired.groupby("strain")["a"].transform("size")
    return 1 / (paired["strain"].nunique() * counts)


def amplitude_grid(paired):
    x, y = paired[["a", "next_a"]].to_numpy().T
    limit = np.ceil(np.abs([x, y]).max())
    # Equally spaced display bins on both axes, with zero as a bin boundary.
    width = AMPLITUDE_LINEAR_WIDTH
    steps = np.linspace(0, np.arcsinh(limit / width), AMPLITUDE_BINS // 2 + 1)
    half = np.sinh(steps) * width
    half[-1] = limit
    edges = np.r_[-half[:0:-1], half]
    counts, _, _ = np.histogram2d(x, y, bins=[edges, edges],
                                   weights=100 * equal_strain_weights(paired))
    return edges, counts.T


def matched_amplitudes(paired):
    matched = paired.loc[paired["response_status"].eq("template_match")
                        & paired["next_response_status"].eq("template_match")].copy()
    matched["difference"] = matched["next_a"].sub(matched["a"]).abs()
    ordered = matched.sort_values("difference")
    weights = equal_strain_weights(ordered)
    same_direction = weights.loc[ordered["a"].mul(ordered["next_a"]).gt(0)].sum()
    median_difference = ordered.loc[weights.cumsum().ge(0.5), "difference"].iloc[0]
    return matched, same_direction, median_difference


def make_caption(example, trials, pairs, rates):
    first = example.iloc[0]
    date = pd.Timestamp(first["date"]).strftime("%d %b %Y")
    segments = ", ".join(example["segment_index"].astype(str))
    n_strains = trials["strain"].nunique()
    amplitude_pairs = pairs.loc[pairs["amplitude_eligible"]]
    time_pairs = pairs.loc[pairs["eligible"]]
    status = pairs["timing_outcome"].value_counts()
    matched, same_direction, median_difference = matched_amplitudes(amplitude_pairs)
    return [
        f"a  {date}, strain {first['strain']}, worm {first['worm_key']}, "
        f"{first['neuron']} (cell ID {first['cell_id']}), segments {segments}. One strain and three "
        "adjacent pairs. The first complete quartet, prioritizing 23 Nov then sorting by date, "
        "worm, strain, cell label, ID and segment, included one or more template mismatches and two "
        f"adjacent confirmed same-sign responses with a delay ≥ {EXAMPLE_DELAY_S} s and a drop in |a| "
        f"≥ {EXAMPLE_AMPLITUDE_DROP:g} ΔF/F₀. Fits are drawn over the scoring window.",
        f"b  {len(amplitude_pairs):,} adjacent pairs with two usable traces from "
        f"{amplitude_pairs['strain'].nunique()} of {n_strains} strains. Each strain contributes equal "
        "weight. The dashed line marks equal amplitudes. Both axes use the same asinh scale "
        f"(linear width {AMPLITUDE_LINEAR_WIDTH:g} ΔF/F₀). All usable projections "
        "enter the bins, including nondetections and poor fits. Among "
        f"{len(matched):,} pairs with two detectable, template-matched responses, {same_direction:.1%} "
        f"had the same coefficient sign and median |a₂ − a₁| was {median_difference:.3f} ΔF/F₀ "
        "with equal strain weight.",
        f"c  {len(time_pairs):,} pairs from {len(rates)} of {n_strains} strains and "
        f"{len(time_pairs[SESSION].drop_duplicates())} worms across {time_pairs['date'].nunique()} "
        "recording days had two usable traces and a detectable first response. The numerator requires "
        "two confirmed shifts, matching coefficient signs and |τ₂ − τ₁| ≤ Δ. "
        f"{status.get('next_not_detected', 0):,} second-trial nondetections and "
        f"{status.get('confirmed_opposite_sign', 0):,} opposite-sign pairs with confirmed "
        "shifts remain in the denominator. "
        f"Among pairs with two detections, {status.get('uncertain_shift', 0):,} had an unresolved shift. "
        f"The mean at Δ\u00a0=\u00a0{READOUT_DELTA_S}\u00a0s was {rates[READOUT_DELTA_S].mean():.1%}. "
        "The band spans strain percentiles 25–75.",
        f"Fits used the fixed 1-s poster templates for {len(CLASSES)} classes from the original 106 strains "
        "(RMS = 1, largest absolute sample positive). Each tracked cell was fitted separately. "
        "The search minimized the residual sum of squares (RSS) over "
        f"integer shifts from −{MAX_SHIFT_S} to +{MAX_SHIFT_S} s on the same "
        f"{FIT_TIMES[0]}–{FIT_TIMES[-1]} s samples. Positive τ denotes a delay. Detection used a centered "
        f"{SMOOTH_POINTS}-sample mean and a local peak/trough in 0–{LAST_RESPONSE_S} s from onset, with "
        f"absolute departure from baseline ≥ max({AMPLITUDE_FLOOR:g} ΔF/F₀, {NOISE_MULTIPLIER} × "
        "prestimulus SD). Timing required ≥ "
        f"{MIN_EXPLAINED_ENERGY:.0%} of trace energy explained and a unique interior optimum. A competing "
        "shift was indistinguishable when its RSS increase was at most the larger of the five-sample "
        f"prestimulus variance and best RSS/{len(FIT_TIMES) - 1}. Usable traces passed available QC and "
        f"had complete −5 to {FIT_TIMES[-1]} s coverage. The audit lists "
        f"{status.get('unusable_record', 0):,} pairs with unusable records and "
        f"{status.get('unverified_order', 0):,} candidates spanning unlabeled segments.",
    ]


def plot_figure(example, observed, fit, edges, density, rates, caption=()):
    ink, muted, accent = "#233642", "#506571", "#AE4C29"
    stimulus, line, band = "#ECEFF1", "#143F5A", "#C9DBE8"
    width, chart_height = 17.15, 5.55
    notes = "\n\n".join(fill(p, width=183) for p in caption)
    notes_height = 0.36 + 0.18 * len(notes.splitlines()) if notes else 0
    height = chart_height + notes_height
    fig = plt.figure(figsize=(width, height), facecolor="white")

    def fy(y):
        return (notes_height + y * chart_height) / height

    a_x, a_w = 0.061, 0.238
    b_x, c_x, c_w = 0.413, 0.708, 0.265
    bottom, top, gutter = 0.158, 0.819, 0.024
    b_w = (top - bottom) * chart_height / width
    strip_h = (top - bottom - 3 * gutter) / 4
    stacked = []
    for i in range(4):
        y = top - (i + 1) * strip_h - i * gutter
        stacked.append(fig.add_axes(
            [a_x, fy(y), a_w, fy(y + strip_h) - fy(y)],
            sharex=stacked[0] if stacked else None,
            sharey=stacked[0] if stacked else None,
        ))
    b = fig.add_axes([b_x, fy(bottom), b_w, fy(top) - fy(bottom)])
    c = fig.add_axes([c_x, fy(bottom), c_w, fy(top) - fy(bottom)])
    for panel, x, title in [("a", a_x, "Four repeat trials"), ("b", b_x, "Paired amplitudes"),
                            ("c", c_x, "Timing recurrence")]:
        fig.text(x - 0.029, fy(0.941), panel, weight="bold", fontsize=18, color=ink, va="center")
        fig.text(x, fy(0.941), title, weight="bold", fontsize=17, color=ink, va="center")
    for ax in [*stacked, b, c]:
        ax.spines[["top", "right"]].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color(muted)
            ax.spines[side].set_linewidth(0.8)
        ax.tick_params(axis="both", which="major", labelsize=11, colors=ink, length=3.5)

    waveforms = observed.to_numpy()
    low, high = min(0, waveforms.min(), fit.min()), max(0, waveforms.max(), fit.max())
    pad = 0.09 * (high - low)
    yticks = MaxNLocator(nbins=3).tick_values(low, high)
    stacked[0].set_yticks(yticks[(low < yticks) & (yticks < high)])
    stacked[0].set_ylim(low - pad, high + pad)
    stacked[0].set_xticks([-5, 0, 10, 20, 30, 40])
    stacked[0].set_xlim(-5.2, 40)
    fit_dash = (0, (4, 2))
    for i, (ax, row, trace, fitted) in enumerate(
        zip(stacked, example.itertuples(), waveforms, fit), start=1
    ):
        ax.axvspan(0, row.stimulus_duration_s, color=stimulus, linewidth=0, zorder=0)
        ax.axhline(0, color="#A6B2B8", linewidth=0.75, linestyle=(0, (3, 2)), zorder=1)
        ax.plot(observed.columns, trace, color=ink, linewidth=1.65, zorder=2)
        ax.plot(FIT_TIMES, fitted, color=accent, linewidth=1.85, linestyle=fit_dash, zorder=3)
        if row.tau_status == "confirmed":
            state = f"τ = {row.tau_s:+.0f} s".replace("-", "−")
        else:
            state = {"template_mismatch": "Poor fit", "not_detected": "Undetected"}.get(
                row.tau_status, "τ uncertain"
            )
        ax.text(1.025, 0.74, f"Trial {i}", transform=ax.transAxes, fontsize=10.5,
                weight="bold", va="center", color=ink)
        ax.text(1.025, 0.28, f"a = {row.a:+.2f}\n{state}".replace("-", "−"),
                transform=ax.transAxes, fontsize=10.5, va="center", linespacing=1.23, color=muted)
        if i < len(stacked):
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="x", bottom=False, labelbottom=False)
    stacked[0].legend(
        handles=[Line2D([], [], color=ink, lw=1.65, label="Measured"),
                 Line2D([], [], color=accent, lw=1.85, linestyle=fit_dash, label="Fit"),
                 Patch(facecolor=stimulus, edgecolor="none", label="Stimulus")],
        loc="lower left", bbox_to_anchor=(-0.012, 1.13), ncols=3, frameon=False,
        fontsize=11, handlelength=1.65, columnspacing=1.2, labelcolor=ink,
    )
    fig.text(0.020, fy((top + bottom) / 2), "ΔF/F₀", size=14,
             rotation=90, ha="center", va="center", color=ink)
    stacked[-1].set_xlabel("Time from stimulus onset (s)", size=13, color=ink, labelpad=8)

    palette = LinearSegmentedColormap.from_list(
        "amplitude", ["#E6EEF3", "#B6CEDD", "#6B9DB5", "#376C88", "#143F5A"]
    )
    positive = density[density > 0]
    lo = 10.0 ** np.floor(np.log10(positive.min()))
    hi = 10.0 ** np.ceil(np.log10(positive.max()))
    mesh = b.pcolormesh(edges, edges, np.ma.masked_equal(density, 0),
                        norm=LogNorm(lo, hi), cmap=palette, shading="flat", antialiased=False)
    axis_scale = dict(linear_width=AMPLITUDE_LINEAR_WIDTH)
    b.set_xscale("asinh", **axis_scale)
    b.set_yscale("asinh", **axis_scale)
    limits = [edges[0], edges[-1]]
    ticks = [x for x in [-5, -1, -0.2, 0, 0.2, 1, 5] if limits[0] <= x <= limits[1]]
    b.set(xlim=limits, ylim=limits, xticks=ticks, yticks=ticks)
    tick_labels = [f"{value:g}".replace("-", "−") for value in ticks]
    b.set_xticklabels(tick_labels)
    b.set_yticklabels(tick_labels)
    b.minorticks_off()
    for guide in [b.axhline, b.axvline]:
        guide(0, color="#96A6AF", linewidth=0.8, linestyle=(0, (2, 2)))
    b.plot(limits, limits, color=accent, linewidth=1.2, linestyle=(0, (5, 3)))
    b.set_xlabel("Previous a (ΔF/F₀)", size=13, color=ink, labelpad=8)
    b.set_ylabel("Next a (ΔF/F₀)", size=13, color=ink, labelpad=9)
    cax = fig.add_axes([b_x + 0.094, fy(top + 0.053), b_w - 0.097, fy(top + 0.071) - fy(top + 0.053)])
    bar = fig.colorbar(mesh, cax=cax, orientation="horizontal",
                       ticks=10.0 ** np.arange(np.log10(lo), np.log10(hi) + 1),
                       format=FormatStrFormatter("%g"))
    bar.solids.set_rasterized(False)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9.4, length=2.5, pad=2, colors=ink)
    bar.ax.minorticks_off()
    fig.text(b_x, fy(top + 0.062), "Weight per bin (%)", color=ink, size=10.5, va="center")

    pct = rates.to_numpy() * 100
    q25, q75 = np.percentile(pct, [25, 75], axis=0)
    mean = rates.mean(axis=0) * 100
    c.fill_between(rates.columns, q25, q75, step="post", color=band,
                   linewidth=0, label="25th–75th percentile", zorder=2)
    c.step(rates.columns, mean, where="post", color=line, linewidth=2.6,
           label="Equal-strain mean", zorder=3)
    c.plot(READOUT_DELTA_S, mean.loc[READOUT_DELTA_S], marker="o", markersize=6,
           markerfacecolor="white", markeredgecolor=line, markeredgewidth=1.5, zorder=4)
    levels = MaxNLocator(nbins=4, min_n_ticks=4, integer=True).tick_values(
        0, 1.10 * max(q75.max(), mean.max()),
    )
    c.set(xlim=(0, rates.columns[-1]), xticks=np.arange(0, rates.columns[-1] + 1, 2),
          ylim=(0, levels[-1]), yticks=levels)
    c.set_xlabel("Allowed shift difference (s)", size=13, color=ink, labelpad=8)
    c.set_ylabel("Confirmed same-sign recurrence (%)", size=13, color=ink, labelpad=10)
    c.set_axisbelow(True)
    c.grid(axis="y", color="#E3E9ED", linewidth=0.8)
    handles, labels = c.get_legend_handles_labels()
    c.legend(handles[::-1], labels[::-1], loc="lower left", bbox_to_anchor=(-0.012, 1.025),
             ncols=2, frameon=False, fontsize=11, handlelength=1.7,
             columnspacing=1.4, labelcolor=ink)

    if notes:
        fig.text(a_x, (notes_height - 0.12) / height, notes, va="top", size=10.5,
                 linespacing=1.24, color=ink)
    return fig


def main():
    trials, occurrences, pairs, rates, example, observed, example_fit = analyze(ROOT)
    amplitude_pairs = pairs.loc[pairs["amplitude_eligible"]]
    edges, density = amplitude_grid(amplitude_pairs)
    caption = make_caption(example, trials, pairs, rates)
    figure_dir = ROOT / "output/response_template_recurrence"
    audit_dir = ROOT / "reports/response_template_recurrence"
    figure_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    occurrences.drop(columns="sequence_run").to_csv(audit_dir / "trial_fits.csv", index=False)
    pairs["amplitude_weight"] = equal_strain_weights(amplitude_pairs)
    pairs.to_csv(audit_dir / "adjacent_pairs.csv", index=False)
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "savefig.bbox": None,
                         "svg.fonttype": "none", "svg.hashsalt": "response_template_recurrence",
                         "path.simplify": False}):
        stem = figure_dir / "response_template_recurrence"
        chart = plot_figure(example, observed, example_fit, edges, density, rates)
        chart.savefig(stem.with_suffix(".png"), dpi=300)
        chart.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
        plt.close(chart)
        page = plot_figure(example, observed, example_fit, edges, density, rates, caption)
        page.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
        plt.close(page)
    print("\n\n".join(caption))
    print("\nExample fits")
    print(example[[*TRACE, "neuron", "a", "tau_s", "explained_energy", "tau_status"]].to_string(index=False))
    print("\nPair outcomes")
    print(pairs["timing_outcome"].value_counts().to_string())


if __name__ == "__main__":
    main()
