"""Plot next-presentation recurrence in the five 145-strain neural inputs.

From the repository root, run
    pixi run python analysis/explorations/response_timing_recurrence_20261203/plot_response_timing_recurrence.py

The input ΔF/F₀ traces are never overwritten. The three figure files go to
output/response_timing_recurrence and the pair audit goes to
reports/response_timing_recurrence. All times are seconds from stimulus onset.
"""

from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.signal import find_peaks


ROOT = Path(__file__).resolve().parents[3]
LEGACY = "data/106bac.parquet"
SUPPLEMENTS = tuple(
    f"data/20261123_new/{name}.parquet" for name in (
        "20260624_named_long", "20260710_named_long", "20260731_named_long",
        "20261123_named_long_v2",
    )
)
SESSION = ["date", "worm_key"]
TRIAL = [*SESSION, "segment_index"]
TRACE = [*TRIAL, "cell_id"]
REPEATS = [*SESSION, "strain", "cell_id"]
SIGNAL = "delta_F_over_F0"
BASELINE = np.arange(-5, 0)
LAST_RESPONSE_S = 30
SMOOTH_POINTS = 3  # Odd number of samples for a centered average.
# Use the original noise multiplier and floor in notebook 03's AWCON settings
# as an operational single-trial threshold.
NOISE_MULTIPLIER = 3
AMPLITUDE_FLOOR = 0.03
PREFERRED_DATE = "20261123"
EXAMPLE_DELAY_S = 3
EXAMPLE_AMPLITUDE_CHANGE = 0.05


def load_recordings(root):
    """Build a stimulus catalog before excluding controls or any QC failures."""
    old_names = {"stim_name": "stimulus", "time_point": "time_index",
                 "start_time": "onset", "end_time": "offset"}
    new_names = {"batch_id": "date", "stimulus_onset_index": "onset",
                 "stimulus_offset_index": "offset"}
    flags = ["interval_qc", "n_seg_qc", "baseline_qc", "f0_fit_status"]
    legacy = pd.read_parquet(root / LEGACY, columns=[
        *TRIAL, "neuron", SIGNAL, *old_names,
    ]).rename(columns=old_names)
    legacy["cell_id"] = legacy["neuron"]
    legacy["passed_qc"] = True  # No analogous flags are present in this export.
    frames = [legacy]
    for path in SUPPLEMENTS:
        source = pd.read_parquet(root / path, columns=[
            *new_names, "worm_key", "segment_index", "stimulus", "neuron", SIGNAL,
            "digital_id", "time_index", "time_s", "output_sampling_rate_hz", *flags,
        ]).rename(columns=new_names)
        if not (source["output_sampling_rate_hz"].eq(1).all()
                and source["time_s"].eq(source["time_index"]).all()):
            raise ValueError(f"Unexpected time grid in {path}")
        source["cell_id"] = source["digital_id"].astype(str)
        source["passed_qc"] = source[flags].eq("ok").all(axis=1)
        frames.append(source.drop(columns=[*flags, "time_s", "output_sampling_rate_hz", "digital_id"]))

    data = pd.concat(frames, ignore_index=True)
    identity = [*TRACE, "neuron", "stimulus", "time_index", "onset", "offset"]
    if data[identity].isna().any().any():
        raise ValueError("Stimulus, cell or time identity is missing")
    trials = data[[*TRIAL, "stimulus", "onset", "offset"]].drop_duplicates()
    if trials.duplicated(TRIAL).any():
        raise ValueError("Conflicting stimulus metadata for the same segment")
    trials = trials.sort_values(TRIAL).reset_index(drop=True)
    trials["strain"] = trials["stimulus"].str.extract(r"^(A\d{3})(?=\s|$)", expand=False)
    # A gap lacking any stimulus label might hide another presentation of the same
    # strain. Known intervening controls or other strains do not interrupt a sequence.
    gaps = trials.groupby(SESSION)["segment_index"].diff().gt(1)
    trials["sequence_run"] = gaps.groupby([trials[key] for key in SESSION]).cumsum()
    trials["stimulus_duration_s"] = trials["offset"] - trials["onset"]

    cells = data[[*SESSION, "cell_id", "neuron"]].drop_duplicates()
    if cells.duplicated([*SESSION, "cell_id"]).any():
        raise ValueError("A within-worm cell ID has conflicting names")
    bacterial_trials = trials.dropna(subset=["strain"])
    traces = data.merge(bacterial_trials[TRIAL], on=TRIAL, validate="many_to_one")
    traces["time_s"] = traces["time_index"] - traces["onset"]
    raw = traces.pivot(index=TRACE, columns="time_s", values=SIGNAL).sort_index()
    qc = traces.groupby(TRACE)["passed_qc"].all().reindex(raw.index)
    return bacterial_trials, cells, raw, qc


def detect_responses(raw, qc):
    """One signed local extremum per usable cell trace, without time interpolation."""
    radius = SMOOTH_POINTS // 2
    # Include a smoothed point at each side so only local extrema qualify even
    # at the two search boundaries. Smoothing those points needs one more sample.
    smoothing_times = np.arange(-1 - radius, LAST_RESPONSE_S + 2 + radius)
    required = np.union1d(BASELINE, smoothing_times)
    finite = np.isfinite(raw.reindex(columns=required).to_numpy()).all(axis=1)
    usable = qc.to_numpy() & finite
    baseline = raw.loc[usable, BASELINE].to_numpy()
    values = raw.loc[usable, smoothing_times].to_numpy()
    averages = np.lib.stride_tricks.sliding_window_view(values, SMOOTH_POINTS, axis=1).mean(axis=2)
    centered = averages - baseline.mean(axis=1, keepdims=True)
    thresholds = np.maximum(AMPLITUDE_FLOOR, NOISE_MULTIPLIER * baseline.std(axis=1, ddof=1))

    latencies = np.full(len(raw), np.nan)
    amplitudes = np.full(len(raw), np.nan)
    for row, curve, threshold in zip(np.flatnonzero(usable), centered, thresholds):
        peaks = find_peaks(curve, height=threshold)[0]
        troughs = find_peaks(-curve, height=threshold)[0]
        extrema = np.sort(np.concatenate([peaks, troughs]))
        if extrema.size:
            # Sorted candidates make the earliest extremum win an exact tie.
            k = extrema[np.argmax(np.abs(curve[extrema]))]
            latencies[row], amplitudes[row] = k - 1, curve[k]
    responses = pd.DataFrame({
        "record_status": np.where(usable, "usable", "incomplete"),
        "sign": np.sign(amplitudes),
        "latency_s": latencies,
        "signed_amplitude": amplitudes,
        "threshold": np.nan,
    }, index=raw.index)
    responses.loc[~qc, "record_status"] = "failed_qc"
    responses.loc[usable & np.isnan(amplitudes), "sign"] = 0
    responses.loc[usable, "threshold"] = thresholds
    return responses.reset_index()


def build_occurrences(trials, cells, responses):
    occurrences = trials.merge(cells, on=SESSION)
    occurrences = occurrences.merge(responses, on=TRACE, how="left", validate="one_to_one")
    occurrences["record_status"] = occurrences["record_status"].fillna("absent")
    return occurrences.sort_values([*REPEATS, "segment_index"]).reset_index(drop=True)


def pair_in_stimulus_order(occurrences, fields):
    """Join consecutive same-strain trials before checking either trace."""
    columns = ["segment_index", "sequence_run", *fields]
    earlier = occurrences[[*REPEATS, "neuron", *columns]]
    later = earlier.groupby(REPEATS, sort=False)[columns].shift(-1).add_prefix("next_")
    pairs = earlier.join(later).dropna(subset=["next_segment_index"]).copy()
    pairs["next_segment_index"] = pairs["next_segment_index"].astype(int)
    return pairs


def make_pairs(occurrences):
    pairs = pair_in_stimulus_order(
        occurrences, ["record_status", "sign", "latency_s", "signed_amplitude", "threshold"]
    )
    same_run = pairs["sequence_run"].eq(pairs["next_sequence_run"])
    usable = pairs["record_status"].eq("usable") & pairs["next_record_status"].eq("usable")
    pairs["eligible"] = same_run & usable & pairs["sign"].ne(0)
    same_sign = pairs["eligible"] & pairs["sign"].eq(pairs["next_sign"])
    pairs["latency_difference_s"] = (
        pairs["next_latency_s"].sub(pairs["latency_s"]).abs().where(same_sign)
    )
    pairs["outcome"] = np.select(
        [~same_run, ~usable, ~pairs["eligible"], pairs["next_sign"].eq(0), same_sign],
        ["unverified_order", "unusable_record", "first_no_response", "next_no_response",
         "same_sign"],
        default="opposite_sign",
    )
    return pairs.drop(columns=["sequence_run", "next_sequence_run"])


def recurrence(pairs, *, last_delta_s=LAST_RESPONSE_S, difference_col="latency_difference_s"):
    """Return strain-specific fractions (rows) at each integer tolerance (columns)."""
    deltas = np.arange(last_delta_s + 1)
    per_strain = {}
    for strain, group in pairs.loc[pairs["eligible"]].groupby("strain", sort=True):
        differences = np.sort(group[difference_col].dropna().to_numpy())
        per_strain[strain] = np.searchsorted(differences, deltas, side="right") / len(group)
    return pd.DataFrame.from_dict(per_strain, orient="index", columns=deltas)


def choose_example(occurrences, raw):
    """Choose the first consecutive sequence showing delay, amplitude change and a miss."""
    ranked = occurrences.assign(preferred=occurrences["date"].ne(PREFERRED_DATE))
    keys = ["preferred", "date", "strain", "worm_key", "neuron", "cell_id", "sequence_run"]
    for _, group in ranked.groupby(keys, sort=True):
        for start in range(len(group) - 3):
            four = group.iloc[start:start + 4]
            if not four["record_status"].eq("usable").all():
                continue
            signs = four["sign"].to_numpy()
            delays = np.diff(four["latency_s"].to_numpy())
            changes = np.abs(np.diff(four["signed_amplitude"].to_numpy()))
            same_sign = (signs[:-1] == signs[1:]) & (signs[:-1] != 0)
            illustrative = same_sign & (delays >= EXAMPLE_DELAY_S) & (
                changes >= EXAMPLE_AMPLITUDE_CHANGE
            )
            if (signs == 0).sum() != 1 or not illustrative.any():
                continue
            index = pd.MultiIndex.from_frame(four[TRACE])
            measured = raw.loc[index, np.arange(-5, 40)]
            if np.isfinite(measured.to_numpy()).all():
                return four, measured
    raise ValueError("No set of four trials matches the illustrative selection rule")


def make_caption(example, trials, pairs, rates):
    first = example.iloc[0]
    date = pd.Timestamp(first["date"]).strftime("%d %b %Y")
    segments = ", ".join(example["segment_index"].astype(str))
    neuron = first["neuron"]
    cell = f"{neuron} (ID {first['cell_id']})" if first["cell_id"] != neuron else neuron
    eligible = pairs.loc[pairs["eligible"]]
    worms = len(eligible[SESSION].drop_duplicates())
    counts = pairs["outcome"].value_counts()
    return [
        f"a  Measured ΔF/F₀ on {date} for strain {first['strain']}, worm {first['worm_key']}, "
        f"{cell}, segments {segments}. Gray shading marks stimulus delivery. Ticks place the times "
        "detected from smoothed signals on the measured traces. With 23 Nov prioritized, "
        "the first sequence by date, strain, worm, cell label, ID and segment had four complete traces, one "
        f"nondetection and an adjacent same-sign pair with a delay ≥ {EXAMPLE_DELAY_S} s and "
        f"an amplitude change ≥ {EXAMPLE_AMPLITUDE_CHANGE:g} ΔF/F₀.",
        f"b  Across {eligible['date'].nunique()} recording days, {len(rates)} of "
        f"{trials['strain'].nunique()} strains and {worms} worms contributed {len(eligible):,} eligible "
        "cell-level pairs. Each pair joins successive presentations of the same strain within "
        "one worm and tracked cell. Eligibility required two usable traces and a detected first "
        "response. The strain-specific rate is the fraction with the same sign and an absolute timing difference "
        "≤ Δ. Second-trial nondetections and sign reversals remain in the denominator. "
        f"The audit records {counts.get('unusable_record', 0):,} pairs with an unusable trace and "
        f"{counts.get('unverified_order', 0):,} potential pairs across unlabeled segments separately. "
        "The dark step gives the equal-strain mean and the band the across-strain 25th–75th percentile. "
        f"At Δ\u00a0=\u00a05\u00a0s, the mean recurrence was {rates[5].mean():.1%}.",
        f"Detection used a centered {SMOOTH_POINTS}-sample moving average (1 sample/s) and subtraction "
        f"of the 5-s prestimulus mean. The main peak or trough was the largest absolute local "
        f"excursion in 0–{LAST_RESPONSE_S} s after onset, with amplitude at least "
        f"max({AMPLITUDE_FLOOR:g} ΔF/F₀, {NOISE_MULTIPLIER} × prestimulus sample SD). Usable traces had "
        f"all samples from −5 to {LAST_RESPONSE_S + SMOOTH_POINTS // 2 + 1} s and passed available QC flags.",
    ]


def plot_figure(example, raw, rates, caption=()):
    ink = "#233642"
    secondary = "#425764"
    marker = "#9B4022"
    stimulus = "#ECEEEF"
    band_color = "#C9DBE8"
    dark_blue = "#123C59"
    figure_width, chart_height = 12.6, 5.35
    notes = "\n\n".join(fill(p, width=135) for p in caption)
    note_height = 0.36 + 0.172 * len(notes.splitlines()) if notes else 0
    height = chart_height + note_height
    fig = plt.figure(figsize=(figure_width, height), facecolor="white")

    def chart_y(y):
        return (note_height + y * chart_height) / height

    left, left_width = 0.096, 0.344
    right, right_width = 0.568, 0.402
    bottom, top = 0.155, 0.815
    gutter = 0.024
    strip = (top - bottom - 3 * gutter) / 4
    axes = []
    for i in range(4):
        y = top - (i + 1) * strip - i * gutter
        ax = fig.add_axes(
            [left, chart_y(y), left_width, strip * chart_height / height],
            sharex=axes[0] if axes else None, sharey=axes[0] if axes else None,
        )
        axes.append(ax)
    main = fig.add_axes([right, chart_y(bottom), right_width,
                         (top - bottom) * chart_height / height])

    for panel, x, title in [("a", left, "Four repeated trials"),
                            ("b", right, "Response timing across strains")]:
        fig.text(x - 0.044, chart_y(0.934), panel, size=18, weight="bold", color=ink, va="center")
        fig.text(x, chart_y(0.934), title, size=17, weight="bold", color=ink, va="center")

    for ax in [*axes, main]:
        ax.spines[["top", "right"]].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color(secondary)
            ax.spines[side].set_linewidth(0.8)
        ax.tick_params(axis="both", which="major", labelsize=11, colors=ink, length=3.5)

    low, high = min(0, raw.min().min()), max(0, raw.max().max())
    margin = 0.20 * (high - low)
    ticks = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)
    axes[0].set_yticks(ticks[(low <= ticks) & (ticks <= high)])
    axes[0].set_ylim(low - margin, high + margin)
    axes[0].set_xlim(-5.2, 40)
    axes[0].set_xticks([-5, 0, 10, 20, 30, 40])
    for i, (ax, row, trace) in enumerate(zip(axes, example.itertuples(), raw.to_numpy()), start=1):
        ax.axvspan(0, row.stimulus_duration_s, color=stimulus, linewidth=0, zorder=0)
        ax.axhline(0, color="#9DA9AF", linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
        ax.plot(raw.columns, trace, color=ink, linewidth=1.65, zorder=2)
        if row.sign:
            t = int(row.latency_s)
            ax.plot(t, trace[raw.columns.get_loc(t)], marker="|", color=marker,
                    markersize=11, markeredgewidth=2.2, zorder=3)
        ax.text(1.022, 0.51, f"Trial {i}", transform=ax.transAxes, color=secondary,
                fontsize=10.5, va="center")
        if i < len(axes):
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="x", bottom=False, labelbottom=False)
    fig.text(0.025, chart_y((bottom + top) / 2), "ΔF/F₀", size=14,
             color=ink, rotation=90, ha="center", va="center")
    axes[-1].set_xlabel("Time from stimulus onset (s)", fontsize=14, color=ink, labelpad=8)
    axes[0].legend(
        handles=[Patch(facecolor=stimulus, edgecolor="none", label="Stimulus"),
                 Line2D([], [], linestyle="none", marker="|", markersize=10,
                        markeredgewidth=2.1, color=marker, label="Peak / trough")],
        ncols=2, loc="lower left", bbox_to_anchor=(-0.012, 1.11),
        frameon=False, handlelength=1.3, columnspacing=1.5, fontsize=11, labelcolor=ink,
    )

    q25, q75 = np.percentile(rates.to_numpy() * 100, [25, 75], axis=0)
    mean = rates.mean(axis=0) * 100
    main.fill_between(rates.columns, q25, q75, step="post", color=band_color,
                      linewidth=0, label="25th–75th percentile", zorder=2)
    main.step(rates.columns, mean, where="post", color=dark_blue, linewidth=2.6,
              label="Equal-strain mean", zorder=3)
    main.plot(5, mean.loc[5], marker="o", markersize=6, markerfacecolor="white",
              markeredgecolor=dark_blue, markeredgewidth=1.6, zorder=4)
    main.set(xlim=(0, LAST_RESPONSE_S), ylim=(0, 100),
             xticks=np.arange(0, LAST_RESPONSE_S + 1, 5), yticks=np.arange(0, 101, 20))
    main.set_xlabel("Peak / trough time tolerance, Δ (s)", fontsize=14, color=ink, labelpad=8)
    main.set_ylabel("Same-sign recurrence (%)", fontsize=14, color=ink, labelpad=11)
    main.set_axisbelow(True)
    main.grid(axis="y", color="#E4EAEE", linewidth=0.8)
    handles, labels = main.get_legend_handles_labels()
    main.legend(handles[::-1], labels[::-1], ncols=2, loc="lower left",
                bbox_to_anchor=(-0.012, 1.025), frameon=False, handlelength=1.9,
                columnspacing=1.6, fontsize=11, labelcolor=ink)

    if notes:
        fig.text(left, (note_height - 0.10) / height, notes, va="top",
                 fontsize=10.2, linespacing=1.25, color=ink)
    return fig


def main():
    trials, cells, raw, qc = load_recordings(ROOT)
    occurrences = build_occurrences(trials, cells, detect_responses(raw, qc))
    pairs = make_pairs(occurrences)
    rates = recurrence(pairs)
    example, example_traces = choose_example(occurrences, raw)
    caption = make_caption(example, trials, pairs, rates)
    figure_dir = ROOT / "output/response_timing_recurrence"
    audit_dir = ROOT / "reports/response_timing_recurrence"
    figure_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(audit_dir / "adjacent_pairs.csv", index=False)
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "savefig.bbox": None,
                         "svg.fonttype": "none", "svg.hashsalt": "response_timing_recurrence",
                         "path.simplify": False}):
        stem = figure_dir / "response_timing_recurrence"
        chart = plot_figure(example, example_traces, rates)
        chart.savefig(stem.with_suffix(".png"), dpi=300)
        chart.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
        plt.close(chart)
        page = plot_figure(example, example_traces, rates, caption)
        page.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
        plt.close(page)
    print("\n\n".join(caption))
    print("\nExample events")
    print(example[[*TRACE, "neuron", "sign", "latency_s", "signed_amplitude",
                   "stimulus_duration_s"]].to_string(index=False))
    print("\nPair outcomes")
    print(pairs["outcome"].value_counts().to_string())


if __name__ == "__main__":
    main()
