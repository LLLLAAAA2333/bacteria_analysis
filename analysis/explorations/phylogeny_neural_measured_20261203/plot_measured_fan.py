"""Draw the measured 16S fan from the repository root with:

    pixi run python analysis/explorations/phylogeny_neural_measured_20261203/plot_measured_fan.py

Use the saved signed per-trace coefficients (ΔF/F₀) from the 145-strain
template recurrence analysis, with RMS-one templates and fitted time shifts.
Pool tracked cells of a class within a trial, then take available-value means
of trials within each worm, worms within a recording date, and dates within
each strain. This is the equal-worm, equal-date weighting of poster preparation.
All usable fits contribute regardless of detection or fit-quality category.
The exported table lists the coefficient and contributing units for each tile.

The tree, radii, and label positions follow the supplied layout reference.
Midpoint rooting arranges the tree for display. Dotted extensions are tip guides.
"""

from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Arc, Rectangle, Wedge
from Bio import Phylo
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[3]
OUTPUT = PROJECT / "output/phylogeny_neural_measured"
TRIAL_FITS = PROJECT / "reports/response_template_recurrence/trial_fits.csv"
STRAIN_AMPLITUDES = OUTPUT / "strain_amplitudes.csv"
NEURONS = ("ASK", "ADL", "ASI", "AWA", "AWB", "ASG", "ADF", "ASH", "ASJ",
           "ASEL", "ASER", "AWCON", "AWCOFF")
AMPLITUDE = "signed_amplitude_delta_f_over_f0"
TRIAL_KEYS = ["strain", "date", "worm_key", "segment_index"]
# Same near-zero scale as the project's repeated-stimulus amplitude figure.
LINEAR_WIDTH = 0.2  # ΔF/F₀
SHARED_COLOR_LIMIT = 3  # ΔF/F₀, for the two ordered-ring figures.
INK = "#263D45"
BRANCH = "#435359"
GUIDE = "#C5CDD0"
MISSING = "#B0B5BA"
HEAT_INNER = 0.640
HEAT_OUTER = 1.0
TREE_OUTER = 0.611
TIP_LABEL = 1.012
GENUS_ARC = 1.079
GENUS_LABEL = 1.104


def load_trials():
    identity = [*TRIAL_KEYS, "cell_id", "neuron_class"]
    fits = pd.read_csv(TRIAL_FITS, usecols=[*identity, "record_status", "a"],
                       dtype={"date": str, "cell_id": str})
    usable = fits.loc[fits["record_status"].eq("usable")]
    if usable.empty or usable[identity].isna().any().any():
        raise ValueError("Usable fits must have strain, trial, animal, and cell identities")
    if (usable.duplicated([*TRIAL_KEYS[1:], "cell_id"]).any()
            or not usable["neuron_class"].isin(NEURONS).all()):
        raise ValueError("Duplicate tracked-cell fits or unexpected neuron classes")
    return usable


def summarize_amplitudes(fits, strain_ids):
    finite = fits.loc[np.isfinite(fits["a"])]
    # Equal cells per class within the trial, then equal trials within the worm.
    trial = finite.groupby([*TRIAL_KEYS, "neuron_class"])["a"].mean()
    worm = trial.groupby(level=["strain", "date", "worm_key", "neuron_class"]).mean()
    date = worm.groupby(level=["strain", "date", "neuron_class"]).mean()
    by_strain = ["strain", "neuron_class"]
    summary = date.groupby(level=by_strain).agg(**{AMPLITUDE: "mean", "n_dates": "size"})
    summary["n_worms"] = worm.groupby(level=by_strain).size()
    summary["n_trials"] = trial.groupby(level=by_strain).size()

    tiles = pd.MultiIndex.from_product([strain_ids, NEURONS], names=by_strain)
    summary = summary.reindex(tiles)
    counts = ["n_trials", "n_worms", "n_dates"]
    summary[counts] = summary[counts].fillna(0).astype(int)
    return summary[[AMPLITUDE, *counts]]


def load_layout_data(measured):
    tree = Phylo.read(PROJECT / "data/16S.aln.trim.fa.treefile", "newick")
    tips = tree.get_terminals()
    names = [tip.name for tip in tips]
    if len(names) != len(set(names)) or not measured.issubset(names):
        raise ValueError("Every included strain needs one unique 16S tip")
    for tip in tips:
        if tip.name not in measured:
            tree.prune(tip)
    tree.root_at_midpoint()
    tree.ladderize(reverse=True)

    taxonomy = pd.read_excel(PROJECT / "data/GM300_bacteria_species_summary.xlsx",
                             sheet_name="Axxx_species_mapping", usecols=["AID", "genus_clean"])
    genus = taxonomy.set_index("AID", verify_integrity=True)["genus_clean"]
    ids = [tip.name for tip in tree.get_terminals()]
    return tree, genus.reindex(ids)


def load_ordered_amplitudes():
    """Read the saved strain estimates, returning amplitudes and ring quantiles."""
    table = pd.read_csv(STRAIN_AMPLITUDES, usecols=["strain", "neuron_class", AMPLITUDE],
                        float_precision="round_trip")
    amplitudes = table.pivot(index="strain", columns="neuron_class", values=AMPLITUDE)
    if len(amplitudes) != 145 or set(amplitudes.columns) != set(NEURONS):
        raise ValueError("Expected the 145 strains and 13 neurons in the measured fan")
    if amplitudes.abs().gt(SHARED_COLOR_LIMIT).any().any():
        raise ValueError("An amplitude exceeds the measured fan's ±3 ΔF/F₀ scale")
    amplitudes = amplitudes.sort_index().loc[:, list(NEURONS)]
    quantiles = amplitudes.quantile([0.10, 0.90], interpolation="linear").T
    quantiles.columns = ["p10", "p90"]
    quantiles["p90_minus_p10"] = quantiles["p90"] - quantiles["p10"]
    quantiles = quantiles.sort_values("p90_minus_p10", kind="stable")
    return amplitudes.loc[:, quantiles.index], quantiles


def xy(radius, theta):
    return (radius * np.cos(theta), radius * np.sin(theta))


def ring_arc(ax, radius, lo, hi, **style):
    ax.add_patch(Arc((0, 0), 2 * radius, 2 * radius,
                     theta1=np.degrees(lo), theta2=np.degrees(hi), **style))


def draw_tree(ax, tree, centers):
    tips = tree.get_terminals()
    theta = dict(zip(tips, centers))
    extent = {tip: (angle, angle) for tip, angle in theta.items()}
    for node in tree.get_nonterminals(order="postorder"):
        lo = min(extent[child][0] for child in node.clades)
        hi = max(extent[child][1] for child in node.clades)
        extent[node] = (lo, hi)
        theta[node] = (lo + hi) / 2
    depth = tree.depths()
    scale = TREE_OUTER / max(depth[tip] for tip in tips)
    segments = []
    for parent in tree.get_nonterminals():
        radius = depth[parent] * scale
        if radius > 0:
            angles = [theta[child] for child in parent.clades]
            ring_arc(ax, radius, min(angles), max(angles), color=BRANCH, lw=0.86, zorder=3)
        for child in parent.clades:
            segments.append([xy(radius, theta[child]), xy(depth[child] * scale, theta[child])])
    ax.add_collection(LineCollection(segments, colors=BRANCH, linewidths=0.86,
                                     zorder=3, capstyle="round"))
    extensions = [[xy(depth[t] * scale, theta[t]), xy(HEAT_INNER - 0.006, theta[t])]
                  for t in tips]
    ax.add_collection(LineCollection(extensions, colors=GUIDE, linewidths=0.45,
                                     linestyles=(0, (1.2, 2.2)), zorder=1, gid="tip-guides"))
    return scale


def draw_rings(ax, amplitudes, edges, cmap, norm, *, neurons=NEURONS):
    radii = np.linspace(HEAT_INNER, HEAT_OUTER, len(neurons) + 1)
    for j, name in enumerate(neurons):
        wedges = [Wedge((0, 0), radii[j + 1], np.degrees(edges[i + 1]),
                        np.degrees(edges[i]), width=radii[j + 1] - radii[j])
                  for i in range(len(amplitudes))]
        values = np.ma.masked_invalid(amplitudes[name].to_numpy(dtype=float))
        band = PatchCollection(wedges, facecolors=cmap(norm(values)), edgecolors="none",
                               antialiased=False, zorder=2)
        band.set_gid("heat-" + name)
        ax.add_collection(band)
        center = (radii[j] + radii[j + 1]) / 2
        ax.text(center, -0.018, name, ha="center", va="top", rotation=90,
                color=INK, fontsize=8.4, gid="name-" + name)
    for radius in radii:
        ring_arc(ax, radius, 0, np.pi, color="#FFFFFF", lw=0.52, zorder=3)
    return radii


def label_strains(ax, ids, centers):
    for strain, angle in zip(ids, centers):
        left_half = angle > np.pi / 2
        rotation = np.degrees(angle) - 180 if left_half else np.degrees(angle)
        ax.text(*xy(TIP_LABEL, angle), strain, rotation=rotation, rotation_mode="anchor",
                va="center", ha="right" if left_half else "left", color=INK,
                fontsize=7.2, gid="tip-" + strain)


def label_genera(ax, genus, edges):
    # Use the next track if neighbouring names would otherwise overlap.
    font = FontProperties(family="Arial", style="italic", size=9.0)
    renderer = ax.figure.canvas.get_renderer()
    pixels_per_unit = ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0]
    offset, candidates = 0, []
    for name, run in groupby(genus):
        count = len(list(run))
        hi, lo = edges[offset], edges[offset + count]
        offset += count
        if count >= 4 and pd.notna(name):
            gap = min(0.003, 0.11 * (hi - lo))
            ring_arc(ax, GENUS_ARC, lo + gap, hi - gap, color="#72868A", lw=0.85, zorder=2,
                     gid=f"genus-arc-{offset}")
            candidates.append((count, offset, name, (lo + hi) / 2))

    tracks = {GENUS_LABEL: [], GENUS_LABEL + 0.040: []}
    for _, offset, name, theta in sorted(candidates, key=lambda group: -group[0]):
        text_width = renderer.get_text_width_height_descent(name, font, ismath=False)[0]
        for radius, used in tracks.items():
            half = (text_width + 5 * ax.figure.dpi / 72) / (2 * radius * pixels_per_unit)
            lo, hi = theta - half, theta + half
            if any(lo < previous_hi and hi > previous_lo for previous_lo, previous_hi in used):
                continue
            used.append((lo, hi))
            pts = np.array([xy(GENUS_ARC, theta), xy(radius - 0.017, theta)])
            ax.plot(*pts.T, color="#829397", lw=0.55)
            ax.text(*xy(radius, theta), name, fontproperties=font,
                    rotation=np.degrees(theta) - 90, rotation_mode="anchor",
                    ha="center", va="center", color=INK, gid=f"genus-{offset}")
            break
        else:
            raise ValueError(f"No room for the genus label {name} at tip {offset}")


def draw_keys(ax, branch_scale, cmap, norm):
    # These keys share the physical drawing scale with the semicircle.
    x0, y0 = -1.052, -0.119
    width = branch_scale * 0.2
    ax.text(x0, y0 + 0.040, "16S branch length", fontsize=9.2, color=INK)
    ax.plot([x0, x0 + width], [y0, y0], color=BRANCH, lw=1.6, solid_capstyle="butt")
    ax.vlines([x0, x0 + width], y0 - 0.007, y0 + 0.007, color=BRANCH, lw=1.0)
    ax.text(x0 + width / 2, y0 - 0.015, "0.2", ha="center", va="top", fontsize=8.2, color=INK)

    x0, x1 = -0.418, 0.203
    ax.text((x0 + x1) / 2, y0 + 0.040, r"Signed template amplitude ($\Delta F/F_0$)",
            ha="center", fontsize=10, fontweight="bold", color=INK)
    # Vector strips keep the colour key sharp in PDF and editable in SVG.
    steps = np.linspace(x0, x1, cmap.N + 1)
    strips = [Rectangle((x, y0 - 0.004), right - x, 0.024) for x, right in zip(steps[:-1], steps[1:])]
    key = PatchCollection(strips, facecolors=cmap(np.arange(cmap.N)),
                          edgecolors="none", antialiased=False)
    key.set_gid("colour-key")
    ax.add_collection(key)
    ticks = [norm.vmin, -LINEAR_WIDTH, 0, LINEAR_WIDTH, norm.vmax]
    if norm.vmax > 1:
        ticks = sorted([*ticks, -1, 1])
    positions = x0 + (x1 - x0) * norm(ticks)
    ax.vlines(positions, y0 - 0.009, y0 - 0.004, color=INK, lw=0.55)
    for x, value in zip(positions, ticks):
        lab = f"{value:+g}".replace("-", "−") if value else "0"
        ax.text(x, y0 - 0.016, lab, ha="center", va="top", fontsize=8.4, color=INK)
    ax.add_patch(Rectangle((0.278, y0 - 0.003), 0.023, 0.023,
                           facecolor=MISSING, edgecolor="none", gid="missing-swatch"))
    ax.text(0.312, y0 + 0.008, "Missing", ha="left", va="center", fontsize=8.2, color=INK)


def plot_fan(tree, genus, amplitudes, *, color_limit, neurons=NEURONS):
    plt.rcParams.update({
        "font.family": "Arial", "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "16s_neural_fan_measured",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    tip_ids = [tip.name for tip in tree.get_terminals()]
    if set(amplitudes.index) != set(tip_ids) or set(amplitudes.columns) != set(NEURONS):
        raise ValueError("The heat rings must have one row per displayed strain and one column per neuron class")
    if not amplitudes.index.is_unique or not amplitudes.columns.is_unique:
        raise ValueError("Strain IDs and neuron class names must be unique")
    amplitudes = amplitudes.loc[tip_ids, list(neurons)]
    edges = np.linspace(np.pi, 0, len(tip_ids) + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    cmap = LinearSegmentedColormap.from_list("signed_amplitude",
        ["#265787", "#86B0D0", "#FFFFFF", "#E7A395", "#AD4237"], N=257)
    cmap.set_bad(MISSING)
    norm = AsinhNorm(linear_width=LINEAR_WIDTH, vmin=-color_limit, vmax=color_limit)

    fig = plt.figure(figsize=(300 / 25.4, 180 / 25.4), dpi=150)
    ax = fig.add_axes([0.030, 0.027, 0.940, 0.946], aspect="equal")
    ax.set(xlim=(-1.17, 1.17), ylim=(-0.215, 1.172))
    ax.axis("off")
    fig.canvas.draw()
    ax.text(-1.095, 1.110, "16S phylogeny", fontsize=14.5, fontweight="bold", color=INK)
    ax.text(-1.094, 1.059, f"{len(tip_ids)} strains", fontsize=9.8, color="#52646A")
    branch_scale = draw_tree(ax, tree, centers)
    draw_rings(ax, amplitudes, edges, cmap, norm, neurons=neurons)
    label_strains(ax, tip_ids, centers)
    label_genera(ax, genus.loc[tip_ids], edges)
    draw_keys(ax, branch_scale, cmap, norm)
    fig.canvas.draw()
    return fig


def main():
    fits = load_trials()
    tree, genus = load_layout_data(set(fits["strain"]))
    summary = summarize_amplitudes(fits, genus.index)
    values = summary[AMPLITUDE].unstack().reindex(index=genus.index, columns=NEURONS)
    max_abs = summary[AMPLITUDE].abs().max()
    color_limit = max(1, np.ceil(max_abs))  # Symmetric outer ticks cover every finite value.
    fig = plot_fan(tree, genus, values, color_limit=color_limit)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(STRAIN_AMPLITUDES)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(OUTPUT / f"16s_neural_fan_measured.{extension}", dpi=300,
                    metadata={"Title": "16S phylogeny and signed neural template amplitudes"})
    plt.close(fig)
    n_measured = summary[AMPLITUDE].count()
    print(f"{len(values)} strains × {len(NEURONS)} neurons: "
          f"{n_measured} measured tiles, {len(summary) - n_measured} missing. "
          f"Color limits ±{color_limit:g} ΔF/F₀.")


if __name__ == "__main__":
    main()
