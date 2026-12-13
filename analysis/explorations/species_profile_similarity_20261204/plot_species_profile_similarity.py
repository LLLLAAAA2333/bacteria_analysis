"""Plot matched within-genus chemical and neural distances from measured data.

Run from the repository root with `pixi run python` and this script path.
Outputs are written to output/species_profile_similarity_145strains.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "species_recall_within_genus_20261204"))

from plot_species_recall import NEURONS, SECONDS, WORM, load_inputs


PANEL_SOURCE = (
    "reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/"
    "tables/fresh_chemical_log2.csv"
)
SPECIES = ["genus", "species"]
STRAINS = ["strain_a", "strain_b", "strain_c"]
CHEMICAL = ["chemical_same_log2_ratio", "chemical_other_log2_ratio"]
NEURAL = ["neural_same_dff0", "neural_other_dff0"]
DISTANCES = [*CHEMICAL, *NEURAL]
FIGURE_STEM = "within_genus_profile_similarity"


def chemical_distances(root, strain_ids):
    # Start from the existing QC list. Completeness is checked on all 145 strains.
    features = pd.read_csv(root / PANEL_SOURCE, index_col="strain", nrows=0).columns
    raw = pd.read_excel(root / "data/metabolism_raw_data.xlsx", sheet_name="all",
                        usecols=["name", *strain_ids])
    raw["name"] = raw.name.str.strip()
    concentrations = raw.set_index("name", verify_integrity=True).loc[features, strain_ids].T
    complete = (np.isfinite(concentrations) & concentrations.gt(0)).all(axis=0)
    if concentrations.shape != (145, 162) or complete.sum() != 154:
        raise ValueError("The concentration workbook no longer matches the 145-strain panel")
    log2 = np.log2(concentrations.loc[:, complete].to_numpy(float))
    distance = np.median(np.abs(log2[:, None, :] - log2[None, :, :]), axis=2)
    return pd.DataFrame(distance, index=strain_ids, columns=strain_ids), int(complete.sum())


def measure_triplets(trials, flattened, chemistry):
    # Keep both A,B orientations because swapping the anchor changes the A–C distance.
    keys = [*WORM, *SPECIES, "strain"]
    measured = trials.rename(columns={"true_species": "species"})[keys].drop_duplicates()
    same = measured.merge(measured, on=[*WORM, *SPECIES], suffixes=("_a", "_b"))
    same = same.loc[same.strain_a.ne(same.strain_b)]
    controls = measured.rename(columns={"strain": "strain_c", "species": "control_species"})
    matched = same.merge(controls, on=[*WORM, "genus"])
    matched = matched.loc[matched.species.ne(matched.control_species)].copy()

    # LDA inputs already pool QC-passing channels within a stimulus. Average the
    # available repeat measurements at each second in each worm-strain record.
    worm_strain = pd.MultiIndex.from_frame(trials[[*WORM, "strain"]])
    averages = pd.DataFrame(flattened, index=worm_strain).groupby(level=worm_strain.names).mean()
    waveforms = [
        averages.loc[pd.MultiIndex.from_frame(matched[[*WORM, strain]])].to_numpy()
        .reshape(len(matched), len(NEURONS), len(SECONDS))
        for strain in STRAINS
    ]
    common = np.logical_and.reduce([np.isfinite(waveform).all(axis=2) for waveform in waveforms])
    usable = common.any(axis=1)
    excluded = matched.loc[~usable & matched.strain_a.lt(matched.strain_b), [*WORM, *STRAINS]]
    matched = matched.loc[usable].copy()
    common = common[usable]
    matched["n_common_neurons"] = common.sum(axis=1)
    a, b, c = [waveform[usable] for waveform in waveforms]
    for column, comparison in zip(NEURAL, (b, c)):
        neuron_rms = np.sqrt(np.mean((a - comparison) ** 2, axis=2))
        matched[column] = np.mean(neuron_rms, axis=1, where=common)

    a_index, b_index, c_index = [chemistry.index.get_indexer(matched[strain]) for strain in STRAINS]
    assert min(a_index.min(), b_index.min(), c_index.min()) >= 0
    distances = chemistry.to_numpy()
    matched[CHEMICAL[0]] = distances[a_index, b_index]
    matched[CHEMICAL[1]] = distances[a_index, c_index]
    assert not matched.duplicated([*WORM, *STRAINS]).any()
    assert np.isfinite(matched[DISTANCES]).all().all()
    return matched, excluded


def summarize_species(matched, taxonomy):
    anchor = [*SPECIES, "strain_a"]
    control = [*anchor, "control_species"]
    triplet = [*control, "strain_b", "strain_c"]
    by_date = matched.groupby([*triplet, "date"])[DISTANCES].mean()
    by_triplet = by_date.groupby(level=triplet).mean()
    by_control_species = by_triplet.groupby(level=control).mean()
    by_anchor = by_control_species.groupby(level=anchor).mean()
    species_means = by_anchor.groupby(level=SPECIES).mean().reset_index()
    species_means["chemical_gap_log2_ratio"] = species_means[CHEMICAL[1]] - species_means[CHEMICAL[0]]
    species_means["neural_gap_dff0"] = species_means[NEURAL[1]] - species_means[NEURAL[0]]

    coverage = []
    qc_flags = taxonomy.true_taxonomy_qc_flag
    for (genus, species), group in matched.groupby(SPECIES):
        focal = sorted(group.strain_a.unique())
        controls = sorted(group.strain_c.unique())
        flagged = qc_flags.loc[sorted(set(focal) | set(controls))].dropna()
        # Counts use each co-measured set once. Both anchor orientations enter the means.
        physical = group.loc[group.strain_a.lt(group.strain_b)]
        coverage.append({
            "genus": genus,
            "species": species,
            "n_species_strains": len(focal),
            "n_control_species": group.control_species.nunique(),
            "n_worms": len(group[WORM].drop_duplicates()),
            "n_dates": group.date.nunique(),
            "n_triplets": len(physical[STRAINS].drop_duplicates()),
            "n_triplet_worm_observations": len(physical),
            "min_common_neurons": group.n_common_neurons.min(),
            "max_common_neurons": group.n_common_neurons.max(),
            "species_strains": " | ".join(focal),
            "control_strains": " | ".join(controls),
            "taxonomy_qc_flags": " | ".join(f"{strain}={flag}" for strain, flag in flagged.items()),
        })
    species = species_means.merge(pd.DataFrame(coverage), on=SPECIES, validate="one_to_one")
    columns = [*SPECIES, "n_species_strains", *CHEMICAL, "chemical_gap_log2_ratio",
               *NEURAL, "neural_gap_dff0"]
    return species.loc[:, [*columns, *species.columns.difference(columns, sort=False)]]


def draw_figure(species, caption, output):
    navy, ink, secondary = "#224A73", "#202C38", "#536272"
    style = {
        "font.family": ["Arial", "DejaVu Sans", "sans-serif"],
        "font.size": 12,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#8B98A5",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": secondary,
        "svg.fonttype": "none",
        "svg.hashsalt": FIGURE_STEM,
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        markers = [
            dict(marker="o", markerfacecolor=navy, markeredgecolor=navy, markersize=5.8, markeredgewidth=0),
            dict(marker="o", markerfacecolor="white", markeredgecolor=navy, markersize=8.1, markeredgewidth=1.35),
        ]
        fig, (labels, chemical, neural) = plt.subplots(
            1, 3, figsize=(12.2, 6.6), sharey=True, width_ratios=[3.40, 4, 4],
        )
        fig.subplots_adjust(left=.039, right=.972, bottom=.178, top=.903, wspace=.096)
        rows = np.arange(len(species))
        labels.set(ylim=(len(species) - .5, -.5), yticks=[])
        labels.set_axis_off()
        genus_breaks = rows[1:][species.genus.to_numpy()[1:] != species.genus.to_numpy()[:-1]] - .5
        for ax in (labels, chemical, neural):
            for boundary in genus_breaks:
                ax.axhline(boundary, c="#D7E0E8", linewidth=.7, zorder=0)
        for y, row in enumerate(species.itertuples(index=False)):
            name = TextArea(row.species, textprops={"fontstyle": "italic", "fontsize": 13.6})
            count = TextArea(f"({row.n_species_strains})", textprops={"color": secondary, "fontsize": 11.5})
            label = HPacker(children=[name, count], align="baseline", pad=0, sep=6)
            labels.add_artist(AnnotationBbox(label, (0, y), xycoords=labels.get_yaxis_transform(),
                                             box_alignment=(0, .5), frameon=False, pad=0))

        panels = [
            (chemical, "Chemical profile", "Median |log₂ concentration ratio|", CHEMICAL),
            (neural, "Neural response", "Mean RMS difference (ΔF/F₀)", NEURAL),
        ]
        for ax, title, xlabel, columns in panels:
            within, between = species[columns].to_numpy().T
            ax.set(xlim=(0, max(within.max(), between.max()) * 1.085), xlabel=xlabel)
            ax.set_title(title, fontsize=17, weight="bold", color=ink, pad=13)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
            ax.xaxis.labelpad = 9
            ax.tick_params(axis="x", length=4, width=.75, pad=5)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#E7EDF2", linewidth=.7)
            ax.hlines(rows, within, between, color="#7F92A5", linewidth=1.05, zorder=2)
            ax.plot(between, rows, ls="none", clip_on=False, zorder=3, **markers[1])
            ax.plot(within, rows, ls="none", clip_on=False, zorder=4, **markers[0])

        legend = [Line2D([], [], ls="none", label=label, **marker) for label, marker in zip(
            ("Same species", "Other species in genus"), markers,
        )]
        fig.legend(handles=legend, ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(.65, .015),
                   fontsize=12.4, handletextpad=.55, columnspacing=2.6)
        fig.savefig(output / f"{FIGURE_STEM}.png", dpi=300, metadata={"Description": caption})
        fig.savefig(output / f"{FIGURE_STEM}.svg", metadata={"Description": caption, "Date": None})
        plt.close(fig)


def main():
    trials, flattened, taxonomy = load_inputs(ROOT)
    chemistry, n_metabolites = chemical_distances(ROOT, sorted(trials.strain.unique()))
    matched, excluded = measure_triplets(trials, flattened, chemistry)
    species = summarize_species(matched, taxonomy)
    caption = (
        f"Within-genus distances for {len(species)} bacterial species. Filled and open points show "
        "weighted mean distances from a reference strain to another strain of the same species or of "
        "another species within its genus. Parentheses give the number of focal strains. Both panels "
        f"use the same {species.n_triplets.sum()} co-measured triplets "
        f"({species.n_triplet_worm_observations.sum()} triplet–worm observations from "
        f"{len(matched[WORM].drop_duplicates())} worms on {matched.date.nunique()} days). "
        f"Both panels exclude {len(excluded)} observations with no shared complete neuron class. "
        f"Chemical distance is the median absolute log₂ concentration ratio across {n_metabolites} measured "
        "metabolites (1 denotes a typical twofold difference). The chemistry and neural recordings used separate "
        "cultures matched by strain, with one chemical profile per strain. Neural distance averages the RMS "
        "differences of 0–36 s ΔF/F₀ waveforms across neuron "
        "classes with complete curves for all three strains, after averaging QC-passing repeats at each time point "
        "within worm and strain. Each focal strain serves as a reference. Means give equal weight to worms within "
        "day, days within triplet, triplets within comparator species, comparator species within reference strain, "
        "and reference strains within focal species."
    )
    output = ROOT / "output/species_profile_similarity_145strains"
    output.mkdir(parents=True, exist_ok=True)
    draw_figure(species, caption, output)
    species.to_csv(output / "species_distances.csv", index=False, float_format="%.10g")
    (output / "figure_caption.txt").write_text(caption + "\n", encoding="utf-8")
    print(species.iloc[:, :9].round(5).to_string(index=False))
    print("Triplet–worm observations without a shared complete neuron class:")
    print(excluded.to_string(index=False))
    print(caption)


if __name__ == "__main__":
    main()
