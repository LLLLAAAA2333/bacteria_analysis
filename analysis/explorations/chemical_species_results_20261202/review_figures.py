"""Presentation figures from saved measurements and predictions, without model fitting."""
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports"
POP = REPORTS / "population"
TRIAL = ROOT / "analysis/explorations/trial_report_figures_20261201"
CHEM = REPORTS / "chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables"
PAIRS = REPORTS / "poster/migration_unbinned_20261010/tables/fig03_162concentration_matched_pairs.csv"
NAVY, COPPER, GRAY = "#24496B", "#985125", "#59616B"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13.2, "axes.labelcolor": "#222833",
    "xtick.color": "#303744", "ytick.color": "#303744", "text.color": "#202632",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8,
    "figure.facecolor": "#FFFFFF", "savefig.facecolor": "#FFFFFF",
    "legend.frameon": False, "axes.unicode_minus": True,
})


def png(fig):
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=175, bbox_inches="tight", pad_inches=.10)
    plt.close(fig)
    return stream.getvalue()


def paired_dots(labels, first, second, series, xlabel, limits, ticks):
    fig, ax = plt.subplots(figsize=(9.8, 3.55))
    y = np.arange(len(labels))
    for row, a, b in zip(y, first, second):
        ax.plot([a, b], [row-.10, row+.10], color="#AFB7C0", lw=1.6, zorder=1)
    ax.scatter(first, y-.10, s=58, color=NAVY, edgecolors="white", lw=.7, label=series[0], zorder=3)
    ax.scatter(second, y+.10, s=57, marker="D", color=COPPER, edgecolors="white", lw=.7,
               label=series[1], zorder=4)
    ax.set(yticks=y, yticklabels=labels, xticks=ticks, xlim=limits, xlabel=xlabel)
    ax.set_ylim(len(y)-.40, -.60)
    ax.grid(axis="x", color="#E1E4E7", zorder=0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.legend(loc="lower left", bbox_to_anchor=(0,1.01), borderaxespad=0,
              ncol=2, handlelength=1.0, columnspacing=1.9, fontsize=12)
    fig.subplots_adjust(left=.28, right=.97, top=.86, bottom=.22)
    return png(fig)


def annotation_figure():
    table = pd.read_csv(POP/"population_exploration_20260930/tables/chemical_groups_audit.csv")
    selected = table[table.kind.eq("annotation") & table.primary_candidate].sort_values("pair_rho_median")
    assert len(selected) == 7
    short = {"Pteridines and derivatives":"Pteridines", "Lineolic acids and derivatives":"Linoleic acid derivatives",
             "Proline and derivatives":"Proline derivatives", "Alpha hydroxy acids and derivatives":"α-Hydroxy acids",
             "Beta hydroxy acids and derivatives":"β-Hydroxy acids"}
    return paired_dots(selected.label.replace(short), selected.pair_rho_median,
                       selected.within_genus_pair_rho_median, ["All strains","Within genera"],
                       "Median pairwise Spearman correlation", (-.02,1.02), np.arange(0,1.01,.2))


def genus_strains_figure():
    tables = REPORTS/"genus/exploration_genus_patterns_independent_20261003/chemical/tables"
    scores = pd.read_csv(tables/"strain_module_scores.csv",index_col="strain")
    taxonomy = pd.read_csv(tables/"sample_context_main.csv",index_col="strain")
    data = scores.join(taxonomy[["genus"]], validate="one_to_one")
    genera = data.genus.value_counts().head(2).index.tolist()
    assert genera == ["Bacteroides", "Bifidobacterium"]
    panels = [("C04", "Lactate / threonine"), ("C07", "Phenyllactic acid"), ("C15", "Acetylated compounds")]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.35), sharex=True, sharey=True)
    rng = np.random.default_rng(42)
    for i, (genus,color) in enumerate(zip(genera,[NAVY,COPPER])):
        group = data[data.genus.eq(genus)]
        # Identical strain positions in each panel. Jitter affects only the categorical axis.
        y = i + rng.uniform(-.21, .21, len(group))
        for ax, (module, label) in zip(axes,panels):
            ax.scatter(group[module], y, s=27, color=color, alpha=.78, linewidths=.3, edgecolors="white")
            ax.set_title(f"{module} · {label}", fontsize=12.7, pad=10)
    assert ((data.genus.eq(genera[0]) & data.C04.gt(0)).sum(),
            (data.genus.eq(genera[0]) & data.C07.lt(0)).sum(),
            (data.genus.eq(genera[1]) & data.C15.gt(0)).sum()) == (28, 28, 11)
    values = data[data.genus.isin(genera)][[k for k,_ in panels]].to_numpy()
    low, high = np.floor(values.min()), np.ceil(values.max())
    for ax in axes:
        ax.axvline(0, ls="--", color=GRAY, lw=1, zorder=0)
        ax.set(xlim=(low-.15, high+.15), ylim=(1.6,-.60), yticks=[0,1],
               yticklabels=[f"{name} ({data.genus.eq(name).sum()})" for name in genera],
               xticks=np.arange(2*np.ceil(low/2),high+0.1,2))
        ax.tick_params(axis="y",length=0,pad=5)
        ax.spines["left"].set_visible(False)
    fig.supxlabel("Chemical-group score relative to the 13-genus reference", x=.60,y=.035, fontsize=13.5)
    fig.subplots_adjust(left=.20, right=.99, bottom=.23, top=.83, wspace=.16)
    return png(fig)


def genus_modules_figure():
    table = pd.read_csv(REPORTS/"genus/exploration_genus_patterns_independent_20261003/chemical/tables/module_summary.csv")
    ranked = table[table.pair_scope.eq("cross_family_pairs")].sort_values("within_genus_equal_genus_r_median")
    selected = pd.concat([ranked.head(2),ranked.tail(2)]).set_index("module")
    labels = {"C12":"C12  ·  Pterin group", "C04":"C04  ·  Threonine group",
              "C10":"C10  ·  Anserine group", "C09":"C09  ·  Indoxyl sulfate group"}
    assert set(selected.index) == set(labels)
    return paired_dots([labels[k] for k in selected.index], selected.between_genus_r_median,
                       selected.within_genus_equal_genus_r_median, ["Between genera","Within genera"],
                       "Median correlation across measurement families", (0,.9), np.arange(0,.81,.2))


def taxonomic_figure():
    table = pd.read_csv(POP/"population_first_20260930/tables/shared_task_genus_results.csv")
    part = table.pivot(index="genus", columns="model", values="recall").sort_values("neural_raw", ascending=False)
    n = table.groupby("genus").n_strains.first().reindex(part.index)
    assert n.sum() == 74 and len(n) == 8
    return paired_dots([f"{k} ({n[k]})" for k in part.index], 100*part.neural_raw,
                       100*part.chemical_log2fc, ["Neural response","Chemical profile"],
                       "Correct genus within each genus (%)", (-3,103), np.arange(0,101,20))


def case_figure():
    chem = pd.read_csv(CHEM/"fresh_chemical_log2.csv", index_col=0)
    scores = pd.read_csv(TRIAL/"six_sources_trial_predictions.csv")
    ids = set(scores.sample_id)
    pairs = pd.read_csv(PAIRS)
    panel = pairs[pairs.strain_a.isin(ids) & pairs.strain_b.isin(ids)].copy()
    case = panel[panel.strain_a.eq("A013") & panel.strain_b.eq("A014")].iloc[0]
    x, y = chem.loc["A013"], chem.loc["A014"]
    assert len(panel)==15 and len(x)==162
    np.testing.assert_allclose(np.sqrt(np.mean((x-y)**2)), case.chemical_distance, atol=1e-12)
    assert [(panel[k]<case[k]).sum()+1 for k in ("chemical_distance","neural_distance")]==[3,1]
    fig,(ax,ranks)=plt.subplots(1,2,figsize=(10.7,3.55),gridspec_kw={"width_ratios":[1,1.45]})
    lo,hi=np.floor(min(x.min(),y.min())),np.ceil(max(x.max(),y.max()))
    ax.plot([lo,hi],[lo,hi],color="#838B93",lw=1.2,ls="--",zorder=1)
    ax.scatter(x,y,color=NAVY,alpha=.73,s=19,lw=0,zorder=2)
    ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel="A013 · log₂(c / 1 ng mL⁻¹)",ylabel="A014 · log₂(c / 1 ng mL⁻¹)")
    ax.set_aspect("equal")
    ax.set_title("162 measured features",fontsize=14)
    ys=[1,0]
    for ycoord,field in zip(ys,["chemical_distance","neural_distance"]):
        ranks.hlines(ycoord,1,15,color="#C5CDD3",lw=1.5)
        ranks.scatter(np.arange(1,16),np.full(15,ycoord),s=31,color="#A8B1BA",zorder=2)
        rank=int((panel[field]<case[field]).sum()+1)
        ranks.scatter(rank,ycoord,s=95,color=COPPER,marker="D",zorder=3)
        ranks.text(rank,ycoord+.20,f"{rank} of 15",ha="center",fontsize=12,color=COPPER)
    ranks.set(xlim=(.3,15.7),ylim=(-.48,1.72),yticks=ys,yticklabels=["Chemistry","Neural pattern"],
              xticks=[1,5,10,15],xlabel="Pair rank  ·  1 = closest")
    ranks.tick_params(axis="y",length=0,pad=8)
    ranks.spines["left"].set_visible(False)
    ranks.set_title("All 15 pairs among the six test strains",fontsize=14)
    ranks.legend(handles=[Line2D([],[],marker="D",color=COPPER,linestyle="None",label="A013 / A014")],
                 loc="upper right",fontsize=11)
    fig.subplots_adjust(left=.09,right=.98,bottom=.20,top=.86,wspace=.44)
    return png(fig)


def species_confusion():
    table=pd.read_csv(TRIAL/"six_sources_trial_predictions.csv")
    ref=pd.read_csv(POP/"exploration_20260929/tables/taxonomy.csv").set_index("sample_id").species_clean
    names=["Bacteroides caccae","Bacteroides coprophilus","Bacteroides nordii",
           "Bacteroides ovatus","Bacteroides uniformis"]
    short=[name.split()[1] for name in names]
    abbr=["Cac","Cop","Nor","Ova","Uni"]
    cmap=LinearSegmentedColormap.from_list("blues",["#FCFCFC","#ADC2D4",NAVY])
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.8),sharey=True)
    for ax,scheme,title,correct in zip(axes,["six_strains_animal","six_strains_date"],
                                      ["New animal","New recording date"],[184,74]):
        part=table[table.scheme.eq(scheme)]
        assert part.record_id.is_unique and len(part)==308
        actual=part.sample_id.map(ref); predicted=part.predicted.map(ref)
        assert set(actual)==set(names) and set(predicted)==set(names)
        counts=pd.crosstab(actual,predicted).reindex(index=names,columns=names).to_numpy()
        assert counts.trace()==correct and counts.sum()==308
        frac=counts/counts.sum(axis=1)[:,None]
        ax.imshow(frac,cmap=cmap,vmin=0,vmax=1,aspect="auto")
        for i in range(5):
            for j in range(5):
                ax.text(j,i,str(counts[i,j]),ha="center",va="center",
                        color="white" if frac[i,j]>.62 else "#202932",fontsize=13,
                        fontweight="bold" if i==j else "normal")
                if i==j:
                    ax.add_patch(plt.Rectangle((j-.48,i-.48),.96,.96,fill=False,lw=1.4,color=NAVY))
        ax.set_title(f"{title} · {correct}/308",fontsize=14)
        ax.set(xticks=range(5),xticklabels=abbr, yticks=range(5),
               yticklabels=[f"{n} ({m})" for n,m in zip(short,counts.sum(axis=1))],xlabel="Predicted species")
        ax.tick_params(length=0,pad=5)
        for spine in ax.spines.values(): spine.set_visible(False)
    axes[0].set_ylabel("True Bacteroides species")
    fig.subplots_adjust(left=.22,right=.98,top=.86,bottom=.19,wspace=.16)
    return png(fig)
