"""Global-only Figure 4 and separately labeled within-genus support.

Display only: saved scatter coordinates, fits and chemical associations are used.
No fitting, chemical selection or random sampling is performed here.
"""
from pathlib import Path
import hashlib
import json
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .constants import NEURONS
from .global_local_display import PANELS, plot_global_local
from .local_states import GROUPS
from .score_subsampling_display import FEATURES, LABELS, COLORS
from .style import apply_style, save_figure


CHEMICAL_CAPTION = (
    'B, metabolite concentrations versus the global score. Dots show '
    'abundance-adjusted rank correlations between concentration and the global '
    'score across all 106 strains; horizontal lines show the central 95% '
    'range across 5,000 random subsets of 53 strains. Lines are subset ranges, '
    'not confidence intervals. Orange denotes higher and blue lower concentrations '
    'associated with higher global scores. Adjustment removes the rank of the broad '
    'abundance reference B, excluding the target measurement family. The four score '
    'members, weights, full-cohort standardization, B centers and six target annotations '
    'were fixed before subsampling. Targets are nonmembers selected descriptively as '
    'the original three strongest positive and three strongest negative unadjusted '
    'associations. This composition-level interpretation applies to the global score '
    'and is not assigned to the independently learned within-genus scores. Overlapping '
    'subsets assess stability in this cohort, not independent validation or mechanism.'
)

CAPTION = (
    'A global chemical score and its composition-level meaning. A, all 106 strains '
    'shown against the same saved global chemical score. Each point is one strain; '
    'point color is uniform. Neural projection is the observed unit-neural vector '
    'minus the global mean, dotted with the unit-length saved 13-neuron slope '
    'direction. The line is the projection of saved OLS predictions, not a new '
    'regression. The score and direction were learned on these displayed strains; '
    'the positive fitted projection slope follows from the learned direction '
    'and is not independent prediction evidence. ' + CHEMICAL_CAPTION + ' '
    'Both panels describe the same global score. Independently fitted within-genus '
    'scores are displayed in a separate supporting figure. No model fitting, '
    'feature selection or resampling was performed for this figure.'
)

POSTER_CAPTION = (
    'A, the global chemical score versus its fitted neural projection in all '
    '106 strains; one point per strain. The line is descriptive, not independent '
    'prediction evidence. B, six nonmember metabolites associated with the same '
    'global score: dots show abundance-adjusted rank correlations between '
    'concentration and the global score in all 106 strains; lines show central 95% '
    'ranges across 5,000 random half-samples (53 strains), not confidence intervals. '
    'The six metabolites were selected from the full-cohort associations and held '
    'fixed during subsampling. Orange and blue denote higher and lower '
    'concentrations associated with higher global scores.'
)

LOCAL_CAPTION = (
    'Independently fitted within-genus patterns. A–B, Bacteroides (29 strains) '
    'and Bifidobacterium (11 strains). Each genus uses its own saved chemical '
    'score, neural center and fitted unit-length 13-neuron projection direction. '
    'Neither chemical score is the global score in main Figure 4; neither '
    'neural projection is its global direction. Shared numerical limits do '
    'not make the two axes biologically identical. Points are observed '
    'projections and lines are projected saved OLS predictions. Blue, gray '
    'and orange denote within-genus score thirds (10/10/9 and 4/4/3). '
    'C–D, observed neural means in each third minus the corresponding genus '
    'mean, with the original shared color scale and no neuron z-scoring. '
    'All 13 neurons are shown. Bacteroides chemical selection uses the '
    'ADF-minus-ASH objective; Bifidobacterium uses total 13-coordinate SSE. '
    'The two genera are subsets of the global cohort. These independently '
    'learned, descriptive patterns do not validate the global-score relationship '
    'within each genus. Learned projection directions impose positive fitted '
    'slopes. The display performs no new fitting or selection.'
)


def interpretation_table(baseline, summary):
    """Six full-cohort points and the matching n=53 adjusted subset ranges."""
    full = baseline.set_index('feature').loc[FEATURES]
    half = summary.loc[summary.method.eq('adjusted') &
                       summary.sample_size.eq(53)].set_index('feature').loc[FEATURES]
    assert full.index.is_unique and half.index.is_unique
    result = pd.DataFrame({
        'feature': FEATURES, 'label': LABELS,
        'full_rho': full.adjusted_rho.to_numpy(),
        'subset_q025': half.rho_q025.to_numpy(),
        'subset_q975': half.rho_q975.to_numpy(),
        'expected_sign': full.expected_sign.to_numpy(),
    })
    assert np.isfinite(result[['full_rho', 'subset_q025', 'subset_q975']]).all().all()
    assert result[['full_rho', 'subset_q025', 'subset_q975']].abs().max().max() < .8
    return result


def draw_chemical_meaning(ax, table, fontsize=10):
    """One marker per target; the zero line separates lower from higher."""
    ax.set(xlim=(-.8, .8), ylim=(5.65, -.65), xticks=[-.5, 0, .5])
    ax.axvline(0, color='#ADB5B9', lw=.8, zorder=0)
    ax.axhline(2.5, color='#E2E6E8', lw=.7, zorder=0)
    for y, row, color in zip(range(6), table.itertuples(), COLORS):
        ax.plot([row.subset_q025, row.subset_q975], [y, y], color=color,
                lw=2.0, solid_capstyle='round', zorder=2)
        ax.scatter(row.full_rho, y, s=35, color=color, edgecolor='white',
                   linewidth=.6, zorder=3)
    ax.set_yticks(range(6), table.label)
    ax.tick_params(axis='y', length=0, pad=7, labelsize=fontsize)
    ax.tick_params(axis='x', labelsize=fontsize-1)
    for label, color in zip(ax.get_yticklabels(), COLORS):
        label.set_color(color)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Correlation with global score (ρ)', fontsize=fontsize, labelpad=6)


def plot_global_focus(scores, table):
    """One score throughout: global projection on the left, meaning on the right."""
    part = scores.loc[scores.panel.eq('All strains')].sort_values(['chemical_score', 'strain'])
    fig = plt.figure(figsize=(11.6, 4.5))
    ax = fig.add_axes([.075, .18, .36, .63])
    ax.scatter(part.chemical_score, part.display_projection, color='#70858F', s=35,
               alpha=.85, edgecolor='white', linewidth=.5, zorder=3)
    ax.plot(part.chemical_score, part.display_prediction, color='#35464F', lw=1.5, zorder=2)
    ax.axhline(0, color='#D6DDE0', lw=.7, zorder=1)
    x = part.chemical_score
    yy = part[['display_projection', 'display_prediction']].to_numpy()
    xpad, ypad = .07 * np.ptp(x), .08 * np.ptp(yy)
    ax.set(xlim=(x.min()-xpad, x.max()+xpad),
           ylim=(yy.min()-ypad, yy.max()+ypad),
           xlabel='Global chemical score', ylabel='Neural projection',
           yticks=[-1, -.5, 0, .5])
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#EDF0F2', lw=.6)
    chem_ax = fig.add_axes([.75, .18, .23, .63])
    draw_chemical_meaning(chem_ax, table, fontsize=11)
    chem_ax.set_xlabel('Correlation with global score (ρ)', fontsize=10.5)
    fig.text(.03, .93, 'A', fontsize=15, weight='bold', va='center')
    fig.text(.255, .93, 'All 106 strains', fontsize=13, ha='center', va='center')
    fig.text(.505, .93, 'B', fontsize=15, weight='bold', va='center')
    fig.text(.757, .93, 'Metabolite concentrations vs global score',
             fontsize=12, ha='center', va='center')
    return fig, ax, chem_ax


def plot_local_support(scores, heat):
    """Move the saved genus panels into their own explicitly local figure."""
    fig = plot_global_local(scores, heat)
    axes = list(fig.axes)
    axes[0].remove()
    axes[1].remove()
    for label in list(fig.texts):
        label.remove()
    fig.set_size_inches(10.5, 7.6)
    fig.suptitle('Independently fitted within-genus patterns', y=.985,
                 fontsize=15, weight='bold')
    for k, panel in enumerate(PANELS[1:]):
        left = [.105, .61][k]
        ax, heat_ax = axes[2*k+2:2*k+4]
        ax.set_position([left, .56, .35, .26])
        heat_ax.set_position([left, .18, .35, .27])
        ax.set_xlabel('Genus-specific chemical score', fontsize=10.5)
        ax.set_ylabel('Genus-specific\nneural projection' if k == 0 else '', fontsize=11)
        heat_ax.set_yticks(range(13), NEURONS if k == 0 else ['']*13)
        for target, letter in [(ax, 'AB'[k]), (heat_ax, 'CD'[k])]:
            for label in list(target.texts):
                label.remove()
            target.text(-.17, 1.02, letter, transform=target.transAxes,
                        fontsize=14, weight='bold')
        fig.text(left+.175, .915, panel, fontsize=14, fontstyle='italic', ha='center')
        fig.text(left+.175, .872, f'{int(scores.panel.eq(panel).sum())} strains',
                 fontsize=10.5, color='#4C5357', ha='center')
    fig.text(.535, .48, 'Observed neural deviations', ha='center', fontsize=11)
    fig.text(.535, .10, 'Within-genus score thirds', ha='center', fontsize=10)
    axes[-1].set_position([.385, .055, .30, .014])
    axes[-1].set_xlabel('Observed unit coefficient − genus mean', fontsize=10, labelpad=3)
    return fig, axes


def render_interpreted_figure4(root):
    """Export global-only Figure 4 and independent within-genus support."""
    root = Path(root)
    original = root / 'poster/data/prepared/global_local_display_20261012'
    subsets = root / 'poster/data/prepared/chemical_score_random_subsamples_20261016'
    paths = [original/'scatter_data.csv', original/'heatmap_data.csv',
             subsets/'baseline.csv', subsets/'summary.csv']
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    before = {str(p.relative_to(root)): digest(p) for p in paths}
    # Verify data identity against the existing analysis manifests, without
    # requiring old rendering-code/output hashes to describe the new layout.
    for path in paths:
        manifest = json.loads((path.parent/'manifest.json').read_text())
        key = str(path.relative_to(root)) if path.parent == original else path.name
        assert digest(path) == manifest['output_sha256'][key], path
    scores, heat, baseline, summary = [pd.read_csv(p) for p in paths]
    table = interpretation_table(baseline, summary)
    output = root / 'poster/data/prepared/figure4_global_focus_20261017'
    output.mkdir(exist_ok=True)
    with plt.rc_context():
        apply_style()
        fig, global_ax, chemical_ax = plot_global_focus(scores, table)
        global_part = scores.loc[scores.panel.eq('All strains')].sort_values(['chemical_score', 'strain'])
        np.testing.assert_allclose(global_ax.collections[0].get_offsets(),
                                   global_part[['chemical_score', 'display_projection']], atol=0, rtol=0)
        np.testing.assert_allclose(global_ax.lines[0].get_xdata(), global_part.chemical_score, atol=0, rtol=0)
        np.testing.assert_allclose(global_ax.lines[0].get_ydata(), global_part.display_prediction, atol=0, rtol=0)
        for y, (collection, row) in enumerate(zip(chemical_ax.collections, table.itertuples())):
            np.testing.assert_allclose(collection.get_offsets(), [[row.full_rho, y]], atol=0, rtol=0)
            np.testing.assert_allclose(chemical_ax.lines[y+2].get_xdata(),
                                       [row.subset_q025, row.subset_q975], atol=0, rtol=0)
        assert len(fig.axes) == 2
        exports = save_figure(fig, root/'poster/figures/main/fig04_global_score_interpretation')
        plt.close(fig)
        local_fig, old_axes = plot_local_support(scores, heat)
        for k, panel in enumerate(PANELS[1:], 1):
            part = scores.loc[scores.panel.eq(panel)].sort_values(['chemical_score', 'strain'])
            ax = old_axes[2*k]
            for group, collection in zip(GROUPS, ax.collections):
                expected = part.loc[part.rank_group.eq(group), ['chemical_score', 'display_projection']]
                np.testing.assert_allclose(collection.get_offsets(), expected, atol=0, rtol=0)
            np.testing.assert_allclose(ax.lines[0].get_xdata(), part.chemical_score, atol=0, rtol=0)
            np.testing.assert_allclose(ax.lines[0].get_ydata(), part.display_prediction, atol=0, rtol=0)
            matrix = heat.loc[heat.panel.eq(panel)].pivot(
                index='neuron', columns='rank_group', values='centered_mean').loc[NEURONS, GROUPS]
            np.testing.assert_allclose(old_axes[2*k+1].collections[0].get_array().ravel(),
                                       matrix.to_numpy().ravel(), atol=0, rtol=0)
        assert old_axes[2].get_xlim() == old_axes[4].get_xlim()
        assert old_axes[2].get_ylim() == old_axes[4].get_ylim()
        assert old_axes[3].collections[0].get_clim() == old_axes[5].collections[0].get_clim()
        exports += save_figure(local_fig, root/'poster/figures/supporting/fig04_independent_within_genus')
        plt.close(local_fig)

    # Existing validation is supporting material; preserve its bytes and old links.
    validation_copies = []
    for ext in ['png', 'svg', 'pdf']:
        old = root/f'poster/figures/main/fig04_global_score_validation.{ext}'
        target = root/f'poster/figures/supporting/fig04_global_score_validation.{ext}'
        before[str(old.relative_to(root))] = digest(old)
        if target.exists():
            assert digest(target) == digest(old), target
        else:
            shutil.copy2(old, target)
        validation_copies.append(target)
    table.to_csv(output/'chemical_meaning_display.csv', index=False)
    (output/'caption.txt').write_text(CAPTION + '\n')
    (output/'poster_caption.txt').write_text(POSTER_CAPTION + '\n')
    (output/'chemical_panel_caption.txt').write_text(CHEMICAL_CAPTION + '\n')
    (output/'within_genus_caption.txt').write_text(LOCAL_CAPTION + '\n')
    global_part.to_csv(output/'global_scatter_display.csv', index=False)
    assert all(digest(root/p) == value for p, value in before.items())
    code = [Path(__file__), Path(__file__).with_name('global_local_display.py'),
            Path(__file__).with_name('style.py'), Path(__file__).with_name('score_subsampling_display.py')]
    manifest = dict(
        date='2026-10-17', fits_executed=0, resampling_executed=0,
        original_overview='poster/figures/main/fig04_global_and_local_states',
        display_change='Global scatter and global chemical meaning only in main A-B; independently fitted genus panels and existing validation in supporting figures',
        chemical_points='Full-cohort abundance-adjusted correlations, n=106',
        chemical_lines='Central 95% subset range, n=53, 5000 saved draws; not confidence intervals',
        verification='146 scatter points, 3 fit lines, 78 local heat cells, 6 chemical dots and 6 ranges match saved data',
        main_strains=106, support_strains={'Bacteroides':29, 'Bifidobacterium':11},
        main_scatter_color='Uniform blue-grey; no score thirds or genus coloring',
        design_references=[
            'https://www.nature.com/articles/nmeth0211-101',
            'https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003833',
            'https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/',
        ],
        input_sha256=before,
        code_sha256={str(p.relative_to(root)): digest(p) for p in code},
        output_sha256={str(p.relative_to(root)): digest(p) for p in
                       [*exports, *validation_copies, output/'chemical_meaning_display.csv', output/'caption.txt',
                        output/'poster_caption.txt', output/'chemical_panel_caption.txt',
                        output/'within_genus_caption.txt', output/'global_scatter_display.csv']},
    )
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return exports, table
