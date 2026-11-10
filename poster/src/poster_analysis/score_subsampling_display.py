"""Figures from saved random-subset results; no fitting or resampling."""
from pathlib import Path
import hashlib
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .style import apply_style, save_figure


FEATURES = [
    'Glucaric acid', 'Glycerol 3-phosphate', 'Pantothenic acid(VB5)',
    '2-Hydroxycaproic acid', 'p-Hydroxymandelic acid', 'Phenyllactic acid',
]
LABELS = [name.replace('(VB5)', '') for name in FEATURES]
COLORS = ['#C66B36'] * 3 + ['#347FA3'] * 3
METHOD_TITLES = {'raw': 'Unadjusted', 'adjusted': 'Abundance-adjusted'}
SIZES = [27, 53, 80]

COMMON_CAPTION = (
    'The original four-member chemical score, weights and full-cohort standardization '
    'were held fixed. At each sample size, 5,000 subsets were sampled uniformly from '
    '106 strains, without replacement within each subset (seed 20261016). '
    'The six nonmember annotations were fixed before subsampling: the three strongest '
    'positive and three strongest negative unadjusted associations in the original '
    'full-cohort description. Unadjusted values are Spearman correlations. '
    'Abundance-adjusted values correlate score and target rank residuals after removing '
    'the broad chemical abundance reference B; the target measurement family is excluded '
    'from B, and full-cohort family centers remain fixed. Orange and blue in the '
    'association plots identify originally positive and negative associations. '
    'These overlapping subsets assess stability within the existing mixed-genus cohort; '
    'they are not independent biological replicates or external validation.'
)


def _association_axes(ax, labels=False):
    ax.set(xlim=(-1, 1), ylim=(5.6, -.65), xticks=[-1, -.5, 0, .5, 1])
    ax.set_yticks(np.arange(6), LABELS if labels else [''] * 6)
    ax.tick_params(axis='y', length=0, pad=10)
    ax.axvline(0, color='#889297', lw=.9, zorder=0)
    ax.axhline(2.5, color='#DDE1E3', lw=.7, zorder=0)
    ax.grid(axis='x', color='#EDF0F2', lw=.6)
    ax.spines['left'].set_visible(False)
    if labels:
        for tick, color in zip(ax.get_yticklabels(), COLORS):
            tick.set_color(color)


def _association_points(ax, summary, baseline, method, sample_size):
    part = summary.loc[(summary.method == method) &
                       (summary.sample_size == sample_size)].set_index('feature').loc[FEATURES]
    full = baseline.set_index('feature').loc[FEATURES, f'{method}_rho']
    for y, (_, row), value, color in zip(range(6), part.iterrows(), full, COLORS):
        # Small vertical separation keeps the full-cohort reference visible when
        # it nearly coincides with the subset median. The y axis is categorical.
        ax.plot([row.rho_q025, row.rho_q975], [y + .10] * 2,
                lw=2.2, color=color, solid_capstyle='round', zorder=2)
        ax.scatter(row.rho_median, y + .10, s=40, color=color,
                   edgecolor='white', linewidth=.5, zorder=3)
        ax.scatter(value, y - .13, s=25, marker='D', color='#313B40', zorder=4)


def _association_legend(fig):
    handles = [
        Line2D([0], [0], color='#69757A', lw=2.2, marker='o', markersize=5,
               label='Subset median + central 95% range'),
        Line2D([0], [0], color='#313B40', lw=0, marker='D', markersize=4.5,
               label='All 106 strains'),
    ]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.59, .015),
               ncol=2, frameon=False, fontsize=10, columnspacing=2.0)


def plot_half_samples(summary, baseline):
    """Compact interpretation display: six directions, raw and adjusted, n=53."""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.7))
    fig.subplots_adjust(left=.255, right=.98, bottom=.20, top=.79, wspace=.13)
    fig.suptitle('Chemical associations persist in random half-samples',
                 x=.52, y=.97, fontsize=15, weight='bold')
    for j, (ax, method) in enumerate(zip(axes, ['raw', 'adjusted'])):
        _association_axes(ax, labels=j == 0)
        _association_points(ax, summary, baseline, method, 53)
        ax.set_title(METHOD_TITLES[method], pad=14, fontsize=12)
        ax.set_xlabel('Correlation with chemical score', labelpad=9)
    _association_legend(fig)
    return fig


def plot_sample_sizes(summary, baseline):
    """Identical correlation axes show the range at all saved subset sizes."""
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.8))
    fig.subplots_adjust(left=.235, right=.985, bottom=.20, top=.79, wspace=.16)
    fig.suptitle('Chemical associations across random subset sizes',
                 x=.53, y=.97, fontsize=15, weight='bold')
    for j, (ax, size) in enumerate(zip(axes, SIZES)):
        _association_axes(ax, labels=j == 0)
        _association_points(ax, summary, baseline, 'adjusted', size)
        ax.set_title(f'{size} of 106 strains', pad=14, fontsize=12)
    fig.text(.61, .12, 'Abundance-adjusted correlation with chemical score',
             ha='center', fontsize=11)
    _association_legend(fig)
    return fig


def plot_joint_stability(joint):
    """All-six sign retention, with a full 0–100% scale and exact percentages."""
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    fig.subplots_adjust(left=.16, right=.98, bottom=.20, top=.72, wspace=.15)
    fig.suptitle('Joint stability of the six chemical associations',
                 x=.52, y=.97, fontsize=15, weight='bold')
    for j, (ax, method) in enumerate(zip(axes, ['raw', 'adjusted'])):
        part = joint.loc[joint.method == method].set_index('sample_size').loc[SIZES]
        values = 100 * part.all_six_fraction.to_numpy()
        ax.barh(range(3), [100] * 3, height=.48, color='#E5E9EB', zorder=1)
        ax.barh(range(3), values, height=.48, color='#347FA3', zorder=2)
        for y, value in enumerate(values):
            ax.text(value - 3, y, f'{value:.2f}%', ha='right', va='center',
                    color='white', fontsize=11, weight='bold')
        ax.set(xlim=(0, 100), ylim=(2.6, -.6), xticks=[0, 25, 50, 75, 100])
        ax.set_yticks(range(3), [f'{n} of 106' for n in SIZES] if j == 0 else [''] * 3)
        ax.tick_params(axis='y', length=0, pad=10)
        ax.spines['left'].set_visible(False)
        ax.set_title(METHOD_TITLES[method], pad=16, fontsize=12)
        ax.grid(axis='x', color='#EDF0F2', lw=.6, zorder=0)
        ax.set_axisbelow(True)
        if j == 0:
            ax.set_ylabel('Strains per subset', labelpad=10)
    fig.text(.57, .06, 'Subsets retaining all six directions (%)', ha='center', fontsize=11)
    return fig


def render_subsample_figures(source, output):
    """Read saved summaries and export three figures plus captions/provenance.

    source: prepared random-subsample directory; output: under poster/figures.
    The statistical tables and original Figure 4 are not modified.
    """
    source, output = Path(source), Path(output)
    filenames = ['baseline.csv', 'summary.csv', 'joint_stability.csv',
                 'execution_parameters.json']
    paths = [source / name for name in filenames]
    baseline, summary, joint = [pd.read_csv(p) for p in paths[:3]]
    settings = json.loads(paths[3].read_text())
    assert settings['sample_sizes'] == SIZES and settings['n_draws_per_size'] == 5000
    assert list(settings['expected_signs']) == FEATURES
    assert len(baseline) == 6 and len(summary) == 36 and len(joint) == 6
    assert set(summary.method) == {'raw', 'adjusted'}
    assert not summary.duplicated(['sample_size', 'method', 'feature']).any()
    assert np.isfinite(summary[['rho_q025', 'rho_median', 'rho_q975']]).all().all()
    assert ((summary.rho_q025 <= summary.rho_median) &
            (summary.rho_median <= summary.rho_q975)).all()
    assert (summary.n_draws == 5000).all() and (joint.n_draws == 5000).all()
    output.mkdir(parents=True, exist_ok=True)
    specs = [
        ('01_half_sample_associations', plot_half_samples, (summary, baseline),
         'Circles and lines show medians and central 95% ranges over 5,000 random '
         'subsets of 53 strains; diamonds show all 106 strains. Ranges describe subset '
         'variation within this finite cohort, not population confidence intervals.'),
        ('02_sample_size_associations', plot_sample_sizes, (summary, baseline),
         'Abundance-adjusted associations at each saved subset size. Circles and lines '
         'show medians and central 95% ranges; diamonds show all 106 strains. The three '
         'panels use identical axes. Ranges describe subset variation, not confidence intervals.'),
        ('03_joint_direction_stability', plot_joint_stability, (joint,),
         'Bars show the percentage of 5,000 subsets retaining all six expected signs '
         'simultaneously. Grey remainders denote subsets where at least one direction '
         'was not retained. Retention concerns sign, not statistical significance. '
         'Observed 100% retention does not guarantee every possible subset retains all six signs.'),
    ]
    exports, captions = [], {}
    with plt.rc_context():
        apply_style()
        for name, plot, args, caption in specs:
            fig = plot(*args)
            exports.extend(save_figure(fig, output / name))
            plt.close(fig)
            captions[name] = caption + ' ' + COMMON_CAPTION
    captions_path = output / 'captions.json'
    captions_path.write_text(json.dumps(captions, indent=2) + '\n')
    overview = ['# Chemical score: random-subset figure candidates\n',
                'Candidate 1 combines composition-level interpretation with half-sample '
                'stability. Candidates 2 and 3 provide supporting stability views.\n']
    for i, (name, _, _, caption) in enumerate(specs, 1):
        overview.extend([
            f'## Candidate {i}\n',
            f'![Candidate {i}]({(output / (name + ".png")).resolve()})\n',
            caption + '\n',
            f'[SVG]({(output / (name + ".svg")).resolve()}) · '
            f'[PDF]({(output / (name + ".pdf")).resolve()})\n',
        ])
    overview.extend(['## Shared methods and scope\n', COMMON_CAPTION + '\n'])
    overview_path = output / 'README.md'
    overview_path.write_text('\n'.join(overview))
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    manifest = {
        'purpose': 'Display existing random-subsample results; no refitting or resampling',
        'settings': settings,
        'source_sha256': {str(p.resolve()): digest(p) for p in paths},
        'code_sha256': {str(Path(__file__).resolve()): digest(__file__),
                        str(Path(__file__).with_name('style.py').resolve()):
                        digest(Path(__file__).with_name('style.py'))},
        'output_sha256': {p.name: digest(p) for p in [*exports, captions_path, overview_path]},
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return [output / f'{name}.png' for name, *_ in specs], captions
