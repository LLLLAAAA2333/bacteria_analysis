"""Render conference Figures 1–4 using the recalculated plot inputs."""

import json
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from poster_analysis.atlas import _extend, _response_cmap
from poster_analysis.constants import NEURONS
from poster_analysis.repeatability import COLORS, histogram_summary

INK = '#26354A'
BLUE = '#2166AC'
RED = '#B2182B'
STIMULUS = '#E9EDF2'
STYLE = {'font.family': ['DejaVu Sans', 'Arial', 'sans-serif'], 'font.size': 10, 'axes.labelcolor': INK,
         'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
         'svg.fonttype': 'none', 'svg.hashsalt': 'conference-poster-145', 'savefig.facecolor': 'white'}


def figure1(neural, repeat, metrics):
    display = neural['display']['display_profile']
    n = len(display)
    profiles = display.to_numpy().reshape(n, len(NEURONS), 25)
    tiles = np.full((n, len(NEURONS) * 30 - 5), np.nan)
    for j in range(len(NEURONS)):
        tiles[:, j*30:j*30+25] = profiles[:, j]

    fig, (atlas, hist) = plt.subplots(2, 1, figsize=(14.3, 10.2), layout='constrained',
                                     gridspec_kw={'height_ratios': [2.65, 1]})
    limits = (-.5, 1.)
    im = atlas.imshow(tiles, cmap=_response_cmap(), norm=TwoSlopeNorm(0, *limits),
                      aspect='auto', interpolation='nearest', rasterized=True)
    for j, neuron in enumerate(NEURONS):
        start = j * 30
        if j:
            atlas.axvspan(start - 5.5, start - .5, color='white', lw=0)
        atlas.axvline(start + 9.5, color=INK, ls=(0, (3, 3)), lw=.65, alpha=.85)
        atlas.text(start + 12, 1.014, neuron, ha='center', va='bottom', weight='bold', fontsize=9,
                   transform=atlas.get_xaxis_transform())
    atlas.set_xticks([j*30 + t for j in range(len(NEURONS)) for t in (0, 9.5, 24)],
                     ['0', '10', '24'] * len(NEURONS), fontsize=7)
    rows = np.arange(0, n, 10)
    atlas.set_yticks(rows, display.index[rows], fontsize=8)
    atlas.set(xlabel='Time (s) · Dashed lines mark stimulus offset at 10 s', ylabel='Bacterial strains')
    atlas.set_title(f'A   Reconstructed response profiles (n = {metrics["n_atlas_strains"]})', loc='left',
                    fontweight='bold', pad=24)
    atlas.tick_params(length=0)
    atlas.spines[:].set_visible(False)
    colorbar = fig.colorbar(im, ax=atlas, shrink=.71, pad=.017, extend=_extend(profiles, limits))
    colorbar.set_label('Reconstructed ΔF/F₀')
    colorbar.ax.legend(handles=[Patch(facecolor=im.cmap.get_bad(), label='Unavailable')], frameon=False,
                       fontsize=8, loc='upper left', bbox_to_anchor=(-1.15, -.10), borderaxespad=0)

    edges = repeat['histogram_edges']
    for key, title in [('different', 'Different strains'), ('same', 'Same strain')]:
        stats = histogram_summary(repeat['distributions'][key], edges)
        hist.stairs(stats['density'], edges, fill=True, alpha=.24, color=COLORS[key])
        unit = 'pairs' if key == 'different' else 'strains'
        hist.stairs(stats['density'], edges, lw=1.45, color=COLORS[key],
                    label=f'{title} · {stats["n"]:,} {unit} · mean {stats["mean"]:.3f}')
        hist.axvline(stats['mean'], color=COLORS[key], lw=1.35, ls=(0, (4, 3)))
    hist.set(xlim=(-1, 1), ylim=(0, None), xlabel='Cross-half cosine similarity', ylabel='Density')
    hist.set_title('B   Repeatability across 100 whole-worm splits', loc='left', fontweight='bold')
    handles, labels = hist.get_legend_handles_labels()
    hist.legend(handles[::-1], labels[::-1], frameon=False, loc='upper left')
    return fig


def figure2(neural, metrics):
    curves, info = neural['example'], neural['example_info']
    templates = neural['fit']['templates']
    order = neural['display']['figure_row_order'].strain
    amplitudes = neural['amplitude'].loc[order].to_numpy()
    fig = plt.figure(figsize=(14.3, 9.0))
    fig.subplots_adjust(left=.074, right=.934, top=.926, bottom=.10)
    grid = fig.add_gridspec(2, 2, height_ratios=[2.15, 5.90], width_ratios=[1, .022],
                          hspace=.47, wspace=.068)
    examples = grid[0, 0].subgridspec(1, 3, width_ratios=(1.2, 1.0, .50), wspace=.29)
    observed, shared, coefficient = [fig.add_subplot(examples[j]) for j in range(3)]
    observed.plot(curves.time_s, curves.observed, color=INK, lw=1.9, label='Observed')
    observed.plot(curves.time_s, curves.reconstructed, color=RED, lw=1.45, ls='--', label='Reconstructed')
    observed.set_title(f'A   {info["strain"]} · {info["neuron"]} ({info["worms"]} worms)', loc='left', fontweight='bold')
    observed.set_ylabel('ΔF/F₀')
    observed.legend(frameon=False, fontsize=9)
    shared.plot(curves.time_s, curves.template, color=BLUE, lw=1.8)
    shared.set_title('Shared time course', fontweight='bold')
    shared.set_ylabel('Template (RMS = 1)')
    for ax in (observed, shared):
        ax.axvspan(0, 10, color=STIMULUS, zorder=0)
        ax.axhline(0, color='#A7B1BC', lw=.65, zorder=1)
        ax.set(xlim=(0, 39), xticks=[0, 10, 39], xlabel='Time (s)')
    coefficient.axis('off')
    coefficient.text(.5, .67, 'Signed amplitude', ha='center', va='center')
    coefficient.text(.5, .45, f'{info["amplitude"]:+.2f} ΔF/F₀', ha='center', va='center', fontsize=15, color=RED)
    coefficient.text(.5, .19, r'$\widehat{\mu}(t)=a\,h(t)$', ha='center', va='center', fontsize=13)

    shape_and_matrix = grid[1, :].subgridspec(2, 2, height_ratios=[1.40, 4.25], width_ratios=[1, .022],
                                              hspace=.24, wspace=.068)
    shape_grid = shape_and_matrix[0, 0].subgridspec(1, len(NEURONS), wspace=.09)
    span = np.abs(templates).max() * 1.09
    for j, neuron in enumerate(NEURONS):
        ax = fig.add_subplot(shape_grid[j])
        ax.axvspan(0, 10, color=STIMULUS, zorder=0)
        ax.axhline(0, color='#A7B1BC', lw=.55, zorder=1)
        ax.plot(curves.time_s, templates[j], color=BLUE, lw=1.45, zorder=2)
        ax.set(title=neuron, xlim=(0, 39), ylim=(-span, span), xticks=[0, 39], yticks=[])
        ax.set_xticklabels(['0', '39'])
        start, end = ax.get_xticklabels()
        start.set_ha('left')
        end.set_ha('right')
        ax.tick_params(labelsize=7, length=2)
        ax.spines[['left', 'bottom']].set_visible(False)
        if j == 0:
            ax.set_ylabel('Template', labelpad=8)
            bounds = ax.get_position()
            fig.text(bounds.x0, bounds.y1 + .040, f'B   Templates and signed amplitudes (n = {metrics["n_atlas_strains"]})',
                     fontweight='bold', fontsize=11, va='bottom')

    matrix = fig.add_subplot(shape_and_matrix[1, 0])
    limits = (-.6, .6)
    im = matrix.imshow(amplitudes, cmap=_response_cmap(), norm=TwoSlopeNorm(0, *limits),
                       aspect='auto', interpolation='nearest', rasterized=True)
    rows = np.arange(0, len(order), 10)
    matrix.set(xticks=np.arange(len(NEURONS)), xticklabels=NEURONS, yticks=rows,
               yticklabels=order.iloc[rows], ylabel='Bacterial strains')
    matrix.tick_params(length=0, labelsize=8)
    matrix.spines[:].set_visible(False)
    cax = fig.add_subplot(shape_and_matrix[1, 1])
    fig.colorbar(im, cax=cax, extend=_extend(amplitudes, limits), label='Signed amplitude (ΔF/F₀)')
    matrix.legend(handles=[Patch(facecolor=im.cmap.get_bad(), label='Unavailable'),
                           Patch(facecolor=im.cmap(im.norm(0.)), edgecolor='#B9C1C9', lw=.5,
                                 label='Zero · includes SNR-screened')], loc='upper left',
                  bbox_to_anchor=(-.006, -.073), ncol=2, frameon=False, fontsize=9)
    return fig


def figure3(neural, distances):
    order = neural['display']['figure_row_order'].strain
    metrics = distances['metrics']
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.75), layout='constrained',
                            gridspec_kw={'width_ratios': [1, 1, 1.16]})
    fig.get_layout_engine().set(h_pad=.10)
    chemical = distances['chemical'].loc[order, order].to_numpy()
    panels = [(distances['neural'].loc[order, order].to_numpy(),
               f'A   Neural distances (n = {len(distances["valid_ids"])})',
               PowerNorm(gamma=.5, vmin=0, vmax=2), '1 − cosine (square-root scale)',
               [0, .1, .25, .5, 1, 1.5, 2]),
              (chemical, f'B   Chemical distances (n = {len(chemical)})',
               plt.Normalize(0, chemical.max()), 'RMS Δlog₂FC', None)]
    for ax, (values, title, norm, label, ticks) in zip(axes, panels):
        im = ax.imshow(values, cmap=_response_cmap(), norm=norm, interpolation='nearest', rasterized=True)
        ax.set(xlabel='Bacterial strains', ylabel='Bacterial strains', xticks=[], yticks=[])
        ax.set_title(title, fontweight='bold', loc='left')
        ax.set_anchor('N')
        ax.spines[:].set_visible(False)
        fig.colorbar(im, ax=ax, shrink=.81, pad=.026, label=label, ticks=ticks)
    ax = axes[2]
    pairs = distances['pairs']
    density = ax.hexbin(pairs.chemical_distance, pairs.neural_distance, gridsize=27, mincnt=1,
                        cmap='RdBu_r', linewidths=0)
    np.testing.assert_equal(density.get_array().sum(), len(pairs))
    ax.set(xlabel='Chemical RMS Δlog₂FC', ylabel='Neural 1 − cosine', ylim=(0, 2))
    ax.set_title(f'C   Matched strain pairs (n = {len(pairs):,})', fontweight='bold', loc='left')
    ax.text(.025, .975, f'Pearson r = {metrics["pearson_r"]:.3f}   ·   Spearman ρ = {metrics["spearman_rho"]:.3f}',
            transform=ax.transAxes, ha='left', va='top', fontsize=9)
    colorbar = fig.colorbar(density, ax=ax, shrink=.81, pad=.026, label='Pairs per bin')
    colorbar.locator = MaxNLocator(integer=True, nbins=6)
    colorbar.update_ticks()
    return fig


def figure4(pls):
    scores, bins, heatmap = (pls[key] for key in ['scores', 'bins', 'heatmap'])
    fig = plt.figure(figsize=(13.1, 8.9))
    scatter = fig.add_axes([.095, .545, .347, .367])
    heat = fig.add_axes([.546, .545, .342, .367])
    cax = fig.add_axes([.902, .545, .016, .367])
    bars = fig.add_axes([.240, .095, .652, .315])

    points = scatter.scatter(scores.chemical_score, scores.unit_response_projection,
        s=25, color='#59778B', alpha=.85, edgecolor='white', linewidth=.35, zorder=3)
    ordered = scores.sort_values('chemical_score')
    scatter.plot(ordered.chemical_score, ordered.fitted_trend, color=INK, lw=1.2, ls=(0, (4, 3)), zorder=2)
    scatter.axhline(0, color='#DFE5E9', lw=.8, zorder=0)
    scatter.set(xlabel='Chemical composition score', ylabel='Neural configuration score')
    scatter.set_title(f'A   PLS scores (n = {len(scores)})', loc='left', fontweight='bold', pad=9)
    scatter.set_title(f'In-sample $R^2$ = {pls["projection"]["projection_gain"]:.3f}', loc='right', fontsize=10.5, pad=9)
    np.testing.assert_array_equal(points.get_offsets(), scores[['chemical_score', 'unit_response_projection']])

    limit = float(np.abs(heatmap.to_numpy()).max())
    im = heat.imshow(heatmap, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto', interpolation='nearest', rasterized=True)
    np.testing.assert_array_equal(im.get_array(), heatmap)
    heat.set(xticks=np.arange(len(bins)), yticks=np.arange(len(heatmap)), yticklabels=heatmap.index,
             xlabel='Chemical score (bin median)')
    heat.set_xticklabels([f'{r.score_median:.1f}\n(n={r.n_strains})' for r in bins.itertuples()], fontsize=8)
    heat.tick_params(length=0, pad=5, labelcolor=INK)
    heat.set_title('B   Mean amplitudes by score bin', loc='left', fontweight='bold', pad=9)
    heat.spines[:].set_visible(False)
    fig.colorbar(im, cax=cax, label='Mean amplitude − cohort mean (ΔF/F₀)')

    examples = pls['examples'].sort_values('structure_loading')
    names = [fill(' / '.join(json.loads(names)), width=34) for names in examples.member_annotations_json]
    values = examples.structure_loading.to_numpy()
    bars.barh(np.arange(len(examples)), values, height=.62, color='#004D95', zorder=2)
    bars.axvline(0, color='#9FAFB9', lw=.8)
    bars.set_axisbelow(True)
    bars.grid(axis='x', color='#E1E8ED', lw=.7)
    bars.set(xlim=(-1.09, 1.09), xticks=[-1, -.5, 0, .5, 1], xlabel='Pearson r with the chemical score',
             yticks=np.arange(len(examples)), yticklabels=names)
    bars.set_title(f'C   Extreme correlations among {len(pls["groups"])} measurement groups',
                   loc='left', fontweight='bold', pad=9)
    bars.invert_yaxis()
    bars.spines[:].set_visible(False)
    bars.tick_params(length=0, pad=6)
    for i, value in enumerate(values):
        bars.text(value + np.copysign(.025, value), i, f'{value:+.2f}'.replace('-', '−'),
                  ha='left' if value > 0 else 'right', va='center', fontsize=9)
    return fig


def render(directory, neural, repeat, distances, pls, metrics):
    directory.mkdir(exist_ok=True)
    with plt.rc_context(STYLE):
        for draw, args in [(figure1, (neural, repeat, metrics)), (figure2, (neural, metrics)),
                           (figure3, (neural, distances)), (figure4, (pls,))]:
            fig = draw(*args)
            fig.savefig(directory / f'{draw.__name__}.png', dpi=300)
            fig.savefig(directory / f'{draw.__name__}.svg', dpi=300, metadata={'Date': None})
            plt.close(fig)
