"""Notebook-callable displays of frozen Figure 4 coordinates.

Each row is one strain. Both scores are dimensionless. These functions only
display saved coordinates and the saved full-cohort calibration line: no PLS,
regression, standardization, or centering is fitted here. ``limits`` is a
mapping with ``x`` and ``y`` pairs, normally read from ``verification.json``.
"""
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_hex, to_rgb
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


_X = 'chemical_score'
_Y = 'unit_response_projection'
_STYLE = {
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#9AA7AD', 'axes.labelcolor': '#35464F',
    'text.color': '#35464F', 'xtick.color': '#66757D',
    'ytick.color': '#66757D', 'svg.fonttype': 'none', 'pdf.fonttype': 42,
}


def _validate(frame, limits):
    required = ['strain', 'genus', _X, _Y, 'saved_trend']
    if not set(required).issubset(frame.columns):
        raise ValueError(f'Required columns: {required}')
    if frame.empty or frame.strain.isna().any() or not frame.strain.is_unique:
        raise ValueError('Expected nonempty, unique, named strain rows')
    if frame.genus.isna().any():
        raise ValueError('Every strain needs a genus label')
    if not np.isfinite(frame[[_X, _Y, 'saved_trend']].to_numpy(float)).all():
        raise ValueError('Saved coordinates and predictions must be finite')
    for axis in ('x', 'y'):
        bound = np.asarray(limits[axis], dtype=float)
        if bound.shape != (2,) or not np.isfinite(bound).all() or bound[0] >= bound[1]:
            raise ValueError(f'Invalid {axis} limits')


def genus_palette(frame):
    """Return deterministic categorical colors, with two existing colors kept.

    Colors identify categories; distances between colors carry no meaning.
    Build this once from the full cohort and reuse it for every subset.
    """
    fixed = {'Bacteroides': '#28789B', 'Bifidobacterium': '#C77B36'}
    names = sorted(frame.genus.dropna().unique())
    candidates = []
    for palette in ('tab20', 'Set3', 'tab20b'):
        for i in range(plt.get_cmap(palette).N):
            rgb = np.asarray(to_rgb(plt.get_cmap(palette)(i)))
            luminance = float(rgb @ np.array([.2126, .7152, .0722]))
            if luminance > .70:
                rgb *= .65 / luminance
            candidates.append(to_hex(rgb))
    candidates = list(dict.fromkeys(color for color in candidates
                                   if color.lower() not in {v.lower() for v in fixed.values()}))
    other_names = [name for name in names if name not in fixed]
    if len(other_names) > len(candidates):
        raise ValueError('Too many genera for this qualitative palette')
    colors = {name: color for name, color in zip(other_names, candidates)}
    colors.update({name: fixed[name] for name in names if name in fixed})
    return {name: colors[name] for name in names}


def _base_axis(ax, frame, limits):
    """Draw the frozen zero-intercept line, recovering no fitted parameters."""
    nonzero = frame.loc[frame[_X].ne(0)]
    if nonzero.empty:
        raise ValueError('Need one nonzero saved chemical score to recover the line')
    point = nonzero.iloc[0]
    gamma = float(point.saved_trend / point[_X])
    if not np.allclose(frame.saved_trend, gamma * frame[_X], atol=1e-12, rtol=1e-12):
        raise ValueError('Saved trend is inconsistent with the frozen line')
    line_x = np.asarray(limits['x'], dtype=float)
    ax.axhline(0, color='#E6EAEC', lw=.6, zorder=0)
    ax.plot(line_x, gamma * line_x, color='#596970', lw=1,
            linestyle=(0, (4, 3)), zorder=1)
    ax.set(xlim=limits['x'], ylim=limits['y'])
    ax.tick_params(labelsize=9)


def _scatter_genera(ax, frame, colors, size=42):
    missing = set(frame.genus) - set(colors)
    if missing:
        raise ValueError(f'Missing genus colors: {sorted(missing)}')
    for genus, group in frame.groupby('genus', sort=True):
        ax.scatter(group[_X], group[_Y], s=size, color=colors[genus],
                   edgecolors='white', linewidths=.5, alpha=.95, zorder=3)


def plot_genus_overview(frame, limits, colors):
    """All saved strains, colored by genus; a complete external key has counts."""
    _validate(frame, limits)
    counts = frame.genus.value_counts().sort_index()
    with plt.rc_context(_STYLE):
        fig = plt.figure(figsize=(11.8, 6.6))
        ax = fig.add_axes([.09, .12, .57, .79])
        _base_axis(ax, frame, limits)
        _scatter_genera(ax, frame, colors)
        ax.set(xlabel='Chemical composition score', ylabel='Neural configuration score',
               title=f'All strains (n = {len(frame)})')
        handles = [Line2D([], [], marker='o', linestyle='', color=colors[genus],
                          markersize=6, label=f'{genus} (n = {n})')
                   for genus, n in counts.items()]
        handles.append(Line2D([], [], color='#596970', linestyle='--',
                              label='Full-cohort calibration'))
        fig.legend(handles=handles, loc='center left', bbox_to_anchor=(.69, .5),
                   frameon=False, fontsize=8.5, labelspacing=.55, handlelength=1.5)
    return fig


def plot_id_overview(frame, limits):
    """Color by the numeric part of Axxx solely to help locate identifiers.

    This is an identifier key, not a measured biological variable, rank, or
    distance. Exact identities should be read from a point table or hover key.
    """
    _validate(frame, limits)
    numbers = frame.strain.str.extract(r'^A(\d+)$', expand=False)
    if numbers.isna().any():
        raise ValueError('Strain identifiers must have the form Axxx')
    numbers = numbers.astype(int)
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(8.1, 6.3), layout='constrained')
        _base_axis(ax, frame, limits)
        dots = ax.scatter(frame[_X], frame[_Y], c=numbers, cmap='cividis',
                          norm=Normalize(numbers.min(), numbers.max()),
                          s=46, edgecolors='white', linewidths=.5, zorder=3)
        ax.set(xlabel='Chemical composition score', ylabel='Neural configuration score',
               title=f'All strains (n = {len(frame)})')
        bar = fig.colorbar(dots, ax=ax, pad=.035, fraction=.045)
        low, high = int(numbers.min()), int(numbers.max())
        margin = .10 * (high - low)
        middle_ticks = [n for n in range(100, high + 1, 100)
                        if low + margin <= n <= high - margin]
        ticks = sorted(set([low, *middle_ticks, high]))
        bar.set_ticks(ticks, labels=[f'A{n:03d}' for n in ticks])
        bar.set_label('Strain ID (identifier only)', labelpad=10)
    return fig


def plot_subset_panels(frame, subsets: Mapping[str, Sequence[str]], limits,
                       colors, ncols=3):
    """Highlight each explicit strain subset against the same full cohort.

    All panels retain full-cohort limits and the saved full-cohort line. Grey
    background points are the whole cohort. Small groups are displayed without
    implying that their sample size supports reliable statistical estimation.
    """
    _validate(frame, limits)
    if not subsets or not isinstance(ncols, int) or ncols < 1:
        raise ValueError('Provide at least one subset and a positive integer ncols')
    reference = frame.set_index('strain', drop=False)
    selected = {}
    for name, ids in subsets.items():
        ids = list(ids)
        if len(ids) != len(set(ids)):
            raise ValueError(f'Duplicate strain IDs in {name}')
        unknown = set(ids) - set(reference.index)
        if unknown:
            raise ValueError(f'Unknown strain IDs in {name}: {sorted(unknown)}')
        selected[name] = reference.loc[ids]
    ncols = min(ncols, len(subsets))
    nrows = (len(subsets) + ncols - 1) // ncols
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                                 figsize=(4.15 * ncols, 3.15 * nrows),
                                 sharex=True, sharey=True, layout='constrained')
        for ax, (name, group) in zip(axes.flat, selected.items()):
            _base_axis(ax, frame, limits)
            ax.scatter(frame[_X], frame[_Y], s=12, color='#E0E5E8',
                       edgecolors='none', zorder=1)
            _scatter_genera(ax, group, colors, size=34)
            ax.set_title(f'{name} (n = {len(group)})', loc='left', fontsize=10, pad=9)
        for ax in list(axes.flat)[len(subsets):]:
            ax.set_visible(False)
        fig.supxlabel('Chemical composition score', fontsize=11)
        fig.supylabel('Neural configuration score', fontsize=11)
    return fig
