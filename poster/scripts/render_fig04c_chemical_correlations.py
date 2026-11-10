"""Render the six saved Figure 4C correlations as a standalone figure.

Only display is changed. The saved Pearson correlations, annotation selection,
and negative-to-positive order are retained; no model is fitted. No PPTX is edited.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'poster/data/prepared/figure4_pls_20261018/chemical_direction_examples.csv'
OUTPUT = ROOT / 'poster/figures/main/fig04c_chemical_score_correlations'


def plot_chemical_correlations(examples):
    """Return a figure using saved structure loadings (Pearson r, dimensionless).

    Input columns: member_annotations_json, structure_loading. These six rows are
    the three strongest positive and negative correlations among 149 measurement
    groups; each displayed group contains one annotation. They describe the score
    composition, not independent validation or causal effects.
    """
    ordered = examples.sort_values('structure_loading', kind='stable')
    labels = [' / '.join(json.loads(value)) for value in ordered.member_annotations_json]
    values = ordered.structure_loading.to_numpy(float)
    if len(values) != 6 or not np.isfinite(values).all() or np.any(np.abs(values) > 1):
        raise ValueError('Expected six finite saved Pearson correlations in [-1, 1].')
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 20,
                         'svg.fonttype': 'path', 'pdf.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(14.2, 4.8))
        fig.subplots_adjust(left=.335, right=.94, bottom=.16, top=.82)
        positions = np.arange(len(values))
        bars = ax.barh(positions, values, height=.58, color='#004D95', zorder=3)
        ax.set_yticks(positions, labels, fontsize=21)
        ax.invert_yaxis()
        ax.set_xlim(-1, 1)
        ax.set_xticks([-1, -.5, 0, .5, 1], ['−1', '−0.5', '0', '0.5', '1'])
        ax.tick_params(axis='y', length=0, pad=15)
        ax.tick_params(axis='x', length=0, pad=9, labelsize=19)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#E5E9ED', linewidth=.7)
        ax.axvline(0, color='#8E979F', linewidth=1, zorder=2)
        ax.spines[:].set_visible(False)
        # Labels belong to the far-left axis, not the zero line through the bars.
        for y, value in enumerate(values):
            ax.text(value + (.025 if value >= 0 else -.025), y,
                    f'{value:+.2f}'.replace('-', '−'),
                    ha='left' if value >= 0 else 'right', va='center',
                    fontsize=20, color='#222222')
        fig.suptitle('C  Correlation with chemical score (Pearson r)',
                     x=.5, y=.965, fontsize=22, fontweight='bold')
        np.testing.assert_array_equal([bar.get_width() for bar in bars], values)
        assert [tick.get_text() for tick in ax.get_yticklabels()] == labels
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # Check exported text bounds before writing any deliverable.
        for artist in [fig._suptitle, *ax.texts,
                       *ax.get_yticklabels(), *ax.get_xticklabels()]:
            bounds = artist.get_window_extent(renderer)
            if not (bounds.x0 >= 0 and bounds.y0 >= 0 and
                    bounds.x1 <= fig.bbox.width and bounds.y1 <= fig.bbox.height):
                raise ValueError(f'Text would be clipped: {artist.get_text()}')
    return fig


def main():
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    examples = pd.read_csv(SOURCE, float_precision='round_trip')
    fig = plot_chemical_correlations(examples)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({'svg.fonttype': 'path', 'pdf.fonttype': 42}):
        for extension in ['png', 'svg', 'pdf']:
            fig.savefig(OUTPUT.with_suffix('.' + extension), dpi=400, facecolor='white')
    plt.close(fig)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == source_hash
    print('Saved PNG, SVG and PDF; six original values and text bounds verified.')
    print(OUTPUT)


if __name__ == '__main__':
    main()
