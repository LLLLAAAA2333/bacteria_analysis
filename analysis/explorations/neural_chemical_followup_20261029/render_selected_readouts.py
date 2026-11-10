"""Render the strongest preset primary endpoint in each decoding task.

This is a reporting selection from the completed comparison, not model fitting.
Every primary endpoint/model remains in focused_decoding and the complete CSVs.
"""
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PRIMARY = ['overall', 'amino_relative', 'fatty_relative', 'carbohydrate_relative']


def main():
    summary = pd.read_csv(OUT/'decoding_summary.csv')
    source = pd.read_csv(OUT/'decoding_by_source.csv')
    definitions = [
        ('all_strains', 'Carbohydrate contrast', 'Training-mean baseline', '#B68244'),
        ('seen_genus', 'Amino-acid / peptide contrast', 'Training-genus-mean baseline', '#22928E')]
    records, selected = [], []
    style = {'font.family': 'DejaVu Sans', 'font.size': 11, 'svg.fonttype': 'none',
        'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(12.3, 5.8), sharex=True, layout='constrained')
        for ax, (task, title, baseline, color) in zip(axes, definitions):
            candidates = summary.loc[summary.task.eq(task) & summary.target.isin(PRIMARY)
                                     & summary.weighting.eq('strain_equal')]
            best = candidates.sort_values(['gain', 'target', 'representation'], ascending=[False, True, True]).iloc[0]
            selected.append(dict(task=task, target=best.target, representation=best.representation,
                                 primary_strain_equal_gain=float(best.gain), n=int(best.n), baseline=baseline))
            chosen = summary.loc[summary.task.eq(task) & summary.target.eq(best.target)
                                  & summary.representation.eq(best.representation)].set_index('weighting')
            for pos, (weight, label, marker) in enumerate([
                ('strain_equal', 'Strains equal', 'o'), ('source_equal', 'Sources equal', '^'),
                ('genus_equal', 'Genera equal', 's')]):
                gain = 100*chosen.loc[weight, 'gain']
                ax.scatter(gain, pos, color=color, s=65, marker=marker, zorder=3)
                records.append(dict(task=task, row=label, gain_percent=gain, n=int(best.n)))
            subset = source.loc[source.task.eq(task) & source.target.eq(best.target)
                                & source.representation.eq(best.representation)].set_index('source_group')
            labels = ['Strains equal', 'Sources equal', 'Genera equal']
            for pos, group in enumerate(['S1', 'S2', 'S3', 'S4', 'S5'], start=4):
                row = subset.loc[group]
                gain = 100*row.gain
                ax.scatter(gain, pos, color=color, s=45, zorder=3)
                ax.hlines(pos, min(0, gain), max(0, gain), color=color, lw=1.4, alpha=.6)
                labels.append(f'{group}  (n = {int(row.n)})')
                records.append(dict(task=task, row=group, gain_percent=gain, n=int(row.n)))
            ax.axvline(0, color='#A1ADB4', lw=1)
            ax.axhline(3.1, color='#D8DFE3', lw=.8)
            ax.set(yticks=[0, 1, 2, 4, 5, 6, 7, 8], yticklabels=labels, ylim=(8.7, -.7),
                   xlim=(-9, 45), xlabel='Reduction in held-out squared error (%)',
                   title=f'{title}\n{baseline}')
            ax.tick_params(axis='y', length=0)
            ax.grid(axis='x', color='#E7ECEF', lw=.6, zorder=0)
        for extension in ['png', 'pdf', 'svg']:
            fig.savefig(OUT/f'selected_chemical_readouts.{extension}', dpi=190, bbox_inches='tight')
        plt.close(fig)
    pd.DataFrame(records).to_csv(OUT/'selected_readouts_display.csv', index=False)
    (OUT/'selected_readouts_manifest.json').write_text(json.dumps(dict(
        selection='Largest strain-equal error reduction among all preset primary endpoint/representation combinations in each task',
        selected=selected, all_results='decoding_summary.csv',
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest()), indent=2)+'\n')


if __name__ == '__main__':
    main()
