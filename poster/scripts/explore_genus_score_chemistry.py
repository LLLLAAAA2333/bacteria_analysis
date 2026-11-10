"""Explore concentration associations with each genus's saved chemical score.

Run explicitly from the repository root:
    .pixi/envs/default/bin/python poster/scripts/explore_genus_score_chemistry.py

Inputs are existing QC-passed log2 concentrations [strain, annotation], local
scores [strain], and saved local score weights/scales. Concentrations are in
log2(c / (1 ng/mL)); ranks are unchanged by this log transform. No neural data
are used, no score is refitted, and no predictive model is trained.

The settings below control the two genera, number of displayed examples, and
exploratory output paths. Importing this script does not read data or write files.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from textwrap import fill

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'poster/src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from poster_analysis.score_interpretation import broad_reference, correlation, digest
from poster_analysis.style import apply_style, save_figure


GENERA = ('Bacteroides', 'Bifidobacterium')
N_EXAMPLES = 6
OUTPUT = ROOT / 'poster/data/prepared/genus_score_chemistry_exploration_20261017'
FIGURE = ROOT / 'poster/figures/supporting/exploratory/fig04_genus_score_chemistry_20261017'
SELECTION = (
    'Largest absolute unadjusted Spearman correlations within each genus, '
    'one annotation per measurement family; alphabetical annotation order breaks '
    'exact ties. No forced balance of positive and negative associations.'
)


def load_inputs():
    """Read only the five required tables and verify their saved source hashes."""
    chemistry = ROOT / 'reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables'
    local = ROOT / 'poster/data/prepared/local_states_unbinned'
    paths = dict(
        log2=chemistry / 'fresh_chemical_log2.csv',
        metadata=chemistry / 'fresh_feature_metadata.csv',
        context=chemistry / 'sample_context.csv',
        scores=local / 'strain_scores.csv',
        members=local / 'selected_members.csv',
        source_manifest=local / 'manifest.json',
    )
    manifest = json.loads(paths['source_manifest'].read_text())
    for name in ('log2', 'metadata', 'context', 'scores', 'members'):
        path = paths[name]
        section, key = ('output_sha256', path.name) if name in ('scores', 'members') else (
            'input_sha256', str(path.relative_to(ROOT)))
        if digest(path) != manifest[section][key]:
            raise ValueError(f'Input differs from the saved local analysis: {path}')
    x = pd.read_csv(paths['log2'], index_col='strain')
    metadata = pd.read_csv(paths['metadata'], index_col='metabolite').loc[x.columns]
    context = pd.read_csv(paths['context'], index_col='strain')
    scores, members = [pd.read_csv(paths[name]) for name in ('scores', 'members')]
    if scores.duplicated(['genus', 'strain']).any():
        raise ValueError('Repeated strain within a genus')
    for genus in GENERA:
        ids = scores.loc[scores.genus.eq(genus), 'strain']
        if not set(ids) or not set(ids).issubset(x.index):
            raise ValueError(f'Missing paired concentrations for {genus}')
        if not context.loc[ids, 'genus'].eq(genus).all():
            raise ValueError(f'Genus labels disagree for {genus}')
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in paths.values()}
    return x, metadata, scores, members, hashes


def analyze_genus(x, metadata, scores, members, genus, n_examples=N_EXAMPLES):
    """Return all nonmember associations, display examples, and a broad reference.

    Every saved strain in the genus is retained. Reference B is constructed only
    from this genus: mean log2 concentration per measurement family, centered by
    that family's within-genus median, then median across families per strain.
    All score-member families are excluded. Each adjusted association also
    excludes the target's entire family from B. Adjustment correlates rank
    residuals; it is a descriptive comparison, not a causal correction.
    """
    if not isinstance(n_examples, int) or n_examples < 1:
        raise ValueError('n_examples must be a positive integer')
    score = scores.loc[scores.genus.eq(genus)].set_index('strain').chemical_score.sort_index()
    cp = members.loc[members.genus.eq(genus)].set_index('metabolite')
    local = x.loc[score.index]
    if len(score) < 4 or cp.empty or not cp.index.is_unique:
        raise ValueError('Require at least four strains and unique saved score members')
    if not local.index.is_unique or not local.columns.is_unique or not metadata.index.is_unique:
        raise ValueError('Strain and annotation identifiers must be unique')
    if not np.isfinite(local).all().all() or not np.isfinite(score).all():
        raise ValueError('Expected complete finite QC-passed concentrations and scores')
    if metadata.loc[local.columns, 'family'].isna().any():
        raise ValueError('Every annotation needs a measurement family')
    if score.nunique() < 2 or not (cp.training_log2_sample_sd > 0).all():
        raise ValueError('Score must vary and saved member SDs must be positive')
    np.testing.assert_allclose(cp.weight.sum(), 1., atol=1e-12)
    np.testing.assert_array_equal(cp.family, metadata.loc[cp.index, 'family'])
    reconstructed = ((local[cp.index] - cp.training_log2_mean) /
                     cp.training_log2_sample_sd) @ cp.weight
    np.testing.assert_allclose(reconstructed, score, atol=1e-10, rtol=1e-10)

    keep, families, centers, broad, leave = broad_reference(local, metadata, cp.index)
    if families.shape[1] < 3:
        raise ValueError('Require at least three nonmember measurement families')
    rows = []
    for feature in keep:
        family = metadata.loc[feature, 'family']
        raw, n, _ = correlation(score, local[feature])
        adjusted, adjusted_n, remaining = correlation(score, local[feature], control=leave[family])
        rows.append(dict(genus=genus, n=n, feature=feature, family=family,
                         raw_rho=raw, adjusted_rho=adjusted, adjusted_n=adjusted_n,
                         score_rank_variance_remaining=remaining))
    associations = pd.DataFrame(rows)
    # Selection uses raw associations only; adjustment never changes the examples.
    candidates = associations.loc[np.isfinite(associations.raw_rho)].copy()
    candidates['abs_raw_rho'] = candidates.raw_rho.abs()
    examples = (candidates.sort_values(['abs_raw_rho', 'feature'], ascending=[False, True])
                .drop_duplicates('family').head(n_examples).drop(columns='abs_raw_rho'))
    examples = examples.assign(display_order=np.arange(1, len(examples) + 1))
    if examples.empty:
        raise ValueError(f'No estimable nonmember correlations for {genus}')
    broad_rho, _, _ = correlation(score, broad)
    summary = dict(genus=genus, n_strains=len(score), n_score_members=len(cp),
                   n_score_families=cp.family.nunique(), n_nonmembers=len(keep),
                   n_nonmember_families=families.shape[1], score_broad_rho=broad_rho,
                   n_raw_finite=int(np.isfinite(associations.raw_rho).sum()),
                   n_adjusted_finite=int(np.isfinite(associations.adjusted_rho).sum()),
                   n_examples=len(examples),
                   score_reconstruction_max_error=float(np.max(np.abs(reconstructed-score))))
    reference = pd.DataFrame({'genus': genus, 'chemical_score': score, 'broad_reference': broad})
    return dict(associations=associations, examples=examples, summary=summary,
                reference=reference.reset_index(),
                centers=centers.rename('median_log2').rename_axis('family').reset_index().assign(genus=genus))


def plot_examples(examples, summary):
    """Two explicitly local panels; lines connect estimates, not uncertainty bounds."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle('Metabolite concentrations vs genus-specific scores', y=.98, fontsize=15)
    for k, genus in enumerate(GENERA):
        part = examples.loc[examples.genus.eq(genus)].sort_values('display_order')
        n = int(summary.set_index('genus').loc[genus, 'n_strains'])
        ax = fig.add_axes([.26 + .50*k, .21, .225, .56])
        fig.text(.265 + .50*k, .865, f'{genus}  ·  n = {n}',
                 ha='center', fontsize=12, fontstyle='italic')
        fig.text(.015 + .50*k, .865, 'AB'[k], fontsize=14, weight='bold')
        ax.axvline(0, color='#ADB5B9', lw=.8, zorder=0)
        for y, row in enumerate(part.itertuples()):
            if np.isfinite(row.adjusted_rho):
                ax.plot([row.raw_rho, row.adjusted_rho], [y, y], color='#BBC3C7', lw=1.2)
            ax.scatter(row.raw_rho, y, s=57, facecolor='white', edgecolor='#77868E', linewidth=1.2, zorder=3)
            if np.isfinite(row.adjusted_rho):
                color = '#C66B36' if row.adjusted_rho >= 0 else '#347FA3'
                ax.scatter(row.adjusted_rho, y, s=25, color=color, zorder=4)
        labels = [fill(name.replace('(VB5)', ''), width=34, break_long_words=False)
                  for name in part.feature]
        ax.set(xlim=(-1.04, 1.04), ylim=(len(part)-.4, -.6), xticks=[-1, -.5, 0, .5, 1])
        ax.set_yticks(range(len(part)), labels)
        ax.tick_params(axis='y', length=0, pad=8, labelsize=10)
        ax.spines['left'].set_visible(False)
        ax.set_xlabel('Correlation with genus-specific score (ρ)', fontsize=10)
    fig.legend(handles=[
        Line2D([], [], marker='o', linestyle='', markerfacecolor='white', markeredgecolor='#77868E',
               markersize=7, label='Unadjusted'),
        Line2D([], [], marker='o', linestyle='', color='#525D63', markersize=5,
               label='Abundance-adjusted'),
    ], loc='lower center', bbox_to_anchor=(.52, .015), ncol=2, frameon=False, fontsize=10)
    return fig


def run():
    """Explicit execution writes separate exploratory tables and figure exports."""
    x, metadata, scores, members, hashes = load_inputs()
    results = [analyze_genus(x, metadata, scores, members, genus) for genus in GENERA]
    tables = {name: pd.concat([r[name] for r in results], ignore_index=True)
              for name in ('associations', 'examples', 'reference', 'centers')}
    tables['summary'] = pd.DataFrame([r['summary'] for r in results])
    counts = ', '.join(f"{r['summary']['genus']} ({r['summary']['n_strains']} strains)" for r in results)
    caption = (
        f'Exploratory within-genus concentration associations: {counts}. Each panel '
        'uses its own saved chemical score, not the global score. All score-member '
        'measurement families are excluded from targets and abundance references. '
        f'Up to {N_EXAMPLES} examples per genus are selected by {SELECTION} '
        'Open circles show Spearman correlations; filled circles show correlations '
        'between score and concentration rank residuals after abundance adjustment. '
        'B is the across-family median of family-mean log2 concentrations centered '
        'by within-genus family medians; each target family is additionally removed '
        'from its control. Orange and blue filled circles indicate positive and '
        'negative adjusted associations. Lines connect the two estimates, not '
        'confidence intervals or random-subset ranges. Undefined adjusted values '
        'have no filled circle. Selection and estimation use the same strains, '
        'so large selected correlations are descriptive and potentially optimistic, '
        'especially at n=11. No score refitting, random subsampling, independent '
        'validation, or causal interpretation is performed.\n'
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    outputs = []
    for name, table in tables.items():
        path = OUTPUT / f'{name}.csv'
        table.to_csv(path, index=False)
        outputs.append(path)
    with plt.rc_context():
        apply_style()
        fig = plot_examples(tables['examples'], tables['summary'])
        outputs.extend(save_figure(fig, FIGURE))
        plt.close(fig)
    caption_path = OUTPUT / 'caption.txt'
    caption_path.write_text(caption)
    outputs.append(caption_path)
    if any(digest(ROOT / name) != value for name, value in hashes.items()):
        raise ValueError('A source changed during execution')
    code = [Path(__file__), ROOT/'poster/src/poster_analysis/score_interpretation.py',
            ROOT/'poster/src/poster_analysis/style.py']
    manifest = dict(
        executed_at_utc=datetime.now(timezone.utc).isoformat(), genera=GENERA,
        n_examples=N_EXAMPLES, selection=SELECTION, score_fits_executed=0,
        predictive_fits_executed=0, resampling_executed=0,
        score_definition='Each genus uses its own saved members, weights and standardization',
        abundance_centers='Within-genus medians, not global-cohort medians',
        input_sha256=hashes, code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code},
        output_sha256={str(p.relative_to(ROOT)): digest(p) for p in outputs})
    (OUTPUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(tables['summary'].to_string(index=False))
    print(tables['examples'][['genus', 'feature', 'raw_rho', 'adjusted_rho']].to_string(index=False))
    print(f'Exploratory outputs: {OUTPUT}')


if __name__ == '__main__':
    run()
