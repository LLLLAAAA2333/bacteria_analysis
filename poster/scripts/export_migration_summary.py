"""Export descriptive old/new changes after notebooks 00–04 have run."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'poster/src'))
from poster_analysis.paths import report_path, prepared_response_path, table_dir
from poster_analysis.binning_comparison import template_comparison_tables


def export():
    prepared = prepared_response_path(ROOT)
    old = report_path('responses', ROOT) / 'tables'
    output = table_dir(ROOT)
    legacy = ROOT / 'reports/poster/migration_unbinned_20261010/tables'
    if not legacy.is_dir():
        raise FileNotFoundError('Missing pre-migration snapshot; do not use current results as old values')
    with np.load(prepared / 'tables/representation_arrays.npz') as handle:
        new = dict(handle)
    with np.load(old / 'representation_arrays.npz') as handle:
        previous = dict(handle)
    pd.read_csv(prepared / 'tables/display_profile.csv', index_col=0).to_csv(output / 'fig01_display_profile.csv')
    pd.read_csv(prepared / 'tables/templates.csv').to_csv(output / 'fig01_templates.csv', index=False)
    pd.read_csv(prepared / 'tables/strain_coefficients.csv', index_col=0).to_csv(output / 'fig01_strain_coefficients.csv')
    c = new['cells'].tolist().index('AWCON')
    k = np.flatnonzero((new['conditions'][:, 0] == 'A300') & (new['conditions'][:, 1] == '20260520')).item()
    pd.DataFrame(dict(time_s=np.arange(40), observed=new['means'][k,c], template=new['templates'][c],
                      coefficient=new['coefficients'][k,c], reconstruction=new['reconstruction'][k,c])).to_csv(
        output / 'fig01_example_curves.csv', index=False)
    curves, shapes = template_comparison_tables({1:new, 5:previous}, new['cells'].tolist())
    shapes.rename(columns={'display_sign_1s':'sign_to_legacy_for_comparison'}).to_csv(output / 'migration_templates.csv', index=False)
    curves.to_csv(output / 'migration_template_curves.csv', index=False)
    signs = shapes.set_index('cell').display_sign_1s
    before = pd.read_csv(old / 'strain_coefficients.csv', index_col=0)
    after = pd.read_csv(prepared / 'tables/strain_coefficients.csv', index_col=0).loc[before.index, before.columns]
    rows = [dict(strain=strain, cell=cell, old_value=before.loc[strain,cell], new_value=after.loc[strain,cell],
                 new_minus_old=after.loc[strain,cell]-before.loc[strain,cell],
                 sign_aligned_new_minus_old=after.loc[strain,cell]*signs[cell]-before.loc[strain,cell])
            for strain in before.index for cell in before.columns]
    pd.DataFrame(rows).to_csv(output / 'migration_coefficients.csv', index=False)
    old_condition = pd.read_csv(old/'condition_metrics.csv').set_index(['strain','block','cell'])
    new_condition = pd.read_csv(prepared/'tables/condition_metrics.csv').set_index(['strain','block','cell'])
    coverage = old_condition[['n_animals','snr','status']].add_prefix('old_').join(
        new_condition[['n_animals','snr','status']].add_prefix('new_'))
    coverage.to_csv(output/'migration_coverage.csv')
    old_order = pd.read_csv(old/'figure_row_order.csv').set_index('strain').position
    new_order = pd.read_csv(prepared/'tables/figure_row_order.csv').set_index('strain').position
    pd.concat([old_order.rename('old_position'),new_order.rename('new_position')],axis=1).to_csv(output/'migration_row_order.csv')
    summary = []
    for name in ['fig02_checks.json','fig03_descriptive_correspondence.json','fig03_162concentration_descriptive_correspondence.json']:
        previous_stats = json.loads((legacy/name).read_text())
        current_stats = json.loads((output/name).read_text())
        for key in set(previous_stats) & set(current_stats):
            if isinstance(current_stats[key], (int,float)) and not isinstance(current_stats[key], bool):
                summary.append(dict(result=name, metric=key, old_value=previous_stats[key], new_value=current_stats[key],
                                    change=current_stats[key]-previous_stats[key]))
    for field in ['mse_filtered','mse_unfiltered','mse_zero']:
        old_errors = pd.read_csv(old/'loao_cell_summary.csv').set_index('cell')[field]
        new_errors = pd.read_csv(ROOT/'poster/data/prepared/repeatability_unbinned/tables/loao_cell_summary.csv').set_index('cell')[field]
        for cell in new['cells']:
            summary.append(dict(result='LOAO (old target=8 bins; new target=40 samples)',metric=f'{cell}:{field}',
                                old_value=old_errors[cell],new_value=new_errors[cell],change=new_errors[cell]-old_errors[cell]))
    pd.DataFrame(summary).to_csv(output/'migration_result_summary.csv',index=False)
    old_pairs=pd.read_csv(legacy/'fig03_matched_pairs.csv').set_index(['strain_a','strain_b']).neural_distance
    new_pairs=pd.read_csv(output/'fig03_matched_pairs.csv').set_index(['strain_a','strain_b']).neural_distance
    pd.concat([old_pairs.rename('old_neural_distance'),new_pairs.rename('new_neural_distance')],axis=1).to_csv(output/'migration_neural_distances.csv')
    for name, keys in [('selection_summary',['case','objective']),('performance_summary',['task','scheme'])]:
        old_frame=pd.read_csv(legacy/f'fig04_{name}.csv').set_index(keys)
        new_frame=pd.read_csv(output/f'fig04_{name}.csv').set_index(keys)
        # Align the neutral name of the retained full-vector support task.
        old_frame=old_frame.rename(index={'Bacteroides: failed population extension':'Bacteroides: population objective'},level=0)
        old_frame.add_prefix('old_').join(new_frame.add_prefix('new_'),how='outer').to_csv(output/f'migration_local_{name}.csv')
    report = [
        '# Unbinned template migration', '',
        'All current neural results use unbinned_1s_template: 40 samples (0–39 s). The atlas displays only samples 0–24 s.',
        'Animal identities, raw means, signal/scatter/coherent power and SNR are unchanged. No raw fluorescence or trial QC was rerun.',
        'The 100 saved animal partitions match actual historical seed 20261001, despite the old function default of 20261002.',
        'Template direction: largest absolute sample positive, first index breaks ties. ADF and ASH retain their legacy direction; comparison-only signs do not modify current coordinates.',
        'Current full-data selections were independently refitted, not forced to historical identities: ' + '; '.join(f'{row.case}: {row.state}/{row.annotations}' for row in pd.read_csv(output/'fig04_selection_summary.csv').itertuples()),
        'LOAO old/new MSE values use different temporal targets and must not be interpreted as a matched method comparison. Use the retained paired 1-s/5-s comparison for that question.',
        'Local validation fixes the neural representation and global chemical QC; it is not fully nested validation from raw neural measurements.', '',
        '## Current local pooled SSE improvement', '',
        pd.read_csv(output/'fig04_performance_summary.csv').to_csv(index=False),
        '## Files', '',
        '\n'.join('- '+p.name for p in sorted(output.glob('migration_*.csv'))),
    ]
    (output/'migration_report.md').write_text('\n\n'.join(report)+'\n')
    print('Exported migration tables and report')


if __name__ == '__main__':
    export()
