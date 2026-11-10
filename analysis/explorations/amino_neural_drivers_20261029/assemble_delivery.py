"""Assemble compact result tables and a hash manifest; no model fitting."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    tables=OUT/'report_tables'
    tables.mkdir(exist_ok=True)
    chemicals=pd.read_csv(OUT/'chemical_summary.csv').set_index('label')
    summary, genera, neurons=[],[],[]
    for label,neuron,folder in [('1-Methylhistidine','ADF','methylhistidine_details'),
                                ('Citrulline','ADF','candidate_details'),
                                ('Arginine','AWCON','candidate_details')]:
        family=chemicals.loc[label,'family']
        target='relative::'+family
        metrics=pd.read_csv(OUT/folder/'performance.csv')
        metrics=metrics.loc[metrics.target.eq(target)&metrics.weighting.eq('strain_equal')].set_index('model')
        bygenus=pd.read_csv(OUT/folder/'performance_by_genus.csv')
        bygenus=bygenus.loc[bygenus.target.eq(target)&bygenus.model.isin(['full','transfer'])]
        bysource=pd.read_csv(OUT/folder/'performance_by_source.csv')
        bysource=bysource.loc[bysource.target.eq(target)&bysource.model.isin(['full','transfer'])]
        nf=pd.read_csv(OUT/folder/'neuron_summary.csv')
        nf=nf.loc[nf.target.eq(target)]
        main_neuron=nf.set_index('neuron').loc[neuron]
        summary.append(dict(label=label,family=family,target=target,leading_removal_neuron=neuron,
            full_gain_percent=100*metrics.loc['full','gain'],
            transferred_gain_percent=100*metrics.loc['transfer','gain'],
            single_neuron_gain_percent=100*main_neuron.only_gain,
            without_neuron_gain_percent=100*main_neuron.drop_gain,
            removal_loss_percentage_points=100*main_neuron.removal_damage,
            raw_log_level_gain_percent=100*chemicals.loc[label,'level_strain_equal_gain'],
            full_positive_genera=int(bygenus.loc[bygenus.model.eq('full'),'gain'].gt(0).sum()),
            transferred_positive_genera=int(bygenus.loc[bygenus.model.eq('transfer'),'gain'].gt(0).sum()),
            full_positive_sources=int(bysource.loc[bysource.model.eq('full'),'gain'].gt(0).sum()),
            transferred_positive_sources=int(bysource.loc[bysource.model.eq('transfer'),'gain'].gt(0).sum()),
            n_strains=52,n_genera=9,n_sources=5))
        genera.append(bygenus.assign(label=label))
        neurons.append(nf)
    summary=pd.DataFrame(summary)
    summary.to_csv(tables/'candidate_summary.csv',index=False)
    pd.concat(genera,ignore_index=True).to_csv(tables/'candidate_genus_results.csv',index=False)
    pd.concat(neurons,ignore_index=True).to_csv(tables/'candidate_neuron_results.csv',index=False)
    report=(OUT/'REPORT.md').read_text()
    # Check the main report's numeric comparison directly against saved results.
    for row in summary.itertuples():
        for value in [row.full_gain_percent,row.transferred_gain_percent,
                      row.single_neuron_gain_percent,row.without_neuron_gain_percent,
                      row.raw_log_level_gain_percent]:
            printed=f'{value:.2f}%'.replace('-','−')
            assert printed in report, printed
    sources=[]
    for match in re.finditer(r'\]\((/[^)]+)\)',report):
        path=Path(match.group(1))
        assert path.exists(),path
        sources.append(str(path.relative_to(ROOT)))
    for file in ['REPORT.md','FIGURE_CAPTIONS.md']:
        assert (OUT/file).stat().st_size>0
    main_audit=json.loads((OUT/'verification.json').read_text())
    audits=[main_audit]
    for folder,protocol in [('candidate_details','CANDIDATE_FOLLOWUP.md'),
                            ('methylhistidine_details','METHYLHISTIDINE_FOLLOWUP.md')]:
        audit=json.loads((OUT/folder/'verification.json').read_text())
        assert digest(OUT/folder/'code_at_run.py')==audit['code_sha256']
        assert digest(OUT/protocol)==audit['protocol_sha256']
        audits.append(audit)
        # Saved parameter reconstruction is independent of the in-run audit.
        indices=json.loads((OUT/folder/'parameter_index.json').read_text())
        state=pd.read_csv(OUT/folder/'state_index.csv').set_index('state_id')
        features=pd.read_csv(ROOT/'analysis/explorations/neural_chemical_followup_20261029/features_screened_amplitude.csv.gz').set_index(['feature_fit_id','strain'])
        predictions=pd.read_csv(OUT/folder/'predictions.csv')
        perf=pd.read_csv(OUT/folder/'performance.csv')
        with np.load(OUT/folder/'model_parameters.npz',allow_pickle=False) as param:
            for entry in indices:
                sid=entry['state_id']
                x=features.loc[state.loc[sid,'feature_fit_id'],entry['columns']].loc[entry['test_ids']]
                rebuilt=x.to_numpy()@param[sid+'__coefficient']+param[sid+'__intercept']
                recorded=predictions.loc[predictions.state_id.eq(sid)].pivot(index='strain',columns='target',values='predicted').loc[entry['test_ids'],entry['target_names']]
                np.testing.assert_allclose(rebuilt,recorded,atol=1e-12)
        errors=predictions.assign(error=(predictions.observed-predictions.predicted)**2,
                                  baseline_error=(predictions.observed-predictions.baseline)**2)
        sums=errors.groupby(['model','target'])[['error','baseline_error']].sum()
        gains=1-sums.error/sums.baseline_error
        recorded=perf.loc[perf.weighting.eq('strain_equal')].set_index(['model','target'])
        np.testing.assert_allclose(gains,recorded.loc[gains.index,'gain'],atol=1e-12)
    main_manifest=json.loads((OUT/'manifest.json').read_text())
    for path,expected in {**main_manifest['input_hashes'],**main_manifest['code_hashes']}.items():
        assert digest(ROOT/path)==expected,path
    files=[path for path in OUT.rglob('*') if path.is_file()
           and '__pycache__' not in path.parts and path.name not in ['.DS_Store','delivery_manifest.json','delivery.log']]
    hashes={str(path.relative_to(OUT)):digest(path) for path in sorted(files)}
    n_states=main_audit['n_verified_models']+sum(a['n_verified_states'] for a in audits[1:])
    n_choices=sum(a['n_verified_penalty_choices'] for a in audits)
    assert (n_states,n_choices)==(492,1191)
    figure_names=[str(path.relative_to(OUT)) for folder in ['figures','supporting_figures']
                  for path in sorted((OUT/folder).glob('*.png'))]
    assert len(figure_names)==7
    result=dict(completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        input_and_fit_code_hashes_verified=True,all_report_links_exist=True,
        candidate_report_metrics_verified=True,all_candidate_saved_parameters_reconstructed=True,
        candidate_primary_gains_independently_recomputed=True,n_verified_states=n_states,
        n_verified_penalty_choices=n_choices,n_synthetic_tests=main_audit['recorded_synthetic_tests_passed'],
        figures=figure_names,figure_formats=['PNG','PDF','SVG'],
        candidate_selection='Exploratory within the existing cohort; full 52-family screen retained',
        candidate_summary=summary.to_dict('records'),
        hash_exclusions=['delivery_manifest.json','delivery.log','__pycache__','.DS_Store'],file_hashes=hashes)
    (OUT/'delivery_manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(summary.round(2).to_string(index=False))
    print(f'Verified {n_states} states and {n_choices} penalty choices; {len(files)} files hashed.')


if __name__=='__main__':
    main()
