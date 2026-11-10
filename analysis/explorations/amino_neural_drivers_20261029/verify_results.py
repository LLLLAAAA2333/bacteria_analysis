"""Independent audit of all fitted readouts and the exact decompositions."""
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
PREV=ROOT/'analysis/explorations/neural_chemical_followup_20261029'
SAVED=ROOT/'analysis/explorations/chemical_neural_plssvd_unit_comparison_20261018'


def main():
    y=pd.read_csv(OUT/'chemical_values.csv',index_col=0)
    x=pd.read_csv(PREV/'features_screened_amplitude.csv.gz').set_index(['feature_fit_id','strain'])
    genotype=pd.read_csv(SAVED/'cohort.csv',index_col=0).genus
    source=pd.read_csv(ROOT/'analysis/explorations/pls_cross_validation_20261027/source_assignments.csv',index_col=0).source_group
    metadata=pd.read_csv(OUT/'state_index.csv').set_index('state_id')
    indices=json.loads((OUT/'parameter_index.json').read_text())
    predictions=pd.read_csv(OUT/'predictions.csv')
    reconstruction,normal_errors=[],[]
    with np.load(OUT/'model_parameters.npz',allow_pickle=False) as saved:
        for entry in indices:
            sid=entry['state_id']
            row=metadata.loc[sid]
            features=x.loc[row.feature_fit_id,entry['columns']]
            train,slope,test=entry['train_ids'],entry['slope_train_ids'],entry['test_ids']
            targets=entry['target_names']
            actual=predictions.loc[predictions.state_id.eq(sid)].pivot(index='strain',columns='target',values='predicted').loc[test,targets].to_numpy()
            rebuilt=features.loc[test].to_numpy()@saved[sid+'__coefficient']+saved[sid+'__intercept']
            reconstruction.append(float(np.max(np.abs(rebuilt-actual))))
            assert not set(train)&set(test)
            assert not set(source.loc[train])&set(source.loc[test])
            if entry['excluded_slope_genus'] is not None:
                assert not genotype.loc[slope].eq(entry['excluded_slope_genus']).any()
                assert genotype.loc[test].eq(entry['excluded_slope_genus']).all()
            feature_mean=features.loc[train].groupby(genotype.loc[train]).mean().loc[genotype.loc[test]].to_numpy()
            baseline=y.loc[train,targets].groupby(genotype.loc[train]).mean().loc[genotype.loc[test]].to_numpy()
            scale=features.loc[slope].std(ddof=0).to_numpy()
            scale[scale<=1e-8]=1.
            dummies=pd.get_dummies(genotype.loc[slope],dtype=float).to_numpy()
            design=np.c_[dummies,features.loc[slope].to_numpy()/scale]
            lambdas=saved[sid+'__chosen_lambda']
            for lam in np.unique(lambdas):
                js=np.flatnonzero(lambdas==lam)
                if np.isinf(lam):
                    coefficient=np.zeros((len(entry['columns']),len(js)))
                else:
                    penalty=np.diag([0.]*dummies.shape[1]+[len(slope)*lam]*len(entry['columns']))
                    solution=np.linalg.solve(design.T@design+penalty,design.T@y.loc[slope,targets].iloc[:,js].to_numpy())
                    coefficient=solution[dummies.shape[1]:]/scale[:,None]
                independent=baseline[:,js]+(features.loc[test].to_numpy()-feature_mean)@coefficient
                normal_errors.append(float(np.max(np.abs(independent-actual[:,js]))))
    fitids={tuple(sorted(v)) for v in json.loads((PREV/'feature_fit_training_ids.json').read_text()).values()}
    inner=pd.read_csv(OUT/'inner_audit.csv')
    for row in inner.itertuples():
        template_train=json.loads(row.template_train_ids_json)
        slope_train=json.loads(row.slope_train_ids_json)
        val=json.loads(row.validation_ids_json)
        assert tuple(sorted(template_train)) in fitids
        assert set(slope_train).issubset(template_train)
        assert not set(source.loc[template_train])&set(source.loc[val])
        assert row.outer_fold not in set(source.loc[template_train])|set(source.loc[val])
        if pd.notna(row.excluded_slope_genus):
            assert not genotype.loc[slope_train+val].eq(row.excluded_slope_genus).any()
    tuning=pd.read_csv(OUT/'tuning.csv')
    selections=0
    for _,part in tuning.groupby(['state_id','target']):
        part=part.sort_values('lambda_')
        minimum=part.inner_sse.min()
        selected=part.loc[part.inner_sse<=minimum+1e-12*max(1,abs(minimum))].iloc[-1]
        assert part.selected.sum()==1 and bool(selected.selected)
        selections+=1
    ref=pd.read_csv(OUT/'reference_predictions.csv').set_index('strain')
    full=predictions.loc[predictions.model.eq('full')&predictions.target.eq('amino_relative')].set_index('strain')
    np.testing.assert_allclose(full.loc[ref.index,['observed','predicted','baseline']],ref[['observed','predicted','baseline']],atol=1e-12)
    for _,part in predictions.groupby(['model','target']):
        assert part.strain.is_unique and set(part.strain)==set(full.index)
    neural=pd.read_csv(OUT/'neural_contributions.csv')
    nc=neural.groupby('strain').contribution.sum().loc[full.index]
    na=neural.groupby('strain').squared_error_allocation.sum().loc[full.index]
    np.testing.assert_allclose(nc,full.predicted-full.baseline,atol=1e-12)
    np.testing.assert_allclose(na,(full.observed-full.baseline)**2-(full.observed-full.predicted)**2,atol=1e-12)
    chemicals=pd.read_csv(OUT/'chemical_alignment_contributions.csv')
    cs=chemicals.groupby('strain').alignment_contribution.sum().loc[full.index]
    np.testing.assert_allclose(cs,(full.observed-full.baseline)*(full.predicted-full.baseline),atol=1e-12)
    perf=pd.read_csv(OUT/'performance.csv')
    check=predictions.assign(error=(predictions.observed-predictions.predicted)**2,
                             base=(predictions.observed-predictions.baseline)**2)
    group=check.groupby(['model','target'])[['error','base']].sum()
    independent=1-group.error/group.base
    recorded=perf.loc[perf.weighting.eq('strain_equal')].set_index(['model','target'])
    np.testing.assert_allclose(recorded.loc[independent.index,'gain'],independent,atol=1e-12)
    before=json.loads((OUT/'input_hashes_before.json').read_text())
    assert all(sha256((ROOT/path).read_bytes()).hexdigest()==h for path,h in before.items())
    manifest=json.loads((OUT/'manifest.json').read_text())
    assert all(sha256((ROOT/path).read_bytes()).hexdigest()==h for path,h in manifest['code_hashes'].items())
    assert max(reconstruction)<1e-10 and max(normal_errors)<1e-8
    test_log=(OUT/'tests.log').read_text()
    assert 'OK' in test_log and 'FAILED' not in test_log
    result=dict(n_verified_models=len(indices),n_verified_penalty_choices=selections,
        max_saved_prediction_reconstruction_error=max(reconstruction),
        max_independent_normal_equation_error=max(normal_errors),
        complete_matching_52_strain_coverage=True,original_readout_reproduced=True,
        source_separation_verified=True,target_genus_excluded_from_transfer_slopes_and_tuning=True,
        neural_error_and_chemical_alignment_decompositions_verified=True,
        all_primary_gains_independently_recomputed=True,inputs_and_fit_code_unchanged=True,
        recorded_synthetic_tests_passed=int(re.search(r'Ran (\d+) tests',test_log).group(1)),
        test_log_sha256=sha256((OUT/'tests.log').read_bytes()).hexdigest())
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
