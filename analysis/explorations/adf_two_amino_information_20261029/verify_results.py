"""Independent saved-result reconstruction, support and leakage audit."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
PREV=ROOT/'analysis/explorations/neural_chemical_followup_20261029'


def main():
    chem=pd.read_csv(OUT/'chemical_coordinates.csv',index_col=0)
    features=pd.read_csv(PREV/'features_screened_amplitude.csv.gz').set_index(['feature_fit_id','strain'])
    signs=pd.read_csv(OUT/'adf_template_alignment.csv').set_index('feature_fit_id').sign_to_reference
    fitids=json.loads((PREV/'feature_fit_training_ids.json').read_text())
    indices=json.loads((OUT/'parameter_index.json').read_text())
    by_state={item['state_id']:item for item in indices}
    predictions=pd.read_csv(OUT/'predictions.csv')
    source=pd.read_csv(ROOT/'analysis/explorations/pls_cross_validation_20261027/source_assignments.csv',index_col=0)
    membership=pd.read_csv(ROOT/'analysis/explorations/chemical_neural_plssvd_unit_comparison_20261018/source_membership.csv')
    animal=membership.groupby('sample_id').animal_id.agg(set)
    date=membership.groupby('sample_id').date.agg(set)
    checked_splits=set(); split_audit=[]

    def audit_split(train,test):
        key=(tuple(sorted(train)),tuple(sorted(test)))
        if key in checked_splits:
            return
        assert not set(train)&set(test)
        assert not set(source.loc[train,'source_group'])&set(source.loc[test,'source_group'])
        animals=set().union(*animal.loc[train]) & set().union(*animal.loc[test])
        dates=set().union(*date.loc[train]) & set().union(*date.loc[test])
        assert not animals and not dates
        checked_splits.add(key)
        split_audit.append(dict(n_train=len(train),n_test=len(test),train_ids=train,test_ids=test,
                                n_shared_animals=0,n_shared_dates=0))

    def frame_for(item,key):
        frame=chem.copy()
        suffix='relative' if item['coordinate']=='relative' else 'raw'
        frame['M']=frame['M_'+suffix]; frame['C']=frame['C_'+suffix]
        frame['balance']=frame.M-frame.C; frame['common']=(frame.M+frame.C)/2
        frame['ADF']=features.loc[key,'ADF']*signs[key]
        return frame

    errors=[]
    with np.load(OUT/'model_parameters.npz',allow_pickle=False) as saved:
        for item in indices:
            sid,key=item['state_id'],item['feature_fit_id']
            train,test=item['train_ids'],item['test_ids']
            assert set(train)==set(fitids[key])
            audit_split(train,test)
            frame=frame_for(item,key)
            rows=predictions.loc[predictions.state_id.eq(sid)].set_index('strain').loc[test]
            rebuilt=frame.loc[test,item['x_columns']].to_numpy()@saved[sid+'__coefficient']
            rebuilt+=frame.loc[test,item['z_columns']].to_numpy()@saved[sid+'__nuisance_coefficient']
            rebuilt+=saved[sid+'__intercept']
            errors.append(float(np.max(np.abs(rebuilt[:,0]-rows.predicted))))
            np.testing.assert_allclose(rows.observed,frame.loc[test,item['target']],atol=1e-12)
    inner=json.loads((OUT/'inner_audit.json').read_text())
    for row in inner:
        item=by_state[row['state_id']]
        assert set(row['train_ids'])==set(fitids[row['feature_fit_id']])
        assert set(row['train_ids']+row['validation_ids']).issubset(item['train_ids'])
        audit_split(row['train_ids'],row['validation_ids'])
        frame=frame_for(item,row['feature_fit_id'])
        np.testing.assert_allclose(row['target_values'],frame.loc[row['validation_ids'],item['target']],atol=1e-12)
    tuning=pd.read_csv(OUT/'tuning.csv')
    for _,part in tuning.groupby('state_id'):
        part=part.sort_values('lambda_'); minimum=part.inner_sse.min()
        chosen=part.loc[part.inner_sse<=minimum+1e-12*max(1,abs(minimum))].iloc[-1]
        assert bool(chosen.selected) and part.selected.sum()==1
    keys=['task','coordinate','model','target']
    errors_table=predictions.assign(error=(predictions.observed-predictions.predicted)**2,
                                    baseline_error=(predictions.observed-predictions.baseline)**2)
    sums=errors_table.groupby(keys)[['error','baseline_error']].sum()
    gains=1-sums.error/sums.baseline_error
    saved_perf=pd.read_csv(OUT/'performance.csv')
    saved_perf=saved_perf.loc[saved_perf.weighting.eq('strain_equal')].set_index(keys)
    np.testing.assert_allclose(saved_perf.loc[gains.index,'gain'],gains,atol=1e-12)
    expected=set(pd.read_csv(OUT/'outer_heldout_coordinates.csv',index_col=0).index)
    for _,part in predictions.groupby(keys):
        assert part.strain.is_unique and set(part.strain)==expected
    # Primary within-genus partial correlations via the independent three-r formula.
    a=pd.read_csv(OUT/'associations.csv')
    checks=0
    for _,part in a.loc[a.scope.eq('within_genus')&a.coordinate.eq('relative')].groupby('scope_label'):
        r=part.set_index('relation')
        for target,partner in [('M','C'),('C','M')]:
            label=f'ADF_{target}_given_{partner}'
            if bool(r.loc[label,'valid']):
                ax,az,xz=r.loc[f'ADF_{target}','r'],r.loc[f'ADF_{partner}','r'],r.loc['M_C','r']
                direct=(ax-az*xz)/np.sqrt((1-az**2)*(1-xz**2))
                np.testing.assert_allclose(direct,r.loc[label,'r'],atol=1e-10)
                checks+=1
    manifest=json.loads((OUT/'manifest.json').read_text())
    for path,h in {**manifest['input_hashes'],**manifest['code_hashes']}.items():
        assert sha256((ROOT/path).read_bytes()).hexdigest()==h,path
    tests=(OUT/'tests.log').read_text()
    assert 'Ran 6 tests' in tests and '\nOK\n' in tests
    assert max(errors)<1e-10
    (OUT/'source_split_verification.json').write_text(json.dumps(split_audit,indent=2)+'\n')
    result=dict(n_verified_states=len(indices),n_verified_penalty_choices=tuning.state_id.nunique(),
        max_saved_prediction_reconstruction_error=max(errors),n_inner_target_checks=len(inner),
        n_distinct_source_splits=len(checked_splits),n_independent_partial_correlation_checks=checks,
        primary_gains_independently_recomputed=True,all_52_strains_present=True,
        no_shared_neural_date_or_animal=True,inner_adf_targets_are_fold_local=True,
        inputs_and_fit_code_unchanged=True,n_synthetic_tests=6,
        max_independent_augmented_least_squares_error=manifest['max_independent_augmented_least_squares_error'])
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
