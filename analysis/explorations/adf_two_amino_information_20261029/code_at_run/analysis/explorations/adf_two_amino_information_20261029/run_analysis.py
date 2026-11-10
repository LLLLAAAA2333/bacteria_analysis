"""Run the fixed ADF two-chemical analysis from verified saved source features."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
PREV=ROOT/'analysis/explorations/neural_chemical_followup_20261029'
AMINO=ROOT/'analysis/explorations/amino_neural_drivers_20261029'
SAVED=ROOT/'analysis/explorations/chemical_neural_plssvd_unit_comparison_20261018'
sys.path.insert(0,str(ROOT/'poster/src'))
from poster_analysis.adf_conditional import partial_association, conditional_ridge_path
from poster_analysis.amino_decoding import performance
from poster_analysis.neural_chemical_followup import LAMBDAS,choose_penalties


def plain(value):
    if isinstance(value,dict):
        return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer):
        return int(value)
    if isinstance(value,np.bool_):
        return bool(value)
    return value


def write_json(name,value):
    (OUT/name).write_text(json.dumps(plain(value),ensure_ascii=False,indent=2)+'\n')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    protected={}
    for folder in [AMINO,PREV]:
        delivery=json.loads((folder/'delivery_manifest.json').read_text())
        for name,expected in delivery['file_hashes'].items():
            path=folder/name
            assert digest(path)==expected,path
            protected[str(path.relative_to(ROOT))]=expected
    for path in [OUT/'PROTOCOL.md',SAVED/'input_log2_chemistry.csv',SAVED/'feature_metadata.csv',
                 SAVED/'cohort.csv',SAVED/'source_membership.csv',
                 ROOT/'analysis/explorations/pls_cross_validation_20261027/source_assignments.csv',
                 ROOT/'poster/notebooks/03_global_chemical_neural.ipynb',ROOT/'poster/docs/captions.md',
                 ROOT/'poster/docs/figure_catalogue.md']:
        protected[str(path.relative_to(ROOT))]=digest(path)
    write_json('input_hashes_before.json',protected)
    source=pd.read_csv(ROOT/'analysis/explorations/pls_cross_validation_20261027/source_assignments.csv',index_col=0)
    genus=source.genus
    targets=pd.read_csv(AMINO/'chemical_values.csv',index_col=0).loc[source.index]
    meta=pd.read_csv(AMINO/'chemical_family_metadata.csv',index_col=0)
    families={short:meta.index[meta.label.eq(label)].item()
        for short,label in [('M','1-Methylhistidine'),('C','Citrulline')]}
    chem=pd.DataFrame({'G':targets.overall},index=targets.index)
    for short,family in families.items():
        chem[short+'_relative']=targets['relative::'+family]
        chem[short+'_raw']=targets['level::'+family]
    np.testing.assert_allclose(chem.M_relative-chem.C_relative,chem.M_raw-chem.C_raw,atol=1e-12)
    chem.to_csv(OUT/'chemical_coordinates.csv')
    features=pd.read_csv(PREV/'features_screened_amplitude.csv.gz').set_index(['feature_fit_id','strain'])
    fit_ids=json.loads((PREV/'feature_fit_training_ids.json').read_text())
    fit_by_train={tuple(sorted(ids)):key for key,ids in fit_ids.items()}
    templates=pd.read_csv(PREV/'training_templates.csv')
    tcols=[str(i) for i in range(40)]
    with np.load(ROOT/'poster/data/prepared/responses_unbinned/tables/representation_arrays.npz',allow_pickle=False) as data:
        ref=data['templates'][list(data['cells']).index('ADF')]
    adf,template_rows={},[]
    for key in fit_ids:
        template=templates.loc[templates.feature_fit_id.eq(key)&templates.neuron.eq('ADF'),tcols].to_numpy().ravel()
        cosine=float(template@ref/(np.linalg.norm(template)*np.linalg.norm(ref)))
        sign=float(np.sign(cosine))
        assert sign!=0 and abs(cosine)>.5
        adf[key]=features.loc[key,'ADF']*sign
        template_rows.append(dict(feature_fit_id=key,sign_to_reference=sign,cosine_to_reference=cosine,
                                  n_train=len(fit_ids[key]),template_rms=float(np.sqrt(np.mean(template**2)))))
    pd.DataFrame(template_rows).to_csv(OUT/'adf_template_alignment.csv',index=False)
    splits=pd.read_csv(PREV/'splits.csv')
    spec=[]
    for coordinate in ['relative','raw_G']:
        for task in ['reference_decoding','conditional_decoding']:
            for target in ['M','C']:
                label='raw' if task=='reference_decoding' and coordinate=='raw_G' else coordinate
                spec.append(dict(task=task,coordinate=label,model='ADF',target=target))
        for model in ['M','C','M+C','balance','common']:
            spec.append(dict(task='encoding',coordinate=coordinate,model=model,target='ADF'))
    write_json('model_specifications.json',spec)

    def data_for(train,item):
        key=fit_by_train[tuple(sorted(train))]
        frame=chem.copy()
        raw=item['coordinate']!='relative'
        frame['M']=chem.M_raw if raw else chem.M_relative
        frame['C']=chem.C_raw if raw else chem.C_relative
        frame['ADF']=adf[key]
        frame['balance']=frame.M-frame.C
        frame['common']=(frame.M+frame.C)/2
        if item['task']=='encoding':
            predictors=item['model'].split('+')
            nuisance=['G'] if raw else []
        else:
            predictors=['ADF']
            nuisance=[]
            if item['task']=='conditional_decoding':
                nuisance=['C' if item['target']=='M' else 'M']
                if raw:
                    nuisance+=['G']
        return key,frame,predictors,nuisance

    rows,tuning,states,inner_audit,params,indices,coefs,independent_errors=[],[],[],[],{},[],[],[]
    oof=[]
    for fold in sorted(source.source_group.unique()):
        train=source.index[source.source_group.ne(fold)].tolist()
        test=source.index[source.source_group.eq(fold)&genus.isin(genus.loc[train])].tolist()
        key=fit_by_train[tuple(sorted(train))]
        oof.append(pd.concat([chem.loc[test],adf[key].loc[test].rename('ADF'),source.loc[test,['genus','source_group']]],axis=1).assign(feature_fit_id=key))
        inner=splits.loc[splits.outer_fold.eq(fold)&splits.inner_fold.ne('outer')]
        for item in spec:
            sid=f'A{len(indices)+1:03d}'
            losses=np.zeros((len(LAMBDAS),1)); nvalid=0
            for split in inner.itertuples():
                itrain=json.loads(split.train_ids_json)
                valid=[s for s in json.loads(split.test_ids_json) if genus[s] in set(genus.loc[itrain])]
                assert set(itrain)|set(json.loads(split.test_ids_json))==set(train)
                assert not set(source.loc[itrain,'source_group'])&set(source.loc[valid,'source_group'])
                ikey,frame,xcols,zcols=data_for(itrain,item)
                inner_audit.append(dict(state_id=sid,outer_fold=fold,inner_fold=split.inner_fold,
                    feature_fit_id=ikey,train_ids=itrain,validation_ids=valid,
                    target_values=frame.loc[valid,item['target']].tolist(),
                    max_adf_difference_from_outer=float(np.max(np.abs(adf[ikey].loc[itrain+valid]-adf[key].loc[itrain+valid])))))
                if not valid:
                    continue
                path=conditional_ridge_path(frame.loc[itrain,xcols],frame.loc[itrain,[item['target']]],
                    frame.loc[itrain,zcols],frame.loc[valid,xcols],frame.loc[valid,zcols],
                    genus.loc[itrain],genus.loc[valid],LAMBDAS)
                losses+=((path['prediction']-frame.loc[valid,[item['target']]].to_numpy()[None])**2).sum(axis=1)
                nvalid+=len(valid)
            selected=choose_penalties(losses).item()
            assert nvalid>0
            key,frame,xcols,zcols=data_for(train,item)
            path=conditional_ridge_path(frame.loc[train,xcols],frame.loc[train,[item['target']]],
                frame.loc[train,zcols],frame.loc[test,xcols],frame.loc[test,zcols],
                genus.loc[train],genus.loc[test],LAMBDAS)
            lam=LAMBDAS[selected]
            beta=path['coefficient'][selected]; gamma=path['nuisance_coefficient'][selected]
            intercept=path['intercept'][selected]
            predicted=path['prediction'][selected,:,0]
            # Independent augmented least squares, with explicit genus dummies.
            levels=sorted(set(genus.loc[train]))
            d=pd.get_dummies(genus.loc[train],dtype=float).reindex(columns=levels).to_numpy()
            td=pd.get_dummies(genus.loc[test],dtype=float).reindex(columns=levels,fill_value=0).to_numpy()
            unpen=np.c_[d,frame.loc[train,zcols].to_numpy()]
            tunpen=np.c_[td,frame.loc[test,zcols].to_numpy()]
            if np.isinf(lam):
                independent=tunpen@np.linalg.lstsq(unpen,frame.loc[train,[item['target']]],rcond=None)[0]
            else:
                scale=frame.loc[train,xcols].std(ddof=0).to_numpy()
                scale[scale<=1e-8]=1.
                design=np.c_[unpen,frame.loc[train,xcols].to_numpy()/scale]
                penalty=np.c_[np.zeros((len(xcols),unpen.shape[1])),np.eye(len(xcols))*np.sqrt(len(train)*lam)]
                solution=np.linalg.lstsq(np.r_[design,penalty],np.r_[frame.loc[train,[item['target']]].to_numpy(),np.zeros((len(xcols),1))],rcond=None)[0]
                independent=np.c_[tunpen,frame.loc[test,xcols].to_numpy()/scale]@solution
            independent_errors.append(float(np.max(np.abs(independent[:,0]-predicted))))
            for i,strain in enumerate(test):
                rows.append(dict(state_id=sid,**item,strain=strain,genus=genus[strain],source_group=fold,
                    observed=frame.loc[strain,item['target']],predicted=predicted[i],baseline=path['baseline'][i,0],
                    genus_baseline=path['genus_baseline'][i,0],lambda_=lam))
            for j,penalty in enumerate(LAMBDAS):
                tuning.append(dict(state_id=sid,**item,source_group=fold,lambda_=penalty,
                    inner_sse=losses[j,0],selected=j==selected,n_inner_validation=nvalid))
            for j,name in enumerate(xcols):
                coefs.append(dict(state_id=sid,**item,source_group=fold,predictor=name,coefficient=beta[j,0],lambda_=lam))
            states.append(dict(state_id=sid,**item,outer_fold=fold,feature_fit_id=key,lambda_=lam,n_train=len(train),n_test=len(test),n_inner_validation=nvalid))
            indices.append(dict(state_id=sid,**item,train_ids=train,test_ids=test,feature_fit_id=key,x_columns=xcols,z_columns=zcols))
            params[sid+'__coefficient']=beta; params[sid+'__nuisance_coefficient']=gamma
            params[sid+'__intercept']=intercept; params[sid+'__feature_scale']=path['feature_scale']
        print(f'{fold}: all {len(spec)} fixed comparisons completed and independently verified.',flush=True)
    pd.concat(oof).to_csv(OUT/'outer_heldout_coordinates.csv')
    predictions=pd.DataFrame(rows)
    predictions.to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(tuning).to_csv(OUT/'tuning.csv',index=False)
    pd.DataFrame(states).to_csv(OUT/'state_index.csv',index=False)
    pd.DataFrame(coefs).to_csv(OUT/'coefficients.csv',index=False)
    write_json('parameter_index.json',indices); write_json('inner_audit.json',inner_audit)
    np.savez_compressed(OUT/'model_parameters.npz',**params)
    keys=['task','coordinate','model','target']
    overall,by_source,by_genus=performance(predictions,keys=keys)
    overall.to_csv(OUT/'performance.csv',index=False)
    by_source.to_csv(OUT/'performance_by_source.csv',index=False)
    by_genus.to_csv(OUT/'performance_by_genus.csv',index=False)
    alternative=predictions.copy(); alternative['baseline']=alternative.genus_baseline
    group_perf,_,_=performance(alternative,keys=keys)
    group_perf.to_csv(OUT/'performance_vs_genus_mean.csv',index=False)
    # Reproduce the original ADF-only decoder for both relative targets.
    for target,folder in [('M','methylhistidine_details'),('C','candidate_details')]:
        old=pd.read_csv(AMINO/folder/'predictions.csv')
        old=old.loc[old.model.eq('only::ADF')&old.target.eq('relative::'+families[target])].set_index('strain')
        new=predictions.loc[predictions.task.eq('reference_decoding')&predictions.coordinate.eq('relative')&predictions.target.eq(target)].set_index('strain').loc[old.index]
        np.testing.assert_allclose(new[['observed','predicted','baseline']],old[['observed','predicted','baseline']],atol=1e-11)
        np.testing.assert_array_equal(new.lambda_,old.lambda_)
    assert max(independent_errors)<1e-8
    expected=set(pd.concat(oof).index)
    for _,part in predictions.groupby(keys):
        assert part.strain.is_unique and set(part.strain)==expected
    assert len(expected)==52
    for path,expected_hash in protected.items():
        assert digest(ROOT/path)==expected_hash,path
    code=[Path(__file__),ROOT/'poster/src/poster_analysis/adf_conditional.py',ROOT/'tests/poster/test_adf_conditional.py']
    for path in code:
        dest=OUT/'code_at_run'/path.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(path,dest)
    write_json('manifest.json',dict(completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        input_hashes=protected,code_hashes={str(p.relative_to(ROOT)):digest(p) for p in code},
        n_states=len(indices),n_penalty_choices=len(indices),n_strains_evaluated=52,
        n_genera_evaluated=9,reference_predictions_reproduced=True,all_source_partitions_verified=True,
        inner_adf_targets_use_inner_training_templates=True,
        max_independent_augmented_least_squares_error=max(independent_errors)))
    print('PRIMARY PERFORMANCE',overall.loc[overall.weighting.eq('strain_equal')].round(5).to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
