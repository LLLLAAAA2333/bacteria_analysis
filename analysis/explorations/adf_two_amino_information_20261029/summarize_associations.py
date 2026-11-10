"""Descriptive within-genus associations and fixed-prediction comparisons."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT/'poster/src'))
from poster_analysis.adf_conditional import partial_association


def main():
    frame=pd.read_csv(OUT/'outer_heldout_coordinates.csv',index_col=0)
    rows,deletion,residuals=[],[],[]
    relations=[('M_C','M','C',None),('ADF_M','ADF','M',None),('ADF_C','ADF','C',None),
               ('ADF_M_given_C','ADF','M','C'),('ADF_C_given_M','ADF','C','M')]
    scopes=[('within_genus',g,part) for g,part in frame.groupby('genus')]
    scopes+=[('pooled_genus','all',frame),('pooled_genus_source','all',frame)]

    def estimate(part,coordinate,scope,xname,yname,partner):
        data=part.copy()
        suffix='relative' if coordinate=='relative' else 'raw'
        data['M']=data['M_'+suffix]; data['C']=data['C_'+suffix]
        nuisance=[]
        if scope in ['pooled_genus','pooled_genus_source']:
            nuisance.append(pd.get_dummies(data.genus,dtype=float))
        if scope=='pooled_genus_source':
            nuisance.append(pd.get_dummies(data.source_group,dtype=float))
        if coordinate=='raw_G':
            nuisance.append(data[['G']])
        if partner:
            nuisance.append(data[[partner]])
        controls=pd.concat(nuisance,axis=1).to_numpy() if nuisance else None
        out=partial_association(data[xname],data[yname],controls)
        return out

    for scope,label,part in scopes:
        for coordinate in ['relative','raw','raw_G']:
            for relation,xname,yname,partner in relations:
                common=dict(scope=scope,scope_label=label,coordinate=coordinate,relation=relation)
                result=estimate(part,coordinate,scope,xname,yname,partner)
                summary={k:v for k,v in result.items() if not k.startswith('residual_')}
                rows.append(dict(**common,n_sources=part.source_group.nunique(),**summary))
                for i,strain in enumerate(part.index):
                    residuals.append(dict(**common,strain=strain,genus=part.loc[strain,'genus'],
                        source_group=part.loc[strain,'source_group'],
                        x_residual=result['residual_x'][i],y_residual=result['residual_y'][i]))
                delete_kinds=['strain','source_group']+(['genus'] if scope!='within_genus' else [])
                for kind in delete_kinds:
                    values=part.index if kind=='strain' else sorted(part[kind].unique())
                    for value in values:
                        subset=part.loc[part.index!=value] if kind=='strain' else part.loc[part[kind]!=value]
                        if not len(subset):
                            continue
                        out=estimate(subset,coordinate,scope,xname,yname,partner)
                        summary={k:v for k,v in out.items() if not k.startswith('residual_')}
                        deletion.append(dict(**common,deleted_kind=kind,deleted_value=value,**summary))
    stats=pd.DataFrame(rows); drops=pd.DataFrame(deletion)
    stats.to_csv(OUT/'associations.csv',index=False)
    drops.to_csv(OUT/'association_deletions.csv',index=False)
    pd.DataFrame(residuals).to_csv(OUT/'association_residual_coordinates.csv',index=False)
    stability=[]
    keys=['scope','scope_label','coordinate','relation','deleted_kind']
    for labels,part in drops.groupby(keys,sort=False):
        valid=part.loc[part.valid]
        expected=1 if labels[3] in ['ADF_M','ADF_M_given_C'] else -1 if labels[3] in ['ADF_C','ADF_C_given_M'] else np.nan
        stability.append(dict(zip(keys,labels),n_deleted=len(part),n_valid=len(valid),
            r_min=valid.r.min(),r_max=valid.r.max(),n_positive=int(valid.r.gt(0).sum()),
            expected_sign=expected,n_expected_sign=int((valid.r*expected).gt(0).sum()) if np.isfinite(expected) else np.nan))
    pd.DataFrame(stability).to_csv(OUT/'association_stability.csv',index=False)
    qc=frame.groupby('genus').agg(n=('ADF','size'),n_sources=('source_group','nunique'),
        adf_min=('ADF','min'),adf_max=('ADF','max'),adf_sd=('ADF','std'),
        n_zero_adf=('ADF',lambda x:int(x.eq(0).sum())))
    qc.to_csv(OUT/'genus_support.csv')

    # Paired held-out model comparisons; all models have identical targets and
    # the same fold-specific ADF target in the encoding direction.
    pred=pd.read_csv(OUT/'predictions.csv')
    pairs=[]
    for coordinate,part in pred.loc[pred.task.eq('encoding')].groupby('coordinate'):
        pivot=part.pivot(index='strain',columns='model',values='predicted')
        obs=part.loc[part.model.eq('M+C')].set_index('strain').loc[pivot.index]
        assert part.groupby('strain')['observed'].nunique().max()==1
        assert part.groupby('strain')['baseline'].nunique().max()==1
        groups=[('all','all',obs.index)]
        for field in ['genus','source_group']:
            groups += [(field,label,sub.index) for label,sub in obs.groupby(field)]
        for comparison in ['M','C','balance','common']:
            for scope,label,ids in groups:
                actual=obs.loc[ids,'observed']
                full_sse=float(np.sum((actual-pivot.loc[ids,'M+C'])**2))
                other_sse=float(np.sum((actual-pivot.loc[ids,comparison])**2))
                baseline_sse=float(np.sum((actual-obs.loc[ids,'baseline'])**2))
                pairs.append(dict(coordinate=coordinate,full_model='M+C',comparison=comparison,
                    scope=scope,scope_label=label,n=len(ids),full_sse=full_sse,comparison_sse=other_sse,
                    gain_over_comparison=1-full_sse/other_sse if other_sse>0 else np.nan,
                    gain_difference=(other_sse-full_sse)/baseline_sse if baseline_sse>0 else np.nan))
    pd.DataFrame(pairs).to_csv(OUT/'encoding_paired_comparisons.csv',index=False)
    # Chemical decoder comparison to its partner-only baseline, with all fold
    # predictions kept fixed; report sensitivity to each genus and strain.
    influence=[]
    for keys,part in pred.groupby(['task','coordinate','model','target'],sort=False):
        err=(part.observed-part.predicted)**2; base=(part.observed-part.baseline)**2
        total_e,total_b=err.sum(),base.sum()
        for field in ['genus','strain']:
            for label,indices in part.groupby(field).groups.items():
                e,b=err.loc[indices].sum(),base.loc[indices].sum()
                influence.append(dict(zip(['task','coordinate','model','target'],keys),
                    deleted_kind=field,deleted_value=label,n_removed=len(indices),
                    gain_without=1-(total_e-e)/(total_b-b),
                    share_of_net_improvement=(b-e)/(total_b-total_e) if abs(total_b-total_e)>1e-15 else np.nan))
    pd.DataFrame(influence).to_csv(OUT/'prediction_influence.csv',index=False)
    print('POOLED',stats.loc[stats.scope.ne('within_genus')].round(4).to_string(index=False),flush=True)
    print('GENUS RELATIVE',stats.loc[stats.scope.eq('within_genus')&stats.coordinate.eq('relative')].pivot(index='scope_label',columns='relation',values='r').round(4).to_string(),flush=True)
    print('ENCODING PAIRED',pd.DataFrame(pairs).loc[lambda x:x.scope.eq('all')].round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
