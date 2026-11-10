"""Audit post hoc controls separately from the prespecified analysis."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'poster/src'))
from poster_analysis import strain_identification as si


def run():
    raw,meta,_=si.load_inputs(ROOT)
    for name,code,protocol in [('time_checks_manifest.json','run_time_checks.py','TIME_FEATURE_CHECK.md'),
                               ('date_matched_manifest.json','run_date_matched.py','DATE_MATCHED_CHECK.md')]:
        manifest=json.loads((OUT/name).read_text())
        assert manifest['original_manifest_sha256']==si.sha256(OUT/'manifest.json')
        assert manifest['code_sha256']==si.sha256(OUT/code)
        recorded=manifest.get('protocol_sha256',manifest.get('explanation_sha256'))
        assert recorded==si.sha256(OUT/protocol)
        assert all(si.sha256(v['path'])==v['sha256'] for v in manifest['input_files'].values())
    original=pd.read_csv(OUT/'split_audit.csv',dtype={'fold':str})
    original=original.set_index(['scheme','fold'])
    time_pred=pd.read_parquet(OUT/'predictions_time_checks.parquet')
    for (scheme,fold),rows in time_pred.groupby(['scheme','fold']):
        audit=original.loc[(scheme,fold)]
        train,test=json.loads(audit.train_records),json.loads(audit.test_records)
        assert set(rows.record_id)==set(test)
        assert not set(meta.iloc[train].animal_id)&set(meta.iloc[test].animal_id)
        if scheme=='six_strains_date':assert not set(meta.iloc[train].date)&set(meta.iloc[test].date)
        if scheme=='complete_case':assert meta.iloc[train].n_neurons.eq(13).all() and rows.n_neurons.eq(13).all()
    matched=pd.read_csv(OUT/'date_matched_audit.csv',dtype={'date':str})
    pred=pd.read_parquet(OUT/'predictions_date_matched.parquet')
    for (repeat,fold),block in matched.groupby(['repeat','fold']):
        block=block.set_index('scheme')
        same,other=block.loc['same_date_reference'],block.loc['other_date_reference']
        assert same.test_records==other.test_records
        st,ot=json.loads(same.train_records),json.loads(other.train_records)
        test=json.loads(same.test_records)
        assert len(st)==len(ot)==18
        for train in (st,ot):
            assert meta.iloc[train].groupby('sample_id').size().eq(3).all()
            assert not set(meta.iloc[train].animal_id)&set(meta.iloc[test].animal_id)
        assert not set(meta.iloc[ot].date)&set(meta.iloc[test].date)
        date=same.date
        test_sources=set(meta.iloc[test].sample_id)
        for source in meta.iloc[st].sample_id.unique():
            s=meta.iloc[st].query('sample_id == @source')
            o=meta.iloc[ot].query('sample_id == @source')
            if source in test_sources:
                assert s.date.eq(date).all() and not o.date.eq(date).any()
            else:
                assert set(s.record_id)==set(o.record_id)
        rows=pred.loc[pred.repeat.eq(repeat)&pred.fold.eq(fold)]
        assert set(rows.record_id)==set(test)
        assert rows.groupby(['scheme','model']).size().eq(len(test)).all()
    assert len(matched)==600
    max_error=0.
    for predictions,metric_file,keys in [(time_pred,'metrics_time_checks.csv',['scheme','model']),
        (pred,'date_matched_by_split.csv',['scheme','model','repeat'])]:
        saved=pd.read_csv(OUT/metric_file).set_index(keys)
        for group,rows in predictions.groupby(keys):
            if not isinstance(group,tuple):group=(group,)
            # Explicit equal-date/equal-source calculation, independent of the
            # production summarize_predictions helper.
            for metric in ('correct','top5','reciprocal_rank'):
                value=np.mean([np.mean([d[metric].mean() for _,d in s.groupby('date')])
                               for _,s in rows.groupby('sample_id')])
                error=abs(value-saved.loc[group,metric]);max_error=max(max_error,float(error))
                assert error<1e-12
    # Reconstruct two matched-reference time-bin fits using direct sklearn calls
    # and ordinary training moments (exactly three records in every class).
    for scheme in ('same_date_reference','other_date_reference'):
        row=matched.loc[matched.repeat.eq(0)&matched.fold.eq(0)&matched.scheme.eq(scheme)].iloc[0]
        tr,te=json.loads(row.train_records),json.loads(row.test_records)
        x=raw[tr].reshape(len(tr),13,8,5).mean(axis=-1).reshape(len(tr),104)
        v=raw[te].reshape(len(te),13,8,5).mean(axis=-1).reshape(len(te),104)
        mean=np.nanmean(x,axis=0);scale=np.nanstd(x,axis=0)
        mean=np.nan_to_num(mean);scale=np.where(np.isfinite(scale)&(scale>=1e-8),scale,1.)
        classifier=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto',priors=np.repeat(1/6,6))
        classifier.fit(np.nan_to_num((x-mean)/scale),meta.iloc[tr].sample_id.to_numpy())
        decision=classifier.decision_function(np.nan_to_num((v-mean)/scale))
        result=pred.loc[pred.repeat.eq(0)&pred.fold.eq(0)&pred.scheme.eq(scheme)&pred.model.eq('timebins_lda')]
        for score,r in zip(decision,result.itertuples()):
            winners=classifier.classes_[np.abs(score-score.max())<=1e-10]
            assert set(winners)==set(r.predicted.split('|'))
    out=dict(status='PASS',time_feature_predictions=len(time_pred),matched_reference_predictions=len(pred),
        matched_reference_splits=len(matched),identical_test_animals_and_training_counts=True,
        no_test_animal_overlap=True,other_date_reference_disjoint=True,
        max_summary_error=max_error,direct_timebin_lda_reconstruction=True,
        all_input_and_code_hashes_match=True)
    (OUT/'sensitivity_verification.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
