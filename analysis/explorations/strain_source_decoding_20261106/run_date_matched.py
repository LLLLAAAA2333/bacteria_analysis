"""Matched classifier training counts for same-date versus other-date references."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'poster/src'))
from poster_analysis import strain_identification as si


def run():
    raw, meta, inputs = si.load_inputs(ROOT)
    manifest = json.loads((OUT/'manifest.json').read_text())
    sources = manifest['repeated_sources']
    repeated = meta.sample_id.isin(sources)
    dates = sorted(meta.loc[repeated, 'date'].unique())
    templates = np.load(OUT/'training_templates_and_reference.npz', allow_pickle=False)
    rng = np.random.default_rng(si.SEED + 1)
    results, audits = [], []
    specs = {k: si.MAIN_MODELS[k] for k in ('amplitude_centroid','amplitude_lda','timebins_lda')}
    for repeat in range(60):
        for fold, date in enumerate(dates):
            day = meta.loc[meta.date.eq(date)]
            calibration = set(rng.choice(sorted(day.animal_id.unique()), size=3, replace=False))
            test = np.flatnonzero(meta.date.eq(date) & ~meta.animal_id.isin(calibration) & repeated)
            libraries = {'same_date_reference': [], 'other_date_reference': []}
            for source in sources:
                rows = meta.loc[meta.sample_id.eq(source)]
                same = rows.loc[rows.date.eq(date) & rows.animal_id.isin(calibration)].index.to_numpy()
                available_other = rows.loc[~rows.date.eq(date)].index.to_numpy()
                other = rng.choice(available_other, size=3, replace=False)
                libraries['other_date_reference'].extend(other)
                libraries['same_date_reference'].extend(same if len(same) else other)
            h = templates[f'date_leaveout_templates_{fold}']
            vf = si.make_features(raw[test], h)
            for scheme, indices in libraries.items():
                train = np.sort(indices)
                assert meta.iloc[train].groupby('sample_id').size().eq(3).all()
                audit = si.split_audit(meta, train, test, require_dates=scheme=='other_date_reference')
                audits.append(dict(scheme=scheme, repeat=repeat, fold=fold, date=date, **audit))
                tf = si.make_features(raw[train], h)
                for name,(feature,method) in specs.items():
                    state = si.fit_classifier(tf[feature], meta.iloc[train].sample_id.to_numpy(), method)
                    assert not state.get('warnings')
                    score = si.classifier_scores(state, vf[feature])
                    result = si.evaluate_scores(score, state['classes'], meta.iloc[test].sample_id.to_numpy(),
                                                meta.iloc[test], meta.iloc[train], within_date=False)
                    result['scheme'],result['model']=scheme,name
                    result['repeat'],result['fold']=repeat,fold
                    results.append(result)
        if (repeat+1)%10==0: print(f'Matched-date split {repeat+1}/60',flush=True)
    pred = pd.concat(results,ignore_index=True)
    pred.to_parquet(OUT/'predictions_date_matched.parquet',index=False)
    pd.DataFrame(audits).to_csv(OUT/'date_matched_audit.csv',index=False)
    by_split = si.summarize_predictions(pred,keys=('scheme','model','repeat'))
    by_split.to_csv(OUT/'date_matched_by_split.csv',index=False)
    summary = by_split.groupby(['scheme','model']).agg(accuracy=('correct','mean'),
        split_q10=('correct',lambda x:x.quantile(.1)),split_q90=('correct',lambda x:x.quantile(.9)),
        top5=('top5','mean'),n_strains=('n_strains','first'),n_candidates=('n_candidates','first')).reset_index()
    summary.to_csv(OUT/'date_matched_summary.csv',index=False)
    differences = by_split.pivot(index=['model','repeat'],columns='scheme',values='correct')
    differences['same_minus_other'] = differences.same_date_reference-differences.other_date_reference
    differences.reset_index().to_csv(OUT/'date_matched_paired_differences.csv',index=False)
    assert all(si.sha256(v['path'])==v['sha256'] for v in inputs.values())
    detail = dict(post_hoc=True,seed=si.SEED+1,records_per_source=3,repeats=60,
        original_manifest_sha256=si.sha256(OUT/'manifest.json'),code_sha256=si.sha256(__file__),
        protocol_sha256=si.sha256(OUT/'DATE_MATCHED_CHECK.md'),input_files=inputs)
    (OUT/'date_matched_manifest.json').write_text(json.dumps(detail,indent=2))
    print(summary.to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
