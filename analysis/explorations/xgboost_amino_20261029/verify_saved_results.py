"""Check saved predictions, native tree arrays and statistics without refitting."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PREV = OUT.parent/'neural_chemical_followup_20261029'
FOREST = OUT.parent/'random_forest_amino_20261029'


def read(name):
    # Preserve equal floating-point scores when loading saved ranking data.
    return pd.read_csv(OUT/name, float_precision='round_trip')


def equal(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12, equal_nan=True)


def native_tree_prediction(metadata, model, features, genera):
    """Directly traverse saved numeric tree arrays; no XGBoost API is used."""
    mean = metadata['x_mean']
    mean = pd.DataFrame(mean['data'], index=mean['index'], columns=mean['columns'])
    baseline = np.array([metadata['y_mean'][g] for g in genera])
    x = features[metadata['columns']].to_numpy()-mean.loc[genera].to_numpy()
    x = x.astype(np.float32)
    learner = model['learner']
    assert json.loads(learner['learner_model_param']['base_score']) == [0.]
    assert learner['feature_names'] == metadata['columns']
    trees = learner['gradient_booster']['model']['trees']
    assert len(trees) == metadata['config']['n_rounds']
    correction = np.zeros(len(x), dtype=np.float32)
    for tree in trees:
        assert not tree['categories'] and not any(tree['split_type'])
        for i, row in enumerate(x):
            node = 0
            while tree['left_children'][node] != -1:
                column = tree['split_indices'][node]
                branch = 'left_children' if row[column] < np.float32(tree['split_conditions'][node]) else 'right_children'
                node = tree[branch][node]
            correction[i] += np.float32(tree['split_conditions'][node])
    return baseline+correction.astype(float)


def main():
    pred = read('predictions.csv')
    metrics = read('performance.csv')
    groups = {name: read('performance_by_'+name+'.csv') for name in ['source','genus']}
    classification = read('classification_metrics.csv').set_index(['target','model'])
    audit = {}
    assert len(pred) == 624
    for key, part in pred.groupby(['target','model']):
        target, model = key
        assert len(part) == part.strain.nunique() == 52
        assert part.source_group.nunique() == 5 and part.genus.nunique() == 9
        equal(part.squared_error, (part.observed-part.predicted)**2)
        equal(part.score, part.predicted-part.baseline)
        equal(part.observed_margin, part.observed-part.baseline)
        assert np.array_equal(part.true_positive,part.observed_margin>0)
        assert np.array_equal(part.predicted_positive,part.score>0)
        work = part.assign(error=(part.observed-part.predicted)**2,
                           base_error=(part.observed-part.baseline)**2)
        for weighting, field in [('strain_equal',None),('source_equal','source_group'),('genus_equal','genus')]:
            means = work[['error','base_error']].mean() if field is None else work.groupby(field)[['error','base_error']].mean().mean()
            m = metrics.loc[metrics.target.eq(target)&metrics.model.eq(model)&metrics.weighting.eq(weighting)].iloc[0]
            equal([m.mse,m.baseline_mse,m.rmse,m.gain],
                  [means.error,means.base_error,np.sqrt(means.error),1-means.error/means.base_error])
        for name, field in [('source','source_group'),('genus','genus')]:
            for value, subset in work.groupby(field):
                m = groups[name].loc[lambda d:d.target.eq(target)&d.model.eq(model)&d[field].eq(value)].iloc[0]
                equal([m.mse,m.rmse,m.n],[subset.error.mean(),np.sqrt(subset.error.mean()),len(subset)])
        y,s = part.true_positive.to_numpy(),part.score.to_numpy()
        positive,negative = s[y],s[~y]
        auc = np.mean((positive[:,None]>negative[None,:])+.5*(positive[:,None]==negative[None,:]))
        ap,last_recall = 0.,0.
        for threshold in np.unique(s)[::-1]:
            selected = s>=threshold
            recall = y[selected].sum()/y.sum()
            precision = y[selected].mean()
            ap += (recall-last_recall)*precision
            last_recall = recall
        m = classification.loc[key]
        equal([m.roc_auc,m.average_precision,m.mae], [auc,ap,np.abs(part.observed-part.predicted).mean()])
        equal([m.tn,m.fp,m.fn,m.tp], [sum(~y&(s<=0)),sum(~y&(s>0)),sum(y&(s<=0)),sum(y&(s>0))])
    audit['matched_model_target_summaries_checked'] = 12
    # Confirm both saved reference models and their ranking metrics are retained.
    old = pd.read_csv(FOREST/'predictions.csv',float_precision='round_trip')
    keys = ['target','model','strain']
    old = old.sort_values(keys).reset_index(drop=True)
    ref = pred.loc[~pred.model.str.startswith('xgboost')].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(old[keys],ref[keys])
    np.testing.assert_array_equal(old[['predicted','observed','baseline','score']],ref[['predicted','observed','baseline','score']])
    audit['reference_predictions_and_scores_exactly_preserved'] = True
    # Saved numeric arrays independently reproduce all new outer predictions.
    features = pd.read_csv(PREV/'features_screened_amplitude.csv.gz').set_index(['feature_fit_id','strain'])
    selected = read('selected_parameters.csv').set_index('state_id')
    max_error = 0.
    for sid, part in pred.loc[pred.model.str.startswith('xgboost')].groupby('state_id'):
        metadata = json.loads((OUT/'models'/f'{sid}.meta.json').read_text())
        model = json.loads((OUT/'models'/metadata['model_file']).read_text())
        assert not set(metadata['train_ids']) & set(part.strain)
        x = features.loc[selected.loc[sid,'feature_fit_id']].loc[part.strain]
        reconstructed = native_tree_prediction(metadata,model,x,part.genus.tolist())
        error = float(np.max(np.abs(reconstructed-part.predicted)))
        max_error = max(max_error,error)
        equal(reconstructed,part.predicted)
    audit['native_json_models_checked_without_xgboost'] = len(selected)
    audit['max_native_array_prediction_error'] = max_error
    # Parameter selection is reconstructible solely from saved inner rows.
    inner,tuning = read('inner_predictions.csv.gz'),read('xgboost_tuning.csv')
    for sid, part in tuning.groupby('state_id',sort=False):
        assert len(part)==37 and part.selected.sum()==1
        rows = inner.loc[inner.state_id.eq(sid)]
        sse = rows.assign(error=(rows.observed-rows.predicted)**2).groupby('config_id').error.sum()
        equal(part.inner_sse,sse.loc[part.config_id])
        best = part.inner_sse.min()
        chosen = part.loc[part.inner_sse<=best+1e-12*max(1,best)].iloc[0]
        assert chosen.selected and chosen.config_id==selected.loc[sid,'selected_config']
        assert rows.groupby('config_id').size().nunique()==1
    audit['inner_configurations_checked'] = len(tuning)
    for _,row in read('paired_comparisons.csv').iterrows():
        frame = metrics if row.scope=='overall' else groups[row.scope]
        field = {'overall':'weighting','source':'source_group','genus':'genus'}[row.scope]
        part = frame.loc[frame.target.eq(row.target)&frame.feature_set.eq(row.feature_set)&frame[field].eq(row.group)].set_index('algorithm')
        equal(row.xgboost_mse_reduction,1-part.loc['xgboost','mse']/part.loc[row.reference_algorithm,'mse'])
    hashes = json.loads((OUT/'input_hashes_before.json').read_text())
    for path,expected in hashes.items():
        assert sha256((ROOT/path).read_bytes()).hexdigest()==expected,path
    audit['protected_files_checked_unchanged'] = len(hashes)
    (OUT/'saved_result_verification.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
