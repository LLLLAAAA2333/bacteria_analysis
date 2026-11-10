"""Fit the fixed XGBoost search and compare saved source-held-out models."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost as xgb
from sklearn.metrics import precision_recall_curve, roc_curve
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PREV = OUT.parent/'neural_chemical_followup_20261029'
AMINO = OUT.parent/'amino_neural_drivers_20261029'
FOREST = OUT.parent/'random_forest_amino_20261029'
EVAL = OUT.parent/'adf_prediction_performance_20261029'
SAVED = OUT.parent/'chemical_neural_plssvd_unit_comparison_20261018'
sys.path.insert(0, str(ROOT/'poster/src'))
sys.path.insert(0, str(EVAL))
from poster_analysis.amino_decoding import performance
from poster_analysis.nonlinear_amino import manual_tree_prediction, select_configuration
from poster_analysis.xgboost_amino import (
    xgboost_grid, booster_parameters, fit_nested_xgboost, fit_genus_xgboost,
    predict_genus_xgboost, manual_boosted_prediction)
from evaluate_predictions import binary_metrics, zero_roundoff

SEED = 20261029
OTHER_SEEDS = [20261030, 20261031]
CHEMICALS = {'M':'1-Methylhistidine', 'C':'Citrulline'}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, dict):
        return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value, (list,tuple,np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, (float,np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(filename, data):
    (OUT/filename).write_text(json.dumps(plain(data), indent=2, ensure_ascii=False)+'\n')


def protect_inputs():
    protected = {}
    for folder in [PREV, AMINO, FOREST, EVAL]:
        manifest = folder/'delivery_manifest.json'
        for relative, expected in json.loads(manifest.read_text())['file_hashes'].items():
            path = folder/relative
            assert digest(path) == expected, path
            protected[str(path.relative_to(ROOT))] = expected
        protected[str(manifest.relative_to(ROOT))] = digest(manifest)
    paths = [ROOT/'pixi.toml', ROOT/'pixi.lock',
        ROOT/'analysis/explorations/pls_cross_validation_20261027/source_assignments.csv',
        SAVED/'source_membership.csv', ROOT/'poster/notebooks/03_global_chemical_neural.ipynb',
        ROOT/'poster/docs/captions.md', ROOT/'poster/docs/figure_catalogue.md',
        ROOT/'poster/src/poster_analysis/amino_decoding.py',
        ROOT/'poster/src/poster_analysis/nonlinear_amino.py',
        ROOT/'poster/src/poster_analysis/xgboost_amino.py',
        ROOT/'tests/poster/test_xgboost_amino.py', OUT/'PROTOCOL.md', OUT/'requirements.txt', Path(__file__)]
    for path in paths:
        protected[str(path.relative_to(ROOT))] = digest(path)
    write_json('input_hashes_before.json', protected)
    return protected


def save_state(sid, state):
    model_file = None
    if state['booster'] is not None:
        model_file = f'{sid}.json'
        state['booster'].save_model(OUT/'models'/model_file)
    metadata = {k:state[k] for k in ['config','seed','train_ids','columns']}
    metadata.update(x_mean=state['x_mean'].to_dict(orient='split'),
                    y_mean=state['y_mean'].to_dict(), model_file=model_file)
    write_json('models/'+sid+'.meta.json', metadata)
    return model_file


def load_state(sid):
    m = json.loads((OUT/'models'/f'{sid}.meta.json').read_text())
    x = m.pop('x_mean')
    m['x_mean'] = pd.DataFrame(x['data'], index=x['index'], columns=x['columns'])
    m['y_mean'] = pd.Series(m['y_mean'], dtype=float)
    name = m.pop('model_file')
    m['booster'] = None if name is None else xgb.Booster(params={'nthread':1}, model_file=OUT/'models'/name)
    return m


def summaries(predictions):
    overall, by_source, by_genus = performance(predictions)
    for name, frame in [('performance',overall), ('performance_by_source',by_source), ('performance_by_genus',by_genus)]:
        frame['chemical'] = frame.target.map(CHEMICALS)
        frame['algorithm'] = frame.model.str.split('__').str[0]
        frame['feature_set'] = frame.model.str.split('__').str[1]
        frame.to_csv(OUT/f'{name}.csv', index=False)
    pairs = []
    for scope, frame, column in [('overall',overall,'weighting'),('source',by_source,'source_group'),('genus',by_genus,'genus')]:
        for (target,feature,value), part in frame.groupby(['target','feature_set',column]):
            indexed = part.set_index('algorithm')
            new = indexed.loc['xgboost']
            for comparator in ['ridge','forest']:
                ref = indexed.loc[comparator]
                pairs.append(dict(scope=scope,target=target,feature_set=feature,group=value,
                    reference_algorithm=comparator,n=int(new.n),xgboost_rmse=new.rmse,reference_rmse=ref.rmse,
                    xgboost_gain=new.gain,reference_gain=ref.gain,
                    xgboost_mse_reduction=1-new.mse/ref.mse, xgboost_minus_reference_mse=new.mse-ref.mse))
    pd.DataFrame(pairs).to_csv(OUT/'paired_comparisons.csv',index=False)
    metric_rows, curve_rows, subgroup = [], [], []
    for (target,model), part in predictions.groupby(['target','model']):
        truth = zero_roundoff(part.observed-part.baseline)>0
        score = zero_roundoff(part.predicted-part.baseline)
        meta = dict(target=target,chemical=CHEMICALS[target],model=model)
        metric_rows.append(dict(**meta,**binary_metrics(truth,score),mae=float(np.abs(part.observed-part.predicted).mean())))
        fpr,tpr,roc_t = roc_curve(truth,score,drop_intermediate=False)
        precision,recall,pr_t = precision_recall_curve(truth,score,drop_intermediate=False)
        for kind,xx,yy,threshold in [('ROC',fpr,tpr,roc_t),('PR',recall,precision,np.r_[pr_t,np.nan])]:
            curve_rows.extend(dict(**meta,curve=kind,x=float(a),y=float(b),threshold_ge=float(c)) for a,b,c in zip(xx,yy,threshold))
        for field in ['source_group','genus']:
            for value, sub in part.groupby(field):
                y = zero_roundoff(sub.observed-sub.baseline)>0
                s = zero_roundoff(sub.predicted-sub.baseline)
                subgroup.append(dict(**meta,group_type=field,group=value,**binary_metrics(y,s)))
    pd.DataFrame(metric_rows).to_csv(OUT/'classification_metrics.csv',index=False)
    pd.DataFrame(curve_rows).to_csv(OUT/'curve_coordinates.csv',index=False)
    pd.DataFrame(subgroup).to_csv(OUT/'classification_by_group.csv',index=False)
    data = predictions.copy()
    data['squared_error'] = (data.observed-data.predicted)**2
    data['observed_margin'] = zero_roundoff(data.observed-data.baseline)
    data['score'] = zero_roundoff(data.predicted-data.baseline)
    data['true_positive'] = data.observed_margin>0
    data['predicted_positive'] = data.score>0
    data.to_csv(OUT/'predictions.csv',index=False)
    return overall


def main():
    protected = protect_inputs()
    assert xgb.__version__ == '3.2.0'
    source = pd.read_csv(ROOT/'analysis/explorations/pls_cross_validation_20261027/source_assignments.csv',index_col=0)
    genus = source.genus
    chemistry = pd.read_csv(AMINO/'chemical_values.csv',index_col=0).loc[source.index]
    meta = pd.read_csv(AMINO/'chemical_family_metadata.csv',index_col=0)
    families = {k:'relative::'+meta.index[meta.label.eq(v)].item() for k,v in CHEMICALS.items()}
    y = pd.DataFrame({k:chemistry[f] for k,f in families.items()},index=source.index)
    assert len(y) == 106
    feature = pd.read_csv(PREV/'features_screened_amplitude.csv.gz').set_index(['feature_fit_id','strain'])
    feature_ids = json.loads((PREV/'feature_fit_training_ids.json').read_text())
    fit_by_train = {tuple(sorted(ids)):key for key,ids in feature_ids.items()}
    cache = {ids:feature.loc[key] for ids,key in fit_by_train.items()}
    columns = {'all':feature.columns.tolist(),'adf':['ADF']}
    splits = pd.read_csv(PREV/'splits.csv')
    membership = pd.read_csv(SAVED/'source_membership.csv')
    split_checks = []
    for row in splits.itertuples():
        train,test = json.loads(row.train_ids_json),json.loads(row.test_ids_json)
        assert not set(train)&set(test)
        assert not set(source.loc[train,'source_group'])&set(source.loc[test,'source_group'])
        a,b = (membership.loc[membership.sample_id.isin(ids)] for ids in [train,test])
        assert set(train).issubset(set(a.sample_id)) and set(test).issubset(set(b.sample_id))
        assert not set(a.date)&set(b.date) and not set(a.animal_id)&set(b.animal_id)
        key = fit_by_train[tuple(sorted(train))]
        assert set(feature_ids[key]) == set(train)
        split_checks.append(dict(outer_fold=row.outer_fold,inner_fold=row.inner_fold,feature_fit_id=key,
                                 n_train=len(train),n_test=len(test),shared_sources=0,shared_dates=0,shared_animals=0))
    pd.DataFrame(split_checks).to_csv(OUT/'split_verification.csv',index=False)
    # Preserve the saved binary floats: default CSV parsing can perturb exact
    # score ties when prediction minus baseline is recomputed for ROC/AP.
    saved = pd.read_csv(FOREST/'predictions.csv', float_precision='round_trip')
    keep = ['state_id','model','target','chemical','strain','genus','source_group','observed','predicted','baseline','seed']
    reference = saved[keep].copy()
    reference['prediction_origin'] = 'saved_random_forest_comparison'
    comparison_checks = []
    ridge_index = json.loads((FOREST/'ridge_parameter_index.json').read_text())
    with np.load(FOREST/'ridge_parameters.npz',allow_pickle=False) as parameters:
        for index in ridge_index:
            sid,train,test = index['state_id'],index['train_ids'],index['test_ids']
            x = feature.loc[index['feature_fit_id']]
            z = x.loc[test,index['columns']].to_numpy()-parameters[sid+'__center_x']
            baseline = y.loc[train,index['target_order']].groupby(genus.loc[train]).mean().loc[genus.loc[test]].to_numpy()
            predicted = baseline+z@parameters[sid+'__coefficient']
            for j,target in enumerate(index['target_order']):
                d = reference.loc[reference.state_id.eq(sid)&reference.target.eq(target)].set_index('strain').loc[test]
                np.testing.assert_allclose(predicted[:,j],d.predicted,atol=1e-12,rtol=0)
                comparison_checks.append(dict(algorithm='ridge',state_id=sid,target=target,max_error=float(np.max(np.abs(predicted[:,j]-d.predicted)))))
    forest_states = pd.read_csv(FOREST/'selected_parameters.csv')
    for r in forest_states.itertuples():
        state = joblib.load(FOREST/'models'/f'{r.state_id}.joblib')
        d = reference.loc[reference.state_id.eq(r.state_id)]
        assert not set(state['train_ids'])&set(d.strain)
        expected_center = y.loc[state['train_ids'],r.target].groupby(genus.loc[state['train_ids']]).mean()
        np.testing.assert_allclose(state['y_mean'].loc[expected_center.index],expected_center,atol=1e-12,rtol=0)
        predicted = manual_tree_prediction(state,feature.loc[r.feature_fit_id].loc[d.strain],genus)
        np.testing.assert_allclose(predicted,d.predicted,atol=1e-12,rtol=0)
        comparison_checks.append(dict(algorithm='forest',state_id=r.state_id,target=r.target,max_error=float(np.max(np.abs(predicted-d.predicted)))))
    write_json('comparator_reconstruction.json',comparison_checks)
    previous_audit = json.loads((FOREST/'inner_audit.json').read_text())
    old_audit = {(r['state_id'],r['inner_fold']):r for r in previous_audit}
    config = dict(grid=xgboost_grid(),seed=SEED,sensitivity_seeds=OTHER_SEEDS,feature_sets=columns,
                  targets=families,common_parameters=booster_parameters(xgboost_grid()[1],SEED),
                  protocol_sha256=digest(OUT/'PROTOCOL.md'),early_stopping_used=False)
    write_json('parameters.json',config)
    write_json('environment.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
        xgboost=xgb.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,joblib=joblib.__version__,xgboost_build=xgb.build_info()))
    (OUT/'models').mkdir(exist_ok=True)
    rows, states, tune, inner_frames, audits, sensitivity = [],[],[],[],[],[]
    tree_errors, reload_errors, prefix_errors, loss_errors = [],[],[],[]
    for fold in sorted(source.source_group.unique()):
        train = source.index[source.source_group.ne(fold)].tolist()
        test = source.index[source.source_group.eq(fold)&genus.isin(genus.loc[train])].tolist()
        fit_id = fit_by_train[tuple(sorted(train))]
        x = cache[tuple(sorted(train))]
        inner = [dict(fold=r.inner_fold,train=json.loads(r.train_ids_json),test=json.loads(r.test_ids_json))
                 for r in splits.loc[splits.outer_fold.eq(fold)&splits.inner_fold.ne('outer')].itertuples()]
        for features, selected in columns.items():
            for target in y:
                sid = f'X_{fold}_{features}_{target}'
                fitted = fit_nested_xgboost(y.loc[train,target],genus,x,test,inner,cache,selected,seed=SEED)
                state = fitted['state']
                filename = save_state(sid,state)
                reconstructed = manual_boosted_prediction(state,x.loc[test,selected],genus)
                tree_errors.append(float(np.max(np.abs(reconstructed-fitted['prediction']))))
                np.testing.assert_allclose(reconstructed,fitted['prediction'],atol=1e-6,rtol=0)
                reloaded = predict_genus_xgboost(load_state(sid),x.loc[test,selected],genus)['prediction']
                reload_errors.append(float(np.max(np.abs(reloaded-fitted['prediction']))))
                np.testing.assert_allclose(reloaded,fitted['prediction'],atol=1e-12,rtol=0)
                ref = reference.loc[reference.model.eq('ridge__'+features)&reference.target.eq(target)&reference.source_group.eq(fold)].set_index('strain')
                assert ref.index.tolist() == test
                np.testing.assert_allclose(fitted['baseline'],ref.baseline,atol=1e-12,rtol=0)
                np.testing.assert_allclose(y.loc[test,target],ref.observed,atol=1e-12,rtol=0)
                validation = fitted['inner_predictions'].assign(state_id=sid,outer_fold=fold,target=target,feature_set=features)
                inner_frames.append(validation)
                losses = []
                for k,candidate in enumerate(fitted['configs']):
                    v = validation.loc[validation.config_id.eq(candidate['config_id'])]
                    loss = float(np.sum((v.observed-v.predicted)**2))
                    losses.append(loss);loss_errors.append(abs(loss-fitted['inner_losses'][k]))
                    tune.append(dict(state_id=sid,source_group=fold,target=target,feature_set=features,
                                     **candidate,inner_sse=loss,selected=k==fitted['chosen_index']))
                assert select_configuration(losses) == fitted['chosen_index']
                for audit in fitted['inner_audit']:
                    prior = old_audit[(f'F_{fold}_{features}_{target}',audit['inner_fold'])]
                    assert audit['train_ids'] == prior['train_ids'] and audit['validation_ids'] == prior['validation_ids']
                    ikey = fit_by_train[tuple(sorted(audit['train_ids']))]
                    audits.append(dict(state_id=sid,outer_fold=fold,feature_fit_id=ikey,**audit))
                    if audit['validation_ids']:
                        # Refit at the selected shorter length, independently
                        # checking prefix-based tuning on the actual inner data.
                        ix = cache[tuple(sorted(audit['train_ids']))]
                        shorter = fit_genus_xgboost(ix.loc[audit['train_ids'],selected],y.loc[audit['train_ids'],target],
                                                   genus,fitted['chosen_config'],seed=SEED)
                        short_pred = predict_genus_xgboost(shorter,ix.loc[audit['validation_ids'],selected],genus)['prediction']
                        expected = validation.loc[validation.inner_fold.eq(audit['inner_fold']) &
                                                  validation.config_id.eq(fitted['chosen_config']['config_id'])].set_index('strain').loc[audit['validation_ids']]
                        prefix_errors.append(float(np.max(np.abs(short_pred-expected.predicted))))
                        np.testing.assert_allclose(short_pred,expected.predicted,atol=1e-12,rtol=0)
                states.append(dict(state_id=sid,source_group=fold,feature_set=features,target=target,
                    feature_fit_id=fit_id,selected_config=fitted['chosen_config']['config_id'],
                    **{k:v for k,v in fitted['chosen_config'].items() if k!='config_id'},
                    n_train=len(train),n_test=len(test),n_inner_validation=fitted['n_inner_validation'],model_file=filename))
                for i,strain in enumerate(test):
                    rows.append(dict(state_id=sid,model='xgboost__'+features,target=target,chemical=CHEMICALS[target],
                        strain=strain,genus=genus[strain],source_group=fold,observed=y.loc[strain,target],
                        predicted=fitted['prediction'][i],baseline=fitted['baseline'][i],seed=SEED,prediction_origin='new_nested_xgboost'))
                for seed in OTHER_SEEDS:
                    other = fit_genus_xgboost(x.loc[train,selected],y.loc[train,target],genus,fitted['chosen_config'],seed=seed)
                    pred = predict_genus_xgboost(other,x.loc[test,selected],genus)
                    sensitivity.extend(dict(state_id=sid,model='xgboost__'+features,target=target,seed=seed,
                        strain=s,genus=genus[s],source_group=fold,observed=y.loc[s,target],predicted=pred['prediction'][i],
                        baseline=pred['baseline'][i]) for i,s in enumerate(test))
                print(f'{fold} / {features} / {CHEMICALS[target]}: selected {fitted["chosen_config"]}; checks passed.',flush=True)
                pd.DataFrame(states).to_csv(OUT/'selected_parameters.csv',index=False)
                pd.DataFrame(tune).to_csv(OUT/'xgboost_tuning.csv',index=False)
                pd.concat(inner_frames,ignore_index=True).to_csv(OUT/'inner_predictions.csv.gz',index=False)
                pd.DataFrame(rows).to_csv(OUT/'xgboost_predictions_checkpoint.csv',index=False)

    new = pd.DataFrame(rows)
    predictions = pd.concat([reference,new],ignore_index=True)
    for _,part in predictions.groupby(['model','target']):
        assert len(part)==52 and part.strain.is_unique and set(part.strain)==set(reference.strain)
    assert len(predictions)==624
    summary = summaries(predictions)
    seed_pred = pd.concat([new,pd.DataFrame(sensitivity)],ignore_index=True)
    seed_pred.to_csv(OUT/'seed_sensitivity_predictions.csv',index=False)
    performance(seed_pred,keys=('model','target','seed'))[0].to_csv(OUT/'seed_sensitivity_metrics.csv',index=False)
    write_json('inner_audit.json',audits)
    for path,expected in protected.items():
        assert digest(ROOT/path)==expected,path
    write_json('verification.json',dict(completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        n_xgboost_states=len(states),n_inner_audit_rows=len(audits),n_split_checks=len(split_checks),
        n_comparator_states_reconstructed=len(comparison_checks),n_prefix_checks=len(prefix_errors),
        max_manual_boosted_prediction_error=max(tree_errors),max_json_reload_error=max(reload_errors),
        max_direct_selected_round_prediction_error=max(prefix_errors),max_inner_sse_reconstruction_error=max(loss_errors),
        no_shared_source_date_or_animal=True,identical_inner_and_outer_evaluation_ids=True,
        all_parameters_chosen_from_inner_predictions=True,protected_files_unchanged=True,
        n_protected_files=len(protected),n_synthetic_tests=6,
        baseline_states=sum(r['baseline_only'] for r in states)))
    snapshot = OUT/'code_at_run';snapshot.mkdir(exist_ok=True)
    for path in [Path(__file__),ROOT/'poster/src/poster_analysis/xgboost_amino.py',ROOT/'tests/poster/test_xgboost_amino.py']:
        (snapshot/path.name).write_bytes(path.read_bytes())
    (OUT/'xgboost_predictions_checkpoint.csv').unlink()
    print(summary.loc[summary.weighting.eq('strain_equal'),['target','model','rmse','baseline_rmse','gain']].to_string(index=False),flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
