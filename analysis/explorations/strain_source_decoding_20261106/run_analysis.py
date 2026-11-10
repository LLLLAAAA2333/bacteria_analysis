"""Execute the prespecified existing-data source-identification analysis.

Run with the repository .pixi Python. No notebook or raw-data processing runs.
The reusable functions live in poster_analysis.strain_identification.
"""
from pathlib import Path
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'poster/src'))
from poster_analysis import strain_identification as si


def run():
    started = time.time()
    raw, meta, inputs = si.load_inputs(ROOT)
    meta.to_csv(OUT / 'animal_observations.csv', index=False)
    observed = np.isfinite(raw).all(axis=2)
    pd.DataFrame(observed.astype(int), columns=si.NEURON_ORDER).assign(
        record_id=meta.record_id).to_csv(OUT / 'neuron_observation_mask.csv', index=False)
    counts = meta.groupby(['sample_id', 'date']).size().rename('n_animals').reset_index()
    counts['max_test_animals_at_fixed_training'] = counts.n_animals - 2
    counts.to_csv(OUT / 'condition_coverage.csv', index=False)
    complete_ids = meta.loc[meta.n_neurons.eq(13)].groupby('sample_id').size()
    complete_ids = complete_ids[complete_ids >= 3].index.to_numpy()
    repeat_ids = meta.groupby('sample_id').date.nunique()
    repeat_ids = repeat_ids[repeat_ids > 1].index.to_numpy()
    classes = np.sort(meta.sample_id.unique())
    assert len(classes) == 106 and len(repeat_ids) == 6 and len(complete_ids) == 51
    arrays, audits, template_audits, warnings = {}, [], [], []
    single, grouped, transfer, complete, date_predictions = [], [], [], [], []
    score_arrays = {}

    def learn(train, test, scheme, fold, require_dates=False):
        audit = si.split_audit(meta, train, test, require_dates=require_dates)
        audits.append(dict(scheme=scheme, fold=str(fold), **audit))
        templates, template_audit = si.fit_templates(raw, meta, train)
        key = f'{scheme}_{fold}'.replace('|', '_')
        arrays[key] = templates
        template_audits.append(dict(scheme=scheme, fold=str(fold), **template_audit))
        return templates, si.make_features(raw[train], templates)

    def classify(train, testmeta, trainfeatures, testfeatures, specs, scheme, fold,
                 target_list, within_date=True, seed=si.SEED, save_scores=False):
        tm = meta.iloc[train]
        y = tm.sample_id.to_numpy()
        for name, (feature, method) in specs.items():
            state = si.fit_classifier(trainfeatures[feature], y, method, seed=seed)
            scores = si.classifier_scores(state, testfeatures[feature])
            result = si.evaluate_scores(scores, state['classes'], testmeta.sample_id.to_numpy(),
                                        testmeta, tm, within_date=within_date)
            result['scheme'], result['model'], result['fold'] = scheme, name, str(fold)
            target_list.append(result)
            for warning in state.get('warnings', []):
                warnings.append(dict(scheme=scheme, fold=str(fold), model=name, warning=warning))
            if save_scores:
                score_arrays[f'{fold}_{name}'] = scores
                if fold == 0 and name == 'amplitude_centroid':
                    arrays['reference_train_amplitudes'] = trainfeatures[feature]
                    arrays['reference_test_amplitudes'] = testfeatures[feature]
                    arrays['reference_train_labels'] = y
                    arrays['reference_mean'] = state['mean']
                    arrays['reference_scale'] = state['scale']
                    arrays['reference_centroids'] = state['centroids']
                    arrays['reference_scores'] = scores
                    arrays['reference_classes'] = state['classes']
                    arrays['reference_train_records'] = train
                    arrays['reference_test_records'] = testmeta.record_id.to_numpy()

    def restrict_features(features, take):
        return {k: v[take] for k, v in features.items()}

    for fold, (animal, train, test) in enumerate(si.animal_splits(meta)):
        templates, tf = learn(train, test, 'animal_leaveout', fold)
        vf = si.make_features(raw[test], templates)
        vm, tm = meta.iloc[test], meta.iloc[train]
        classify(train, vm, tf, vf, si.MAIN_MODELS, 'animal_leaveout', fold, single,
                 seed=si.SEED + fold, save_scores=True)
        ds = si.date_only_scores(tm, vm, classes)
        baseline = si.evaluate_scores(ds, classes, vm.sample_id.to_numpy(), vm, tm)
        baseline['scheme'], baseline['model'], baseline['fold'] = 'animal_leaveout', 'date_only', str(fold)
        single.append(baseline)

        # Date recognition is diagnostic, not evidence separating date artifacts
        # from the different biological source panels recorded on each date.
        for feature in ('amplitude', 'mask', 'common2'):
            state = si.fit_classifier(tf[feature], tm.date.to_numpy(), 'logistic')
            score = si.classifier_scores(state, vf[feature])
            result = pd.concat([vm.reset_index(drop=True),
                si.rank_scores(score, state['classes'], vm.date.to_numpy())], axis=1)
            result['model'], result['fold'] = feature, str(fold)
            date_predictions.append(result)

        # Complete-case selected cohort: actual complete records on both sides.
        tkeep = tm.n_neurons.eq(13).to_numpy() & tm.sample_id.isin(complete_ids).to_numpy()
        vkeep = vm.n_neurons.eq(13).to_numpy() & vm.sample_id.isin(complete_ids).to_numpy()
        if vkeep.any():
            ct, cv = train[tkeep], test[vkeep]
            audit = si.split_audit(meta, ct, cv)
            audits.append(dict(scheme='complete_case', fold=str(fold), **audit))
            classify(ct, meta.iloc[cv], restrict_features(tf, tkeep), restrict_features(vf, vkeep),
                     {k: si.MAIN_MODELS[k] for k in ('amplitude_centroid', 'amplitude_lda', 'amplitude_logistic')},
                     'complete_case', fold, complete, within_date=False)

        tkeep, vkeep = tm.sample_id.isin(repeat_ids).to_numpy(), vm.sample_id.isin(repeat_ids).to_numpy()
        if vkeep.any():
            rt, rv = train[tkeep], test[vkeep]
            audit = si.split_audit(meta, rt, rv)
            audits.append(dict(scheme='six_strains_animal', fold=str(fold), **audit))
            classify(rt, meta.iloc[rv], restrict_features(tf, tkeep), restrict_features(vf, vkeep),
                     si.TRANSFER_MODELS, 'six_strains_animal', fold, transfer, within_date=False)
        print(f'Animal holdout {fold+1}/49: {animal}', flush=True)

    pd.concat(single, ignore_index=True).to_parquet(OUT / 'predictions_single.parquet', index=False)
    pd.concat(complete, ignore_index=True).to_parquet(OUT / 'predictions_complete.parquet', index=False)
    pd.concat(date_predictions, ignore_index=True).to_parquet(OUT / 'predictions_date.parquet', index=False)
    np.savez_compressed(OUT / 'single_scores.npz', **score_arrays)

    repeated = meta.sample_id.isin(repeat_ids)
    dates = sorted(meta.loc[repeated, 'date'].unique())
    for fold, date in enumerate(dates):
        training_all = np.flatnonzero(~meta.date.eq(date))
        test = np.flatnonzero(meta.date.eq(date) & repeated)
        train = np.flatnonzero(~meta.date.eq(date) & repeated)
        # Source coverage for temporal learning also includes the six known
        # test identities, so train/test membership is verifiable independently.
        templates, _ = learn(training_all, test, 'date_leaveout_templates', fold, require_dates=True)
        audit = si.split_audit(meta, train, test, require_dates=True)
        audits.append(dict(scheme='six_strains_date', fold=str(fold), **audit))
        classify(train, meta.iloc[test], si.make_features(raw[train], templates),
                 si.make_features(raw[test], templates), si.TRANSFER_MODELS,
                 'six_strains_date', fold, transfer, within_date=False)
        print(f'Date holdout {fold+1}/{len(dates)}: {date}', flush=True)
    pd.concat(transfer, ignore_index=True).to_parquet(OUT / 'predictions_transfer.parquet', index=False)

    for repeat, train, test in si.budget_splits(meta):
        templates, tf = learn(train, test, 'fixed_training_budget', repeat)
        groupraw, groupmeta = si.aggregate_test_animals(raw, meta, test)
        groupmeta['repeat'] = repeat
        gf = si.make_features(groupraw, templates)
        classify(train, groupmeta, tf, gf, si.CURVE_MODELS, 'fixed_training_budget', repeat,
                 grouped, seed=si.SEED + repeat)
        print(f'Animal-number split {repeat+1}/60: {len(groupmeta)} test combinations', flush=True)
    pd.concat(grouped, ignore_index=True).to_parquet(OUT / 'predictions_groups.parquet', index=False)
    pd.DataFrame(audits).to_csv(OUT / 'split_audit.csv', index=False)
    (OUT / 'template_audit.json').write_text(json.dumps(template_audits, indent=2))
    (OUT / 'model_warnings.json').write_text(json.dumps(warnings, indent=2))
    np.savez_compressed(OUT / 'training_templates_and_reference.npz', **arrays)
    for name in ('single', 'complete', 'transfer'):
        pred = pd.read_parquet(OUT / f'predictions_{name}.parquet')
        si.summarize_predictions(pred).to_csv(OUT / f'metrics_{name}.csv', index=False)
    dp = pd.read_parquet(OUT / 'predictions_date.parquet')
    dp.groupby(['model', 'date']).correct.mean().groupby('model').mean().rename(
        'date_balanced_accuracy').to_csv(OUT / 'metrics_date_prediction.csv')
    gp = pd.read_parquet(OUT / 'predictions_groups.parquet')
    curves = []
    for max_m in (2, 3, 4, 5):
        sub = gp.loc[gp.max_test_animals.ge(max_m) & gp.m.le(max_m)]
        curve = si.summarize_predictions(sub, keys=('scheme', 'model', 'repeat', 'm'))
        curve['cohort_max_m'] = max_m
        curves.append(curve)
    by_repeat = pd.concat(curves, ignore_index=True)
    by_repeat.to_csv(OUT / 'animal_number_by_split.csv', index=False)
    ci = by_repeat.groupby(['model', 'cohort_max_m', 'm']).agg(
        accuracy=('correct', 'mean'), split_q10=('correct', lambda x: x.quantile(.1)),
        split_q90=('correct', lambda x: x.quantile(.9)), top5=('top5', 'mean'),
        within_date_accuracy=('within_date_correct', 'mean'),
        n_strains=('n_strains', 'first'), n_dates=('n_dates', 'first'),
        n_candidates=('n_candidates', 'first')).reset_index()
    ci.to_csv(OUT / 'animal_number_summary.csv', index=False)

    sp = pd.read_parquet(OUT / 'predictions_single.parquet')
    recall = sp.groupby(['model', 'sample_id', 'date'])[['correct', 'top5']].mean().groupby(
        ['model', 'sample_id']).mean().reset_index()
    support = meta.groupby('sample_id').agg(genus=('genus', 'first'),
        n_animals=('animal_id', 'nunique'), n_dates=('date', 'nunique'),
        mean_neurons=('n_neurons', 'mean')).reset_index()
    recall.merge(support).to_csv(OUT / 'recall_by_strain_and_model.csv', index=False)
    confusions, pair_rows, strain_rows = {}, [], []
    for model in si.MAIN_MODELS:
        cm = si.confusion_matrix(sp.loc[sp.model.eq(model)], classes)
        confusions[model] = cm
        cm.to_csv(OUT / f'confusion_{model}.csv')
        for i, source in enumerate(classes):
            wrong = cm.loc[source].drop(source).sort_values(ascending=False)
            strain_rows.append(dict(model=model, sample_id=source, recall=cm.loc[source, source],
                most_confused_with=wrong.index[0], error_to_neighbor=wrong.iloc[0],
                second_neighbor=wrong.index[1], second_error=wrong.iloc[1]))
            for j in range(i+1, len(classes)):
                target = classes[j]
                pair_rows.append(dict(model=model, strain_a=source, strain_b=target,
                    a_to_b=cm.iloc[i,j], b_to_a=cm.iloc[j,i],
                    mean_confusion=(cm.iloc[i,j]+cm.iloc[j,i])/2))
    pd.DataFrame(strain_rows).merge(support).to_csv(OUT / 'strain_confusions.csv', index=False)
    pd.DataFrame(pair_rows).to_csv(OUT / 'confusion_pairs.csv', index=False)

    source_paths = [Path(si.__file__), Path(__file__), OUT / 'PROTOCOL.md',
                    ROOT / 'poster/src/poster_analysis/preparation.py']
    manifest = dict(task='known-source identification in new animals', seed=si.SEED,
        input_files=inputs, input_hashes_unchanged=all(si.sha256(v['path']) == v['sha256'] for v in inputs.values()),
        sources={str(p.relative_to(ROOT)): si.sha256(p) for p in source_paths},
        models=si.MAIN_MODELS, curve_models=si.CURVE_MODELS,
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
        sklearn=sklearn.__version__, n_animals=meta.animal_id.nunique(), n_sources=len(classes),
        n_dates=meta.date.nunique(), n_records=len(meta), complete_case_sources=complete_ids.tolist(),
        repeated_sources=repeat_ids.tolist(), elapsed_seconds=time.time()-started,
        raw_data_processed=False, notebook_executed=False,
        inference='exploratory internal validation; repeated splits are not independent experiments')
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print('Complete. Elapsed seconds:', round(time.time()-started, 1), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
