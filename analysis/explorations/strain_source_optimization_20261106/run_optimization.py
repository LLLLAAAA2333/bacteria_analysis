"""Run the fixed optimization protocol using existing animal-mean caches."""
from pathlib import Path
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
OLD = OUT.parent / 'strain_source_decoding_20261106'
sys.path.insert(0, str(ROOT / 'poster/src'))
from poster_analysis import strain_identification as si
from poster_analysis import strain_identification_optimization as opt


def experiments(meta):
    for fold, (animal, train, test) in enumerate(si.animal_splits(meta)):
        yield 'animal', fold, animal, train, test
    previous = pd.read_csv(OLD / 'split_audit.csv', dtype={'fold': str})
    for scheme in ('six_strains_animal', 'six_strains_date'):
        for fold, row in enumerate(previous.loc[previous.scheme.eq(scheme)].itertuples()):
            yield scheme, fold, row.fold, np.array(json.loads(row.train_records)), np.array(json.loads(row.test_records))


def dropout_predictions(raw, meta, test, bases, states, models, fold):
    complete = test[meta.iloc[test].n_neurons.to_numpy() == 13]
    if not len(complete):
        return []
    rng = np.random.default_rng(opt.SEED + 10000 + fold)
    curves, records = [], []
    for dropped in (0, 2, 4):
        for repeat in range(1 if dropped == 0 else 20):
            for record in complete:
                curve = raw[record].copy()
                mask = rng.choice(13, dropped, replace=False)
                curve[mask] = np.nan
                curves.append(curve)
                records.append(dict(record_id=int(record), sample_id=meta.iloc[record].sample_id,
                    date=meta.iloc[record].date, animal_id=meta.iloc[record].animal_id,
                    dropped=dropped, repeat=repeat, deleted_neurons=','.join(map(str, sorted(mask)))))
    dm = pd.DataFrame(records)
    features = opt.feature_bundle(np.stack(curves), bases)
    results = []
    for name in ('nested_all', 'fixed_bins5'):
        state = states[models[name]]
        score = opt.score_model(state, features[state['spec']['feature']])
        result = si.evaluate_scores(score, state['classes'], dm.sample_id.to_numpy(), dm, meta.iloc[[]], within_date=False)
        result['scheme'], result['model'], result['fold'] = 'controlled_dropout', name, fold
        results.append(result)
    return results


def run():
    start = time.monotonic()
    raw, meta, inputs = si.load_inputs(ROOT)
    grid = opt.candidate_grid()
    hashes = {str(path.relative_to(ROOT)): si.sha256(path) for path in
        (Path(__file__), OUT / 'PROTOCOL.md', ROOT / 'poster/src/poster_analysis/strain_identification.py',
         ROOT / 'poster/src/poster_analysis/strain_identification_optimization.py')}
    manifest = dict(status='running', seed=opt.SEED, input_files=inputs, code_and_protocol=hashes,
        previous_manifest_sha256=si.sha256(OLD / 'manifest.json'), n_records=len(meta),
        n_animals=meta.animal_id.nunique(), n_sources=meta.sample_id.nunique(), candidates=grid,
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      scipy=scipy.__version__, sklearn=sklearn.__version__))
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    pd.DataFrame(grid).to_csv(OUT / 'candidate_grid.csv', index=False)
    predictions, dropouts, audits, choices, inner_metrics, warning_rows = [], [], [], [], [], []
    scores_archive, inner_archive, reference = {}, {}, {}
    cases = list(experiments(meta))
    for number, (scheme, fold, group, train, test) in enumerate(cases):
        prefix = f'{scheme}_{fold}'
        date_held = scheme == 'six_strains_date'
        audits.append(dict(scheme=scheme, fold=fold, level='outer', inner_fold=-1,
                           **si.split_audit(meta, train, test, require_dates=date_held)))
        selected, accuracy, correct, nested_audits, messages = opt.tune_training(
            raw, meta, train, seed=opt.SEED + number)
        inner_archive[prefix + '_correct'] = correct
        inner_archive[prefix + '_records'] = train
        inner_metrics.extend(dict(scheme=scheme, fold=fold, **spec, inner_accuracy=accuracy[i])
                             for i, spec in enumerate(grid))
        audits.extend(dict(scheme=scheme, fold=fold, level='inner', **a) for a in nested_audits)
        warning_rows.extend(dict(scheme=scheme, fold=fold, **w) for w in messages)
        for name, index in selected.items():
            choices.append(dict(scheme=scheme, fold=fold, held_out=str(group), selector=name,
                                **grid[index], inner_accuracy=accuracy[index]))
        models = selected.copy() if scheme == 'animal' else {'nested_all': selected['nested_all']}
        fixed = {f"fixed_{spec['feature']}": i for i, spec in enumerate(grid)
                 if spec['method'] == 'lda' and spec['parameter'] == 'auto'}
        models.update(fixed if scheme == 'animal' else {'fixed_bins5': fixed['fixed_bins5']})
        bases, eigenvalues, states = opt.fit_selected(raw, meta, train, models)
        vf = opt.feature_bundle(raw[test], bases)
        scores_archive[prefix + '_records'] = test
        scores_archive[prefix + '_classes'] = states[next(iter(states))]['classes']
        for name, index in models.items():
            state = states[index]
            score = opt.score_model(state, vf[state['spec']['feature']])
            result = si.evaluate_scores(score, state['classes'], meta.iloc[test].sample_id.to_numpy(),
                                        meta.iloc[test], meta.iloc[train], within_date=not date_held)
            result['scheme'], result['model'], result['fold'] = scheme, name, fold
            result['candidate'] = grid[index]['candidate']
            predictions.append(result)
            scores_archive[prefix + '_' + name] = score
            warning_rows.extend(dict(scheme=scheme, fold=fold, inner_fold=-1,
                candidate=grid[index]['candidate'], warning=w) for w in state['warnings'])
        if scheme == 'animal':
            dropouts.extend(dropout_predictions(raw, meta, test, bases, states, models, fold))
        if scheme == 'animal' and fold == 0:
            state = states[models['nested_all']]
            reference.update(bases=bases, eigenvalues=eigenvalues, train=train, test=test,
                mean=state['mean'], scale=state['scale'], classes=state['classes'],
                selected_index=np.array(models['nested_all']),
                coefficients=state['estimator'].coef_, intercept=state['estimator'].intercept_)
            if state['spec']['method'] == 'observed':
                reference.update(covariance=state['covariance'], centroids=state['centroids'])
        if (number + 1) % 5 == 0 or number == len(cases) - 1:
            print(f'{number + 1}/{len(cases)} outer folds; {scheme}; {time.monotonic() - start:.1f} s', flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    dp = pd.concat(dropouts, ignore_index=True)
    pred.to_parquet(OUT / 'predictions.parquet', index=False)
    dp.to_parquet(OUT / 'dropout_predictions.parquet', index=False)
    pd.DataFrame(audits).to_csv(OUT / 'split_audit.csv', index=False)
    pd.DataFrame(choices).to_csv(OUT / 'selected_candidates.csv', index=False)
    pd.DataFrame(inner_metrics).to_csv(OUT / 'inner_candidate_metrics.csv', index=False)
    np.savez_compressed(OUT / 'outer_scores.npz', **scores_archive)
    np.savez_compressed(OUT / 'inner_correct.npz', **inner_archive)
    np.savez_compressed(OUT / 'first_fold_reference.npz', **reference)
    si.summarize_predictions(pred).to_csv(OUT / 'metrics.csv', index=False)
    si.summarize_predictions(dp, keys=('scheme', 'model', 'dropped')).to_csv(OUT / 'dropout_metrics.csv', index=False)
    condition = pred.groupby(['scheme', 'model', 'sample_id', 'date'])[
        ['correct', 'top5', 'reciprocal_rank']].mean().reset_index()
    condition.to_csv(OUT / 'condition_metrics.csv', index=False)
    condition.groupby(['scheme', 'model', 'sample_id'])[['correct', 'top5', 'reciprocal_rank']].mean().reset_index().to_csv(
        OUT / 'strain_metrics.csv', index=False)
    classes = sorted(meta.sample_id.unique())
    for name in ('nested_all', 'fixed_bins5'):
        si.confusion_matrix(pred.loc[pred.scheme.eq('animal') & pred.model.eq(name)], classes).to_csv(
            OUT / f'confusion_{name}.csv')
    assert all(si.sha256(v['path']) == v['sha256'] for v in inputs.values())
    assert all(si.sha256(ROOT / p) == digest for p, digest in hashes.items())
    manifest.update(status='completed', elapsed_seconds=time.monotonic() - start,
        n_outer_folds=len(cases), n_predictions=len(pred), n_dropout_predictions=len(dp), warnings=warning_rows)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(si.summarize_predictions(pred).to_string(index=False), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
