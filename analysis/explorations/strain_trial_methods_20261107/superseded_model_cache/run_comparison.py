"""Execute the fixed trial-classifier comparison; no raw-data writes."""
from pathlib import Path
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn
import xgboost
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'poster/src'))
from poster_analysis import strain_trial_methods as tm
from poster_analysis import strain_identification as si


def run():
    start = time.monotonic()
    raw, meta, inputs = tm.load_trials(ROOT)
    grid = tm.candidate_grid()
    paths = [Path(__file__), OUT / 'PROTOCOL.md', ROOT / 'poster/src/poster_analysis/strain_trial_methods.py',
             ROOT / 'poster/src/poster_analysis/strain_identification.py',
             ROOT / 'poster/src/poster_analysis/strain_identification_optimization.py',
             ROOT / 'poster/src/poster_analysis/preparation.py']
    hashes = {str(p.relative_to(ROOT)): si.sha256(p) for p in paths}
    if (OUT / 'manifest.json').exists():
        before = json.loads((OUT / 'manifest.json').read_text())
        assert before['input_files'] == inputs and before['code_and_protocol'] == hashes, 'Checkpoint contract changed'
    manifest = dict(status='running', seed=tm.SEED, input_files=inputs, code_and_protocol=hashes,
        n_trials=len(meta), n_animals=meta.animal_id.nunique(), n_sources=meta.sample_id.nunique(),
        n_dates=meta.date.nunique(), n_animal_source_pairs=meta.animal_record_id.nunique(),
        n_families=len(tm.FAMILIES), features=tm.FEATURES, n_candidates=len(grid), workers=6,
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      sklearn=sklearn.__version__, xgboost=xgboost.__version__), executable=sys.executable)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    (OUT / 'candidate_grid.json').write_text(json.dumps(grid, indent=2))
    meta.to_csv(OUT / 'trial_metadata.csv', index=False)
    folds = list(si.animal_splits(meta))
    jobs = []
    for fold, (animal, train, test) in enumerate(folds):
        directory = OUT / 'folds' / f'{fold:02d}'
        if not (directory / 'fold.json').exists():
            jobs.append((fold, train, test, directory))
    print(f'{len(grid)} candidates; {len(tm.FAMILIES)} families x {len(tm.FEATURES)} inputs; {len(meta)} trials; {len(jobs)} whole-animal folds pending', flush=True)
    with parallel_config(backend='loky', n_jobs=6, inner_max_num_threads=1):
        results = Parallel(return_as='generator_unordered')(
            delayed(tm.run_fold)(raw, meta, fold, train, test, directory) for fold, train, test, directory in jobs)
        for result in results:
            completed = len(list((OUT / 'folds').glob('*/fold.json')))
            print(f'{completed}/49 completed; animal={result["held_out"]}; fold={result["seconds"]:.1f}s; elapsed={time.monotonic()-start:.1f}s', flush=True)
    directories = [OUT / 'folds' / f'{i:02d}' for i in range(len(folds))]
    predictions = pd.concat([pd.read_parquet(p / 'predictions.parquet') for p in directories], ignore_index=True)
    predictions.to_parquet(OUT / 'predictions.parquet', index=False)
    pd.concat([pd.read_csv(p / 'split_audit.csv') for p in directories], ignore_index=True).to_csv(OUT / 'split_audit.csv', index=False)
    selections, inner, warning_rows, fit_times = [], [], [], []
    for fold, directory in enumerate(directories):
        evidence = json.loads((directory / 'fold.json').read_text())
        im = json.loads((directory / 'inner_metrics.json').read_text())
        inner.extend(dict(fold=fold, **row) for row in im)
        for model, candidate in evidence['selections'].items():
            selections.append(dict(fold=fold, held_out=evidence['held_out'], model=model, **im[candidate]))
        for fit in evidence['fits']:
            fit_times.append(dict(fold=fold, stage=fit['stage'], candidate=fit['candidate'], seconds=fit['elapsed_seconds']))
            warning_rows.extend(dict(fold=fold, stage=fit['stage'], inner=fit['inner'], candidate=fit['candidate'], warning=w) for w in fit['warnings'])
    pd.DataFrame(selections).to_json(OUT / 'selected_candidates.json', orient='records', indent=2)
    pd.DataFrame(inner).to_json(OUT / 'inner_metrics.json', orient='records', indent=2)
    pd.DataFrame(warning_rows, columns=['fold','stage','inner','candidate','warning']).to_csv(OUT / 'warnings.csv', index=False)
    pd.DataFrame(fit_times).to_csv(OUT / 'fit_times.csv', index=False)
    metrics, source, animal = tm.summarize(predictions)
    metrics.to_csv(OUT / 'metrics.csv', index=False)
    source.to_csv(OUT / 'source_metrics.csv', index=False)
    animal.to_csv(OUT / 'animal_source_metrics.csv', index=False)
    assert all(si.sha256(item['path']) == item['sha256'] for item in inputs.values())
    assert all(si.sha256(ROOT / path) == digest for path, digest in hashes.items())
    assert predictions.groupby('model').size().eq(len(meta)).all()
    manifest.update(status='completed', elapsed_seconds=time.monotonic()-start, n_outer_folds=len(folds),
        n_predictions=len(predictions), n_fits=len(fit_times), n_warnings=len(warning_rows))
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(metrics.to_string(index=False), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
