"""Resume the frozen trial comparison on Linux; imports do not fit models.

Examples, from the extracted bundle root:
  python analysis/explorations/strain_trial_methods_20261107/run_linux.py --check-only
  python analysis/explorations/strain_trial_methods_20261107/run_linux.py --workers 8
"""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'poster/src'))
from poster_analysis import strain_trial_methods as tm
from poster_analysis import strain_identification as si
from poster_analysis import strain_identification_optimization as previous


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preflight():
    """Check input bytes, scientific code, versions, exact groups and checkpoints."""
    contract=json.loads((OUT/'portable_contract.json').read_text())
    assert sys.version_info[:2]==(3,11), 'Use Python 3.11.x, as in the frozen run'
    import xgboost
    installed={name:importlib.metadata.version(name) for name in contract['packages'] if name!='xgboost'}
    installed['xgboost']=xgboost.__version__
    assert installed==contract['packages'], f'Library version mismatch: {installed}'
    for relative,expected in contract['required_files'].items():
        assert sha(ROOT/relative)==expected, f'Changed required file: {relative}'
    raw,meta,inputs=tm.load_trials(ROOT)
    for item in inputs.values():item['relative_path']=str(Path(item['path']).relative_to(ROOT))
    origin=json.loads((OUT/'manifest_mac.json').read_text())
    assert {k:v['sha256'] for k,v in inputs.items()}=={k:v['sha256'] for k,v in origin['input_files'].items()}
    canonical=json.loads(json.dumps(tm.candidate_grid()))
    assert canonical==json.loads((OUT/'candidate_grid.json').read_text())
    plan=json.loads((OUT/'split_plan.json').read_text())
    splits=list(si.animal_splits(meta))
    assert len(splits)==len(plan)==49
    completed=[]
    for fold,(animal,train,test) in enumerate(splits):
        expected=plan[fold]
        assert expected['fold']==fold and expected['held_out_animal']==animal
        assert (len(train),len(test))==(expected['n_train_trials'],expected['n_test_trials'])
        for inner,_,validation in previous.inner_splits(meta,train,seed=tm.SEED+fold):
            assert sorted(meta.iloc[validation].animal_id.unique())==expected['inner'][inner]['validation_animals']
        directory=OUT/'folds'/f'{fold:02d}'
        if (directory/'fold.json').exists():
            expected_files=contract['checkpoint_files'].get(str(fold))
            # Mac checkpoints have frozen hashes. Later Linux checkpoints are
            # written only after all outputs, and are checked for completeness.
            for filename in contract['checkpoint_filenames']:
                assert (directory/filename).is_file(), f'Incomplete checkpoint: {directory/filename}'
                if expected_files: assert sha(directory/filename)==expected_files[filename], f'Changed checkpoint: {directory/filename}'
            evidence=json.loads((directory/'fold.json').read_text())
            assert evidence['fold']==fold and evidence['held_out']==animal
            completed.append(fold)
    return raw,meta,inputs,origin,splits,completed,installed


def aggregate(manifest):
    """Only publish overall metrics after all 49 animal checkpoints exist."""
    directories=[OUT/'folds'/f'{fold:02d}' for fold in range(49)]
    assert all((directory/'fold.json').exists() for directory in directories)
    predictions=pd.concat([pd.read_parquet(p/'predictions.parquet') for p in directories],ignore_index=True)
    assert predictions.model.nunique()==52 and predictions.groupby('model').size().eq(2696).all()
    assert not predictions.duplicated(['model','record_id']).any()
    predictions.to_parquet(OUT/'predictions.parquet',index=False)
    pd.concat([pd.read_csv(p/'split_audit.csv') for p in directories],ignore_index=True).to_csv(OUT/'split_audit.csv',index=False)
    selections=[];inner=[];warnings=[];times=[]
    for fold,directory in enumerate(directories):
        evidence=json.loads((directory/'fold.json').read_text())
        im=json.loads((directory/'inner_metrics.json').read_text())
        inner.extend(dict(fold=fold,**row) for row in im)
        selections.extend(dict(fold=fold,held_out=evidence['held_out'],model=model,**im[index])
                          for model,index in evidence['selections'].items())
        for fit in evidence['fits']:
            times.append(dict(fold=fold,stage=fit['stage'],candidate=fit['candidate'],seconds=fit['elapsed_seconds']))
            warnings.extend(dict(fold=fold,stage=fit['stage'],inner=fit['inner'],candidate=fit['candidate'],warning=w) for w in fit['warnings'])
    pd.DataFrame(selections).to_json(OUT/'selected_candidates.json',orient='records',indent=2)
    pd.DataFrame(inner).to_json(OUT/'inner_metrics.json',orient='records',indent=2)
    pd.DataFrame(times).to_csv(OUT/'fit_times.csv',index=False)
    pd.DataFrame(warnings,columns=['fold','stage','inner','candidate','warning']).to_csv(OUT/'warnings.csv',index=False)
    metrics,source,animal=tm.summarize(predictions)
    metrics.to_csv(OUT/'metrics.csv',index=False)
    source.to_csv(OUT/'source_metrics.csv',index=False)
    animal.to_csv(OUT/'animal_source_metrics.csv',index=False)
    manifest.update(status='completed',completed_outer_folds=list(range(49)),n_outer_folds=49,
                    n_predictions=len(predictions),n_fits=len(times),n_warnings=len(warnings))
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('49/49 complete. Run verify_results.py before interpreting or plotting.',flush=True)


def run(workers=4,check_only=False):
    assert workers>=1
    raw,meta,inputs,origin,splits,completed,installed=preflight()
    print(json.dumps(dict(preflight='PASS',platform=platform.system(),trials=len(meta),animals=49,
                         sources=106,candidates=102,completed_folds=completed,pending_folds=49-len(completed),
                         workers=workers,scientific_protocol='unchanged'),indent=2),flush=True)
    if check_only:return
    if platform.system()!='Linux':
        raise RuntimeError('This entry point runs fits on Linux. Use --check-only for local validation.')
    manifest=json.loads((OUT/'manifest.json').read_text())
    history=manifest.get('execution_history',[])
    history.append(dict(start_utc=datetime.now(timezone.utc).isoformat(),platform=platform.platform(),
                        python=platform.python_version(),workers=workers,runner_sha256=sha(__file__),
                        reused_folds=completed,packages=installed))
    versions=dict(origin['versions'],python=platform.python_version())
    manifest.update(status='running',input_files=inputs,execution_history=history,workers=workers,
                    executable=sys.executable,versions=versions,origin_versions=origin['versions'],
                    completed_outer_folds=completed.copy())
    # Existing scientific-code hashes remain unchanged, including the original
    # Mac runner retained for provenance. Input paths are updated to this root.
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    meta.to_csv(OUT/'trial_metadata.csv',index=False)
    jobs=[(fold,train,test,OUT/'folds'/f'{fold:02d}') for fold,(_,train,test) in enumerate(splits) if fold not in completed]
    tick=time.monotonic()
    with parallel_config(backend='loky',n_jobs=workers,inner_max_num_threads=1):
        results=Parallel(return_as='generator_unordered',pre_dispatch=workers)(
            delayed(tm.run_fold)(raw,meta,fold,train,test,directory) for fold,train,test,directory in jobs)
        for result in results:
            manifest['completed_outer_folds'].append(result['fold'])
            manifest['completed_outer_folds']=sorted(set(manifest['completed_outer_folds']))
            (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
            count=len(list((OUT/'folds').glob('*/fold.json')))
            print(f'{count}/49 completed; animal={result["held_out"]}; elapsed={time.monotonic()-tick:.1f}s',flush=True)
    # Do not aggregate a run whose source bytes changed during computation.
    contract=json.loads((OUT/'portable_contract.json').read_text())
    assert all(sha(ROOT/relative)==expected for relative,expected in contract['required_files'].items())
    manifest['linux_elapsed_seconds']=time.monotonic()-tick
    aggregate(manifest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4,help='Independent whole-animal fits; one computational thread each')
    parser.add_argument('--check-only',action='store_true',help='Validate versions/data/groups/checkpoints without fitting')
    args=parser.parse_args()
    with threadpool_limits(limits=1):run(args.workers,args.check_only)
