"""Package only this analysis, its five processed inputs and finished folds."""
from pathlib import Path
import hashlib
import json
import shutil
import tarfile

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
REL=OUT.relative_to(ROOT)
CHECKPOINT_FILES=['fold.json','predictions.parquet','scores.npz','inner_predictions.npz',
                  'templates.npz','split_audit.csv','inner_metrics.json','progress.json']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_contract():
    manifest=json.loads((OUT/'manifest.json').read_text())
    (OUT/'manifest_mac.json').write_text(json.dumps(manifest,indent=2))
    required=set(manifest['code_and_protocol'])
    required.update(str(Path(info['path']).relative_to(ROOT)) for info in manifest['input_files'].values())
    required.update(['poster/src/poster_analysis/__init__.py','poster/src/poster_analysis/constants.py',
                     'tests/poster/test_strain_trial_methods.py'])
    required.update(str(REL/name) for name in ['run_linux.py','requirements-linux.txt','split_plan.json',
                     'candidate_grid.json','trial_metadata.csv','verify_results.py','make_figures.py','manifest_mac.json'])
    packages=dict(numpy='2.4.6',pandas='2.3.3',scipy='1.17.1',**{'scikit-learn':'1.9.0'},
                  xgboost='3.2.0',pyarrow='21.0.0',joblib='1.6.0',threadpoolctl='3.6.0',matplotlib='3.11.1')
    checkpoints={str(int(p.parent.name)):{name:sha(p.parent/name) for name in CHECKPOINT_FILES}
                 for p in sorted((OUT/'folds').glob('*/fold.json'))}
    contract=dict(schema=1,python='3.11.x',packages=packages,
                  required_files={p:sha(ROOT/p) for p in sorted(required)},
                  checkpoint_filenames=CHECKPOINT_FILES,checkpoint_files=checkpoints,
                  source='Mac completed checkpoints; remaining folds will run on Linux',
                  future_reproducibility='Fixed inputs, groups, code and libraries; not a promise of bitwise equality across CPU/OS.')
    (OUT/'portable_contract.json').write_text(json.dumps(contract,indent=2))
    return contract


def build():
    assert json.loads((OUT/'manifest.json').read_text())['status']=='paused_after_current_batch'
    check=json.loads((OUT/'checkpoint_verification.json').read_text())
    assert check['status']=='PASS' and check['completed_folds']==list(range(12))
    contract=write_contract()
    bundle=OUT/'bacteria_trial_linux'
    assert not bundle.exists(), 'Preserve the existing bundle; use a new output name for a new version'
    files=set(contract['required_files'])
    files.update(str(REL/name) for name in ['portable_contract.json','manifest.json','checkpoint_verification.json',
                 'dependency_availability.json','PROTOCOL.md','scientific_checks.log'])
    for fold in contract['checkpoint_files']:
        files.update(str(REL/'folds'/f'{int(fold):02d}'/name) for name in CHECKPOINT_FILES)
    for relative in sorted(files):
        target=bundle/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/relative,target)
        assert sha(target)==sha(ROOT/relative)
    portable_manifest=json.loads((bundle/REL/'manifest.json').read_text())
    for item in portable_manifest['input_files'].values():item['relative_path']=str(Path(item['path']).relative_to(ROOT))
    (bundle/REL/'manifest.json').write_text(json.dumps(portable_manifest,indent=2))
    inventory={p:dict(sha256=sha(bundle/p),bytes=(bundle/p).stat().st_size) for p in sorted(files)}
    (bundle/'BUNDLE_FILES.json').write_text(json.dumps(inventory,indent=2))
    archive=OUT/'bacteria_trial_linux.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:tar.add(bundle,arcname=bundle.name)
    result=dict(bundle=str(bundle),archive=str(archive),archive_sha256=sha(archive),bytes=archive.stat().st_size,
                files=len(files),completed_folds=list(range(12)),remaining_folds=list(range(12,49)))
    (OUT/'bundle_manifest.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':build()
