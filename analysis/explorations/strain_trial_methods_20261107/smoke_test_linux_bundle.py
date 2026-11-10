"""Extract the actual archive elsewhere and check it without classifier fitting."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile

OUT = Path(__file__).resolve().parent
REL = Path('analysis/explorations/strain_trial_methods_20261107')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    bundle = json.loads((OUT / 'bundle_manifest.json').read_text())
    archive = OUT / 'bacteria_trial_linux.tar.gz'
    assert sha(archive) == bundle['archive_sha256']
    with tempfile.TemporaryDirectory(prefix='bacteria-linux-handoff-') as temporary:
        destination = Path(temporary)
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                assert member.name.split('/')[0] == 'bacteria_trial_linux'
                assert '..' not in Path(member.name).parts
                assert not member.issym() and not member.islnk()
            tar.extractall(destination, filter='data')
        root = destination / 'bacteria_trial_linux'
        inventory = json.loads((root / 'BUNDLE_FILES.json').read_text())
        actual = {str(path.relative_to(root)) for path in root.rglob('*') if path.is_file()}
        assert actual == set(inventory) | {'BUNDLE_FILES.json'}
        for relative, entry in inventory.items():
            assert sha(root / relative) == entry['sha256']
            assert (root / relative).stat().st_size == entry['bytes']
        task = root / REL
        for script, flag, log_name in [
            ('run_linux.py', '--check-only', 'linux_preflight_final.log'),
            ('verify_results.py', '--completed-checkpoints', 'linux_relocation_verification.log'),
        ]:
            with (OUT / log_name).open('w') as log:
                subprocess.run([sys.executable, str(task / script), flag], cwd=root,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        verification = json.loads((task / 'checkpoint_verification.json').read_text())
        assert verification['status'] == 'PASS'
        assert verification['completed_folds'] == list(range(12))
        result = dict(status='PASS', archive_sha256=sha(archive), inventory_files=len(inventory),
                      extracted_to_unrelated_temporary_directory=True,
                      completed_folds=12, remaining_folds=37, classifier_fits_run=0,
                      tested_platform='Darwin', linux_training_executed=False,
                      checks=['archive file hashes and sizes', 'portable entry check-only',
                              'independent checkpoint verification after relocation'])
    (OUT / 'linux_bundle_smoke_check.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    check()
