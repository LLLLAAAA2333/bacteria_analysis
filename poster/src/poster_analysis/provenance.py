"""Versioned local result bundles; missing or changed inputs never fall back."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

REPRESENTATION = 'unbinned_1s_template'
TIME_PARAMETERS = dict(representation=REPRESENTATION, sample_interval_s=1,
                       fit_window_s=[0, 40], display_window_s=[0, 25],
                       fit_times_s=list(range(40)), display_times_s=list(range(25)),
                       snr_threshold=.5, min_animals=2)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def publish_bundle(destination, root, inputs, code, parameters, started_at, seconds):
    """Publish last, after outputs exist; record executed sources and dependencies."""
    destination, root = Path(destination), Path(root)
    manifest = dict(**TIME_PARAMETERS, parameters=parameters,
                    started_at_utc=started_at,
                    finished_at_utc=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds=float(seconds),
                    input_sha256={str(Path(p).relative_to(root)): digest(p) for p in inputs},
                    code_sha256={str(Path(p).relative_to(root)): digest(p) for p in code},
                    output_sha256={str(p.relative_to(destination)): digest(p)
                                   for p in sorted(destination.rglob('*'))
                                   if p.is_file() and p.name != 'manifest.json'})
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def require_bundle(destination, root=None):
    destination = Path(destination)
    marker = destination / 'manifest.json'
    if not marker.is_file():
        raise FileNotFoundError(f'Missing unbinned result bundle: {destination}; run its producer notebook.')
    manifest = json.loads(marker.read_text())
    for key, value in TIME_PARAMETERS.items():
        if manifest.get(key) != value:
            raise ValueError(f'Incompatible representation parameter: {key}')
    for name, expected in manifest['output_sha256'].items():
        path = destination / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Missing or changed unbinned result: {path}')
    if root is not None:
        for name, expected in {**manifest['input_sha256'], **manifest['code_sha256']}.items():
            path = Path(root) / name
            if not path.is_file() or digest(path) != expected:
                raise ValueError(f'Stale unbinned dependency: {path}')
    return manifest
