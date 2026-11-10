"""Post hoc sensitivity checks, explicitly separated from the fixed protocol."""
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
    archive = np.load(OUT / 'training_templates_and_reference.npz', allow_pickle=False)
    audit = pd.read_csv(OUT / 'split_audit.csv', dtype={'fold': str})
    results, warnings = [], []
    for row in audit.loc[audit.scheme.isin(['complete_case','six_strains_animal','six_strains_date'])].itertuples():
        train, test = np.array(json.loads(row.train_records)), np.array(json.loads(row.test_records))
        key = ('date_leaveout_templates_' if row.scheme == 'six_strains_date' else 'animal_leaveout_') + row.fold
        tf = si.make_features(raw[train], archive[key])['timebins']
        vf = si.make_features(raw[test], archive[key])['timebins']
        si.split_audit(meta, train, test, require_dates=row.scheme == 'six_strains_date')
        for method in ('lda', 'logistic'):
            state = si.fit_classifier(tf, meta.iloc[train].sample_id.to_numpy(), method)
            score = si.classifier_scores(state, vf)
            result = si.evaluate_scores(score, state['classes'], meta.iloc[test].sample_id.to_numpy(),
                                        meta.iloc[test], meta.iloc[train], within_date=False)
            result['scheme'], result['model'], result['fold'] = row.scheme, f'timebins_{method}', row.fold
            results.append(result)
            warnings.extend(state.get('warnings', []))
    predictions = pd.concat(results, ignore_index=True)
    predictions.to_parquet(OUT / 'predictions_time_checks.parquet', index=False)
    metrics = si.summarize_predictions(predictions)
    metrics.to_csv(OUT / 'metrics_time_checks.csv', index=False)
    assert not warnings
    assert all(si.sha256(v['path']) == v['sha256'] for v in inputs.values())
    manifest = dict(status='completed', post_hoc=True, original_manifest_sha256=si.sha256(OUT/'manifest.json'),
        input_files=inputs, code_sha256=si.sha256(__file__),
        explanation_sha256=si.sha256(OUT/'TIME_FEATURE_CHECK.md'), n_predictions=len(predictions), warnings=warnings)
    (OUT/'time_checks_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(metrics.to_string(index=False))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
