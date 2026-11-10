"""Audit saved results with direct penalized normal equations and CSV inputs.

Does not import the new fitting module. Reconstructs every outer model and
every inner tuning loss, including the unpenalized genus intercepts.
"""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]


def direct_prediction(x, y, test, lam, groups=None, test_groups=None):
    x, y, test = [np.asarray(a, float) for a in (x, y, test)]
    scale = np.std(x, axis=0)
    scale[scale <= 1e-8] = 1.
    if groups is None:
        intercept_train = np.ones((len(x), 1))
        intercept_test = np.ones((len(test), 1))
        baseline = np.broadcast_to(y.mean(0), (len(test), y.shape[1]))
    else:
        labels = sorted(set(groups))
        intercept_train = np.array([[g == label for label in labels] for g in groups], float)
        intercept_test = np.array([[g == label for label in labels] for g in test_groups], float)
        centers = np.stack([y[np.asarray(groups) == g].mean(0) for g in labels])
        baseline = intercept_test@centers
    if np.isinf(lam):
        return baseline
    design = np.c_[intercept_train, x/scale]
    test_design = np.c_[intercept_test, test/scale]
    penalty = np.diag([0.]*intercept_train.shape[1]+[len(x)*lam]*x.shape[1])
    solution = np.linalg.solve(design.T@design+penalty, design.T@y)
    return test_design@solution


def main():
    targets = pd.read_csv(OUT/'chemical_target_values.csv', index_col=0)
    predictions = pd.read_csv(OUT/'predictions.csv')
    descriptors = pd.read_csv(OUT/'parameters.csv').set_index('parameter_id')
    indices = json.loads((OUT/'parameter_index.json').read_text())
    fits = json.loads((OUT/'feature_fit_training_ids.json').read_text())
    key_to_fit = {tuple(sorted(v)): key for key, v in fits.items()}
    source = pd.read_csv(ROOT/'analysis/explorations/pls_cross_validation_20261027/source_assignments.csv', index_col=0)
    features = {name: pd.read_csv(OUT/f'features_{name}.csv.gz').set_index(['feature_fit_id', 'strain'])
                for name in descriptors.representation.unique()}
    all_errors, direct_errors = [], []
    with np.load(OUT/'model_parameters.npz', allow_pickle=False) as saved:
        for entry in indices:
            key = entry['parameter_id']
            descriptor = descriptors.loc[key]
            x = features[descriptor.representation].loc[entry['feature_fit_id']]
            train, test = entry['train_ids'], entry['test_ids']
            actual = predictions[predictions.parameter_id.eq(key)].pivot(
                index='strain', columns='target', values='predicted').loc[test, targets.columns].to_numpy()
            rebuilt = x.loc[test].to_numpy()@saved[key+'__coefficient']+saved[key+'__intercept']
            all_errors.append(float(np.max(np.abs(rebuilt-actual))))
            penalties = saved[key+'__chosen_lambda']
            for penalty in np.unique(penalties):
                chosen = np.flatnonzero(penalties == penalty)
                kwargs = {} if descriptor.task == 'all_strains' else dict(
                    groups=source.loc[train, 'genus'].to_numpy(), test_groups=source.loc[test, 'genus'].to_numpy())
                independent = direct_prediction(x.loc[train], targets.loc[train].iloc[:, chosen], x.loc[test], penalty, **kwargs)
                direct_errors.append(float(np.max(np.abs(independent-actual[:, chosen]))))
    splits = pd.read_csv(OUT/'splits.csv')
    tuning = pd.read_csv(OUT/'tuning.csv')
    inner_errors, selection_checks = [], 0
    for (outer, task, model), saved in tuning.groupby(['outer_fold', 'task', 'representation']):
        penalties = sorted(saved.lambda_.unique())
        loss = np.zeros((len(penalties), targets.shape[1]))
        n_valid = 0
        for split in splits.loc[splits.outer_fold.eq(outer)&splits.inner_fold.ne('outer')].itertuples():
            train, test = json.loads(split.train_ids_json), json.loads(split.test_ids_json)
            if task == 'seen_genus':
                test = [s for s in test if source.loc[s, 'genus'] in set(source.loc[train, 'genus'])]
            if not test:
                continue
            n_valid += len(test)
            fit = key_to_fit[tuple(sorted(train))]
            x = features[model].loc[fit]
            kwargs = {} if task == 'all_strains' else dict(groups=source.loc[train, 'genus'].to_numpy(),
                                                         test_groups=source.loc[test, 'genus'].to_numpy())
            for k, penalty in enumerate(penalties):
                predicted = direct_prediction(x.loc[train], targets.loc[train], x.loc[test], penalty, **kwargs)
                loss[k] += ((predicted-targets.loc[test].to_numpy())**2).sum(0)
        for j, target in enumerate(targets.columns):
            expected = saved.loc[saved.target.eq(target)].set_index('lambda_').loc[penalties]
            error = np.max(np.abs(loss[:, j]-expected.inner_sse))
            inner_errors.append(float(error))
            np.testing.assert_allclose(loss[:, j], expected.inner_sse, atol=1e-7, rtol=1e-9)
            assert expected.n_inner_validation.eq(n_valid).all()
            eligible = np.flatnonzero(loss[:, j] <= loss[:, j].min()+1e-12*max(1., abs(loss[:, j].min())))
            assert penalties[eligible[-1]] == expected.index[expected.selected][0]
            selection_checks += 1
    # Reconstruct chemical indices directly from metadata membership.
    log = pd.read_csv(ROOT/'analysis/explorations/chemical_neural_plssvd_unit_comparison_20261018/input_log2_chemistry.csv', index_col=0)
    metadata = pd.read_csv(ROOT/'analysis/explorations/chemical_neural_plssvd_unit_comparison_20261018/feature_metadata.csv', index_col=0)
    overall = log.T.groupby(metadata.family).mean().mean(axis=0)
    np.testing.assert_allclose(targets.overall, overall.loc[targets.index], atol=1e-12)
    definitions = pd.read_csv(OUT/'chemical_target_definitions.csv')
    for target in definitions.loc[definitions.kind.eq('level')&definitions.target.ne('overall')].itertuples():
        selected = metadata.index[metadata.SubClass.str.strip().eq(target.chemical_class)]
        value = log[selected].T.groupby(metadata.loc[selected, 'family']).mean().mean(axis=0).loc[targets.index]
        np.testing.assert_allclose(targets[target.target], value, atol=1e-12)
        np.testing.assert_allclose(targets[target.target.replace('_level', '_relative')], value-overall.loc[targets.index], atol=1e-12)
    before = json.loads((OUT/'input_hashes_before.json').read_text())
    assert all(sha256((ROOT/path).read_bytes()).hexdigest() == expected for path, expected in before.items())
    assert max(all_errors) < 1e-10 and max(direct_errors) < 1e-8
    test = subprocess.run([sys.executable, '-m', 'unittest',
        'tests.poster.test_neural_chemical_followup', '-v'], cwd=ROOT,
        capture_output=True, text=True)
    test_output = test.stdout+test.stderr
    (OUT/'tests.log').write_text(test_output)
    test.check_returncode()
    test_count = int(re.search(r'Ran (\d+) tests', test_output).group(1))
    result = dict(max_saved_parameter_reconstruction_error=max(all_errors),
        max_independent_outer_normal_equation_error=max(direct_errors),
        max_independent_inner_sse_error=max(inner_errors),
        n_independently_verified_penalty_selections=selection_checks,
        chemical_indices_independently_reconstructed=True, protected_inputs_unchanged=True,
        focused_synthetic_tests_passed=test_count,
        focused_test_command='.pixi/envs/default/bin/python -m unittest tests.poster.test_neural_chemical_followup -v')
    (OUT/'independent_verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
