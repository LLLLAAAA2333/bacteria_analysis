"""Audit the exported per-neuron choices and raw metrics without refitting."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path('/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis')
OUT = ROOT / 'analysis/explorations/chemical_amplitude_model_comparison_20261018'
manifest = json.loads((OUT/'manifest.json').read_text())
folds = pd.read_csv(OUT/'folds.csv')
inner = pd.read_csv(OUT/'inner_audit.csv.gz')
selection = pd.read_csv(OUT/'selection.csv')
tuning = pd.read_csv(OUT/'tuning.csv.gz')
predictions = pd.read_csv(OUT/'predictions.csv.gz')
decisions, max_loss_error = 0, 0.
with np.load(OUT/'inner_parameters.npz', allow_pickle=False) as ip, \
        np.load(OUT/'fold_parameters.npz', allow_pickle=False) as p:
    neurons = p['neuron_names'].tolist()
    for row in folds.itertuples(index=False):
        rows = inner.loc[inner.parameter_row.eq(row.parameter_row)]
        validation_ids = [s for ids in rows.validation_ids_json for s in json.loads(ids)]
        assert sorted(validation_ids) == sorted(json.loads(row.train_ids_json))
        assert len(validation_ids) == len(set(validation_ids)) == row.n_train
        for model, key, penalties, widths in [
                ('ridge_per_neuron', 'inner_linear_sse', p['lambda_grid'], np.zeros(len(p['lambda_grid']))),
                ('rbf_ridge', 'inner_rbf_sse', p['rbf_candidate_lambda'], p['rbf_candidate_multiplier'])]:
            mse = ip[key][rows.inner_parameter_row].sum(axis=0)/row.n_train
            for j, neuron in enumerate(neurons):
                loss = mse[:, j]
                eligible = np.flatnonzero(loss <= loss.min()+1e-12*max(1., abs(loss.min())))
                choice = sorted(eligible, key=lambda k: (-penalties[k], widths[k]))[0]
                part = selection.loc[selection.parameter_row.eq(row.parameter_row)
                                     & selection.model.eq(model) & selection.neuron.eq(neuron)]
                assert len(part) == 1 and part.candidate_index.iloc[0] == choice
                assert part.lambda_.iloc[0] == penalties[choice]
                assert part.gamma_multiplier.iloc[0] == widths[choice]
                losses = tuning.loc[tuning.parameter_row.eq(row.parameter_row)
                                    & tuning.model.eq(model) & tuning.neuron.eq(neuron)].sort_values('candidate_index')
                difference = float(np.abs(losses.inner_mse.to_numpy()-loss).max())
                max_loss_error = max(max_loss_error, difference)
                assert difference < 1e-10 and losses.selected.sum() == 1
                assert losses.loc[losses.selected, 'candidate_index'].iloc[0] == choice
                decisions += 1
overall = pd.read_csv(OUT/'overall.csv')
max_metric_error = 0.
for row in overall.itertuples(index=False):
    part = predictions.loc[predictions.scheme.eq(row.scheme)]
    groups = part[['strain', 'genus']].drop_duplicates().genus.value_counts()
    w = (np.full(len(part), 1./part.strain.nunique()) if row.weighting == 'strain_equal'
         else (1./(len(groups)*part.genus.map(groups))).to_numpy())
    error = w @ (part.observed-part[row.model]).to_numpy()**2
    baseline = w @ (part.observed-part.training_mean).to_numpy()**2
    shared = w @ (part.observed-part.ridge_shared).to_numpy()**2
    difference = max(abs(error-row.weighted_sse), abs(1.-error/baseline-row.gain_over_mean),
                     abs(1.-error/shared-row.gain_over_shared))
    max_metric_error = max(max_metric_error, difference)
    assert difference < 1e-12
for table in ['neuron_performance', 'genus_performance', 'strain_performance']:
    data = pd.read_csv(OUT/(table+'.csv'))
    for (scheme, model), group in data.groupby(['scheme', 'model']):
        part = predictions.loc[predictions.scheme.eq(scheme)]
        benefit = ((part.observed-part.training_mean)**2-(part.observed-part[model])**2).sum()
        assert abs(group.benefit.sum()-benefit) < 1e-10
for name, expected in {**manifest['input_sha256'], **manifest['code_sha256'],
                       **manifest['protected_sha256']}.items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
for name, expected in manifest['output_sha256'].items():
    assert hashlib.sha256((OUT/name).read_bytes()).hexdigest() == expected, name
checks = pd.read_csv(OUT/'figure_checks.csv')
assert len(checks) == 78 and checks.n_points.eq(106).all() and checks.all_points_visible.all()
evidence = dict(per_neuron_tuning_decisions_checked=decisions,
    maximum_inner_mse_difference=max_loss_error, overall_metric_rows_checked=len(overall),
    maximum_overall_metric_difference=max_metric_error, all_error_contributions_checked=True,
    input_code_output_and_protected_hashes_match=True, complete_scatter_panels_checked=len(checks))
(OUT/'independent_audit.json').write_text(json.dumps(evidence, indent=2)+'\n')
print(json.dumps(evidence, indent=2))
