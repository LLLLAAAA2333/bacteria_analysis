"""Execute the amino readout follow-up with the verified source-feature cache."""
from datetime import datetime
from hashlib import sha256
import itertools
import json
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
PREV = ROOT/'analysis/explorations/neural_chemical_followup_20261029'
SAVED = ROOT/'analysis/explorations/chemical_neural_plssvd_unit_comparison_20261018'
CV = ROOT/'analysis/explorations/pls_cross_validation_20261027'
sys.path.insert(0, str(ROOT/'poster/src'))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from poster_analysis.amino_decoding import (
    amino_targets, fit_known_genus, error_allocation, chemical_alignment, performance)
from poster_analysis.neural_chemical_followup import LAMBDAS


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(name, value):
    (OUT/name).write_text(json.dumps(plain(value), ensure_ascii=False, indent=2)+'\n')


def main():
    previous_hashes = json.loads((PREV/'delivery_manifest.json').read_text())['file_hashes']
    previous_files = ['features_screened_amplitude.csv.gz', 'feature_fit_training_ids.json',
        'predictions.csv', 'splits.csv', 'training_templates.csv', 'chemical_target_values.csv',
        'chemical_target_weights.csv', 'model_parameters.npz', 'parameter_index.json']
    for name in previous_files:
        assert digest(PREV/name) == previous_hashes[name], f'Changed previous file: {name}'
    protected = [PREV/name for name in previous_files]+[OUT/'PROTOCOL.md',
        *[SAVED/name for name in ['input_log2_chemistry.csv', 'feature_metadata.csv', 'cohort.csv', 'source_membership.csv']],
        CV/'source_assignments.csv', ROOT/'poster/notebooks/03_global_chemical_neural.ipynb',
        ROOT/'poster/docs/captions.md', ROOT/'poster/docs/figure_catalogue.md']
    before = {str(path.relative_to(ROOT)): digest(path) for path in protected}
    write_json('input_hashes_before.json', before)
    log = pd.read_csv(SAVED/'input_log2_chemistry.csv', index_col=0)
    metadata = pd.read_csv(SAVED/'feature_metadata.csv', index_col=0).loc[log.columns]
    cohort = pd.read_csv(SAVED/'cohort.csv', index_col=0).loc[log.index]
    source = pd.read_csv(CV/'source_assignments.csv', index_col=0).loc[log.index]
    genus = cohort.genus
    chemistry = amino_targets(log, metadata)
    targets = chemistry['values']
    np.testing.assert_allclose(targets.amino_relative,
        pd.read_csv(PREV/'chemical_target_values.csv', index_col=0).loc[targets.index, 'amino_relative'], atol=1e-12)
    assert targets.shape == (106,108)
    for name, frame in chemistry.items():
        frame.to_csv(OUT/f'chemical_{name}.csv', index=name not in ['definitions','members'])
    feature_data = pd.read_csv(PREV/'features_screened_amplitude.csv.gz').set_index(['feature_fit_id','strain'])
    fits = json.loads((PREV/'feature_fit_training_ids.json').read_text())
    fit_by_train = {tuple(sorted(v)): k for k,v in fits.items()}
    features = {key: feature_data.loc[value] for key,value in fit_by_train.items()}
    columns = feature_data.columns.tolist()
    previous_splits = pd.read_csv(PREV/'splits.csv')
    previous_predictions = pd.read_csv(PREV/'predictions.csv')
    reference = previous_predictions.loc[previous_predictions.task.eq('seen_genus') &
        previous_predictions.representation.eq('screened_amplitude') &
        previous_predictions.target.eq('amino_relative')].set_index('strain')
    reference.to_csv(OUT/'reference_predictions.csv')
    templates = pd.read_csv(PREV/'training_templates.csv')
    with np.load(ROOT/'poster/data/prepared/responses_unbinned/tables/representation_arrays.npz', allow_pickle=False) as a:
        ref_templates = pd.DataFrame(a['templates'],index=a['cells'],columns=[str(t) for t in range(40)])
    rows, tuning, state_records, audits, neural_rows, coefficient_rows, chemical_rows = [], [], [], [], [], [], []
    states = {}
    main_target = ['amino_relative']

    def add_fit(fitted, fold, model, feature_fit_id):
        state_id = f'M{len(states)+1:03d}'
        states[state_id] = fitted
        state_records.append(dict(state_id=state_id, outer_fold=fold, model=model,
            feature_fit_id=feature_fit_id, n_features=len(fitted['columns']),
            n_targets=len(fitted['target_names']), n_train=len(fitted['train_ids']),
            n_slope_train=len(fitted['slope_train_ids']), n_test=len(fitted['test_ids']),
            excluded_slope_genus=fitted['excluded_slope_genus']))
        for item in fitted['inner_audit']:
            audits.append(dict(state_id=state_id, outer_fold=fold, model=model,
                excluded_slope_genus=fitted['excluded_slope_genus'], inner_fold=item['inner_fold'],
                template_train_ids_json=json.dumps(item['template_train_ids']),
                slope_train_ids_json=json.dumps(item['slope_train_ids']),
                validation_ids_json=json.dumps(item['validation_ids'])))
        n_peers = genus.loc[fitted['train_ids']].value_counts()
        for j,target in enumerate(fitted['target_names']):
            for k, penalty in enumerate(LAMBDAS):
                tuning.append(dict(state_id=state_id, outer_fold=fold, model=model, target=target,
                    lambda_=penalty, inner_sse=fitted['inner_losses'][k,j],
                    selected=k==fitted['inner_selected'][j], n_inner_validation=fitted['n_inner_validation']))
            for i,strain in enumerate(fitted['test_ids']):
                rows.append(dict(state_id=state_id, model=model, strain=strain, genus=genus[strain],
                    source_group=fold, target=target, observed=targets.loc[strain,target],
                    predicted=fitted['prediction'][i,j], baseline=fitted['baseline'][i,j],
                    n_training_peers=int(n_peers[genus[strain]]), lambda_=fitted['chosen_lambda'][j]))
        return state_id

    for fold in sorted(source.source_group.unique()):
        train = source.index[source.source_group.ne(fold)].tolist()
        test = source.index[source.source_group.eq(fold)&genus.isin(genus.loc[train])].tolist()
        outer_key = tuple(sorted(train))
        x = features[outer_key]
        feature_fit_id = fit_by_train[outer_key]
        inner = [dict(fold=r.inner_fold, train=json.loads(r.train_ids_json), test=json.loads(r.test_ids_json))
                 for r in previous_splits.loc[previous_splits.outer_fold.eq(fold)&previous_splits.inner_fold.ne('outer')].itertuples()]
        full = fit_known_genus(targets.loc[train],genus,x,test,inner,features,columns)
        add_fit(full,fold,'full',feature_fit_id)
        np.testing.assert_allclose(full['prediction'][:,0],reference.loc[test,'predicted'],atol=1e-12)
        np.testing.assert_allclose(full['baseline'][:,0],reference.loc[test,'baseline'],atol=1e-12)
        np.testing.assert_array_equal(full['chosen_lambda'][0],reference.loc[test,'lambda_'].iloc[0])
        deviation = targets.loc[test,'amino_relative'].to_numpy()-full['baseline'][:,0]
        increment = full['increment'][:,0]
        c = (x.loc[test,columns].to_numpy()-full['center_x'])*full['coefficient'][:,0]
        allocation = error_allocation(c,deviation)
        np.testing.assert_allclose(c.sum(1),increment,atol=1e-12)
        fold_t = templates.loc[templates.feature_fit_id.eq(feature_fit_id)].set_index('neuron').loc[columns,[str(t) for t in range(40)]]
        sign = np.sign((fold_t.to_numpy()*ref_templates.loc[columns].to_numpy()).sum(1))
        for j,cell in enumerate(columns):
            standardized = full['coefficient'][j,0]*full['within_x_sd'][j]/full['within_y_sd'][0]*sign[j]
            coefficient_rows.append(dict(source_group=fold,neuron=cell,
                raw_coefficient=full['coefficient'][j,0],standardized_coefficient=standardized,
                template_sign_to_reference=sign[j],within_amplitude_sd=full['within_x_sd'][j],
                within_target_sd=full['within_y_sd'][0],lambda_=full['chosen_lambda'][0]))
            for i,strain in enumerate(test):
                neural_rows.append(dict(strain=strain,genus=genus[strain],source_group=fold,neuron=cell,
                    contribution=c[i,j],squared_error_allocation=allocation[i,j],
                    observed_delta=deviation[i],predicted_delta=increment[i]))
        family = chemistry['family_log']
        family_centers = family.loc[train].groupby(genus.loc[train]).mean()
        residuals = family.loc[test].to_numpy()-family_centers.loc[genus.loc[test]].to_numpy()
        chemical = chemical_alignment(residuals,chemistry['family_metadata'].target_weight.to_numpy(),increment,deviation)
        for j,family_id in enumerate(family.columns):
            for i,strain in enumerate(test):
                chemical_rows.append(dict(strain=strain,genus=genus[strain],source_group=fold,
                    family=family_id,relative_to_training_genus=residuals[i,j],
                    neural_increment=increment[i],alignment_contribution=chemical[i,j]))
        for cell in columns:
            for prefix,selected in [('drop',[c for c in columns if c!=cell]),('only',[cell])]:
                fitted = fit_known_genus(targets.loc[train,main_target],genus,x,test,inner,features,selected)
                add_fit(fitted,fold,prefix+'::'+cell,feature_fit_id)
        for label in sorted(set(genus.loc[test])):
            selected = [s for s in test if genus[s]==label]
            transferred = fit_known_genus(targets.loc[train,main_target],genus,x,selected,
                inner,features,columns,exclude_slope_genus=label)
            add_fit(transferred,fold,'transfer',feature_fit_id)
        print(f'{fold}: {len(test)} held out; 27 neural comparisons, 108 chemistry targets, '
              f'{genus.loc[test].nunique()} genus transfers complete.',flush=True)

    predictions = pd.DataFrame(rows)
    predictions.to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(tuning).to_csv(OUT/'tuning.csv',index=False)
    pd.DataFrame(state_records).to_csv(OUT/'state_index.csv',index=False)
    pd.DataFrame(audits).to_csv(OUT/'inner_audit.csv',index=False)
    param, indices = {}, []
    array_keys = ['coefficient','intercept','center_x','feature_scale','within_x_sd','within_y_sd','chosen_lambda']
    list_keys = ['train_ids','slope_train_ids','test_ids','columns','target_names','excluded_slope_genus']
    for key,state in states.items():
        for name in array_keys:
            param[key+'__'+name] = state[name]
        indices.append(dict(state_id=key,**{name:state[name] for name in list_keys}))
    np.savez_compressed(OUT/'model_parameters.npz',**param)
    write_json('parameter_index.json',indices)
    neural = pd.DataFrame(neural_rows)
    coefficients = pd.DataFrame(coefficient_rows)
    contributions = pd.DataFrame(chemical_rows)
    neural.to_csv(OUT/'neural_contributions.csv',index=False)
    coefficients.to_csv(OUT/'neural_coefficients.csv',index=False)
    contributions.to_csv(OUT/'chemical_alignment_contributions.csv',index=False)
    overall, by_source, by_genus = performance(predictions)
    overall.to_csv(OUT/'performance.csv',index=False)
    by_source.to_csv(OUT/'performance_by_source.csv',index=False)
    by_genus.to_csv(OUT/'performance_by_genus.csv',index=False)
    matched = predictions.loc[predictions.model.eq('full')&predictions.target.eq('amino_relative')]
    baseline_sse = float(np.sum((matched.observed-matched.baseline)**2))
    gains = overall.loc[overall.target.eq('amino_relative')&overall.weighting.eq('strain_equal')].set_index('model')
    neuron_summary = []
    for cell in columns:
        cf = coefficients.loc[coefficients.neuron.eq(cell),'standardized_coefficient']
        allocated = neural.loc[neural.neuron.eq(cell),'squared_error_allocation'].sum()/baseline_sse
        neuron_summary.append(dict(neuron=cell, full_gain=gains.loc['full','gain'],
            drop_gain=gains.loc['drop::'+cell,'gain'], only_gain=gains.loc['only::'+cell,'gain'],
            removal_damage=gains.loc['full','gain']-gains.loc['drop::'+cell,'gain'],
            exact_error_allocation=allocated, coefficient_median=cf.median(),
            coefficient_min=cf.min(),coefficient_max=cf.max(),n_positive_coefficients=int(cf.gt(0).sum())))
    neuron_summary = pd.DataFrame(neuron_summary).sort_values('removal_damage',ascending=False)
    neuron_summary.to_csv(OUT/'neuron_summary.csv',index=False)
    np.testing.assert_allclose(neuron_summary.exact_error_allocation.sum(),gains.loc['full','gain'],atol=1e-12)
    chemistry_summary = chemistry['family_metadata'].copy()
    chemistry_summary['alignment'] = contributions.groupby('family').alignment_contribution.mean()
    total_alignment = chemistry_summary.alignment.sum()
    chemistry_summary['alignment_share'] = chemistry_summary.alignment/total_alignment
    for kind in ['level','relative']:
        for weighting in ['strain_equal','source_equal','genus_equal']:
            subset = overall.loc[overall.model.eq('full')&overall.weighting.eq(weighting)].set_index('target')
            chemistry_summary[kind+'_'+weighting+'_gain'] = [subset.loc[kind+'::'+f,'gain']
                if kind+'::'+f in subset.index else np.nan for f in chemistry_summary.index]
        chemistry_summary[kind+'_positive_sources'] = [int(by_source.loc[by_source.model.eq('full')
            &by_source.target.eq(kind+'::'+f),'gain'].gt(0).sum()) if chemistry_summary.loc[f,'is_amino'] else np.nan
            for f in chemistry_summary.index]
    chemistry_summary.sort_values('alignment',ascending=False).to_csv(OUT/'chemical_summary.csv')
    component_summary = chemistry_summary.groupby('is_amino')[['alignment','alignment_share']].sum()
    component_summary.index = ['Other measured families','Amino-class families']
    component_summary.to_csv(OUT/'amino_background_alignment.csv')
    genetic = by_genus.loc[by_genus.target.eq('amino_relative')&by_genus.model.isin(['full','transfer'])]
    genetic.to_csv(OUT/'genus_consistency.csv',index=False)
    coverage = cohort.groupby('genus').size().rename('total_strains').to_frame()
    coverage['source_groups'] = source.groupby('genus').source_group.nunique()
    coverage['eligible_strains'] = matched.groupby('genus').strain.nunique().reindex(coverage.index,fill_value=0)
    coverage['eligible_sources'] = matched.groupby('genus').source_group.nunique().reindex(coverage.index,fill_value=0)
    coverage.to_csv(OUT/'genus_coverage.csv')
    held = by_source.loc[by_source.target.eq('amino_relative')&by_source.model.isin(['full','transfer'])]
    top = chemistry_summary.loc[chemistry_summary.is_amino].sort_values('alignment',ascending=False).head(8)
    write_json('numerical_results.json',dict(neurons=neuron_summary.to_dict('records'),
        top_amino_components=top.reset_index().to_dict('records'),
        amino_background_alignment=component_summary.reset_index().to_dict('records'),
        full_transfer_summary=overall.loc[overall.target.eq('amino_relative')&overall.model.isin(['full','transfer'])].to_dict('records'),
        genus_consistency=genetic.to_dict('records'),source_consistency=held.to_dict('records')))
    unchanged = {str(path.relative_to(ROOT)):digest(path)==before[str(path.relative_to(ROOT))] for path in protected}
    assert all(unchanged.values())
    code = [Path(__file__).resolve(),ROOT/'poster/src/poster_analysis/amino_decoding.py',
            ROOT/'poster/src/poster_analysis/neural_chemical_followup.py',ROOT/'tests/poster/test_amino_decoding.py']
    for path in code:
        dest = OUT/'code_at_run'/path.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,dest)
    write_json('manifest.json',dict(completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        input_hashes=before,code_hashes={str(path.relative_to(ROOT)):digest(path) for path in code},
        protected_files_unchanged=unchanged,n_strains_total=len(log),n_strains_evaluated=matched.strain.nunique(),
        n_eligible_genera=matched.genus.nunique(),n_states=len(states),n_targets=len(targets.columns),
        n_neurons=len(columns),n_amino_families=int(chemistry['family_metadata'].is_amino.sum()),
        original_full_model_and_penalties_reproduced=True))
    print('NEURONS',neuron_summary.round(4).to_string(index=False),flush=True)
    print('CHEMICAL ALIGNMENT',component_summary.to_string(),flush=True)
    print('TOP AMINO COMPONENTS',top[['label','alignment_share','relative_strain_equal_gain','level_strain_equal_gain','relative_positive_sources']].round(4).to_string(),flush=True)
    print('GENUS GAINS',genetic.pivot(index='genus',columns='model',values='gain').round(4).to_string(),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
