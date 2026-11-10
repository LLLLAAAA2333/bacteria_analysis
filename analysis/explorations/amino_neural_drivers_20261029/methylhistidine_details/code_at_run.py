"""Localize selected candidates with the fixed source-separated design."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREV = ROOT/'analysis/explorations/neural_chemical_followup_20261029'
sys.path.insert(0, str(ROOT/'poster/src'))
from poster_analysis.amino_decoding import fit_known_genus, performance
from poster_analysis.neural_chemical_followup import LAMBDAS


def main(names=('Citrulline','Arginine'), output_dir='candidate_details',
         protocol='CANDIDATE_FOLLOWUP.md'):
    OUT = HERE/output_dir
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((HERE/'manifest.json').read_text())
    for path, expected in manifest['input_hashes'].items():
        assert sha256((ROOT/path).read_bytes()).hexdigest() == expected
    families = pd.read_csv(HERE/'chemical_family_metadata.csv', index_col=0)
    targets = ['relative::'+families.index[families.label.eq(name)].item() for name in names]
    target_names = dict(zip(targets, names))
    y = pd.read_csv(HERE/'chemical_values.csv', index_col=0)[targets]
    source = pd.read_csv(ROOT/'analysis/explorations/pls_cross_validation_20261027/source_assignments.csv', index_col=0)
    genus = source.genus.loc[y.index]
    x = pd.read_csv(PREV/'features_screened_amplitude.csv.gz').set_index(['feature_fit_id','strain'])
    keys = json.loads((PREV/'feature_fit_training_ids.json').read_text())
    fit_by_train = {tuple(sorted(v)): k for k,v in keys.items()}
    cache = {key: x.loc[value] for key,value in fit_by_train.items()}
    splits = pd.read_csv(PREV/'splits.csv')
    columns = x.columns.tolist()
    reference = pd.read_csv(HERE/'predictions.csv')
    reference = reference.loc[reference.model.eq('full') & reference.target.isin(targets)]
    coeff_sign = pd.read_csv(HERE/'neural_coefficients.csv').set_index(['source_group','neuron'])
    params, indices, state_rows, rows, audits, tunes, coefficients = {}, [], [], [], [], [], []
    errors = []
    chosen_count = 0

    def record(fitted, fold, model, fit_id):
        nonlocal chosen_count
        sid = f'C{len(indices)+1:03d}'
        train, slope, test = fitted['train_ids'], fitted['slope_train_ids'], fitted['test_ids']
        selected = fitted['columns']
        assert not set(source.loc[train,'source_group']) & set(source.loc[test,'source_group'])
        excluded = fitted['excluded_slope_genus']
        if excluded:
            assert not genus.loc[slope].eq(excluded).any()
        design_x = x.loc[fit_id,selected]
        scale = design_x.loc[slope].std(ddof=0).to_numpy()
        scale[scale<=1e-8] = 1.
        dummies = pd.get_dummies(genus.loc[slope], dtype=float).to_numpy()
        design = np.c_[dummies,design_x.loc[slope].to_numpy()/scale]
        train_xmean = design_x.loc[train].groupby(genus.loc[train]).mean().loc[genus.loc[test]].to_numpy()
        baseline = y.loc[train].groupby(genus.loc[train]).mean().loc[genus.loc[test]].to_numpy()
        np.testing.assert_allclose(baseline, fitted['baseline'], atol=1e-12)
        for j, target in enumerate(targets):
            lam = fitted['chosen_lambda'][j]
            loss = fitted['inner_losses'][:,j]
            eligible = np.flatnonzero(loss <= loss.min()+1e-12*max(1,abs(loss.min())))
            assert fitted['inner_selected'][j] == eligible[-1]
            chosen_count += 1
            if np.isinf(lam):
                beta = np.zeros(len(selected))
            else:
                penalty = np.diag([0.]*dummies.shape[1]+[len(slope)*lam]*len(selected))
                solved = np.linalg.solve(design.T@design+penalty, design.T@y.loc[slope,target].to_numpy())
                beta = solved[dummies.shape[1]:]/scale
            independent = baseline[:,j]+(design_x.loc[test].to_numpy()-train_xmean)@beta
            errors.append(float(np.max(np.abs(independent-fitted['prediction'][:,j]))))
            for i,strain in enumerate(test):
                rows.append(dict(state_id=sid,model=model,target=target,label=target_names[target],
                    strain=strain,genus=genus[strain],source_group=fold,observed=y.loc[strain,target],
                    predicted=fitted['prediction'][i,j],baseline=baseline[i,j],lambda_=lam))
            for k,penalty in enumerate(LAMBDAS):
                tunes.append(dict(state_id=sid,model=model,target=target,source_group=fold,
                    lambda_=penalty,inner_sse=loss[k],selected=k==fitted['inner_selected'][j]))
            if model == 'full':
                ref = reference.loc[reference.target.eq(target)].set_index('strain').loc[test]
                np.testing.assert_allclose(fitted['prediction'][:,j], ref.predicted, atol=1e-12)
                np.testing.assert_array_equal(lam, ref.lambda_.iloc[0])
                for k,neuron in enumerate(selected):
                    sign = coeff_sign.loc[(fold,neuron),'template_sign_to_reference']
                    coefficients.append(dict(source_group=fold,neuron=neuron,target=target,
                        label=target_names[target],raw_coefficient=fitted['coefficient'][k,j],
                        standardized_coefficient=fitted['coefficient'][k,j]*sign*
                        fitted['within_x_sd'][k]/fitted['within_y_sd'][j]))
        for audit in fitted['inner_audit']:
            a,b = audit['template_train_ids'],audit['validation_ids']
            assert not set(source.loc[a,'source_group']) & set(source.loc[b,'source_group'])
            assert fold not in set(source.loc[a+b,'source_group'])
            if excluded:
                assert not genus.loc[audit['slope_train_ids']+b].eq(excluded).any()
            audits.append(dict(state_id=sid,outer_fold=fold,excluded_slope_genus=excluded,**audit))
        indices.append(dict(state_id=sid,**{key:fitted[key] for key in
            ['train_ids','slope_train_ids','test_ids','columns','target_names','excluded_slope_genus']}))
        state_rows.append(dict(state_id=sid,source_group=fold,model=model,feature_fit_id=fit_id,
                               excluded_slope_genus=excluded))
        for key in ['coefficient','intercept','center_x','feature_scale','within_x_sd','within_y_sd','chosen_lambda']:
            params[sid+'__'+key] = fitted[key]

    for fold in sorted(source.source_group.unique()):
        train = source.index[source.source_group.ne(fold)].tolist()
        test = source.index[source.source_group.eq(fold)&genus.isin(genus.loc[train])].tolist()
        key = tuple(sorted(train))
        inner = [dict(fold=row.inner_fold,train=json.loads(row.train_ids_json),test=json.loads(row.test_ids_json))
            for row in splits.loc[splits.outer_fold.eq(fold)&splits.inner_fold.ne('outer')].itertuples()]
        model_columns = [('full',columns)]
        for neuron in columns:
            model_columns += [('drop::'+neuron,[c for c in columns if c!=neuron]),('only::'+neuron,[neuron])]
        for model, selected in model_columns:
            fit = fit_known_genus(y.loc[train],genus,cache[key],test,inner,cache,selected)
            record(fit,fold,model,fit_by_train[key])
        for label in sorted(set(genus.loc[test])):
            selected_test = [s for s in test if genus[s]==label]
            fit = fit_known_genus(y.loc[train],genus,cache[key],selected_test,inner,cache,columns,
                                  exclude_slope_genus=label)
            record(fit,fold,'transfer',fit_by_train[key])
        print(f'{fold}: {len(names)} candidate readouts completed and independently checked.',flush=True)

    predictions = pd.DataFrame(rows)
    for _,part in predictions.groupby(['model','target']):
        assert part.strain.is_unique and set(part.strain)==set(reference.strain)
    overall, by_source, by_genus = performance(predictions)
    summary = []
    for target in targets:
        part = overall.loc[overall.target.eq(target)&overall.weighting.eq('strain_equal')].set_index('model')
        for neuron in columns:
            summary.append(dict(target=target,label=target_names[target],neuron=neuron,
                full_gain=part.loc['full','gain'],drop_gain=part.loc['drop::'+neuron,'gain'],
                only_gain=part.loc['only::'+neuron,'gain'],
                removal_damage=part.loc['full','gain']-part.loc['drop::'+neuron,'gain']))
    influence = predictions.loc[predictions.model.isin(['full','transfer'])].copy()
    influence['baseline_se'] = (influence.observed-influence.baseline)**2
    influence['model_se'] = (influence.observed-influence.predicted)**2
    influence['improvement'] = influence.baseline_se-influence.model_se
    group_rows, strain_rows = [], []
    for (model,target),part in influence.groupby(['model','target']):
        total_base, total_model = part.baseline_se.sum(), part.model_se.sum()
        for group,subset in part.groupby('genus'):
            b,m = subset.baseline_se.sum(), subset.model_se.sum()
            group_rows.append(dict(model=model,target=target,label=target_names[target],genus=group,n=len(subset),
                baseline_sse=b,model_sse=m,error_improvement=b-m,
                share_of_net_improvement=(b-m)/(total_base-total_model),
                gain_without_genus=1-(total_model-m)/(total_base-b)))
        for row in part.itertuples():
            strain_rows.append(dict(model=model,target=target,label=target_names[target],strain=row.strain,genus=row.genus,
                error_improvement=row.improvement,share_of_net_improvement=row.improvement/(total_base-total_model),
                gain_without_strain=1-(total_model-row.model_se)/(total_base-row.baseline_se)))
    for name,frame in dict(predictions=predictions,performance=overall,performance_by_source=by_source,
        performance_by_genus=by_genus,neuron_summary=pd.DataFrame(summary),state_index=pd.DataFrame(state_rows),
        tuning=pd.DataFrame(tunes),neural_coefficients=pd.DataFrame(coefficients),
        genus_influence=pd.DataFrame(group_rows),strain_influence=pd.DataFrame(strain_rows)).items():
        frame.to_csv(OUT/f'{name}.csv',index=False)
    np.savez_compressed(OUT/'model_parameters.npz',**params)
    (OUT/'parameter_index.json').write_text(json.dumps(indices,indent=2)+'\n')
    (OUT/'inner_audit.json').write_text(json.dumps(audits,indent=2)+'\n')
    assert max(errors)<1e-8
    verification = dict(n_verified_states=len(indices),n_verified_penalty_choices=chosen_count,
        max_independent_normal_equation_error=max(errors),source_separation_verified=True,
        transfer_genus_excluded_from_slopes_and_tuning=True,complete_52_strain_coverage=True,
        original_candidate_predictions_reproduced=True,targets=target_names,
        protocol_sha256=sha256((HERE/protocol).read_bytes()).hexdigest(),
        code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'code_at_run.py').write_bytes(Path(__file__).read_bytes())
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print('SUMMARY',overall.loc[overall.model.isin(['full','transfer'])&overall.weighting.eq('strain_equal')].round(4).to_string(index=False),flush=True)
    print('NEURONS',pd.DataFrame(summary).sort_values(['label','removal_damage'],ascending=[True,False]).round(4).to_string(index=False),flush=True)
    print('GENERA',by_genus.loc[by_genus.model.isin(['full','transfer'])].pivot(index='genus',columns=['target','model'],values='gain').round(4).to_string(),flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
