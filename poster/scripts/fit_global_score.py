"""Fit and evaluate the authorized all-sample score model on saved data only."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'poster/src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from poster_analysis.constants import NEURONS
from poster_analysis.global_score import eligible_inputs, run_validation, full_data_description, plot_summary, SCHEMES
from poster_analysis.provenance import digest, require_bundle
from poster_analysis.style import apply_style, save_figure


def verify_predictions(result, x, y, context):
    """Rebuild predictions from exported tables and audit grouped partitions."""
    pred = result['predictions']
    assert len(pred) == 2*len(x)*len(NEURONS)
    assert not pred.duplicated(['scheme','strain','neuron']).any()
    errors = []
    for row in result['selections'].itertuples(index=False):
        train,test = json.loads(row.train_ids_json),json.loads(row.test_ids_json)
        assert set(train)|set(test) == set(x.index) and not set(train)&set(test)
        if row.scheme == SCHEMES[1]:
            assert set(context.loc[train,'genus']).isdisjoint(context.loc[test,'genus'])
        p = pred.loc[pred.scheme.eq(row.scheme)&pred.fold_id.eq(row.fold_id)]
        cp = result['chemical_parameters']
        cp = cp.loc[cp.scheme.eq(row.scheme)&cp.fold_id.eq(row.fold_id)].dropna(subset=['weight']).set_index('annotation')
        nm = result['neural_parameters']
        nm = nm.loc[nm.scheme.eq(row.scheme)&nm.fold_id.eq(row.fold_id)].set_index('neuron').loc[list(NEURONS)]
        score = ((x.loc[test,cp.index]-cp['mean'])/cp.sd)@cp.weight if len(cp) else pd.Series(0.,index=test)
        expected = nm.intercept.to_numpy()+score.to_numpy()[:,None]*nm.slope.to_numpy()
        actual = p.pivot(index='strain',columns='neuron',values='score_linear').loc[test,list(NEURONS)].to_numpy()
        np.testing.assert_allclose(actual,expected,atol=1e-12)
        np.testing.assert_allclose(nm.training_mean,y.loc[train].mean(),atol=1e-12)
        np.testing.assert_allclose(p.pivot(index='strain',columns='neuron',values='observed').loc[test,list(NEURONS)],y.loc[test],atol=1e-12)
        # Independent genus-control reconstruction using saved training means.
        gm = result['genus_training_means']
        gm = gm.loc[gm.scheme.eq(row.scheme)&gm.fold_id.eq(row.fold_id)]
        for strain in test:
            block=p.loc[p.strain.eq(strain)].set_index('neuron').loc[list(NEURONS)]
            known=context.loc[strain,'genus'] in set(context.loc[train,'genus'])
            assert block.known_genus.eq(known).all()
            if known:
                g=gm.loc[gm.genus.eq(context.loc[strain,'genus'])].set_index('neuron').loc[list(NEURONS)]
                np.testing.assert_allclose(block.genus_mean,g.neural_mean,atol=1e-12)
                np.testing.assert_allclose(block.genus_score,g.neural_mean+(score.loc[strain]-g.score_mean)*nm.within_genus_slope,atol=1e-12)
            else:
                assert block[['genus_mean','genus_score']].isna().all().all()
        errors.append(dict(scheme=row.scheme,fold_id=row.fold_id,max_abs_error=float(np.max(np.abs(actual-expected)))))
    return pd.DataFrame(errors)


def run():
    started,timer=datetime.now(timezone.utc).isoformat(),time.monotonic()
    destination=ROOT/'poster/data/prepared/global_score_20261012'
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'Preserve existing analysis: {destination}')
    cache=ROOT/'poster/data/prepared/local_states_unbinned'
    require_bundle(cache,ROOT)
    chemistry=ROOT/'reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables'
    paths=dict(log2=chemistry/'fresh_chemical_log2.csv',metadata=chemistry/'fresh_feature_metadata.csv',
        context=chemistry/'sample_context.csv',coefficients=ROOT/'poster/data/prepared/responses_unbinned/tables/strain_coefficients.csv',
        source_manifest=cache/'manifest.json')
    old_figures=[ROOT/f'poster/figures/main/fig04_local_chemical_states.{fmt}' for fmt in ['png','svg','pdf']]
    input_hashes={str(p.relative_to(ROOT)):digest(p) for p in [*paths.values(),*old_figures]}
    raw_x=pd.read_csv(paths['log2'],index_col='strain')
    metadata=pd.read_csv(paths['metadata'],index_col='metabolite')
    raw_context=pd.read_csv(paths['context'],index_col='strain')
    coefficients=pd.read_csv(paths['coefficients'],index_col='strain').loc[:,list(NEURONS)]
    x,y,context,audit=eligible_inputs(raw_x,coefficients,raw_context)
    print(f'Eligible: {len(x)} strains, {context.genus.nunique()} genera, {x.shape[1]} annotations',flush=True)
    result=run_validation(x,metadata,y,context,progress=lambda s:print(s,flush=True))
    selected,scores,decomposition,description=full_data_description(x,metadata,y,context)
    result['eligibility']=audit
    result['sample_context']=context.reset_index()
    result['full_scores']=scores.reset_index()
    result['full_neural_parameters']=selected['model'].rename(columns={'genus_mean':'training_mean'}).reset_index()
    result['full_candidates']=selected['candidates']
    result['within_between_decomposition']=decomposition
    result['full_description']=description
    axes=selected['axes']
    members=axes['module_members'].get(selected['state_id'],[])
    weights=axes['score_weights'].get(selected['state_id'],pd.Series(dtype=float))
    full_cp=pd.DataFrame(dict(annotation=x.columns,mean=axes['means'],sd=axes['scales'],weight=weights.reindex(x.columns)))
    result['full_chemical_parameters']=full_cp.reset_index(drop=True)
    full_members=metadata.loc[members].copy()
    full_members['weight']=weights
    result['full_members']=full_members.reset_index()
    result['overall_comparison']=result['performance'].query('neuron == "all13"').copy()
    result['genus_counts']=context.groupby('genus').size().rename('n_strains').reset_index()
    result['selection_stability']=result['selections'][['scheme','fold_id','n_annotations','n_families']].copy()
    result['selection_stability']['jaccard_to_full']=[len(set(json.loads(m))&set(members))/len(set(json.loads(m))|set(members))
        if set(json.loads(m))|set(members) else 1. for m in result['selections'].members_json]
    result['prediction_verification']=verify_predictions(result,x,y,context)
    for scheme,block in result['predictions'].groupby('scheme'):
        assert block.strain.nunique()==len(x)
        assert np.isfinite(block[['observed','training_mean','score_linear']]).all().all()
    assert all(digest(ROOT/name)==sha for name,sha in input_hashes.items())
    destination.mkdir(parents=True)
    for name,frame in result.items():
        frame.to_csv(destination/f'{name}.csv',index=False)
    apply_style()
    fig=plot_summary(result['performance'])
    exports=save_figure(fig,ROOT/'poster/figures/main/fig04_global_score_validation')
    plt.close(fig)
    # Preserve the former main figure byte-for-byte as within-genus support.
    for path in old_figures:
        target=ROOT/'poster/figures/supporting'/path.name
        if target.exists() and digest(target)!=digest(path):
            raise FileExistsError(f'Different supporting figure already exists: {target}')
        shutil.copy2(path,target)
        exports.append(target)
    code=[Path(__file__),ROOT/'poster/src/poster_analysis/global_score.py',
        ROOT/'poster/src/poster_analysis/local_states.py',ROOT/'poster/src/poster_analysis/chemical_axes.py',
        ROOT/'poster/src/poster_analysis/constants.py',ROOT/'poster/src/poster_analysis/style.py',
        ROOT/'tests/poster/test_global_score.py',ROOT/'poster/docs/global_score_protocol.md']
    manifest=dict(started_at_utc=started,finished_at_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-timer,
        n_strains=len(x),n_genera=context.genus.nunique(),n_neurons=len(NEURONS),n_annotations=x.shape[1],
        n_folds=len(result['selections']),schemes=SCHEMES,selection_objective='all13 training SSE, equal strain weights',
        score_definition='One training-selected chemical group; equal family and within-family annotation weights',
        chemistry_parameters=axes['parameters'],neural_target='Fixed saved signed coefficient vector normalized per strain',
        models=dict(score_linear='intercept + score slope per neuron',genus_mean='training mean per known genus',
                    genus_score='genus intercepts + shared within-genus score slope per neuron'),
        genus_control_scope='Same leave-one-strain-out rows whose genus is present in training; unseen levels remain missing',
        error_weights=['strain_equal','genus_equal'],metric='Heldout RMSE; improvement=1-MSE_model/MSE_reference',
        fixed_components='Existing neural screening/templates/unit representation and full-dataset chemical QC',
        limitations='Internal validation on recorded genera, not external cohort or raw-response nested validation; no naive fold-independent intervals',
        sources_unchanged=True,max_prediction_reconstruction_error=float(result['prediction_verification'].max_abs_error.max()),
        versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__),
        input_sha256=input_hashes,code_sha256={str(p.relative_to(ROOT)):digest(p) for p in code},
        output_sha256={str(p.relative_to(ROOT)):digest(p) for p in [*destination.glob('*.csv'),*exports]})
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(description.to_string(index=False),flush=True)
    print(result['overall_comparison'][['scheme','scope','weighting','model','n_strains','rmse','improvement_over_mean','improvement_over_genus']].to_string(index=False),flush=True)
    print(f'Saved: {destination}',flush=True)


if __name__ == '__main__':
    run()
