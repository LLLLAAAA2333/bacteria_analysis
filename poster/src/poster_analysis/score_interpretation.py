"""Descriptive interpretation of the frozen global score; no model selection.

Arrays align on strain IDs. Concentrations are log2(c / (1 ng/mL)); measured
neural curves and ungated coefficients are delta F/F0. No p-values are used.
The functions can be called independently from the existing poster notebook.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from .atlas import aggregate_conditions
from .constants import NEURONS
from .global_score import summarize_predictions


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weighted_ranks(values, weights):
    """Midpoint of weighted empirical CDF, including exact ties.

    Equal weights give ordinary average ranks up to an affine transformation.
    Inverse genus counts give each genus the same total probability mass.
    """
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    _, inverse = np.unique(values, return_inverse=True)
    mass = np.bincount(inverse, weights=weights)
    return (np.cumsum(mass) - mass / 2)[inverse] / weights.sum()


def correlation(x, y, weights=None, control=None, ranked=True):
    """Pairwise finite weighted correlation; optional rank-residual adjustment.

    Returns rho, n, and fraction of score rank variance left after control.
    Constant inputs and exhausted residual variation yield NaN, never zero.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, float)
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    if control is not None:
        control = np.asarray(control, float)
        mask &= np.isfinite(control)
    x, y, w = x[mask], y[mask], w[mask]
    n = len(x)
    if n < 3:
        return np.nan, n, np.nan
    if ranked:
        x, y = weighted_ranks(x, w), weighted_ranks(y, w)
    x, y = x - np.average(x, weights=w), y - np.average(y, weights=w)
    original = np.sum(w * x*x)
    if control is not None:
        z = control[mask]
        z = weighted_ranks(z, w) if ranked else z
        z -= np.average(z, weights=w)
        zz = np.sum(w * z*z)
        if zz > 1e-24:
            x = x - z * (np.sum(w*x*z) / zz)
            y = y - z * (np.sum(w*y*z) / zz)
    xx, yy = np.sum(w*x*x), np.sum(w*y*y)
    rho = np.sum(w*x*y) / np.sqrt(xx*yy) if min(xx, yy) > 1e-24 else np.nan
    return float(rho), n, float(xx/original) if original > 1e-24 else np.nan


def genus_weights(genus):
    return 1 / genus.map(genus.value_counts()).to_numpy(float)


def broad_reference(x, metadata, members):
    """Frozen full-cohort family centers; never include a score member family."""
    blocked = set(metadata.loc[members, 'family'])
    keep = [c for c in x if metadata.loc[c, 'family'] not in blocked]
    family = x[keep].T.groupby(metadata.loc[keep, 'family'], sort=True).mean().T
    centers = family.median(axis=0)
    centered = family - centers
    b = centered.median(axis=1).rename('broad_reference')
    leave_family_out = pd.DataFrame({f: centered.drop(columns=f).median(axis=1)
                                     for f in centered}, index=x.index)
    return keep, family, centers, b, leave_family_out


def load_inputs(root):
    root = Path(root)
    chem = root/'reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables'
    score_dir = root/'poster/data/prepared/global_score_20261012'
    neural_dir = root/'poster/data/prepared/responses_unbinned/tables'
    paths = dict(x=chem/'fresh_chemical_log2.csv', metadata=chem/'fresh_feature_metadata.csv',
                 context=chem/'sample_context.csv', parameters=score_dir/'full_chemical_parameters.csv',
                 scores=score_dir/'full_scores.csv', model=score_dir/'full_neural_parameters.csv',
                 predictions=score_dir/'predictions.csv', validation=score_dir/'overall_comparison.csv',
                 selections=score_dir/'selections.csv', coefficients=neural_dir/'strain_coefficients.csv',
                 arrays=neural_dir/'representation_arrays.npz', audit=neural_dir/'strain_audit.csv',
                 raw=root/'data/metabolism_raw_data.xlsx',
                 animals=root/'reports/population/exploration_20260929/tables/animal_curves.parquet',
                 plan=root/'poster/docs/chemical_score_interpretation_plan_20261015.md',
                 settings=root/'poster/data/prepared/chemical_score_interpretation_20261015/execution_parameters.json')
    hashes = {str(p.relative_to(root)): digest(p) for p in paths.values()}
    x = pd.read_csv(paths['x'], index_col='strain').sort_index()
    metadata = pd.read_csv(paths['metadata'], index_col='metabolite').loc[x.columns]
    context = pd.read_csv(paths['context'], index_col='strain').loc[x.index]
    cp = pd.read_csv(paths['parameters'], index_col='annotation')
    members = cp.index[cp.weight.notna()].tolist()
    z = (x[members] - cp.loc[members, 'mean']) / cp.loc[members, 'sd']
    score = (z @ cp.loc[members, 'weight']).rename('chemical_score')
    saved = pd.read_csv(paths['scores'], index_col='strain').loc[x.index, 'chemical_score']
    np.testing.assert_allclose(score, saved, atol=1e-12, rtol=1e-12)
    assert len(members) == 4 and (cp.loc[members, 'weight'] == .25).all()
    assert x.shape == (106, 162) and context.genus.nunique() == 29
    assert x.index.is_unique and metadata.index.is_unique and np.isfinite(x).all().all()
    coefficients = pd.read_csv(paths['coefficients'], index_col='strain').loc[x.index, NEURONS]
    unit = coefficients.div(np.linalg.norm(coefficients, axis=1), axis=0)
    model = pd.read_csv(paths['model'], index_col='neuron').loc[NEURONS]
    slope = (score.to_numpy() @ (unit-unit.mean()).to_numpy()) / np.sum((score-score.mean())**2)
    np.testing.assert_allclose(slope, model.slope, atol=1e-12)
    with np.load(paths['arrays'], allow_pickle=False) as a:
        arrays = {k: a[k] for k in a.files}
    assert arrays['cells'].tolist() == NEURONS
    np.testing.assert_allclose(aggregate_conditions(arrays['coefficients'], arrays['conditions'], x.index), coefficients, atol=1e-12)
    return dict(root=root, paths=paths, input_sha256=hashes, x=x, metadata=metadata,
                context=context, cp=cp, members=members, z=z, score=score,
                coefficients=coefficients, unit=unit, model=model, arrays=arrays)


def measurement_audit(data):
    source = pd.read_excel(data['paths']['raw'], sheet_name='all')
    source['name'] = source['name'].str.strip()
    source = source.set_index('name', verify_integrity=True)
    x, members, metadata = data['x'], data['members'], data['metadata']
    raw = source.loc[x.columns, x.index].astype(float).T
    np.testing.assert_allclose(np.log2(raw), x, atol=1e-12, rtol=1e-12)
    qc_columns = [f'QC-{i}' for i in range(1, 40)]
    qc = source.loc[x.columns, qc_columns].astype(float).T
    rsd = qc.std(ddof=1)/qc.mean()
    np.testing.assert_allclose(rsd, metadata.qc_rsd_recomputed, atol=1e-12)
    rows = []
    for m in members:
        c, q = raw[m], qc[m].dropna()
        rows.append(dict(metabolite=m, **metadata.loc[m].to_dict(), weight=.25,
            n_strains=c.size, n_qc=len(q), min_ng_ml=c.min(), q05_ng_ml=c.quantile(.05),
            median_ng_ml=c.median(), q95_ng_ml=c.quantile(.95), max_ng_ml=c.max(),
            max_min_fold=c.max()/c.min(), q95_q05_fold=c.quantile(.95)/c.quantile(.05),
            sample_cv=c.std(ddof=1)/c.mean(), sample_log2_sd=x[m].std(ddof=1),
            qc_log2_sd=np.log2(q[q>0]).std(ddof=1),
            qc_median_ng_ml=q.median(), qc_min_ng_ml=q.min(), qc_max_ng_ml=q.max(),
            standardized_variance=np.var(data['z'][m], ddof=1),
            identification_status='Database labels present; standards and identification level unverified',
            calibration_lod_loq_status='Not supplied in available concentration workbook',
            peak_injection_order_status='Not supplied; QC labels are not verified injection order',
            reviewer_decision='pending'))
    return dict(member_measurement_audit=pd.DataFrame(rows).set_index('metabolite'),
                member_raw_concentrations=raw[members], member_qc_concentrations=qc[members],
                member_qc_log2_correlations=np.log2(qc[members]).corr(method='spearman'),
                panel_raw_concentrations=raw)


def association_table(score, targets, genus, controls=None):
    rows = []
    for weighting, w in [('strain_equal', np.ones(len(score))), ('genus_equal', genus_weights(genus))]:
        for name in targets:
            rho, n, _ = correlation(score, targets[name], w)
            row = dict(feature=name, weighting=weighting, rho=rho, n=n)
            if controls is not None:
                b = controls[name] if isinstance(controls, pd.DataFrame) else controls
                r, n_partial, left = correlation(score, targets[name], w, control=b)
                row.update(partial_rho=r, partial_n=n_partial, score_rank_variance_remaining=left)
            rows.append(row)
    return pd.DataFrame(rows)


def chemical_analysis(data):
    x, meta, score, genus = data['x'], data['metadata'], data['score'], data['context'].genus
    keep, family, centers, b, leave = broad_reference(x, meta, data['members'])
    controls = pd.DataFrame({name: leave[meta.loc[name, 'family']] for name in keep})
    assoc = association_table(score, x[keep], genus, controls)
    assoc = assoc.merge(meta.rename_axis('feature').reset_index(), on='feature', validate='many_to_one')
    excluded = meta.assign(is_member=meta.index.isin(data['members']))
    excluded['excluded_from_nonmember'] = ~excluded.index.isin(keep)
    aligned = data['context'].join(score).join(b)
    for m in data['members']:
        aligned[f'log2__{m}'] = x[m]
        aligned[f'z__{m}'] = data['z'][m]
        aligned[f'contribution__{m}'] = data['z'][m] * .25
    aligned = aligned.join(x[keep].add_prefix('nonmember_log2__')).sort_values('chemical_score')
    broad = association_table(score, b.to_frame(), genus)
    # Report residual fractions for global B without interpreting them causally.
    for i, row in broad.iterrows():
        w = np.ones(len(score)) if row.weighting == 'strain_equal' else genus_weights(genus)
        broad.loc[i, 'score_rank_variance_remaining'] = correlation(score, x[keep[0]], w, b)[2]
    return dict(nonmember_associations=assoc, feature_inclusion=excluded,
                aligned_chemistry=aligned, nonmember_family_log2=family,
                broad_family_centers=centers.rename('median_log2').to_frame(),
                broad_reference=b.to_frame(), broad_associations=broad,
                nonmember_controls=controls, nonmember_names=keep)


def neural_analysis(data, b):
    arrays, ids = data['arrays'], data['x'].index
    conditions = arrays['conditions']
    raw = pd.DataFrame(aggregate_conditions(arrays['raw_coefficients'], conditions, ids), index=ids, columns=NEURONS)
    curves = aggregate_conditions(arrays['means'], conditions, ids)
    # Independent reconstruction from animal means; no SNR gating of raw curves.
    animals = pd.read_parquet(data['paths']['animals']).reset_index()
    for key in ['sample_id', 'date', 'worm_key', 'neuron_class']:
        animals[key] = animals[key].astype(str)
    time_cols = [str(t) for t in range(-5, 40)]
    date_means = animals.groupby(['sample_id', 'date', 'neuron_class'])[time_cols].mean()
    for k, (strain, date) in enumerate(conditions):
        observed = date_means.loc[(strain, date)].reindex(NEURONS)[[str(t) for t in range(40)]].to_numpy()
        np.testing.assert_allclose(observed, arrays['means'][k], atol=1e-12, equal_nan=True)
    means = date_means.groupby(['sample_id', 'neuron_class']).mean()
    curves45 = np.stack([means.loc[s].reindex(NEURONS).to_numpy() for s in ids])
    np.testing.assert_allclose(curves45[:, :, 5:], curves, atol=1e-12, equal_nan=True)
    baseline = curves45[:, :, :5].mean(axis=2)
    windows = [(0,5),(5,10),(10,15),(15,20),(20,25)]
    metrics = {}
    metrics['filtered_coefficient_norm'] = np.linalg.norm(data['coefficients'], axis=1)
    metrics['ungated_coefficient_norm'] = np.linalg.norm(raw, axis=1)
    metrics['measured_population_rms_0_40'] = np.sqrt(np.mean(curves**2, axis=(1,2)))
    audit = pd.read_csv(data['paths']['audit']).set_index(['strain','cell'])
    retained = audit.n_retained_dates.unstack('cell').loc[ids, NEURONS].gt(0)
    available = audit.n_available_dates.unstack('cell').loc[ids, NEURONS].gt(0)
    metrics['retained_neuron_count'] = retained.sum(axis=1)
    metrics['available_neuron_count'] = available.sum(axis=1)
    metrics['unavailable_neuron_count'] = (~available).sum(axis=1)
    phase_rows = []
    for j, neuron in enumerate(NEURONS):
        metrics[f'filtered__{neuron}'] = data['coefficients'][neuron]
        metrics[f'ungated__{neuron}'] = raw[neuron]
        metrics[f'unit__{neuron}'] = data['unit'][neuron]
        metrics[f'retained__{neuron}'] = retained[neuron].astype(float).where(available[neuron])
        metrics[f'addition__{neuron}'] = curves[:,j,0:5].mean(axis=1)-baseline[:,j]
        metrics[f'removal__{neuron}'] = curves[:,j,10:15].mean(axis=1)-curves[:,j,5:10].mean(axis=1)
        h = arrays['templates'][j]
        row = dict(neuron=neuron, peak_abs_time_s=int(np.argmax(np.abs(h))),
                   addition_window_mean=h[:5].mean(), removal_contrast=h[10:15].mean()-h[5:10].mean())
        for lo, hi in windows:
            label = f'window_{lo:02d}_{hi:02d}'
            metrics[f'{label}__{neuron}'] = curves[:,j,lo:hi].mean(axis=1)
            row[label] = h[lo:hi].mean()
        phase_rows.append(row)
    metrics = pd.DataFrame(metrics, index=ids)
    assoc = association_table(data['score'], metrics, data['context'].genus, b)
    long = pd.DataFrame(curves45.reshape(len(ids), -1), index=ids,
                        columns=[f'{n}__{t:+03d}s' for n in NEURONS for t in range(-5,40)])
    coverage = animals.groupby(['sample_id', 'neuron_class']).agg(n_animal_conditions=('worm_key','size'),n_dates=('date','nunique'))
    return dict(neural_metrics=metrics, neural_associations=assoc, measured_neural_curves=long,
                template_phase_audit=pd.DataFrame(phase_rows).set_index('neuron'),
                neural_coverage=coverage, curves45=curves45)


def direction(score, unit, weights):
    s = np.asarray(score) - np.average(score, weights=weights)
    y = np.asarray(unit) - np.average(unit, weights=weights, axis=0)
    return (weights*s) @ y / np.sum(weights*s*s)


def sensitivity_analysis(data, chemistry, neural):
    score, genus = data['score'], data['context'].genus
    names = chemistry['nonmember_names']
    targets = pd.concat([data['x'][names], neural['neural_metrics'], chemistry['broad_reference']], axis=1)
    b = chemistry['broad_reference'].iloc[:,0]
    controls = pd.concat([chemistry['nonmember_controls'],
        pd.DataFrame({name:b for name in neural['neural_metrics']})], axis=1)
    variants = [('full', 'none', score, np.ones(len(score), dtype=bool))]
    variants += [('drop_genus', g, score, genus.ne(g).to_numpy()) for g in sorted(genus.unique())]
    variants += [('drop_member', m, data['z'].drop(columns=m).mean(axis=1), np.ones(len(score), dtype=bool)) for m in data['members']]
    association_rows, direction_rows = [], []
    for kind, excluded, s, mask in variants:
        selected = s.index[mask]
        current = association_table(s.loc[selected], targets.loc[selected], genus.loc[selected])
        partial = association_table(s.loc[selected], targets.loc[selected, controls.columns], genus.loc[selected], controls.loc[selected])
        current = current.merge(partial[['feature','weighting','partial_rho','score_rank_variance_remaining']],
                                on=['feature','weighting'], how='left', validate='one_to_one')
        current.insert(0, 'excluded', excluded)
        current.insert(0, 'kind', kind)
        association_rows.append(current)
        for weighting, w in [('strain_equal',np.ones(len(selected))),('genus_equal',genus_weights(genus.loc[selected]))]:
            beta = direction(s.loc[selected], data['unit'].loc[selected], w)
            base = direction(score, data['unit'], np.ones(len(score)) if weighting=='strain_equal' else genus_weights(genus))
            cosine = np.dot(beta,base)/np.linalg.norm(beta)/np.linalg.norm(base)
            row = dict(kind=kind, excluded=excluded, weighting=weighting, n=len(selected),
                       rank_agreement=correlation(score.loc[selected],s.loc[selected],w)[0],
                       direction_cosine=cosine, slope_norm=np.linalg.norm(beta))
            row.update({f'slope__{n}':beta[j] for j,n in enumerate(NEURONS)})
            direction_rows.append(row)
    return dict(influence_associations=pd.concat(association_rows, ignore_index=True),
                influence_directions=pd.DataFrame(direction_rows))


def validation_audit(data):
    pred = pd.read_csv(data['paths']['predictions'])
    performance, _ = summarize_predictions(pred)
    actual = performance.query('neuron == "all13"').reset_index(drop=True)
    saved = pd.read_csv(data['paths']['validation'])
    keys = ['scheme','scope','weighting','neuron','model']
    left, right = actual.set_index(keys).sort_index(), saved.set_index(keys).sort_index()
    assert left.index.equals(right.index)
    for c in ['rmse','mse','improvement_over_mean','improvement_over_genus']:
        np.testing.assert_allclose(left[c],right[c],atol=1e-12,equal_nan=True)
    selections = pd.read_csv(data['paths']['selections'])
    selections['same_frozen_members'] = selections.members_json.map(lambda s:set(json.loads(s))==set(data['members']))
    for row in selections.itertuples():
        train, test = json.loads(row.train_ids_json), json.loads(row.test_ids_json)
        assert not set(train)&set(test) and set(train)|set(test)==set(data['x'].index)
        if row.scheme=='leave_one_genus_out':
            assert set(data['context'].loc[train,'genus']).isdisjoint(data['context'].loc[test,'genus'])
    return dict(reused_validation=actual, reused_selection_stability=selections[
        ['scheme','fold_id','n_train','n_test','same_frozen_members','members_json']])


def run_analysis(root, output):
    """Save review tables to a new directory; figures are a separate function."""
    root, output = Path(root), Path(output)
    table_dir = output/'tables'
    if table_dir.exists():
        raise FileExistsError(f'Preserve prior results: {table_dir}')
    data = load_inputs(root)
    measurement = measurement_audit(data)
    chemistry = chemical_analysis(data)
    neural = neural_analysis(data, chemistry['broad_reference'].iloc[:,0])
    influence = sensitivity_analysis(data, chemistry, neural)
    validation = validation_audit(data)
    table_dir.mkdir(parents=True)
    tables = {k:v for bundle in [measurement,chemistry,neural,influence,validation]
              for k,v in bundle.items() if isinstance(v,pd.DataFrame)}
    for name, frame in tables.items():
        frame.to_csv(table_dir/f'{name}.csv', index=not isinstance(frame.index,pd.RangeIndex))
    assert all(digest(root/p)==sha for p,sha in data['input_sha256'].items())
    manifest = dict(input_sha256=data['input_sha256'], n_strains=106, n_genera=29,
                    n_nonmembers=len(chemistry['nonmember_names']),
                    n_nonmember_families=chemistry['nonmember_family_log2'].shape[1],
                    code_sha256={str(Path(__file__).relative_to(root)):digest(__file__)},
                    scientific_scope='Exploratory interpretation, conditional on unresolved measurement review; no independent validation of new interpretation',
                    checks=['Frozen score reconstructed', 'All 162 concentrations and QC reconstructed',
                            'Neural direction reconstructed', '112 condition curves checked against animal means',
                            'Missing values preserved', 'CV splits and summaries rechecked without refitting'],
                    output_sha256={str(p.relative_to(output)):digest(p) for p in table_dir.glob('*.csv')})
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return data, tables, neural['curves45']
