"""Source-disjoint validation of the current one-component unit-response PLS.

Inputs are the saved strain-by-annotation log2 concentrations, strain-by-neuron
amplitudes, fixed annotation-to-family metadata, strain metadata, and recorded
animal/date memberships. No file access, fitting, or plotting occurs on import.
This validates PLS conditional on the existing QC and neural representations.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from .chemical_neural_plssvd import correlation, fit_axes, project_axes
from .chemical_neural_unit_comparison import unit_response


def _members(strain_ids, membership):
    ids = pd.Index(strain_ids, name='strain')
    required = ['sample_id', 'date', 'worm_key', 'animal_id']
    if ids.empty or not ids.is_unique or ids.isna().any():
        raise ValueError('Nonempty, unique strain identifiers required')
    if not set(required).issubset(membership.columns):
        raise ValueError(f'Source membership requires {required}')
    members = membership.loc[membership.sample_id.isin(ids), required].copy()
    if members.isna().any().any() or set(ids) != set(members.sample_id):
        raise ValueError('Every modeled strain needs complete recorded sources')
    for name in required:
        members[name] = members[name].astype(str)
        if members[name].str.strip().eq('').any():
            raise ValueError('Empty recorded source identifiers')
    members = members.drop_duplicates()
    identity = members[['date', 'worm_key', 'animal_id']].drop_duplicates()
    if (identity.duplicated(['date', 'worm_key']).any()
            or identity.duplicated('animal_id').any()):
        raise ValueError('Animal IDs must map one-to-one to (date, worm_key)')
    return ids, members


def source_components(strain_ids, membership):
    """Connect every date contributing to a strain, then label date components.

    A strain bridges all its dates; a date keeps all of its recorded animals and
    strains together. Thus no modeled strain, date or animal can cross a split.
    Labels S1, S2, ... follow the lexicographically sorted component date tuples,
    independent of row order. Membership rows outside strain_ids are ignored.
    """
    ids, members = _members(strain_ids, membership)
    dates_by_strain = members.groupby('sample_id').date.agg(lambda s: sorted(set(s)))
    parent = {date: date for date in sorted(members.date.unique())}

    def find(date):
        while parent[date] != date:
            parent[date] = parent[parent[date]]
            date = parent[date]
        return date

    for dates in dates_by_strain:
        for date in dates[1:]:
            roots = sorted([find(dates[0]), find(date)])
            parent[roots[1]] = roots[0]
    components = {}
    for date in parent:
        components.setdefault(find(date), []).append(date)
    ordered = sorted(tuple(sorted(values)) for values in components.values())
    groups = {date: f'S{i}' for i, dates in enumerate(ordered, start=1) for date in dates}
    assignments = pd.DataFrame(index=ids)
    assignments['source_group'] = [groups[dates_by_strain.loc[s][0]] for s in ids]
    assignments['dates'] = [';'.join(dates_by_strain.loc[s]) for s in ids]
    assignments['n_animals'] = members.groupby('sample_id').animal_id.nunique().reindex(ids)
    return assignments


def split_metrics(scores):
    """Metrics for ONE fold's axis pair, without refitting the calibration line.

    Both axes are dimensionless. r2_testmean uses the evaluated split's own y
    mean. trainmean_gain uses y=0, the frozen training-mean neural projection.
    Neither is Pearson r squared. A negative value is retained. Correlations
    are not reported for n<3; constant projections give undefined correlations.
    """
    x, y, predicted = (scores[name].to_numpy(float)
                       for name in ['x', 'y', 'predicted_y'])
    if len(x) == 0 or not np.isfinite([x, y, predicted]).all():
        raise ValueError('Nonempty finite projection scores required')
    sse = float(np.sum((y-predicted)**2))
    sst = float(np.sum((y-y.mean())**2))
    baseline = float(np.sum(y**2))
    return dict(n=len(x),
                pearson_r=correlation(x, y) if len(x) >= 3 else float('nan'),
                spearman_rho=correlation(rankdata(x), rankdata(y)) if len(x) >= 3 else float('nan'),
                r2_testmean=1.-sse/sst if sst > 0 else float('nan'),
                trainmean_gain=1.-sse/baseline if baseline > 0 else float('nan'),
                rmse=float(np.sqrt(sse/len(x))),
                baseline_trainmean_rmse=float(np.sqrt(baseline/len(x))),
                sse=sse, sst_testmean=sst, baseline_trainmean_sse=baseline)


def run_pls_cv(log2, amplitude, metadata, cohort, membership, *, splits=None,
               fold_amplitudes=None, require_source_disjoint=True):
    """Run explicitly specified folds, or leave each source component out once.

    log2[n,annotations], amplitude[n,neurons], and cohort[n,metadata] must have
    the same ordered unique strain index. All modeled rows and coordinates are
    retained. Unit response normalization is sample-local and precedes fitting.
    Chemical scales, centers, both PLS directions and gamma use training only.
    No pooled latent-coordinate correlation is computed across different folds.

    splits optionally contains (fold_label, train_ids, test_ids). Every fold
    partitions all rows, and each row must be tested once over the whole design.
    fold_amplitudes optionally supplies an all-strain amplitude frame for every
    fold, allowing the caller to learn upstream temporal templates on training
    data and then project both train/test traces with that fold's templates.
    This function cannot verify how supplied upstream representations were fit.
    require_source_disjoint=False is reserved for explicitly labelled diagnostic
    splits; actual shared-source counts are still reported.

    Returns labelled tables plus states[fold] in the existing fit_axes format.
    Tables can be inspected in a notebook or exported by the caller. No tuning.
    """
    if (not log2.index.equals(amplitude.index) or not log2.index.equals(cohort.index)
            or not log2.index.is_unique or cohort.genus.isna().any()):
        raise ValueError('Aligned unique chemistry, amplitude and genus rows required')
    ids, members = _members(log2.index, membership)
    assignments = source_components(ids, members).assign(genus=cohort.genus)
    groups = assignments.source_group.drop_duplicates().tolist()
    groups = sorted(groups, key=lambda label: int(label[1:]))
    if len(groups) < 2 and splits is None:
        raise ValueError('At least two disjoint source components required')
    if splits is None:
        splits = [(fold, ids[~assignments.source_group.eq(fold)].tolist(),
                   ids[assignments.source_group.eq(fold)].tolist()) for fold in groups]
    if not splits or len({fold for fold, _, _ in splits}) != len(splits):
        raise ValueError('Unique labelled nonempty CV splits required')
    for fold, train, test in splits:
        if (len(train) < 2 or len(test) == 0 or len(set(train)) != len(train)
                or len(set(test)) != len(test) or set(train) & set(test)
                or set(train) | set(test) != set(ids)):
            raise ValueError(f'{fold}: train/test must partition all modeled rows')
    if fold_amplitudes is not None and set(fold_amplitudes) != {fold for fold, _, _ in splits}:
        raise ValueError('Supply one amplitude frame for every fold')
    design, metrics, scores, family_weights, neural_weights = [], [], [], [], []
    parameters, centers, states = [], [], {}
    with threadpool_limits(limits=1):
        for fold, train, test in splits:
            train_members = members.loc[members.sample_id.isin(train)]
            test_members = members.loc[members.sample_id.isin(test)]
            shared_animals = set(train_members.animal_id) & set(test_members.animal_id)
            shared_dates = set(train_members.date) & set(test_members.date)
            if require_source_disjoint and (shared_animals or shared_dates):
                raise AssertionError('Source leakage remains in a source-component split')
            train_genera, test_genera = set(cohort.loc[train, 'genus']), set(cohort.loc[test, 'genus'])
            seen = test_genera & train_genera
            unseen = test_genera - train_genera
            current_amplitude = amplitude if fold_amplitudes is None else fold_amplitudes[fold]
            if (not current_amplitude.index.equals(amplitude.index)
                    or not current_amplitude.columns.equals(amplitude.columns)):
                raise ValueError(f'{fold}: fold amplitudes must retain all aligned rows and neurons')
            unit, _ = unit_response(current_amplitude)
            state = fit_axes(log2.loc[train], unit.loc[train], metadata)
            states[fold] = state
            design.append(dict(fold=fold, n_train=len(train), n_test=len(test),
                n_shared_animals=len(shared_animals), n_shared_dates=len(shared_dates), n_shared_strains=0,
                require_source_disjoint=require_source_disjoint,
                fold_specific_amplitudes=fold_amplitudes is not None,
                n_train_animals=train_members.animal_id.nunique(),
                n_test_animals=test_members.animal_id.nunique(),
                n_train_genera=len(train_genera), n_test_genera=len(test_genera),
                n_seen_genus_test=len(seen), n_unseen_genus_test=len(unseen),
                n_test_strains_seen_genus=int(cohort.loc[test, 'genus'].isin(seen).sum()),
                n_test_strains_unseen_genus=int(cohort.loc[test, 'genus'].isin(unseen).sum()),
                train_ids_json=json.dumps(train), test_ids_json=json.dumps(test),
                train_dates_json=json.dumps(sorted(set(train_members.date))),
                test_dates_json=json.dumps(sorted(set(test_members.date))),
                seen_test_genera_json=json.dumps(sorted(seen)),
                unseen_test_genera_json=json.dumps(sorted(unseen)),
                n_annotations=len(state['chemical_parameters']),
                n_families=len(state['family_weight']), n_neurons=len(state['neural_weight']),
                gamma=state['gamma'], training_covariance=state['training_covariance']))
            for scope, subset in [('training', train), ('held_out', test)]:
                projected = project_axes(log2.loc[subset], unit.loc[subset], state)
                metrics.append(dict(fold=fold, scope=scope, **split_metrics(projected)))
                scores.append(projected.rename_axis('strain').reset_index().assign(
                    fold=fold, scope=scope, genus=cohort.loc[subset, 'genus'].to_numpy()))
            family_weights.append(state['family_weight'].rename_axis('family').reset_index().assign(fold=fold))
            neural_weights.append(state['neural_weight'].rename_axis('neuron').reset_index().assign(fold=fold))
            parameters.append(state['chemical_parameters'].rename_axis('annotation').reset_index().assign(fold=fold))
            for kind, values in [('chemical_family', state['family_mean']),
                                 ('neural_unit', state['neural_mean'])]:
                centers.append(values.rename('center').rename_axis('coordinate').reset_index().assign(fold=fold, kind=kind))
    tables = dict(metrics=pd.DataFrame(metrics), scores=pd.concat(scores, ignore_index=True),
                  design=pd.DataFrame(design), assignments=assignments,
                  family_weights=pd.concat(family_weights, ignore_index=True),
                  neural_weights=pd.concat(neural_weights, ignore_index=True),
                  annotation_parameters=pd.concat(parameters, ignore_index=True),
                  centers=pd.concat(centers, ignore_index=True))
    held = tables['scores'].loc[tables['scores'].scope.eq('held_out')]
    if not held.strain.is_unique or set(held.strain) != set(ids):
        raise AssertionError('Every strain must be held out exactly once')
    return {**tables, 'states': states}


def run_source_cv(log2, amplitude, metadata, cohort, membership, **kwargs):
    """Convenient default source-component CV; see run_pls_cv for extensions."""
    return run_pls_cv(log2, amplitude, metadata, cohort, membership, **kwargs)


score_metrics = split_metrics
