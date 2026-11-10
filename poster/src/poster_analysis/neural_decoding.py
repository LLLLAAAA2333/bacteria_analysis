"""Nested neural-to-chemistry decoding of fixed, saved strain representations.

All cross-strain scaling and Ridge selection are training-only. Source templates
and chemical QC stay fixed; this is conditional internal validation, not a new
fit from raw neural measurements. No computation or file write runs on import.
"""
import json

import numpy as np
import pandas as pd


LAMBDAS = np.r_[np.logspace(-4, 4, 9), np.inf]
SCALE_FLOOR = 1e-8
INPUT_COLUMNS = {
    'magnitude': [13], 'pattern': list(range(13)),
    'combined': list(range(14)), 'genus_combined': list(range(14)),
}
SCHEMES = ('leave_one_genus_out', 'leave_one_strain_out',
           'leave_one_genus_out_no_shared_animals')


def balanced_weights(labels):
    """Each label has equal total weight; weights sum to one."""
    _, inverse, counts = np.unique(np.asarray(labels), return_inverse=True,
                                   return_counts=True)
    return 1. / (len(counts) * counts[inverse])


def training_scale(values, labels):
    """Weighted population moments; retain constant columns with unit scale."""
    values = np.asarray(values, float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('Expected a finite, two-dimensional training matrix')
    w = balanced_weights(labels)
    mean = w @ values
    sd = np.sqrt(np.maximum(w @ ((values - mean) ** 2), 0.))
    constant = sd <= SCALE_FLOOR
    return mean, np.where(constant, 1., sd), sd, constant


def make_features(coefficients):
    """13 signed unit coordinates and one coefficient-vector magnitude."""
    a = np.asarray(coefficients, float)
    if a.ndim != 2 or a.shape[1] != 13 or not np.isfinite(a).all():
        raise ValueError('Expected finite strain x 13 coefficients')
    magnitude = np.linalg.norm(a, axis=1)
    if np.any(magnitude <= SCALE_FLOOR):
        raise ValueError('Zero/near-zero vectors require an explicit direction rule')
    return np.c_[a / magnitude[:, None], magnitude]


def source_membership(animal_table, ids):
    """Local worm labels are reused across days; identity is (date, worm_key)."""
    frame = animal_table.loc[animal_table.sample_id.isin(ids),
                             ['sample_id', 'date', 'worm_key']].drop_duplicates().astype(str)
    frame['animal_id'] = frame.date + '::' + frame.worm_key
    animals = frame.groupby('sample_id').animal_id.agg(set).to_dict()
    dates = frame.groupby('sample_id').date.agg(set).to_dict()
    if not set(ids).issubset(animals):
        raise ValueError('Missing source membership for a strain')
    return frame, [animals[i] for i in ids], [dates[i] for i in ids]


def ridge_path(x, y, test_x, genus, lambdas=LAMBDAS, *,
               conditional=False, test_genus=None):
    """Weighted Ridge path with unpenalized global or genus intercepts.

    Loss is sum_i w_i ||Yz_i - Z_i B||^2 + lambda ||B||^2, sum(w)=1.
    Outputs have the same lambda; family weights enter selection, not a
    target-specific penalty. Returns coefficients in original input/output
    units so predictions can be independently reconstructed by matrix multiply.
    """
    x, y, test_x = (np.asarray(v, float) for v in (x, y, test_x))
    genus, lam = np.asarray(genus), np.asarray(lambdas, float)
    if len(x) < 2 or len(x) != len(y) or len(genus) != len(x):
        raise ValueError('At least two aligned training strains required')
    if (not all(np.isfinite(v).all() for v in (x, y, test_x))
            or np.any(np.isnan(lam)) or np.any(lam <= 0)):
        raise ValueError('Finite data and positive penalties (or infinity) required')
    xm, xs, xsd, xc = training_scale(x, genus)
    ym, ys, ysd, yc = training_scale(y, genus)
    if conditional:
        test_genus = np.asarray(test_genus)
        group_x = {g: x[genus == g].mean(axis=0) for g in np.unique(genus)}
        group_y = {g: y[genus == g].mean(axis=0) for g in np.unique(genus)}
        if not set(test_genus).issubset(group_x):
            raise ValueError('Cannot estimate an unseen genus intercept')
        zx = np.stack([x[i] - group_x[g] for i, g in enumerate(genus)]) / xs
        zy = np.stack([y[i] - group_y[g] for i, g in enumerate(genus)]) / ys
        base_x = np.stack([group_x[g] for g in test_genus])
        base_y = np.stack([group_y[g] for g in test_genus])
    else:
        zx, zy = (x - xm) / xs, (y - ym) / ys
        base_x = np.broadcast_to(xm, test_x.shape)
        base_y = np.broadcast_to(ym, (len(test_x), y.shape[1]))
    w = balanced_weights(genus)
    gram, rhs = zx.T @ (w[:, None] * zx), zx.T @ (w[:, None] * zy)
    eigenvalues, v = np.linalg.eigh(gram)
    inverse = 1. / (np.maximum(eigenvalues, 0.)[None, :] + lam[:, None])
    scaled_coef = np.einsum('pk,lk,kj->lpj', v, inverse, v.T @ rhs)
    coefficient = scaled_coef / xs[None, :, None] * ys[None, None, :]
    intercept = base_y[None] - np.einsum('tp,lpj->ltj', base_x, coefficient)
    prediction = np.einsum('tp,lpj->ltj', test_x, coefficient) + intercept
    return dict(prediction=prediction, coefficient=coefficient, intercept=intercept,
                baseline=np.array(base_y), x_mean=xm, x_scale=xs, x_sd=xsd,
                x_constant=xc, y_mean=ym, y_scale=ys, y_sd=ysd, y_constant=yc)


def leaveout_splits(genus, by_genus=True):
    labels = np.asarray(genus) if by_genus else np.arange(len(genus))
    for label in np.unique(labels):
        yield str(label), np.flatnonzero(labels != label), np.flatnonzero(labels == label)


def purge_shared_animals(train, test, animals):
    heldout = set().union(*(animals[i] for i in test))
    return np.array([i for i in train if not animals[i] & heldout], dtype=int)


def overlap_audit(train, test, animals, dates):
    ta, va = (set().union(*(animals[i] for i in rows)) for rows in (train, test))
    td, vd = (set().union(*(dates[i] for i in rows)) for rows in (train, test))
    return dict(n_shared_animals=len(ta & va), n_shared_dates=len(td & vd),
                shared_animals_json=json.dumps(sorted(ta & va)),
                shared_dates_json=json.dumps(sorted(td & vd)))


def fit_fold(x, y, genus, test_x, test_genus, family_weight, *, by_genus,
             models=('magnitude', 'pattern', 'combined'), animals=None,
             dates=None, purge=False, lambdas=LAMBDAS):
    """One outer fold. The API deliberately accepts no outer test targets."""
    x, y, genus = np.asarray(x), np.asarray(y), np.asarray(genus)
    models, lam = list(models), np.asarray(lambdas)
    q = np.asarray(family_weight)
    if y.shape[1] != len(q) or not np.isclose(q.sum(), 1.):
        raise ValueError('Output weights must align and sum to one')
    known_inner = np.array([(genus == g).sum() >= 2 for g in genus])
    eval_weight = {}
    for model in models:
        eligible = known_inner if model == 'genus_combined' else np.ones(len(x), bool)
        if not eligible.any():
            raise ValueError('No eligible inner validation samples')
        eval_weight[model] = np.zeros(len(x))
        eval_weight[model][eligible] = balanced_weights(genus[eligible])
    losses = {name: np.zeros(len(lam)) for name in models}
    inner_audit, seen = [], {name: set() for name in models}
    for label, original_train, val in leaveout_splits(genus, by_genus):
        train = purge_shared_animals(original_train, val, animals) if purge else original_train
        if len(train) < 2:
            raise ValueError(f'Inner fold {label} has fewer than two training strains')
        audit = dict(inner_fold=label, train_rows=train.tolist(), validation_rows=val.tolist(),
                     n_purged=len(original_train) - len(train))
        if animals is not None:
            audit.update(overlap_audit(train, val, animals, dates))
            if purge and audit['n_shared_animals']:
                raise AssertionError('Shared animal remained after inner purge')
        inner_audit.append(audit)
        for name in models:
            valid = val[eval_weight[name][val] > 0]
            if not len(valid):
                continue
            cols = INPUT_COLUMNS[name]
            fitted = ridge_path(x[train][:, cols], y[train], x[valid][:, cols],
                                genus[train], lam, conditional=name == 'genus_combined',
                                test_genus=genus[valid])
            error = ((fitted['prediction'] - y[valid][None]) / fitted['y_scale']) ** 2
            losses[name] += np.einsum('lij,i,j->l', error, eval_weight[name][valid], q)
            seen[name].update(valid.tolist())
    fitted_models, selection = {}, []
    for name in models:
        if seen[name] != set(np.flatnonzero(eval_weight[name])):
            raise AssertionError('Inner validation coverage changed')
        minimum = losses[name].min()
        chosen = np.flatnonzero(losses[name] <= minimum + 1e-12 * max(1., abs(minimum)))[-1]
        cols = INPUT_COLUMNS[name]
        fitted_models[name] = ridge_path(x[:, cols], y, test_x[:, cols], genus,
            [lam[chosen]], conditional=name == 'genus_combined', test_genus=test_genus)
        for i, alpha in enumerate(lam):
            selection.append(dict(model=name, lambda_=float(alpha), inner_loss=float(losses[name][i]),
                                  selected=i == chosen, n_inner_validation=len(seen[name])))
    return fitted_models, selection, inner_audit


def run_validation(features, chemistry, genus, family_weight, animals, dates, progress=None):
    """All 106 strains; strain/genus leaveout and animal-purged genus leaveout."""
    ids, target_names = features.index.to_numpy(), chemistry.columns.to_numpy()
    x, y, groups = features.to_numpy(), chemistry.to_numpy(), genus.to_numpy()
    rows, folds, tuning, inner, scales, parameter_rows, feature_scales = [], [], [], [], [], [], []
    parameters, parameter_id = {}, 0
    total = len(ids) + 2 * genus.nunique()
    for scheme in SCHEMES:
        purged = scheme == SCHEMES[2]
        for label, original_train, test in leaveout_splits(groups, scheme != SCHEMES[1]):
            if scheme == SCHEMES[1]:
                label = str(ids[test[0]])
            train = purge_shared_animals(original_train, test, animals) if purged else original_train
            common = dict(scheme=scheme, fold_id=label)
            record = dict(**common, n_train=len(train), n_test=len(test),
                n_train_genera=len(np.unique(groups[train])), n_purged=len(original_train) - len(train),
                train_ids_json=json.dumps(ids[train].tolist()), test_ids_json=json.dumps(ids[test].tolist()),
                **overlap_audit(train, test, animals, dates))
            folds.append(record)
            if purged and record['n_shared_animals']:
                raise AssertionError('Shared animal remained after outer purge')
            models = ['combined'] if purged else ['magnitude', 'pattern', 'combined']
            if scheme == SCHEMES[1] and set(groups[test]).issubset(set(groups[train])):
                models.append('genus_combined')
            fitted, selected, audit = fit_fold(x[train], y[train], groups[train], x[test], groups[test],
                family_weight, by_genus=scheme != SCHEMES[1], models=models,
                animals=[animals[i] for i in train], dates=[dates[i] for i in train], purge=purged)
            tuning.extend(dict(**common, **s) for s in selected)
            for a in audit:
                a = a.copy()
                a['train_ids_json'] = json.dumps(ids[train[np.array(a.pop('train_rows'))]].tolist())
                a['validation_ids_json'] = json.dumps(ids[train[np.array(a.pop('validation_rows'))]].tolist())
                inner.append(dict(**common, **a))
            ym, ys, ysd, yc = training_scale(y[train], groups[train])
            centered_train = y[train] - (y[train] @ family_weight)[:, None]
            cm, cs, csd, cc = training_scale(centered_train, groups[train])
            predictions = {'training_mean': np.broadcast_to(ym, (len(test), len(ym)))}
            for name, f in fitted.items():
                predictions[name] = f['prediction'][0]
                cols = INPUT_COLUMNS[name]
                for k, col in enumerate(cols):
                    feature_scales.append(dict(**common, model=name, feature=features.columns[col],
                        mean=f['x_mean'][k], scale=f['x_scale'][k], sd=f['x_sd'][k],
                        constant=bool(f['x_constant'][k])))
            if 'genus_combined' in fitted:
                predictions['genus_mean'] = fitted['genus_combined']['baseline']
            for name, values in predictions.items():
                key = f'fit_{parameter_id:04d}'
                parameter_id += 1
                if name in fitted:
                    f, columns = fitted[name], features.columns[INPUT_COLUMNS[name]].tolist()
                    coefficient, intercept = f['coefficient'][0], f['intercept'][0]
                else:
                    columns, coefficient, intercept = [], np.empty((0, len(ym))), values
                observed_reconstruction = (x[test][:, [features.columns.get_loc(c) for c in columns]]
                                           @ coefficient + intercept)
                np.testing.assert_allclose(observed_reconstruction, values, atol=1e-10, rtol=1e-10)
                parameters[key + '_coefficient'], parameters[key + '_intercept'] = coefficient, intercept
                parameter_rows.append(dict(**common, parameter_key=key, model=name,
                    features_json=json.dumps(columns), test_ids_json=json.dumps(ids[test].tolist())))
            for j, target in enumerate(target_names):
                scales.append(dict(**common, annotation=target, training_mean=ym[j], scale=ys[j],
                    sd=ysd[j], constant=bool(yc[j]), centered_mean=cm[j], centered_scale=cs[j],
                    centered_sd=csd[j], centered_constant=bool(cc[j])))
            for k, i in enumerate(test):
                for j, target in enumerate(target_names):
                    rows.append(dict(**common, strain=ids[i], genus=groups[i], annotation=target,
                        observed=y[i, j], scale=ys[j], centered_scale=cs[j],
                        **{name: values[k, j] for name, values in predictions.items()}))
            if progress and (len(folds) % 5 == 0 or len(folds) == total):
                progress(f'{len(folds)}/{total} outer folds: {scheme}, {label}')
    return dict(predictions=pd.DataFrame(rows), folds=pd.DataFrame(folds), tuning=pd.DataFrame(tuning),
                inner_audit=pd.DataFrame(inner), chemical_scaling=pd.DataFrame(scales),
                feature_scaling=pd.DataFrame(feature_scales), parameter_index=pd.DataFrame(parameter_rows),
                parameters=parameters)


def summarize_predictions(predictions, metadata):
    """Paired complete predictions; every aggregate is a ratio of pooled errors."""
    overall, strains, targets, families, genera = [], [], [], [], []
    names = ['training_mean', 'magnitude', 'pattern', 'combined', 'genus_mean', 'genus_combined']
    annotations = metadata.index.tolist()
    q = balanced_weights(metadata.family.to_numpy())
    for scheme, scheme_data in predictions.groupby('scheme', sort=False):
        scopes = [('all_strains', scheme_data)]
        if scheme == SCHEMES[1]:
            scopes.append(('known_genus', scheme_data.loc[scheme_data.genus_mean.notna()]))
        for scope, part in scopes:
            ids = sorted(part.strain.unique())
            group = part.drop_duplicates('strain').set_index('strain').loc[ids, 'genus'].to_numpy()
            wide = {col: part.pivot(index='strain', columns='annotation', values=col)
                          .loc[ids, annotations].to_numpy()
                    for col in ['observed', 'scale', 'centered_scale', *names] if col in part}
            for space in ['reported_log2', 'centered_log2']:
                observed = wide['observed']
                scale = wide['scale' if space == 'reported_log2' else 'centered_scale']
                transform = (lambda z: z) if space == 'reported_log2' else (lambda z: z - (z @ q)[:, None])
                observed = transform(observed)
                errors = {m: ((transform(wide[m]) - observed) / scale) ** 2
                          for m in names if m in wide and np.isfinite(wide[m]).all()}
                # Genus models do not belong in the all-strain 106-row comparison.
                if scope == 'all_strains':
                    errors = {m: e for m, e in errors.items() if not m.startswith('genus_')}
                for name, error in errors.items():
                    common = dict(scheme=scheme, scope=scope, space=space, model=name)
                    e, b = error @ q, errors['training_mean'] @ q
                    gb = errors.get('genus_mean')
                    gb = gb @ q if gb is not None else np.full(len(ids), np.nan)
                    for i, strain in enumerate(ids):
                        strains.append(dict(**common, strain=strain, genus=group[i], mse=e[i],
                                            baseline_mse=b[i], genus_baseline_mse=gb[i]))
                    for label in np.unique(group):
                        keep = group == label
                        em, bm = e[keep].mean(), b[keep].mean()
                        genera.append(dict(**common, genus=label, n_strains=int(keep.sum()), mse=em,
                            baseline_mse=bm, gain_over_mean=1 - em / bm,
                            genus_baseline_mse=gb[keep].mean()))
                    for weighting in ['genus_equal', 'strain_equal']:
                        w = balanced_weights(group) if weighting == 'genus_equal' else np.ones(len(ids)) / len(ids)
                        mse, baseline = float(w @ e), float(w @ b)
                        genus_base = float(w @ gb)
                        overall.append(dict(**common, weighting=weighting, n_strains=len(ids),
                            n_genera=len(np.unique(group)), mse=mse, rmse=np.sqrt(mse),
                            baseline_mse=baseline, gain_over_mean=1 - mse / baseline,
                            genus_baseline_mse=genus_base,
                            gain_over_genus=1 - mse / genus_base if np.isfinite(genus_base) else np.nan))
                        em, bm = w @ error, w @ errors['training_mean']
                        gbase = w @ errors['genus_mean'] if 'genus_mean' in errors else np.full(len(q), np.nan)
                        for j, annotation in enumerate(annotations):
                            targets.append(dict(**common, weighting=weighting, annotation=annotation,
                                family=metadata.loc[annotation, 'family'], mse=em[j], baseline_mse=bm[j],
                                gain_over_mean=1 - em[j] / bm[j] if bm[j] else np.nan,
                                genus_baseline_mse=gbase[j]))
                        family_frame = pd.DataFrame({'family': metadata.family.to_numpy(),
                                                     'mse': em, 'baseline_mse': bm}).groupby('family').mean()
                        for family, r in family_frame.iterrows():
                            families.append(dict(**common, weighting=weighting, family=family,
                                mse=r.mse, baseline_mse=r.baseline_mse,
                                gain_over_mean=1 - r.mse / r.baseline_mse if r.baseline_mse else np.nan))
    result = dict(overall=pd.DataFrame(overall), strain_performance=pd.DataFrame(strains),
                  target_performance=pd.DataFrame(targets), family_performance=pd.DataFrame(families),
                  genus_performance=pd.DataFrame(genera))
    deletion = []
    s = result['strain_performance']
    s = s.loc[s.scope.eq('all_strains') & s.model.eq('combined')]
    for keys, block in s.groupby(['scheme', 'space']):
        for omit in sorted(block.genus.unique()):
            part = block.loc[block.genus.ne(omit)]
            for weighting in ['genus_equal', 'strain_equal']:
                w = balanced_weights(part.genus) if weighting == 'genus_equal' else np.ones(len(part)) / len(part)
                deletion.append(dict(scheme=keys[0], space=keys[1], omitted_genus=omit,
                    weighting=weighting, n_strains=len(part),
                    gain_over_mean=1 - (w @ part.mse) / (w @ part.baseline_mse)))
    result['genus_deletion_summary'] = pd.DataFrame(deletion)
    return result
