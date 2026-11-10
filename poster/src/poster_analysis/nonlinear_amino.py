"""Notebook-callable forest comparison on training-centered neural amplitudes.

Inputs are strain-indexed pandas objects. X has n strains x p neurons; y is
one relative log2 chemical coordinate. No function accepts outer-test targets.
Feature caches must be keyed by the exact sorted template-training IDs.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def forest_grid(n_features):
    """Prespecified configurations, ordered from conservative to flexible."""
    if n_features < 1:
        raise ValueError('At least one neural feature is required')
    configs = [dict(config_id='baseline', baseline_only=True)]
    for leaf in (10, 5, 2):
        for depth in (2, None):
            for fraction in ((1.0,) if n_features == 1 else (0.5, 1.0)):
                configs.append(dict(config_id=f'RF{len(configs):02d}', baseline_only=False,
                                    min_samples_leaf=leaf, max_depth=depth, max_features=fraction))
    return configs


def training_coordinates(train_x, train_y, genus):
    """Compute all group means using training rows only; y has shape (n,)."""
    if (not train_x.index.equals(train_y.index) or not train_x.index.is_unique
            or train_y.ndim != 1 or len(train_y) < 2 or train_x.shape[1] == 0):
        raise ValueError('Aligned unique training rows and a single target are required')
    if not np.isfinite(train_x.to_numpy()).all() or not np.isfinite(train_y.to_numpy()).all():
        raise ValueError('Training values must be finite')
    groups = genus.loc[train_x.index]
    if groups.isna().any():
        raise ValueError('Every strain requires a genus')
    x_mean = train_x.groupby(groups).mean()
    y_mean = train_y.groupby(groups).mean()
    zx = train_x.to_numpy() - x_mean.loc[groups].to_numpy()
    zy = train_y.to_numpy() - y_mean.loc[groups].to_numpy()
    return dict(x_mean=x_mean, y_mean=y_mean, zx=zx, zy=zy, columns=train_x.columns.tolist())


def fit_genus_forest(train_x, train_y, genus, config, *, n_estimators=500, seed=20261029):
    """Fit a forest to within-training-genus deviations, or the null baseline."""
    coordinates = training_coordinates(train_x, train_y, genus)
    estimator = None
    if not config['baseline_only']:
        estimator = RandomForestRegressor(
            n_estimators=n_estimators, criterion='squared_error', bootstrap=True,
            min_samples_split=2, min_samples_leaf=config['min_samples_leaf'],
            max_depth=config['max_depth'], max_features=config['max_features'],
            max_samples=None, random_state=seed, n_jobs=1,
        ).fit(coordinates['zx'], coordinates['zy'])
    return dict(estimator=estimator, config=config.copy(), seed=seed,
                n_estimators=n_estimators, train_ids=train_x.index.tolist(),
                x_mean=coordinates['x_mean'], y_mean=coordinates['y_mean'],
                columns=coordinates['columns'], residual_range=[float(coordinates['zy'].min()),
                                                              float(coordinates['zy'].max())])


def prediction_coordinates(state, test_x, genus):
    groups = genus.loc[test_x.index]
    if groups.isna().any() or not set(groups).issubset(state['y_mean'].index):
        raise ValueError('A held-out genus requires a training representative')
    x = test_x.loc[:, state['columns']].to_numpy()
    if not np.isfinite(x).all():
        raise ValueError('Prediction features must be finite')
    centered = x - state['x_mean'].loc[groups].to_numpy()
    baseline = state['y_mean'].loc[groups].to_numpy()
    return centered, baseline


def predict_genus_forest(state, test_x, genus):
    centered, baseline = prediction_coordinates(state, test_x, genus)
    correction = np.zeros(len(test_x)) if state['estimator'] is None else state['estimator'].predict(centered)
    return dict(prediction=baseline + correction, baseline=baseline, correction=correction)


def select_configuration(losses):
    losses = np.asarray(losses, dtype=float)
    if losses.ndim != 1 or not len(losses) or not np.isfinite(losses).all():
        raise ValueError('Finite one-dimensional inner losses are required')
    minimum = losses.min()
    return int(np.flatnonzero(losses <= minimum + 1e-12 * max(1., abs(minimum)))[0])


def fit_nested_forest(train_y, genus, outer_features, test_ids, inner_splits,
                      feature_cache, columns, *, configs=None, n_estimators=500, seed=20261029):
    """Tune on source-held-out training rows, then refit on outer training rows.

    The outer target Series contains training rows only. Inner validation
    genera require a peer in their inner training set, matching the Ridge fit.
    """
    train, test, columns = train_y.index.tolist(), list(test_ids), list(columns)
    if not train_y.index.is_unique or len(set(test)) != len(test) or set(train) & set(test):
        raise ValueError('Unique and disjoint outer training/test rows are required')
    if not columns or not test:
        raise ValueError('Nonempty predictors and evaluation rows are required')
    configs = forest_grid(len(columns)) if configs is None else configs
    losses = np.zeros(len(configs))
    audit, validation_rows, coverage = [], [], []
    for split in inner_splits:
        itrain, original_valid = list(split['train']), list(split['test'])
        if (set(itrain) & set(original_valid) or set(itrain) | set(original_valid) != set(train)
                or len(set(itrain)) != len(itrain) or len(set(original_valid)) != len(original_valid)):
            raise ValueError('Each inner split must partition the outer training rows')
        key = tuple(sorted(itrain))
        if key not in feature_cache:
            raise ValueError('Missing fold-local feature cache for inner training IDs')
        x = feature_cache[key].loc[:, columns]
        valid = [s for s in original_valid if genus[s] in set(genus.loc[itrain])]
        audit.append(dict(inner_fold=split['fold'], train_ids=itrain, validation_ids=valid,
                          excluded_unknown_genus_ids=[s for s in original_valid if s not in valid]))
        if not valid:
            continue
        coverage.extend(valid)
        for k, config in enumerate(configs):
            state = fit_genus_forest(x.loc[itrain], train_y.loc[itrain], genus, config,
                                     n_estimators=n_estimators, seed=seed)
            fit = predict_genus_forest(state, x.loc[valid], genus)
            observed = train_y.loc[valid].to_numpy()
            losses[k] += np.sum((observed - fit['prediction']) ** 2)
            validation_rows.extend(dict(config_id=config['config_id'], inner_fold=split['fold'],
                                        strain=s, observed=float(observed[i]),
                                        predicted=float(fit['prediction'][i]), baseline=float(fit['baseline'][i]))
                                   for i, s in enumerate(valid))
    if not coverage or len(set(coverage)) != len(coverage):
        raise ValueError('Nonempty unique inner validation coverage is required')
    chosen = select_configuration(losses)
    state = fit_genus_forest(outer_features.loc[train, columns], train_y, genus, configs[chosen],
                             n_estimators=n_estimators, seed=seed)
    fit = predict_genus_forest(state, outer_features.loc[test, columns], genus)
    return dict(**fit, state=state, chosen_index=chosen, chosen_config=configs[chosen],
                configs=configs, inner_losses=losses, inner_predictions=pd.DataFrame(validation_rows),
                inner_audit=audit, n_inner_validation=len(coverage), test_ids=test)


def manual_tree_prediction(state, test_x, genus):
    """Independent traversal of tree arrays, without estimator.predict/apply."""
    centered, baseline = prediction_coordinates(state, test_x, genus)
    if state['estimator'] is None:
        return baseline.copy()
    # sklearn trees use float32 inputs for comparisons with stored thresholds.
    centered = centered.astype(np.float32)
    correction = np.zeros(len(centered))
    for estimator in state['estimator'].estimators_:
        tree = estimator.tree_
        for i, row in enumerate(centered):
            node = 0
            while tree.children_left[node] != -1:
                node = (tree.children_left[node] if row[tree.feature[node]] <= tree.threshold[node]
                        else tree.children_right[node])
            correction[i] += tree.value[node, 0, 0]
    return baseline + correction / len(state['estimator'].estimators_)
