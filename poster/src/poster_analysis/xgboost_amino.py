"""Notebook-callable XGBoost regression with source-nested parameter selection.

X is a strain-indexed (n, p) amplitude DataFrame; y is a (n,) relative log2
chemical Series. Centering uses training genus means. Fitting and tuning
accept no outer-test chemical values. Requires the pinned XGBoost runtime.
"""
import json
import numpy as np
import pandas as pd
import xgboost as xgb

from .nonlinear_amino import training_coordinates, prediction_coordinates, select_configuration


ROUNDS = (25, 100, 400)


def xgboost_grid():
    """Fixed search; ordering supplies the documented conservative tie rule."""
    result = [dict(config_id='baseline', baseline_only=True, n_rounds=0)]
    for rounds in ROUNDS:
        for depth in (1, 2, 3):
            for child in (5, 2):
                for lam in (10., 1.):
                    result.append(dict(config_id=f'XGB{len(result):02d}', baseline_only=False,
                                       n_rounds=rounds, max_depth=depth,
                                       min_child_weight=child, reg_lambda=lam))
    return result


def booster_parameters(config, seed):
    return dict(booster='gbtree', objective='reg:squarederror', tree_method='hist',
                device='cpu', learning_rate=.05, max_bin=256, subsample=.8,
                sampling_method='uniform', colsample_bytree=1., gamma=0.,
                reg_alpha=0., base_score=0., nthread=1, seed=seed,
                max_depth=config['max_depth'], min_child_weight=config['min_child_weight'],
                reg_lambda=config['reg_lambda'], validate_parameters=True)


def fit_genus_xgboost(train_x, train_y, genus, config, *, seed=20261029):
    coordinates = training_coordinates(train_x, train_y, genus)
    booster = None
    if not config['baseline_only']:
        dtrain = xgb.DMatrix(coordinates['zx'], label=coordinates['zy'],
                              feature_names=coordinates['columns'], nthread=1)
        # No eval_set, early stopping, or validation target enters this fit.
        booster = xgb.train(booster_parameters(config, seed), dtrain,
                             num_boost_round=config['n_rounds'])
    return dict(booster=booster, config=config.copy(), seed=seed,
                train_ids=train_x.index.tolist(), columns=coordinates['columns'],
                x_mean=coordinates['x_mean'], y_mean=coordinates['y_mean'])


def predict_genus_xgboost(state, test_x, genus, *, n_rounds=None):
    centered, baseline = prediction_coordinates(state, test_x, genus)
    if state['booster'] is None:
        if n_rounds not in (None, 0):
            raise ValueError('Null baseline has no boosting rounds')
        correction = np.zeros(len(test_x))
    else:
        rounds = state['config']['n_rounds'] if n_rounds is None else int(n_rounds)
        if rounds < 1 or rounds > state['booster'].num_boosted_rounds():
            raise ValueError('Prediction prefix must lie within the fitted rounds')
        dtest = xgb.DMatrix(centered, feature_names=state['columns'], nthread=1)
        correction = state['booster'].predict(dtest, iteration_range=(0, rounds)).astype(float)
    return dict(prediction=baseline+correction, baseline=baseline, correction=correction)


def fit_nested_xgboost(train_y, genus, outer_features, test_ids, inner_splits,
                       feature_cache, columns, *, configs=None, seed=20261029):
    """Choose tree structure and fixed round count from inner source holdouts."""
    train, test, columns = train_y.index.tolist(), list(test_ids), list(columns)
    if not train_y.index.is_unique or len(set(test)) != len(test) or set(train) & set(test):
        raise ValueError('Unique and disjoint outer training/test rows are required')
    if not columns or not test:
        raise ValueError('Nonempty predictors and evaluation rows are required')
    configs = xgboost_grid() if configs is None else configs
    if not configs or not configs[0]['baseline_only']:
        raise ValueError('The first candidate must be the null baseline')
    structural = {}
    for k, config in enumerate(configs[1:], 1):
        key = (config['max_depth'], config['min_child_weight'], config['reg_lambda'])
        structural.setdefault(key, []).append(k)
    losses = np.zeros(len(configs))
    audit, validation_rows, coverage = [], [], []
    for split in inner_splits:
        itrain, original_valid = list(split['train']), list(split['test'])
        if (set(itrain) & set(original_valid) or set(itrain) | set(original_valid) != set(train)
                or len(set(itrain)) != len(itrain) or len(set(original_valid)) != len(original_valid)):
            raise ValueError('Each inner split must partition outer training rows')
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
        observed = train_y.loc[valid].to_numpy()

        def record(k, fitted):
            losses[k] += np.sum((observed-fitted['prediction'])**2)
            validation_rows.extend(dict(config_id=configs[k]['config_id'], inner_fold=split['fold'],
                                        strain=s, observed=float(observed[i]),
                                        predicted=float(fitted['prediction'][i]), baseline=float(fitted['baseline'][i]))
                                   for i, s in enumerate(valid))

        null = fit_genus_xgboost(x.loc[itrain], train_y.loc[itrain], genus, configs[0], seed=seed)
        record(0, predict_genus_xgboost(null, x.loc[valid], genus))
        for indices in structural.values():
            largest = max(indices, key=lambda k: configs[k]['n_rounds'])
            state = fit_genus_xgboost(x.loc[itrain], train_y.loc[itrain], genus, configs[largest], seed=seed)
            for k in indices:
                record(k, predict_genus_xgboost(state, x.loc[valid], genus, n_rounds=configs[k]['n_rounds']))
    if not coverage or len(set(coverage)) != len(coverage):
        raise ValueError('Nonempty unique inner validation coverage is required')
    chosen = select_configuration(losses)
    state = fit_genus_xgboost(outer_features.loc[train, columns], train_y, genus, configs[chosen], seed=seed)
    predicted = predict_genus_xgboost(state, outer_features.loc[test, columns], genus)
    return dict(**predicted, state=state, chosen_index=chosen, chosen_config=configs[chosen],
                configs=configs, inner_losses=losses, inner_predictions=pd.DataFrame(validation_rows),
                inner_audit=audit, n_inner_validation=len(coverage), test_ids=test)


def manual_boosted_prediction(state, test_x, genus):
    """Traverse dumped trees and add their leaves; no Booster prediction API.

    Leaves already include learning-rate shrinkage. The fitted base_score is
    fixed to zero. Float32 accumulation matches the CPU predictor's arithmetic.
    """
    centered, baseline = prediction_coordinates(state, test_x, genus)
    if state['booster'] is None:
        return baseline.copy()
    trees = [json.loads(text) for text in state['booster'].get_dump(dump_format='json')]
    names = {name: k for k, name in enumerate(state['columns'])}
    centered = centered.astype(np.float32)
    correction = np.zeros(len(centered), dtype=np.float32)
    for tree in trees:
        for i, row in enumerate(centered):
            node = tree
            while 'leaf' not in node:
                column = names[node['split']]
                next_id = node['yes'] if row[column] < np.float32(node['split_condition']) else node['no']
                node = next(child for child in node['children'] if child['nodeid'] == next_id)
            correction[i] += np.float32(node['leaf'])
    return baseline+correction.astype(float)
