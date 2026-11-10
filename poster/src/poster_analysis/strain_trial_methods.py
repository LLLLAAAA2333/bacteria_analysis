"""Compare supervised classifiers on trials, with whole-animal validation.

Notebook-callable functions; import performs no analysis. A trial is one
date/worm/segment stimulus, with measured neuron-class curves (13 x 40 s,
delta-F/F0); missing neurons stay NaN until train-only mean imputation.
"""
from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import strain_identification as si
from . import strain_identification_optimization as previous

SEED = 20261107
FEATURES = {'amplitude': 13, 'bins5': 104, 'full': 520}
FAMILIES = {
    'observed_lda': ('Observed LDA', '观测坐标LDA'),
    'lda': ('Shrinkage LDA', '均值填补LDA'),
    'ridge': ('Ridge', '岭分类器'),
    'logistic': ('Logistic regression', '逻辑回归'),
    'linear_svm': ('Linear SVM', '线性支持向量机'),
    'rbf_svm': ('RBF SVM', '非线性支持向量机'),
    'centroid': ('Nearest centroid', '最近中心'),
    'knn': ('Nearest neighbors', '近邻分类'),
    'naive_bayes': ('Gaussian naive Bayes', '高斯朴素贝叶斯'),
    'qda': ('Regularized QDA', '正则化QDA'),
    'tree': ('Decision tree', '决策树'),
    'forest': ('Random forest', '随机森林'),
    'extra_trees': ('Extra Trees', '极端随机树'),
    'hist_boost': ('Histogram boosting', '直方图梯度提升'),
    'xgboost': ('XGBoost', 'XGBoost'),
    'mlp': ('Neural network', '小型神经网络'),
}


def candidate_grid():
    """Cross the same classifier settings with all three input representations."""
    parameters = {
        'observed_lda': [dict(shrinkage=s) for s in ('auto', .5, .9)],
        'lda': [dict(shrinkage=s) for s in ('auto', .5, .9)],
        'ridge': [dict(alpha=v) for v in (1., 100.)],
        'logistic': [dict(C=v) for v in (.1, 10.)],
        'linear_svm': [dict(C=v) for v in (.1, 10.)],
        'rbf_svm': [dict(C=v) for v in (1., 100.)],
        'centroid': [{}],
        'knn': [dict(n_neighbors=k) for k in (1, 3, 7)],
        'naive_bayes': [dict(var_smoothing=v) for v in (1e-4, .1)],
        'qda': [dict(shrinkage=v) for v in (.5, .9)],
        'tree': [dict(min_samples_leaf=v) for v in (1, 4)],
        'forest': [dict(max_features=v) for v in ('sqrt', .5)],
        'extra_trees': [dict(max_features=v) for v in ('sqrt', .5)],
        'hist_boost': [dict(max_leaf_nodes=v) for v in (7, 15)],
        'xgboost': [dict(max_depth=v) for v in (2, 4)],
        'mlp': [dict(hidden_layer_sizes=h, alpha=a) for h, a in [((64,), .1), ((64, 32), 1.)]],
    }
    grid = []
    for family in FAMILIES:
        for feature in FEATURES:
            for number, params in enumerate(parameters[family]):
                grid.append(dict(family=family, feature=feature, params=params,
                    candidate=f'{family}__{feature}__{number}', order=len(grid)))
    return grid


def load_trials(root):
    """Align neurons by their real stimulus ID; reproduce the saved animal means."""
    root = Path(root)
    means, animal_meta, inputs = si.load_inputs(root)
    path = root / 'reports/population/exploration_20260929/tables/trial_curves.parquet'
    design_path = path.with_name('trial_design.csv')
    frame = pd.read_parquet(path).reset_index()
    keys = ['sample_id', 'date', 'worm_key', 'segment_index']
    for key in keys[:3]:
        frame[key] = frame[key].astype(str)
    frame['segment_index'] = frame.segment_index.astype(int)
    assert not frame.duplicated(keys + ['neuron_class']).any()
    meta = frame[keys].drop_duplicates().sort_values(['date', 'worm_key', 'segment_index']).reset_index(drop=True)
    assert not meta.duplicated(['date', 'worm_key', 'segment_index']).any()
    design = pd.read_csv(design_path, dtype={k: str for k in keys[:3]})
    assert set(map(tuple, meta[keys].to_numpy())) == set(map(tuple, design[keys].to_numpy()))
    lookup = {tuple(row): i for i, row in enumerate(meta[keys].to_numpy())}
    rows = np.array([lookup[tuple(row)] for row in frame[keys].to_numpy()])
    cells = {name: j for j, name in enumerate(si.NEURON_ORDER)}
    cols = frame.neuron_class.map(cells).to_numpy()
    raw = np.full((len(meta), len(cells), 40), np.nan)
    values = frame[[str(t) for t in range(40)]].to_numpy(float)
    assert np.isfinite(values).all()
    raw[rows, cols] = values
    meta['record_id'] = np.arange(len(meta))  # IDs in this trial dataset only.
    meta['animal_id'] = meta.date + '|' + meta.worm_key
    amap = animal_meta.set_index(keys[:3]).record_id.to_dict()
    meta['animal_record_id'] = [amap[tuple(row)] for row in meta[keys[:3]].to_numpy()]
    meta['genus'] = meta.sample_id.map(animal_meta.groupby('sample_id').genus.first())
    meta['n_neurons'] = np.isfinite(raw).all(axis=2).sum(axis=1)
    assert meta.n_neurons.gt(0).all()
    reconstructed = np.stack([si.finite_mean(raw[meta.animal_record_id.eq(i)]) for i in range(len(means))])
    np.testing.assert_allclose(reconstructed, means, rtol=1e-12, atol=1e-12, equal_nan=True)
    for name, filename in [('trial_curves', path), ('trial_design', design_path)]:
        inputs[name] = dict(path=str(filename), sha256=si.sha256(filename))
    return raw, meta, inputs


def features(raw, templates=None):
    """Keep response magnitude: 5-s means, 1-s samples, optional signed amplitudes.

    Templates, when provided, must have been learned from training animals only.
    Projection uses no test label. No per-trial RMS normalization is applied.
    """
    bins = raw.reshape(len(raw), 13, 8, 5).mean(axis=-1).reshape(len(raw), 104)
    result = {'bins5': bins, 'full': raw.reshape(len(raw), 520)}
    if templates is not None:
        result['amplitude'] = si.make_features(raw, templates)['amplitude']
    return result


def fit_trial_templates(raw, meta, train):
    """Learn the existing temporal template on TRAINING animal averages only.

    Repeated trials first average within animal/source. Passing unaggregated
    trials to the older animal-level template function would overwrite repeats.
    This aggregation is for template estimation; classifiers still fit trials.
    """
    groups = meta.iloc[np.asarray(train)].groupby(['sample_id', 'date', 'animal_id'], sort=True)
    averages, rows = [], []
    for (source, date, animal), group in groups:
        averages.append(si.finite_mean(raw[group.index.to_numpy()]))
        rows.append(dict(sample_id=source, date=date, animal_id=animal))
    animal_meta = pd.DataFrame(rows)
    return si.fit_templates(np.stack(averages), animal_meta, np.arange(len(rows)))


def model_keys():
    return ([f'{family}__{feature}' for family in FAMILIES for feature in FEATURES]
            + [f'select_{feature}' for feature in FEATURES] + ['all_methods'])


def metric_weights(meta):
    """Trials -> animal/source -> source/date -> source: equal mass at each level."""
    trial_counts = meta.groupby(['sample_id', 'date', 'animal_id']).size()
    animal_counts = meta.groupby(['sample_id', 'date']).animal_id.nunique()
    date_counts = meta.groupby('sample_id').date.nunique()
    w = np.array([1. / (trial_counts.loc[(s, d, a)] * animal_counts.loc[(s, d)] * date_counts[s] * len(date_counts))
                  for s, d, a in zip(meta.sample_id, meta.date, meta.animal_id)])
    assert np.isclose(w.sum(), 1.)
    return w


def make_estimator(spec, n_classes, seed):
    p, family = spec['params'], spec['family']
    priors = np.full(n_classes, 1. / n_classes)
    if family == 'lda':
        return LinearDiscriminantAnalysis(solver='lsqr', priors=priors, **p)
    if family == 'ridge':
        return RidgeClassifier(solver='cholesky', class_weight='balanced', **p)
    if family == 'logistic':
        return LogisticRegression(solver='lbfgs', max_iter=1500, tol=1e-5, class_weight='balanced', **p)
    if family == 'linear_svm':
        return SVC(kernel='linear', class_weight='balanced', decision_function_shape='ovr', **p)
    if family == 'rbf_svm':
        return SVC(kernel='rbf', gamma='scale', class_weight='balanced', decision_function_shape='ovr', **p)
    if family == 'knn':
        return KNeighborsClassifier(weights='distance', algorithm='brute', n_jobs=1, **p)
    if family == 'naive_bayes':
        return GaussianNB(priors=priors, **p)
    if family == 'qda':
        return QuadraticDiscriminantAnalysis(solver='eigen', reg_param=1e-6, priors=priors, **p)
    if family == 'tree':
        return DecisionTreeClassifier(class_weight='balanced', random_state=seed, **p)
    if family == 'forest':
        return RandomForestClassifier(n_estimators=160, min_samples_leaf=1,
            class_weight='balanced_subsample', n_jobs=1, random_state=seed, **p)
    if family == 'extra_trees':
        return ExtraTreesClassifier(n_estimators=160, min_samples_leaf=1,
            class_weight='balanced', n_jobs=1, random_state=seed, **p)
    if family == 'hist_boost':
        return HistGradientBoostingClassifier(max_iter=50, learning_rate=.1, min_samples_leaf=3,
            l2_regularization=1., early_stopping=False, class_weight='balanced', random_state=seed, **p)
    if family == 'xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=60, learning_rate=.1, min_child_weight=1.,
            reg_lambda=1., subsample=1., colsample_bytree=1., tree_method='hist', max_bin=64,
            objective='multi:softprob', num_class=n_classes, eval_metric='mlogloss',
            n_jobs=1, random_state=seed, verbosity=0, **p)
    if family == 'mlp':
        return MLPClassifier(solver='lbfgs', max_iter=1200, max_fun=30000, tol=1e-4,
                             early_stopping=False, random_state=seed, **p)
    raise ValueError(f'No sklearn estimator for {family}')


def fit_model(x, labels, spec, seed=SEED):
    """Use every training trial. Scaling/imputation never see test observations.

    Standard family-specific balancing: uniform class priors in Gaussian
    classifiers, balanced loss where supported. Trials within a training animal
    are not reweighted; this is retained explicitly as a limitation. Selection
    and evaluation always give animals equal mass within each source/date.
    """
    labels = np.asarray(labels, str)
    classes, encoded, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if spec['family'] == 'observed_lda':
        previous_spec = dict(method='observed', parameter=spec['params']['shrinkage'], feature=spec['feature'])
        old = previous.fit_model(x, labels, previous_spec)
        return dict(spec=spec, classes=classes, observed_state=old, warnings=old['warnings'])
    z, mean, scale = si.training_transform(x, labels)
    z = np.nan_to_num(z, nan=0.)
    state = dict(spec=spec, classes=classes, mean=mean, scale=scale, warnings=[])
    if spec['family'] == 'centroid':
        state['centroids'] = np.stack([z[encoded == j].mean(axis=0) for j in range(len(classes))])
        return state
    estimator = make_estimator(spec, len(classes), seed)
    weights = len(labels) / (len(classes) * counts[encoded])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if spec['family'] == 'xgboost':
            estimator.fit(z, encoded, sample_weight=weights)
        elif spec['family'] == 'mlp':
            estimator.fit(z, labels, sample_weight=weights)
        else:
            estimator.fit(z, labels)
    state['warnings'] = sorted(set(str(w.message) for w in caught))
    state['estimator'] = estimator
    if spec['family'] != 'xgboost':
        assert np.array_equal(estimator.classes_, classes)
    return state


def score_model(state, x):
    family = state['spec']['family']
    if family == 'observed_lda':
        score = previous.score_model(state['observed_state'], x)
    else:
        z = np.nan_to_num((x - state['mean']) / state['scale'], nan=0.)
        if family == 'centroid':
            c = state['centroids']
            score = 2 * z @ c.T - (c ** 2).sum(axis=1)[None, :]
        elif family in ('lda', 'ridge', 'logistic', 'linear_svm', 'rbf_svm', 'qda'):
            score = state['estimator'].decision_function(z)
            if score.ndim == 1:
                score = np.c_[-score, score]
        else:
            score = state['estimator'].predict_proba(z)
    assert score.shape == (len(x), len(state['classes'])) and np.isfinite(score).all()
    return score


def rank_predictions(score, classes, labels):
    """One reproducible answer: score descending, ties within 1e-10 by source ID.

    Same rule in tuning and final evaluation. Retain tie counts and the
    fractional expected Top-1 as a sensitivity, rather than hiding ties.
    """
    classes, labels = np.asarray(classes), np.asarray(labels)
    assert np.array_equal(classes, np.sort(classes))
    top = np.isclose(score, score.max(axis=1)[:, None], atol=1e-10, rtol=0.)
    winners = np.argmax(top, axis=1)
    # Scores rarely tie except discrete models. Group ties explicitly for top-5.
    ordered = np.argsort(-score, axis=1, kind='stable')
    for i, order in enumerate(ordered):
        start = 0
        while start < min(5, len(order)):
            end = start + 1
            while end < len(order) and abs(score[i, order[start]] - score[i, order[end]]) <= 1e-10:
                end += 1
            order[start:end] = np.sort(order[start:end])
            start = end
    target = np.searchsorted(classes, labels)
    assert np.array_equal(classes[target], labels)
    return pd.DataFrame(dict(predicted=classes[winners], correct=(classes[winners] == labels).astype(int),
        top5=np.any(ordered[:, :5] == target[:, None], axis=1).astype(int), n_top_ties=top.sum(axis=1),
        expected_top1=top[np.arange(len(labels)), target] / top.sum(axis=1)))


def summarize(predictions):
    columns = ['correct', 'top5', 'expected_top1']
    # Equal trial weight within an animal/source, then equal animal/date/source.
    animal = predictions.groupby(['model', 'sample_id', 'date', 'animal_id'])[columns].mean()
    condition = animal.groupby(['model', 'sample_id', 'date'])[columns].mean()
    source = condition.groupby(['model', 'sample_id'])[columns].mean()
    overall = source.groupby('model')[columns].mean()
    micro = predictions.groupby('model').agg(n_predictions=('correct', 'size'),
        n_correct=('correct', 'sum'), micro_accuracy=('correct', 'mean'),
        tied_predictions=('n_top_ties', lambda x: int((x > 1).sum())))
    return overall.join(micro).reset_index(), source.reset_index(), animal.reset_index()


def run_fold(raw, meta, fold, train, test, output, seed=SEED):
    """Matched outer/inner animal splits for 16 families x 3 representations."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    grid = candidate_grid()
    labels = meta.sample_id.to_numpy()
    train, test = np.asarray(train), np.asarray(test)
    audits = [dict(level='outer', fold=fold, inner_fold=-1, **si.split_audit(meta, train, test))]
    tf = features(raw)
    template_arrays, template_audit = {}, []
    positions = {record: i for i, record in enumerate(train)}
    inner_correct = np.zeros((len(train), len(grid)), dtype=np.uint8)
    seen = np.zeros(len(train), dtype=int)
    log = []
    for inner, fit, validation in previous.inner_splits(meta, train, seed=seed + fold):
        audits.append(dict(level='inner', fold=fold, inner_fold=inner, **si.split_audit(meta, fit, validation)))
        templates, detail = fit_trial_templates(raw, meta, fit)
        template_arrays[f'inner_{inner}'] = templates
        template_audit.append(dict(stage='inner', inner=inner, **detail))
        tf['amplitude'] = features(raw, templates)['amplitude']
        rows = np.array([positions[r] for r in validation])
        seen[rows] += 1
        for j, spec in enumerate(grid):
            if j == 0 or (grid[j - 1]['family'], grid[j - 1]['feature']) != (spec['family'], spec['feature']):
                (output / 'progress.json').write_text(json.dumps(dict(fold=fold, stage='inner',
                    inner=inner, family=spec['family'], feature=spec['feature'], elapsed_seconds=time.monotonic() - start)))
            tick = time.monotonic()
            state = fit_model(tf[spec['feature']][fit], labels[fit], spec, seed=seed + fold * 10 + inner)
            score = score_model(state, tf[spec['feature']][validation])
            tied_best = np.isclose(score, score.max(axis=1)[:, None], atol=1e-10, rtol=0.)
            inner_correct[rows, j] = state['classes'][np.argmax(tied_best, axis=1)] == labels[validation]
            log.append(dict(stage='inner', inner=inner, candidate=spec['candidate'],
                elapsed_seconds=time.monotonic() - tick, warnings=state['warnings']))
            del state
    assert np.all(seen == 1)
    accuracy = metric_weights(meta.iloc[train]) @ inner_correct
    selections = {}
    for model in model_keys():
        if model == 'all_methods':
            eligible = list(range(len(grid)))
        elif model.startswith('select_'):
            feature = model.removeprefix('select_')
            eligible = [i for i, s in enumerate(grid) if s['feature'] == feature]
        else:
            family, feature = model.split('__')
            eligible = [i for i, s in enumerate(grid) if s['family'] == family and s['feature'] == feature]
        best = max(accuracy[eligible])
        selections[model] = min(i for i in eligible if accuracy[i] >= best - 1e-12)
    templates, detail = fit_trial_templates(raw, meta, train)
    template_arrays['outer'] = templates
    template_audit.append(dict(stage='outer', inner=-1, **detail))
    tf['amplitude'] = features(raw, templates)['amplitude']
    predictions, scores = [], {}
    cached = {}
    for model, j in selections.items():
        (output / 'progress.json').write_text(json.dumps(dict(fold=fold, stage='outer',
            model=model, elapsed_seconds=time.monotonic() - start)))
        spec = grid[j]
        if j not in cached:
            tick = time.monotonic()
            state = fit_model(tf[spec['feature']][train], labels[train], spec, seed=seed + fold * 10 + 9)
            score = score_model(state, tf[spec['feature']][test])
            # Forests store a 106-class distribution at every node. Retaining
            # 48 estimators per worker is unnecessary: selectors reuse scores.
            cached[j] = (state['classes'], score)
            log.append(dict(stage='outer', inner=-1, candidate=spec['candidate'],
                elapsed_seconds=time.monotonic() - tick, warnings=state['warnings']))
            del state
        classes, score = cached[j]
        result = pd.concat([meta.iloc[test].reset_index(drop=True), rank_predictions(score, classes, labels[test])], axis=1)
        result['model'], result['fold'], result['candidate'] = model, fold, spec['candidate']
        result['n_candidates'] = len(classes)
        predictions.append(result)
        scores[model] = score
    pd.concat(predictions, ignore_index=True).to_parquet(output / 'predictions.parquet', index=False)
    pd.DataFrame(audits).to_csv(output / 'split_audit.csv', index=False)
    pd.DataFrame([dict(**s, inner_accuracy=float(accuracy[i])) for i, s in enumerate(grid)]).to_json(
        output / 'inner_metrics.json', orient='records', indent=2)
    np.savez_compressed(output / 'scores.npz', records=test, classes=np.sort(np.unique(labels[train])), **scores)
    np.savez_compressed(output / 'inner_predictions.npz', records=train, correct=inner_correct)
    np.savez_compressed(output / 'templates.npz', **template_arrays)
    evidence = dict(fold=fold, held_out=meta.iloc[test].animal_id.iloc[0], selections=selections,
        elapsed_seconds=time.monotonic() - start, fits=log, templates=template_audit)
    (output / 'fold.json').write_text(json.dumps(evidence, indent=2))
    (output / 'progress.json').write_text(json.dumps(dict(fold=fold, stage='completed',
        elapsed_seconds=evidence['elapsed_seconds'])))
    return dict(fold=fold, held_out=evidence['held_out'], seconds=evidence['elapsed_seconds'])
