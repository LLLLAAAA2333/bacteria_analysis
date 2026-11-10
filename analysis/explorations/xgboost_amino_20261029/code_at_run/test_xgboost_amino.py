from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'poster/src'))
from poster_analysis.xgboost_amino import (
    xgboost_grid, fit_genus_xgboost, predict_genus_xgboost,
    fit_nested_xgboost, manual_boosted_prediction)


def example():
    ids = pd.Index([f's{i}' for i in range(24)])
    g = pd.Series(np.tile(['a', 'b'], 12), index=ids)
    a = np.tile([-2., -1., 0., 1., 2., 3.], 4)
    x = pd.DataFrame({'ADF': a+g.map({'a': 10., 'b': -20.}).to_numpy()}, index=ids)
    y = pd.Series(a**2+g.map({'a': 100., 'b': -70.}).to_numpy(), index=ids)
    train, test = ids[:18].tolist(), ids[18:].tolist()
    splits, cache = [], {}
    for k in range(3):
        valid = train[k*6:(k+1)*6]
        itrain = [s for s in train if s not in valid]
        splits.append(dict(fold=str(k), train=itrain, test=valid))
        cache[tuple(sorted(itrain))] = x.copy()
    return x, y, g, train, test, splits, cache


def small_configs():
    base, tree = xgboost_grid()[0], xgboost_grid()[-1]
    return [base, dict(tree, config_id='short', n_rounds=5), dict(tree, config_id='long', n_rounds=20)]


class XGBoostTests(unittest.TestCase):
    def test_prefix_equals_independent_short_fit(self):
        x, y, g, train, test, _, _ = example()
        config = small_configs()[-1]
        long = fit_genus_xgboost(x.loc[train], y.loc[train], g, config, seed=8)
        short = fit_genus_xgboost(x.loc[train], y.loc[train], g, dict(config, n_rounds=5), seed=8)
        a = predict_genus_xgboost(long, x.loc[test], g, n_rounds=5)
        b = predict_genus_xgboost(short, x.loc[test], g)
        np.testing.assert_array_equal(a['prediction'], b['prediction'])
        with self.assertRaisesRegex(ValueError, 'prefix'):
            predict_genus_xgboost(short, x.loc[test], g, n_rounds=21)

    def test_manual_traversal_and_json_reload(self):
        x, y, g, train, test, _, _ = example()
        state = fit_genus_xgboost(x.loc[train], y.loc[train], g, small_configs()[-1], seed=7)
        pred = predict_genus_xgboost(state, x.loc[test], g)['prediction']
        np.testing.assert_allclose(manual_boosted_prediction(state, x.loc[test], g), pred, atol=1e-6, rtol=0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'model.json'
            state['booster'].save_model(path)
            reloaded = xgb.Booster(params={'nthread': 1}, model_file=path)
            other = dict(state, booster=reloaded)
            np.testing.assert_array_equal(predict_genus_xgboost(other, x.loc[test], g)['prediction'], pred)

    def test_training_genus_shifts_and_unknown_genus(self):
        x, y, g, train, test, _, _ = example()
        settings = small_configs()[-1]
        state = fit_genus_xgboost(x.loc[train], y.loc[train], g, settings, seed=9)
        shifted_y = y+g.map({'a': 500., 'b': -200.})
        shifted = fit_genus_xgboost(x.loc[train], shifted_y.loc[train], g, settings, seed=9)
        a = predict_genus_xgboost(state, x.loc[test], g)
        b = predict_genus_xgboost(shifted, x.loc[test], g)
        np.testing.assert_allclose(a['correction'], b['correction'], atol=1e-6, rtol=0)
        np.testing.assert_allclose(b['prediction']-a['prediction'], g.loc[test].map({'a': 500., 'b': -200.}), atol=1e-6)
        wrong = g.copy(); wrong.loc[test[0]] = 'unseen'
        with self.assertRaisesRegex(ValueError, 'training representative'):
            predict_genus_xgboost(state, x.loc[test], wrong)

    def test_baseline_fallback_and_grid_size(self):
        x, _, g, train, test, splits, cache = example()
        constant = g.map({'a': 3., 'b': -4.})
        fitted = fit_nested_xgboost(constant.loc[train], g, x, test, splits, cache, ['ADF'], configs=small_configs())
        self.assertEqual(fitted['chosen_config']['config_id'], 'baseline')
        np.testing.assert_array_equal(fitted['prediction'], constant.loc[test])
        self.assertEqual(len(xgboost_grid()), 37)
        self.assertEqual(sorted({c['n_rounds'] for c in xgboost_grid()}), [0,25,100,400])

    def test_outer_features_cannot_affect_tuning_and_inner_cache_is_used(self):
        x, y, g, train, test, splits, cache = example()
        args = dict(configs=small_configs(), seed=5)
        first = fit_nested_xgboost(y.loc[train], g, x, test, splits, cache, ['ADF'], **args)
        changed = x.copy(); changed.loc[test, 'ADF'] += 1000
        second = fit_nested_xgboost(y.loc[train], g, changed, test, splits, cache, ['ADF'], **args)
        np.testing.assert_array_equal(first['inner_losses'], second['inner_losses'])
        self.assertEqual(first['chosen_index'], second['chosen_index'])
        constant = {k: pd.DataFrame(0., index=v.index, columns=v.columns) for k,v in cache.items()}
        third = fit_nested_xgboost(y.loc[train], g, x, test, splits, constant, ['ADF'], **args)
        self.assertFalse(np.allclose(first['inner_losses'][1:], third['inner_losses'][1:]))

    def test_reject_split_leakage_and_missing_inner_cache(self):
        x, y, g, train, test, splits, cache = example()
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            fit_nested_xgboost(y.loc[train], g, x, [train[0]], splits, cache, ['ADF'])
        with self.assertRaisesRegex(ValueError, 'fold-local'):
            fit_nested_xgboost(y.loc[train], g, x, test, splits, {}, ['ADF'])
        broken = [dict(splits[0], train=train)]
        with self.assertRaisesRegex(ValueError, 'partition'):
            fit_nested_xgboost(y.loc[train], g, x, test, broken, cache, ['ADF'])


if __name__ == '__main__':
    unittest.main()
