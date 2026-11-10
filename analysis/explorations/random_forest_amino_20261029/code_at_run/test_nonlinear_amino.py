from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'poster/src'))
from poster_analysis.nonlinear_amino import (
    forest_grid, fit_genus_forest, predict_genus_forest, fit_nested_forest,
    training_coordinates, manual_tree_prediction, select_configuration)


def example():
    ids = pd.Index([f's{i}' for i in range(24)])
    genus = pd.Series(np.tile(['a', 'b'], 12), index=ids)
    a = np.tile([-2., -1., 0., 1., 2., 3.], 4)
    x = pd.DataFrame({'ADF': a + genus.map({'a': 10., 'b': -20.}).to_numpy()}, index=ids)
    y = pd.Series(a ** 2 + genus.map({'a': 100., 'b': -70.}).to_numpy(), index=ids)
    train, test = ids[:18].tolist(), ids[18:].tolist()
    splits, cache = [], {}
    for k in range(3):
        valid = train[k*6:(k+1)*6]
        itrain = [s for s in train if s not in valid]
        splits.append(dict(fold=str(k), train=itrain, test=valid))
        cache[tuple(sorted(itrain))] = x.copy()
    return x, y, genus, train, test, splits, cache


class ForestTests(unittest.TestCase):
    def test_training_centering_and_genus_shift(self):
        x, y, g, train, test, _, _ = example()
        c = training_coordinates(x.loc[train], y.loc[train], g)
        for label in ['a', 'b']:
            mask = g.loc[train].eq(label).to_numpy()
            np.testing.assert_allclose(c['zx'][mask].mean(axis=0), 0, atol=1e-14)
            np.testing.assert_allclose(c['zy'][mask].mean(), 0, atol=1e-14)
        config = forest_grid(1)[-1]
        fit = fit_genus_forest(x.loc[train], y.loc[train], g, config, n_estimators=20, seed=7)
        changed_y = y + g.map({'a': 500., 'b': -200.})
        shifted = fit_genus_forest(x.loc[train], changed_y.loc[train], g, config, n_estimators=20, seed=7)
        p = predict_genus_forest(fit, x.loc[test], g)
        q = predict_genus_forest(shifted, x.loc[test], g)
        np.testing.assert_allclose(p['correction'], q['correction'], atol=1e-12)
        np.testing.assert_allclose(q['prediction']-p['prediction'], g.loc[test].map({'a': 500., 'b': -200.}))

    def test_null_fallback_and_unknown_genus(self):
        x, y, g, train, test, splits, cache = example()
        constant = g.map({'a': 3., 'b': -4.})
        fit = fit_nested_forest(constant.loc[train], g, x, test, splits, cache, ['ADF'],
                                configs=forest_grid(1)[:2], n_estimators=5)
        self.assertEqual(fit['chosen_config']['config_id'], 'baseline')
        np.testing.assert_allclose(fit['prediction'], constant.loc[test])
        changed = g.copy(); changed.loc[test[0]] = 'unseen'
        with self.assertRaisesRegex(ValueError, 'training representative'):
            predict_genus_forest(fit['state'], x.loc[test], changed)

    def test_outer_targets_are_not_accessed_and_inner_cache_is_used(self):
        x, y, g, train, test, splits, cache = example()
        configs = [forest_grid(1)[0], forest_grid(1)[-1]]
        first = fit_nested_forest(y.loc[train], g, x, test, splits, cache, ['ADF'], configs=configs, n_estimators=15)
        # Changing outer-test features cannot affect the inner losses or selection.
        different_x = x.copy(); different_x.loc[test, 'ADF'] += 1000
        second = fit_nested_forest(y.loc[train], g, different_x, test, splits, cache, ['ADF'], configs=configs, n_estimators=15)
        np.testing.assert_array_equal(first['inner_losses'], second['inner_losses'])
        self.assertEqual(first['chosen_index'], second['chosen_index'])
        # Replacing fold-local features changes validation losses, while outer
        # features remain fixed: tuning must actually use those inner caches.
        constant_cache = {k: pd.DataFrame(0., index=v.index, columns=v.columns) for k, v in cache.items()}
        third = fit_nested_forest(y.loc[train], g, x, test, splits, constant_cache, ['ADF'], configs=configs, n_estimators=15)
        self.assertFalse(np.allclose(first['inner_losses'][1:], third['inner_losses'][1:]))

    def test_reject_split_leakage_and_missing_cache(self):
        x, y, g, train, test, splits, cache = example()
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            fit_nested_forest(y.loc[train], g, x, [train[0]], splits, cache, ['ADF'])
        with self.assertRaisesRegex(ValueError, 'fold-local'):
            fit_nested_forest(y.loc[train], g, x, test, splits, {}, ['ADF'])
        broken = [dict(splits[0], train=train)]
        with self.assertRaisesRegex(ValueError, 'partition'):
            fit_nested_forest(y.loc[train], g, x, test, broken, cache, ['ADF'])

    def test_tree_traversal_and_training_residual_bounds(self):
        x, y, g, train, test, _, _ = example()
        state = fit_genus_forest(x.loc[train], y.loc[train], g, forest_grid(1)[-1], n_estimators=25, seed=6)
        predicted = predict_genus_forest(state, x.loc[test], g)
        np.testing.assert_allclose(manual_tree_prediction(state, x.loc[test], g), predicted['prediction'], atol=1e-12)
        lo, hi = state['residual_range']
        self.assertTrue(np.all((predicted['correction'] >= lo) & (predicted['correction'] <= hi)))

    def test_tie_breaking_and_grid(self):
        self.assertEqual(select_configuration([2., 2.+1e-13, 4.]), 0)
        self.assertEqual(select_configuration([3., 2., 2.]), 1)
        self.assertEqual(len(forest_grid(1)), 7)
        self.assertEqual(len(forest_grid(13)), 13)


if __name__ == '__main__':
    unittest.main()
