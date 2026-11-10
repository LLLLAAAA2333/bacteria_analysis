"""Scientific contracts for the new decoding direction, using synthetic data."""
import unittest

import numpy as np
import pandas as pd

from poster_analysis import neural_decoding as nd


class NeuralDecodingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261017)
        self.x = rng.normal(size=(18, 14))
        self.y = rng.normal(size=(18, 4))
        self.genus = np.repeat(['a', 'b', 'c', 'd', 'e', 'f'], 3)
        self.q = np.array([.25] * 4)

    def test_family_weights_and_neural_decomposition(self):
        np.testing.assert_allclose(nd.balanced_weights(['a', 'a', 'b']), [.25, .25, .5])
        a = self.x[:, :13]
        f = nd.make_features(a)
        np.testing.assert_allclose(f[:, :13] * f[:, 13, None], a)
        np.testing.assert_allclose(np.linalg.norm(f[:, :13], axis=1), 1.)

    def test_weighted_ridge_matches_augmented_least_squares(self):
        train, test = np.arange(15), np.arange(15, 18)
        alpha = .17
        fit = nd.ridge_path(self.x[train], self.y[train], self.x[test],
                            self.genus[train], [alpha, np.inf])
        xm, xs, _, _ = nd.training_scale(self.x[train], self.genus[train])
        ym, ys, _, _ = nd.training_scale(self.y[train], self.genus[train])
        z = (self.x[train] - xm) / xs
        zy = (self.y[train] - ym) / ys
        w = nd.balanced_weights(self.genus[train])
        design = np.vstack([np.sqrt(w)[:, None] * z, np.sqrt(alpha) * np.eye(14)])
        target = np.vstack([np.sqrt(w)[:, None] * zy, np.zeros((14, 4))])
        coefficient = np.linalg.lstsq(design, target, rcond=None)[0]
        expected = ((self.x[test] - xm) / xs @ coefficient) * ys + ym
        np.testing.assert_allclose(fit['prediction'][0], expected, atol=2e-13)
        np.testing.assert_allclose(fit['prediction'][1], np.tile(ym, (3, 1)), atol=1e-14)

    def test_genus_intercepts_are_not_penalized(self):
        train, test = np.array([i for i in range(18) if i % 3 != 2]), np.arange(2, 18, 3)
        alpha = .3
        g = self.genus[train]
        fit = nd.ridge_path(self.x[train], self.y[train], self.x[test], g,
                            [alpha, np.inf], conditional=True, test_genus=self.genus[test])
        xm, xs, _, _ = nd.training_scale(self.x[train], g)
        ym, ys, _, _ = nd.training_scale(self.y[train], g)
        labels = np.unique(g)
        dummy = (g[:, None] == labels[None]).astype(float)
        z = np.c_[dummy, (self.x[train] - xm) / xs]
        zy = (self.y[train] - ym) / ys
        w = nd.balanced_weights(g)
        penalty = np.diag(np.r_[np.zeros(len(labels)), np.full(14, np.sqrt(alpha))])
        coefficient = np.linalg.lstsq(np.vstack([np.sqrt(w)[:, None] * z, penalty]),
            np.vstack([np.sqrt(w)[:, None] * zy, np.zeros((len(labels) + 14, 4))]), rcond=None)[0]
        ztest = np.c_[(self.genus[test, None] == labels[None]).astype(float),
                       (self.x[test] - xm) / xs]
        np.testing.assert_allclose(fit['prediction'][0], (ztest @ coefficient) * ys + ym, atol=2e-13)
        means = np.stack([self.y[train][g == label].mean(axis=0) for label in self.genus[test]])
        np.testing.assert_allclose(fit['prediction'][1], means, atol=1e-14)
        with self.assertRaises(ValueError):
            nd.ridge_path(self.x[train], self.y[train], self.x[test], g, [alpha],
                          conditional=True, test_genus=np.repeat('unseen', len(test)))

    def test_animal_identity_includes_date_and_purge_uses_all_members(self):
        frame = pd.DataFrame({'sample_id': ['s1', 's2', 's3', 's3'],
            'date': ['d1', 'd2', 'd1', 'd2'], 'worm_key': ['w1', 'w1', 'w1', 'w2']})
        _, animals, _ = nd.source_membership(frame, ['s1', 's2', 's3'])
        self.assertFalse(animals[0] & animals[1])
        np.testing.assert_array_equal(nd.purge_shared_animals([0, 1], [2], animals), [1])

    def test_nested_selection_ignores_outer_targets_and_reconstructs(self):
        train, test = np.arange(15), np.arange(15, 18)
        y = self.y.copy()
        before = nd.fit_fold(self.x[train], y[train], self.genus[train], self.x[test],
            self.genus[test], self.q, by_genus=True, lambdas=[.01, .1, 1., np.inf])
        y[test] += 1e6
        after = nd.fit_fold(self.x[train], y[train], self.genus[train], self.x[test],
            self.genus[test], self.q, by_genus=True, lambdas=[.01, .1, 1., np.inf])
        self.assertEqual(before[1], after[1])
        for name, fit in before[0].items():
            np.testing.assert_array_equal(fit['prediction'], after[0][name]['prediction'])
            expected = self.x[test][:, nd.INPUT_COLUMNS[name]] @ fit['coefficient'][0] + fit['intercept'][0]
            np.testing.assert_allclose(expected, fit['prediction'][0], atol=1e-13)

    def test_purging_applies_to_inner_training(self):
        animals = [{f'animal_{i // 2}'} for i in range(18)]
        dates = [{f'date_{i // 6}'} for i in range(18)]
        fit, _, audit = nd.fit_fold(self.x, self.y, self.genus, self.x[:1],
            self.genus[:1], self.q, by_genus=True, models=['combined'],
            animals=animals, dates=dates, purge=True, lambdas=[.1, 1.])
        self.assertTrue(all(a['n_shared_animals'] == 0 for a in audit))
        self.assertTrue(any(a['n_purged'] > 0 for a in audit))
        self.assertTrue(np.isfinite(fit['combined']['prediction']).all())

    def test_constant_training_target_is_preserved(self):
        y = self.y.copy()
        y[:, 0] = 7.
        fit = nd.ridge_path(self.x[:15], y[:15], self.x[15:], self.genus[:15], [.1])
        self.assertTrue(fit['y_constant'][0])
        self.assertEqual(fit['y_scale'][0], 1.)
        np.testing.assert_allclose(fit['prediction'][0, :, 0], 7.)

    def test_error_gain_is_ratio_of_pooled_errors(self):
        rows = []
        for strain, genus, value, error in [('s1', 'g1', 2., 1.), ('s2', 'g2', 1., np.sqrt(2))]:
            for annotation, sign in [('a', 1), ('b', -1)]:
                rows.append(dict(scheme=nd.SCHEMES[0], fold_id=genus, strain=strain, genus=genus,
                    annotation=annotation, observed=sign * value, training_mean=0.,
                    combined=sign * (value - error), scale=1., centered_scale=1.))
        metadata = pd.DataFrame({'family': ['f1', 'f2']}, index=['a', 'b'])
        result = nd.summarize_predictions(pd.DataFrame(rows), metadata)
        row = result['overall'].query('model == "combined" and space == "reported_log2" and weighting == "genus_equal"').iloc[0]
        self.assertAlmostEqual(row.gain_over_mean, .4)


if __name__ == '__main__':
    unittest.main()
