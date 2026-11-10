"""Tests for raw-amplitude Ridge objective, fold isolation and pooled scoring."""
import json
import unittest

import numpy as np
import pandas as pd

from poster_analysis import chemical_amplitude_ridge as cr
from poster_analysis.independent_global_score import fit_global_score


class ChemicalAmplitudeRidgeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261017)
        ids = [f's{i}' for i in range(18)]
        self.x = pd.DataFrame(rng.normal(size=(18, 7)), index=ids,
                              columns=[f'c{i}' for i in range(7)])
        self.y = pd.DataFrame(rng.normal(size=(18, 13)), index=ids,
                              columns=[f'n{i}' for i in range(13)])
        self.metadata = pd.DataFrame({'family': ['f0', 'f0', 'f1', 'f2', 'f3', 'f4', 'f5']},
                                      index=self.x.columns)
        self.genus = np.repeat(['g0', 'g1', 'g2', 'g3', 'g4', 'g5'], 3)
        self.animals = [{f'animal_{i // 2}'} for i in range(18)]
        self.dates = [{f'date_{i // 6}'} for i in range(18)]
        self.test = self.x.iloc[:2].copy().set_axis(['test0', 'test1'])

    def fit(self, **kwargs):
        return cr.fit_outer_fold(self.x, self.y, self.metadata, self.genus,
            kwargs.pop('log_test', self.test), self.animals, self.dates,
            lambdas=[.01, .1, 1., np.inf], **kwargs)

    def test_raw_ridge_matches_augmented_least_squares(self):
        x, y, test = self.x.to_numpy(), self.y.to_numpy(), self.test.to_numpy()
        alpha = .17
        result = cr.ridge_path(x, y, test, [alpha, np.inf])
        design = np.c_[np.ones(len(x)), x]
        penalty = np.diag(np.r_[0., np.repeat(np.sqrt(len(x) * alpha), x.shape[1])])
        target = np.vstack([y, np.zeros((x.shape[1] + 1, y.shape[1]))])
        coef = np.linalg.lstsq(np.vstack([design, penalty]), target, rcond=None)[0]
        np.testing.assert_allclose(result['prediction'][0], np.c_[np.ones(len(test)), test] @ coef,
                                   atol=2e-13)
        np.testing.assert_array_equal(result['coefficient'][1], np.zeros((7, 13)))
        np.testing.assert_allclose(result['prediction'][1], np.tile(y.mean(axis=0), (2, 1)))

    def test_amplitude_units_and_constant_coordinates_are_preserved(self):
        y = self.y.to_numpy()
        y[:, 0] = 4.7
        result = cr.ridge_path(self.x, y, self.test, [.1])
        scaled_y = y.copy()
        scaled_y[:, 1] *= 50.
        scaled = cr.ridge_path(self.x, scaled_y, self.test, [.1])
        np.testing.assert_allclose(result['prediction'][0, :, 0], 4.7, atol=1e-13)
        np.testing.assert_allclose(scaled['prediction'][0, :, 1],
                                   50. * result['prediction'][0, :, 1], atol=1e-12)
        np.testing.assert_allclose(scaled['prediction'][0, :, 2:], result['prediction'][0, :, 2:])

    def test_no_extra_family_scaling_and_no_outer_test_preprocessing(self):
        before = self.fit()
        after = self.fit(log_test=self.test * 1e5 + 1e6)
        self.assertEqual(before['lambda_selected'], after['lambda_selected'])
        pd.testing.assert_frame_equal(before['tuning'], after['tuning'])
        for key in before['parameters']:
            np.testing.assert_array_equal(before['parameters'][key], after['parameters'][key])
        chemical = fit_global_score(self.x, self.metadata)
        expected = cr.ridge_path(chemical['family_scores'], self.y,
            chemical['family_scores'].iloc[:2], [before['lambda_selected']])
        np.testing.assert_allclose(before['parameters']['coefficient'], expected['coefficient'][0])
        # Two annotations in f0 contribute their mean, retaining reduced family variance.
        z = (self.x - self.x.mean()) / self.x.std(ddof=1)
        np.testing.assert_allclose(chemical['family_scores'].f0, z[['c0', 'c1']].mean(axis=1))
        self.assertEqual(before['parameters']['coefficient'].shape, (6, 13))

    def test_each_inner_scale_excludes_validation_and_purges_animals(self):
        fit = self.fit(purge=True)
        self.assertTrue(fit['inner_audit'].n_shared_animals.eq(0).all())
        self.assertTrue(fit['inner_audit'].n_purged.gt(0).any())
        seen = []
        for i, row in fit['inner_audit'].iterrows():
            train, val = json.loads(row.train_ids_json), json.loads(row.validation_ids_json)
            seen.extend(val)
            self.assertFalse(set(train) & set(val))
            np.testing.assert_allclose(fit['inner_chemical_mean'][i], self.x.loc[train].mean())
            np.testing.assert_allclose(fit['inner_chemical_sd'][i], self.x.loc[train].std(ddof=1))
            train_genus = {self.genus[self.x.index.get_loc(s)] for s in train}
            val_genus = {self.genus[self.x.index.get_loc(s)] for s in val}
            self.assertFalse(train_genus & val_genus)
        self.assertCountEqual(seen, self.x.index)
        np.testing.assert_allclose(fit['inner_sse'].sum(axis=0), fit['tuning'].inner_sse)
        np.testing.assert_allclose(fit['tuning'].inner_mse, fit['inner_sse'].sum(axis=0) / self.y.size)

    def test_nested_outer_coverage_and_no_outer_target_in_fit(self):
        result = cr.run_validation(self.x, self.y, self.metadata,
            pd.Series(self.genus, index=self.x.index), self.animals, self.dates,
            lambdas=[.1, 1., np.inf])
        self.assertEqual(len(result['predictions']), 2 * 18 * 13)
        self.assertTrue(result['folds'].query('scheme == @cr.SCHEMES[1]').n_shared_animals.eq(0).all())
        # Changing an entire outer test genus cannot affect that fold's selection or predictions.
        changed_y = self.y.copy()
        changed_y.iloc[:3] += 1e6
        original = cr.fit_outer_fold(self.x.iloc[3:], self.y.iloc[3:], self.metadata,
            self.genus[3:], self.x.iloc[:3], self.animals[3:], self.dates[3:], lambdas=[.1, 1.])
        changed = cr.fit_outer_fold(self.x.iloc[3:], changed_y.iloc[3:], self.metadata,
            self.genus[3:], self.x.iloc[:3], self.animals[3:], self.dates[3:], lambdas=[.1, 1.])
        self.assertEqual(original['lambda_selected'], changed['lambda_selected'])
        for model in cr.MODELS:
            np.testing.assert_allclose(original['predictions'][model], changed['predictions'][model],
                                       rtol=0., atol=1e-12)

    def test_error_reduction_uses_pooled_sse_and_genus_weights(self):
        rows = []
        for strain, genus, baseline, error in [('s1', 'g1', 2., 1.), ('s2', 'g1', 1., 2.),
                                               ('s3', 'g2', 3., 1.)]:
            for neuron in ['n1', 'n2']:
                rows.append(dict(scheme='test', strain=strain, genus=genus, neuron=neuron,
                    observed=baseline, training_mean=0., PC1=baseline-error,
                    PC2=baseline-error, ridge=baseline-error, **{'global': baseline-error}))
        result = cr.summarize_predictions(pd.DataFrame(rows))
        row = result['overall'].query('model == "ridge" and weighting == "strain_equal"').iloc[0]
        self.assertAlmostEqual(row.gain_over_mean, 1. - 6. / 14.)
        row = result['overall'].query('model == "ridge" and weighting == "genus_equal"').iloc[0]
        self.assertAlmostEqual(row.gain_over_mean, 1. - 1.75 / 5.75)
        for level in ['neuron', 'genus', 'strain']:
            contributions = result[level + '_performance'].query('model == "ridge"')
            self.assertAlmostEqual(contributions.benefit.sum(), 16.)


if __name__ == '__main__':
    unittest.main()
