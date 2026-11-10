"""Scientific contracts for independent penalties and nonlinear amplitude fits."""
import json
import unittest

import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import rbf_kernel

from poster_analysis import chemical_amplitude_models as cm
from poster_analysis import chemical_amplitude_ridge as previous


class ChemicalAmplitudeModelsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261018)
        self.x = pd.DataFrame(rng.normal(size=(18, 7)), index=[f's{i}' for i in range(18)],
                              columns=[f'c{i}' for i in range(7)])
        self.y = pd.DataFrame(rng.normal(size=(18, 13)), index=self.x.index,
                              columns=[f'n{i}' for i in range(13)])
        self.metadata = pd.DataFrame({'family': ['f0', 'f0', 'f1', 'f2', 'f3', 'f4', 'f5']},
                                      index=self.x.columns)
        self.genus = np.repeat(['g0', 'g1', 'g2', 'g3', 'g4', 'g5'], 3)
        self.animals = [{f'a{i // 2}'} for i in range(18)]
        self.dates = [{f'd{i // 6}'} for i in range(18)]
        self.test = self.x.iloc[:2].copy().set_axis(['test0', 'test1'])
        self.lambdas = np.array([.01, .1, 1., np.inf])

    def fit(self, *, test=None, y=None, purge=False):
        return cm.fit_outer_fold(self.x, self.y if y is None else y, self.metadata, self.genus,
            self.test if test is None else test, self.animals, self.dates, purge=purge,
            lambdas=self.lambdas, multipliers=[.1, 1.])

    def test_rbf_path_matches_independent_centered_sklearn_solve(self):
        x, y, test = self.x.to_numpy(), self.y.to_numpy(), self.test.to_numpy()
        result = cm.rbf_path(x, y, test, self.lambdas, [.1, 1.])
        for i, alpha in enumerate(result['lambdas']):
            if np.isinf(alpha):
                np.testing.assert_array_equal(result['dual'][i], np.zeros_like(y))
                np.testing.assert_allclose(result['prediction'][i], np.tile(y.mean(axis=0), (2, 1)))
                continue
            g = result['kernel_index'][i]
            kernel = rbf_kernel(x, gamma=result['gamma'][g])
            mean, grand = kernel.mean(axis=0), kernel.mean()
            kc = kernel - mean[None] - mean[:, None] + grand
            cross = rbf_kernel(test, x, gamma=result['gamma'][g])
            cross = cross - cross.mean(axis=1)[:, None] - mean[None] + grand
            separate = KernelRidge(alpha=len(x)*alpha, kernel='precomputed').fit(kc, y-y.mean(axis=0))
            np.testing.assert_allclose(result['prediction'][i], separate.predict(cross)+y.mean(axis=0),
                                       rtol=0., atol=2e-11)

    def test_raw_units_offset_and_constant_neuron_are_preserved(self):
        y = self.y.to_numpy().copy()
        y[:, 0] = -3.7
        before = cm.rbf_path(self.x, y, self.test, self.lambdas, [.1])
        after = cm.rbf_path(self.x, 30.*y+4., self.test, self.lambdas, [.1])
        np.testing.assert_allclose(after['prediction'], 30.*before['prediction']+4., atol=2e-11)
        np.testing.assert_allclose(before['prediction'][:, :, 0], -3.7, atol=2e-12)

    def test_per_neuron_choices_and_predeclared_tie_rule(self):
        mse = np.array([[0., 3., 3.], [2., 0., 1.], [4., 1., 0.]])
        np.testing.assert_array_equal(cm.choose_parameters(mse, [.01, 1., np.inf]), [0, 1, 2])
        np.testing.assert_array_equal(cm.choose_parameters(np.ones((3, 2)), [1., 1., 10.], [1., .1, 10.]), [2, 2])
        np.testing.assert_array_equal(cm.choose_parameters(np.ones((2, 1)), [1., 1.], [1., .1]), [1])

    def test_outer_test_chemistry_does_not_enter_any_tuning_or_distance_scale(self):
        before, after = self.fit(), self.fit(test=self.test*1e5+1e6)
        pd.testing.assert_frame_equal(before['selection'], after['selection'])
        pd.testing.assert_frame_equal(before['tuning'], after['tuning'])
        for key in before['parameters']:
            np.testing.assert_allclose(before['parameters'][key], after['parameters'][key], atol=0., rtol=0.)
        np.testing.assert_array_equal(before['inner_distance_scale'], after['inner_distance_scale'])

    def test_neuron_tuning_does_not_depend_on_other_neural_coordinates(self):
        before = self.fit()
        changed_y = self.y.copy()
        changed_y['n0'] *= 100.
        after = self.fit(y=changed_y)
        pd.testing.assert_frame_equal(before['selection'].query('neuron != "n0"').reset_index(drop=True),
                                      after['selection'].query('neuron != "n0"').reset_index(drop=True))
        for model in ['ridge_per_neuron', 'rbf_ridge']:
            np.testing.assert_allclose(before['predictions'][model][:, 1:],
                                       after['predictions'][model][:, 1:], atol=1e-12, rtol=0.)

    def test_old_shared_penalty_model_is_exactly_reproduced(self):
        new = self.fit()
        old = previous.fit_outer_fold(self.x, self.y, self.metadata, self.genus, self.test,
            self.animals, self.dates, lambdas=self.lambdas)
        self.assertEqual(new['shared_lambda'], old['lambda_selected'])
        np.testing.assert_allclose(new['predictions']['ridge_shared'], old['predictions']['ridge'], atol=1e-12)
        np.testing.assert_allclose(new['inner_linear_sse'].sum(axis=2), old['inner_sse'], atol=1e-12)

    def test_inner_source_purge_and_training_only_chemical_scales(self):
        fitted = self.fit(purge=True)
        self.assertTrue(fitted['inner_audit'].n_shared_animals.eq(0).all())
        self.assertTrue(fitted['inner_audit'].n_purged.gt(0).any())
        for k, row in fitted['inner_audit'].iterrows():
            train, val = json.loads(row.train_ids_json), json.loads(row.validation_ids_json)
            self.assertFalse(set(train) & set(val))
            np.testing.assert_allclose(fitted['inner_chemical_mean'][k], self.x.loc[train].mean())
            np.testing.assert_allclose(fitted['inner_chemical_sd'][k], self.x.loc[train].std(ddof=1))
        self.assertEqual(fitted['parameters']['train_family'].shape, (18, 6))
        self.assertEqual(fitted['parameters']['rbf_dual'].shape, (18, 13))

    def test_rbf_can_represent_a_known_nonlinear_response(self):
        x = np.linspace(-2., 2., 41)[:, None]
        test = np.array([[-1.7], [-.7], [.4], [1.4]])
        y, truth = x*x, test*test
        nonlinear = cm.rbf_path(x, y, test, [1e-5, np.inf], [1.])['prediction'][0]
        linear = previous.ridge_path(x, y, test, [1e-5])['prediction'][0]
        self.assertLess(float(np.mean((nonlinear-truth)**2)), .01*float(np.mean((linear-truth)**2)))

    def test_undefined_kernel_distance_raises_without_removing_features(self):
        with self.assertRaises(ValueError):
            cm.rbf_path(np.ones((5, 149)), np.ones((5, 13)), np.ones((2, 149)))

    def test_pooled_metrics_and_contributions_match_raw_squared_errors(self):
        rows = pd.DataFrame(dict(scheme=['test']*3, strain=['s1', 's2', 's3'],
            genus=['g1', 'g1', 'g2'], neuron=['n0']*3, observed=[2., 1., 3.],
            training_mean=[0.]*3, ridge_shared=[1., -1., 2.],
            ridge_per_neuron=[2., 1., 3.], rbf_ridge=[0., 0., 0.]))
        result = cm.summarize_predictions(rows)
        part = result['overall'].query('weighting == "strain_equal"').set_index('model')
        self.assertAlmostEqual(part.loc['ridge_shared', 'gain_over_mean'], 1.-6./14.)
        self.assertAlmostEqual(part.loc['ridge_per_neuron', 'gain_over_mean'], 1.)
        for level in ['neuron', 'genus', 'strain']:
            table = result[level+'_performance'].query('model == "ridge_per_neuron"')
            self.assertAlmostEqual(table.benefit_over_shared.sum(), 6.)


if __name__ == '__main__':
    unittest.main()
