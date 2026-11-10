"""Focused contracts for the paired score-curvature comparison."""
import json
import unittest
import numpy as np
import pandas as pd

from poster_analysis.constants import NEURONS
from poster_analysis.score_nonlinear import (
    curvature_path, select_lambdas, fit_comparison_fold, summarize_predictions,
)


class ScoreCurvatureContracts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261012)
        ids = [f'S{i}' for i in range(10)]
        latent = rng.normal(size=(10, 1))
        self.x = pd.DataFrame(latent + .15 * rng.normal(size=(10, 6)), index=ids,
                              columns=[f'C{i}' for i in range(6)])
        self.metadata = pd.DataFrame({'family': ['A', 'A', 'B', 'C', 'D', 'E']}, index=self.x.columns)
        raw = latent @ rng.normal(size=(1, 13)) + .3 * rng.normal(size=(10, 13))
        self.y = pd.DataFrame(raw / np.linalg.norm(raw, axis=1)[:, None], index=ids, columns=NEURONS)
        self.context = pd.DataFrame({'species': np.repeat(['A', 'B', 'C', 'D', 'E'], 2)}, index=ids)

    def test_unpenalized_quadratic_and_infinite_penalty_match_independent_ols(self):
        rng = np.random.default_rng(23)
        x, t, y = rng.normal(size=12), np.array([-3., -.2, .8, 3.]), rng.normal(size=(12, 4))
        result = curvature_path(x, y, t, [0., np.inf])
        for i, powers in enumerate([3, 2]):
            design = np.column_stack([x**p for p in range(powers)])
            test_design = np.column_stack([t**p for p in range(powers)])
            expected = test_design @ np.linalg.lstsq(design, y, rcond=None)[0]
            np.testing.assert_allclose(result['predictions'][i], expected, atol=1e-12)
        np.testing.assert_array_equal(result['predictions'][1], result['linear_prediction'])

    def test_finite_penalties_match_independent_augmented_least_squares(self):
        rng = np.random.default_rng(22)
        x, t, y = rng.normal(size=15), rng.normal(size=4), rng.normal(size=(15, 3))
        values = [.01, 1., 100.]
        fitted = curvature_path(x, y, t, values)
        z = (x - fitted['score_mean']) / fitted['score_sd']
        q = (z**2 - fitted['q_projection'][0] - z * fitted['q_projection'][1]) / fitted['q_rms']
        design = np.column_stack([np.ones(len(x)), x, q])
        td = np.column_stack([np.ones(len(t)), t, fitted['test_q']])
        np.testing.assert_allclose(design[:, :2].T @ q, 0., atol=1e-12)
        self.assertAlmostEqual(np.mean(q**2), 1.)
        for i, lam in enumerate(values):
            augmented = np.vstack([design, [0., 0., np.sqrt(len(x) * lam)]])
            beta = np.linalg.lstsq(augmented, np.vstack([y, np.zeros(y.shape[1])]), rcond=None)[0]
            np.testing.assert_allclose(fitted['predictions'][i], td @ beta, atol=1e-12)

    def test_known_quadratic_is_recovered_and_constant_or_two_level_scores_revert(self):
        x, t = np.linspace(-2, 2, 10), np.array([-3., -.5, 2.5])
        y = (1 + 2*x - .7*x*x)[:, None]
        result = curvature_path(x, y, t, [0.])
        np.testing.assert_allclose(result['predictions'][0, :, 0], 1 + 2*t - .7*t*t, atol=1e-12)
        for score in [np.ones(10), np.tile([-1., 1.], 5)]:
            result = curvature_path(score, y, t)
            self.assertFalse(result['curvature_available'])
            for pred in result['predictions']:
                np.testing.assert_allclose(pred, result['linear_prediction'], atol=1e-12)

    def test_lambda_choices_are_per_neuron_and_ties_prefer_linear(self):
        errors = np.array([[1., 3., 2.], [2., 1., 2.], [3., 2., 2.]])
        np.testing.assert_array_equal(select_lambdas(errors, [0., 1., np.inf]), [0, 1, 2])

    def test_heldout_values_do_not_leak_and_inner_species_stay_grouped(self):
        train, test = self.x.index[:8].tolist(), self.x.index[8:].tolist()
        kwargs = dict(objective='all13', scheme='leave_one_recorded_species_out', lambdas=[0., 1., np.inf])
        a = fit_comparison_fold(self.x, self.metadata, self.y, self.context, train, test, **kwargs)
        altered_y = self.y.copy()
        altered_y.loc[test] += 1000.
        b = fit_comparison_fold(self.x, self.metadata, altered_y, self.context, train, test, **kwargs)
        np.testing.assert_array_equal(a['lambdas'], b['lambdas'])
        self.assertEqual(a['inner_audit'], b['inner_audit'])
        for name in a['predictions']:
            np.testing.assert_allclose(a['predictions'][name], b['predictions'][name], atol=1e-13, rtol=1e-12)
        altered_x = self.x.copy()
        altered_x.loc[test] += 1000.
        c = fit_comparison_fold(altered_x, self.metadata, self.y, self.context, train, test, **kwargs)
        np.testing.assert_array_equal(a['lambdas'], c['lambdas'])
        pd.testing.assert_frame_equal(pd.DataFrame(a['inner_losses']), pd.DataFrame(c['inner_losses']),
                                      check_exact=False, atol=1e-13, rtol=1e-12)
        self.assertEqual(a['inner_audit'], c['inner_audit'])
        for audit in a['inner_audit']:
            itrain, ival = json.loads(audit['train_ids_json']), json.loads(audit['validation_ids_json'])
            self.assertFalse(set(self.context.loc[itrain, 'species']) & set(self.context.loc[ival, 'species']))
            self.assertFalse((set(itrain) | set(ival)) & set(test))
        expected = a['fit']['predictions'][a['indices'], :, np.arange(13)].T
        np.testing.assert_array_equal(a['predictions']['score_quadratic'], expected)

    def test_missing_chemical_group_uses_training_mean(self):
        result = fit_comparison_fold(self.x * 0 + 1., self.metadata, self.y, self.context,
            self.x.index[:8], self.x.index[8:], objective='all13', scheme='leave_one_strain_out')
        self.assertTrue(result['selected']['mean_fallback'])
        self.assertTrue(np.isinf(result['lambdas']).all())
        for values in result['predictions'].values():
            np.testing.assert_allclose(values, result['predictions']['training_mean'])

    def test_pooled_error_counts_strains_in_unequal_folds(self):
        frame = pd.DataFrame({'genus':['G']*3, 'scheme':['s']*3,
            'strain':['a','b','c'], 'fold_id':['one','two','two'], 'neuron':['AWA']*3,
            'observed':[1., 2., 3.], 'score_linear':[0., 0., 0.],
            'score_quadratic':[1., 1., 1.], 'quadratic_unpenalized':[1., 1., 1.], 'training_mean':[0., 0., 0.]})
        row = summarize_predictions(frame).query('neuron == "AWA" and model == "score_quadratic"').iloc[0]
        self.assertAlmostEqual(row.mse, 5/3)
        self.assertAlmostEqual(row.sse_change_from_linear, 5/14 - 1)
        with self.assertRaises(ValueError):
            summarize_predictions(pd.concat([frame, frame.iloc[[0]]]))


if __name__ == '__main__':
    unittest.main()
