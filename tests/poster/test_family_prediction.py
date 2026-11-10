"""Focused contracts for the score-versus-family nested comparison."""
import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from poster_analysis.constants import NEURONS
from poster_analysis.local_states import select_state
from poster_analysis.family_prediction import (
    family_features, ridge_path, fit_comparison_fold, summarize_predictions,
)


class FamilyPredictionContracts(unittest.TestCase):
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

    def test_family_mean_recovers_score_with_unequal_annotation_counts(self):
        fitted = select_state(self.x, self.metadata, self.y)
        f = family_features(self.x, self.metadata, fitted)
        self.assertGreaterEqual(f.shape[1], 3)
        np.testing.assert_allclose(f.mean(axis=1), fitted['score'], atol=1e-12)
        test = self.x.iloc[[0]].copy()
        result = family_features(test, self.metadata, fitted)
        companions = pd.concat([test, self.x.iloc[[1]] * 1e6])
        pd.testing.assert_frame_equal(result, family_features(companions, self.metadata, fitted).iloc[[0]])

    def test_ridge_matches_independent_solver_with_collinearity_and_p_greater_n(self):
        rng = np.random.default_rng(25)
        x = rng.normal(size=(5, 9))
        x[:, 7], x[:, 8] = x[:, 0], 3.
        t, y = rng.normal(size=(3, 9)), rng.normal(size=(5, 4))
        t[:, 8] = 3.
        values = [.0001, .3, 10000.]
        actual = ridge_path(x, y, t, values)
        mean, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
        sd[sd <= 1e-12] = 1.
        for i, lam in enumerate(values):
            reference = Ridge(alpha=len(x) * lam, solver='svd').fit((x - mean) / sd, y)
            np.testing.assert_allclose(actual['predictions'][i], reference.predict((t - mean) / sd), atol=1e-11)
        nearly_mean = ridge_path(x, y, t, [1e12])['predictions'][0]
        np.testing.assert_allclose(nearly_mean, np.tile(y.mean(axis=0), (len(t), 1)), atol=1e-10)

    def test_outer_test_neural_values_do_not_change_selection_tuning_or_predictions(self):
        train, test = self.x.index[:8].tolist(), self.x.index[8:].tolist()
        kwargs = dict(objective='all13', scheme='leave_one_recorded_species_out', lambdas=[.01, 1, 100])
        a = fit_comparison_fold(self.x, self.metadata, self.y, self.context, train, test, **kwargs)
        altered = self.y.copy()
        altered.loc[test] += 1000.
        b = fit_comparison_fold(self.x, self.metadata, altered, self.context, train, test, **kwargs)
        self.assertEqual(a['lambdas'], b['lambdas'])
        self.assertEqual(a['inner_audit'], b['inner_audit'])
        for name in a['predictions']:
            np.testing.assert_allclose(a['predictions'][name], b['predictions'][name], atol=1e-13, rtol=1e-12)
        changed_chemistry = self.x.copy()
        changed_chemistry.loc[test] += 1000.
        c = fit_comparison_fold(changed_chemistry, self.metadata, self.y, self.context, train, test, **kwargs)
        self.assertEqual(a['lambdas'], c['lambdas'])
        self.assertEqual(a['inner_audit'], c['inner_audit'])

    def test_missing_chemical_group_returns_training_mean(self):
        constant = self.x * 0 + 1.
        result = fit_comparison_fold(constant, self.metadata, self.y, self.context,
            self.x.index[:8], self.x.index[8:], objective='all13',
            scheme='leave_one_strain_out', lambdas=[.1, 1.])
        self.assertTrue(result['selected']['mean_fallback'])
        for name, values in result['predictions'].items():
            np.testing.assert_allclose(values, result['predictions']['training_mean'])

    def test_pooled_error_counts_strains_not_unequal_folds(self):
        frame = pd.DataFrame({'genus': ['G']*3, 'scheme': ['s']*3,
            'strain':['a','b','c'], 'fold_id':['one','two','two'], 'neuron':['AWA']*3,
            'observed':[1., 2., 3.], 'score_ols':[0., 0., 0.], 'score_ridge':[0., 0., 0.],
            'family_ridge':[1., 1., 1.], 'training_mean':[0., 0., 0.]})
        summary = summarize_predictions(frame)
        row = summary.query('neuron == "AWA" and model == "family_ridge"').iloc[0]
        self.assertAlmostEqual(row.mse, 5/3)
        self.assertAlmostEqual(row.sse_improvement_over_score, 1 - 5/14)
        with self.assertRaises(ValueError):
            summarize_predictions(pd.concat([frame, frame.iloc[[0]]]))


if __name__ == '__main__':
    unittest.main()
