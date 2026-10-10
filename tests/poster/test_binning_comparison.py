"""Small-array checks of matched targets, raw gates and animal exclusion."""
import unittest

import numpy as np
import pandas as pd

from poster_analysis.binning_comparison import (
    fit_binning_pair, heldout_binning_fold, run_binning_loao,
    summarize_binning_errors, template_comparison_tables,
)


class BinningComparisonContracts(unittest.TestCase):
    def test_piecewise_constant_curves_give_equivalent_fits(self):
        bins = np.array([[2., 1., 0., 0., 0., 0., 0., 0.],
                         [0., 1., 3., 0., 0., 0., 0., 0.]])
        raw = np.repeat(np.repeat(bins, 5, axis=1)[None, :, None, :], 3, axis=0)
        fits = fit_binning_pair(raw, ['A', 'B'])
        np.testing.assert_allclose(fits[1]['templates'], np.repeat(fits[5]['templates'], 5, axis=1), atol=1e-12)
        np.testing.assert_allclose(fits[1]['coefficients'], fits[5]['coefficients'], atol=1e-12)
        np.testing.assert_allclose(fits[1]['reconstruction'], np.repeat(fits[5]['reconstruction'], 5, axis=-1), atol=1e-12)

    def test_both_models_are_scored_against_the_same_unbinned_target(self):
        shape = np.zeros(40)
        shape[0] = 3.
        raw = np.repeat(shape[None, None, None, :], 3, axis=0)
        fold = heldout_binning_fold(raw, ['A'], 0)
        np.testing.assert_array_equal(fold['actual'], raw[0])
        self.assertEqual(fold['predictions'][5].shape, (1, 1, 40))
        np.testing.assert_allclose(fold['predictions'][5][0, 0, :5], .6)
        errors = run_binning_loao(raw, ['w0', 'w1', 'w2'], [('A', 'd')], ['c'])
        self.assertTrue(errors.scored.all())
        np.testing.assert_allclose(errors.mse_1s, 0., atol=1e-26)
        np.testing.assert_allclose(errors.mse_5s, .18)
        # Scoring only the eight target means would incorrectly give MSE=0.
        self.assertTrue((errors.mse_1s_minus_5s < 0).all())

    def test_held_animal_cannot_change_either_training_fit(self):
        raw = np.arange(1., 5.)[:, None, None, None] * np.ones((4, 2, 1, 40))
        first = heldout_binning_fold(raw, ['A', 'B'], 0)
        changed = raw.copy()
        changed[0] = np.arange(40) * 1000. - 700.
        second = heldout_binning_fold(changed, ['A', 'B'], 0)
        for seconds in (1, 5):
            for key in ['snr', 'counts', 'templates', 'coefficients', 'reconstruction']:
                np.testing.assert_allclose(first['fits'][seconds][key], second['fits'][seconds][key], equal_nan=True)
        np.testing.assert_array_equal(first['score_mask'], second['score_mask'])
        self.assertFalse(np.array_equal(first['actual'], second['actual']))

    def test_limited_training_and_unidentified_templates_stay_unscored(self):
        raw = np.ones((2, 1, 1, 40))
        errors = run_binning_loao(raw, ['w0', 'w1'], [('A', 'd')], ['c'])
        self.assertFalse(errors.scored.any())
        self.assertTrue(errors.score_reason.eq('limited_training_animals').all())
        summary = summarize_binning_errors(errors)['cells'].loc['c']
        self.assertEqual(summary.n_unscored, 2)
        self.assertEqual(summary.n_strains, 0)
        self.assertTrue(np.isnan(summary.mse_1s))
        # All 5-s means vanish although the complete curve is nonzero.
        raw = np.zeros((3, 1, 1, 40))
        raw[..., :2] = [1., -1.]
        errors = run_binning_loao(raw, ['w0', 'w1', 'w2'], [('A', 'd')], ['c'])
        self.assertFalse(errors.scored.any())
        self.assertTrue(errors.score_reason.eq('prediction_5s_unavailable').all())

    def test_display_sign_alignment_does_not_change_fits(self):
        h5 = np.arange(1., 9.)
        h5 /= np.sqrt(np.mean(h5 ** 2))
        h1 = -np.repeat(h5, 5)
        fits = {1: dict(templates=h1[None], template_identified=[True], template_n_conditions=[2]),
                5: dict(templates=h5[None], template_identified=[True])}
        curves, metrics = template_comparison_tables(fits, ['c'])
        self.assertEqual(metrics.display_sign_1s.iloc[0], -1)
        self.assertAlmostEqual(metrics.shape_cosine.iloc[0], 1.)
        np.testing.assert_allclose(curves.template_1s, curves.template_5s)
        np.testing.assert_array_equal(fits[1]['templates'][0], h1)

    def test_summary_weights_animals_then_blocks_then_strains(self):
        errors = pd.DataFrame([
            dict(animal_id=f'w{i}', sample_id=strain, block=block, cell='c',
                 scored=True, mse_1s=mse, mse_5s=mse + 1., mse_zero=100., mse_1s_minus_5s=-1.)
            for i, (strain, block, mse) in enumerate([
                ('A', 'd1', 0.), ('A', 'd1', 0.), ('A', 'd1', 0.),
                ('A', 'd2', 4.), ('B', 'd1', 10.)])
        ])
        summary = summarize_binning_errors(errors)['cells'].loc['c']
        self.assertEqual(summary.mse_1s, 6.)  # A=(0+4)/2; B=10; (2+10)/2=6.
        self.assertEqual(summary.mse_5s, 7.)
        self.assertEqual(summary.mse_1s_minus_5s, -1.)
        self.assertEqual(summary.n_strains, 2)


if __name__ == '__main__':
    unittest.main()
