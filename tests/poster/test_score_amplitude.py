"""Contracts for amplitude refitting without changing fold-local scores."""
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from poster_analysis.constants import NEURONS
from poster_analysis.global_score import run_validation
from poster_analysis.local_states import fit_ols
from poster_analysis.score_amplitude import (
    plot_score_heatmap, projection_data, refit_saved_scores, verify_folds,
)


class AmplitudeScoreContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(20261017)
        ids = [f'T{k:02d}' for k in range(12)]
        latent = rng.normal(size=(12, 1))
        cls.x = pd.DataFrame(latent + .08*rng.normal(size=(12, 6)), index=ids,
                             columns=[f'c{k}' for k in range(6)])
        cls.metadata = pd.DataFrame({'family': ['f0', 'f0', 'f1', 'f2', 'f3', 'f4']}, index=cls.x.columns)
        cls.amplitude = pd.DataFrame(rng.normal(size=(12, 13)) + latent,
                                     index=ids, columns=NEURONS)
        cls.context = pd.DataFrame({'genus': ['A']*5 + ['B']*4 + ['C']*2 + ['singleton']}, index=ids)
        unit = cls.amplitude.div(np.linalg.norm(cls.amplitude, axis=1), axis=0)
        cls.previous = run_validation(cls.x, cls.metadata, unit, cls.context)

    def refit(self, amplitude, selections=None):
        return refit_saved_scores(self.x, amplitude, self.context,
            self.previous['selections'] if selections is None else selections, self.previous['chemical_parameters'])

    def test_complete_predictions_match_independent_ols_and_keep_original_scores(self):
        result = self.refit(self.amplitude)
        checks = verify_folds(result, self.x, self.amplitude, self.context)
        self.assertEqual(len(checks), 16)
        keys = ['scheme', 'fold_id', 'strain', 'neuron']
        paired = result['predictions'].merge(self.previous['predictions'], on=keys, suffixes=('', '_old'))
        np.testing.assert_allclose(paired.chemical_score, paired.chemical_score_old, atol=1e-12)
        self.assertFalse(np.allclose(paired.observed, paired.observed_old))

    def test_rescaling_a_rescales_predictions_and_not_normalizes_them(self):
        original, scaled = self.refit(self.amplitude), self.refit(self.amplitude*7)
        for column in ['observed', 'training_mean', 'score_linear', 'genus_mean', 'genus_score']:
            np.testing.assert_allclose(scaled['predictions'][column], original['predictions'][column]*7,
                                       atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(scaled['performance'].improvement_over_mean,
                                   original['performance'].improvement_over_mean, atol=1e-12)

    def test_heldout_amplitude_does_not_change_fitted_predictions(self):
        folds = self.previous['selections'].query('scheme == "leave_one_genus_out" and fold_id == "B"')
        changed = self.amplitude.copy()
        changed.loc[self.context.genus.eq('B')] += 1000.
        first, second = self.refit(self.amplitude, folds), self.refit(changed, folds)
        pd.testing.assert_frame_equal(first['neural_parameters'], second['neural_parameters'])
        for column in ['score_linear', 'training_mean', 'genus_mean', 'genus_score']:
            np.testing.assert_allclose(first['predictions'][column], second['predictions'][column], equal_nan=True)

    def test_projection_and_heatmap_preserve_all_signed_observations(self):
        scores = self.context.assign(chemical_score=self.x.c0)
        model = fit_ols(scores.chemical_score, self.amplitude)
        frame, direction = projection_data(scores, self.amplitude, model)
        expected = self.amplitude.loc[frame.strain, NEURONS].to_numpy()
        np.testing.assert_allclose(frame[[f'observed_{n}' for n in NEURONS]], expected, atol=0)
        np.testing.assert_allclose(np.linalg.norm(direction.unit_direction), 1., atol=1e-12)
        np.testing.assert_allclose(frame.observed_projection,
            (expected - self.amplitude.mean().to_numpy()) @ direction.unit_direction.to_numpy(), atol=1e-12)
        fig, scatter, _, artist = plot_score_heatmap(frame, 'a', 'Chemical score')
        self.addCleanup(plt.close, fig)
        np.testing.assert_allclose(artist.get_array(), expected.T, atol=0)
        self.assertEqual(artist.get_array().shape, (13, 12))
        self.assertGreaterEqual(artist.get_clim()[1], np.abs(expected).max())
        np.testing.assert_allclose(scatter.collections[0].get_offsets(), frame[['chemical_score', 'observed_projection']])


if __name__ == '__main__':
    unittest.main()
