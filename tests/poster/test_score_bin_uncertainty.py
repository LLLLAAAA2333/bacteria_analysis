"""Cluster resampling keeps whole genera and the original strain-mean target."""
import unittest

import numpy as np
import pandas as pd

from poster_analysis.score_bin_uncertainty import genus_bootstrap_bin_means


class ScoreBinUncertainty(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(dict(strain=list('abcdef'),
            genus=['G1', 'G1', 'G2']*2,
            chemical_score=[-3., -2., -1., 1., 2., 3.],
            observed_projection=[1., 3., 9., 21., 23., 29.]))
        self.membership = pd.DataFrame({'strain': list('abcdef'), 'score_bin': [1]*3+[2]*3})

    def test_whole_genus_weights_preserve_pooled_strain_mean(self):
        result = genus_bootstrap_bin_means(self.data, self.membership, n_boot=200, seed=7)
        w = result['genus_multiplicities']
        expected = (4*w[:, 0]+9*w[:, 1])/(2*w[:, 0]+w[:, 1])
        np.testing.assert_allclose(result['resampled_means'][:, 0], expected)
        np.testing.assert_allclose(result['summary'].mean_projection, [13/3, 73/3])
        np.testing.assert_allclose(result['count_matrix'], [[2, 2], [1, 1]])
        np.testing.assert_array_equal(w.sum(axis=1), np.full(200, 2))
        # The SAME genus draw acts on every bin, preserving cross-bin dependence.
        np.testing.assert_allclose(result['resampled_means'][:, 1], expected+20)

    def test_seed_is_reproducible_and_inputs_are_not_changed(self):
        original = self.data.copy(deep=True)
        first = genus_bootstrap_bin_means(self.data, self.membership, n_boot=100, seed=11)
        second = genus_bootstrap_bin_means(self.data, self.membership, n_boot=100, seed=11)
        np.testing.assert_array_equal(first['resampled_means'], second['resampled_means'])
        pd.testing.assert_frame_equal(self.data, original)

    def test_offscale_values_are_included_and_empty_bins_are_reported(self):
        data = self.data.copy()
        data.observed_projection = [-20., 3., 9., 21., 23., 29.]
        membership = self.membership.copy()
        membership.score_bin = [1, 1, 2, 1, 1, 2]  # Each bin contains one genus.
        result = genus_bootstrap_bin_means(data, membership, n_boot=100, seed=3)
        row = result['summary'].iloc[0]
        self.assertAlmostEqual(row.mean_projection, (-20+3+21+23)/4)
        self.assertGreater(row.n_boot_empty, 0)
        np.testing.assert_array_equal(result['summary'].n_boot_valid+result['summary'].n_boot_empty, [100, 100])
        self.assertEqual(int(np.isnan(result['resampled_means'][:, 0]).sum()), row.n_boot_empty)

    def test_percentile_limits_match_saved_replicates(self):
        result = genus_bootstrap_bin_means(self.data, self.membership, n_boot=500, seed=2)
        limits = np.quantile(result['resampled_means'], [.025, .975], axis=0)
        np.testing.assert_allclose(result['summary'][['ci_lower', 'ci_upper']].to_numpy(), limits.T)

    def test_missing_duplicate_or_nonfinite_values_raise(self):
        with self.assertRaisesRegex(ValueError, 'every displayed strain'):
            genus_bootstrap_bin_means(self.data, self.membership.iloc[:-1])
        with self.assertRaisesRegex(ValueError, 'unique'):
            genus_bootstrap_bin_means(self.data, pd.concat([self.membership, self.membership.iloc[:1]]))
        invalid = self.data.copy()
        invalid.loc[0, 'observed_projection'] = np.nan
        with self.assertRaisesRegex(ValueError, 'Finite'):
            genus_bootstrap_bin_means(invalid, self.membership)
