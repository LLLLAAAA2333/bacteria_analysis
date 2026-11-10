"""Scientific contracts for an all-annotation, neural-independent score."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from poster_analysis.constants import NEURONS
from poster_analysis.independent_global_score import (
    chemical_validation_folds, fit_global_score, transform_global_score,
)
from poster_analysis.score_amplitude import refit_saved_scores, verify_folds


class IndependentGlobalScoreContracts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261017)
        self.x = pd.DataFrame(rng.normal(size=(12, 6)), index=[f'T{k:02d}' for k in range(12)],
                              columns=[f'c{k}' for k in range(6)])
        self.metadata = pd.DataFrame({'family': ['A', 'A', 'A', 'B', 'C', 'D']}, index=self.x.columns)
        self.context = pd.DataFrame({'genus': ['G1']*5 + ['G2']*4 + ['G3']*2 + ['singleton']}, index=self.x.index)
        self.a = pd.DataFrame(rng.normal(size=(12, 13)), index=self.x.index, columns=NEURONS)

    def test_two_level_average_uses_all_annotations_and_equal_family_weights(self):
        fitted = fit_global_score(self.x, self.metadata)
        z = (self.x-self.x.mean())/self.x.std(ddof=1)
        manual = (z[['c0', 'c1', 'c2']].mean(axis=1)+z.c3+z.c4+z.c5)/4
        np.testing.assert_allclose(fitted['score'], manual, atol=1e-12)
        np.testing.assert_allclose(fitted['parameters'].groupby('family').weight.sum(), .25, atol=1e-15)
        self.assertEqual(len(fitted['parameters']), self.x.shape[1])
        self.assertTrue(fitted['parameters'].weight.gt(0).all())
        self.assertFalse(np.allclose(fitted['score'], z.mean(axis=1)))

    def test_repeating_whole_family_does_not_increase_its_total_weight(self):
        original = fit_global_score(self.x, self.metadata)
        duplicated = pd.concat([self.x, self.x[['c0', 'c1', 'c2']].add_suffix('_copy')], axis=1)
        metadata = pd.concat([self.metadata, self.metadata.iloc[:3].rename(index=lambda s: s+'_copy')])
        repeated = fit_global_score(duplicated, metadata)
        np.testing.assert_allclose(original['score'], repeated['score'], atol=1e-12)

    def test_heldout_chemical_values_do_not_change_training_scales(self):
        train, test = self.x.index[:8], self.x.index[8:]
        fitted = fit_global_score(self.x.loc[train], self.metadata)
        changed = self.x.copy()
        changed.loc[test] += 1000.
        second = fit_global_score(changed.loc[train], self.metadata)
        pd.testing.assert_frame_equal(fitted['parameters'], second['parameters'])
        np.testing.assert_allclose(transform_global_score(changed.loc[train], fitted['parameters'])[0], fitted['score'])
        expected = ((changed.loc[test]-self.x.loc[train].mean())/self.x.loc[train].std(ddof=1)) @ fitted['parameters'].weight
        np.testing.assert_allclose(transform_global_score(changed.loc[test], fitted['parameters'])[0], expected, atol=1e-12)

    def test_a_and_u_use_identical_scores_without_neural_group_selection(self):
        with (
            patch('poster_analysis.local_states.select_state', side_effect=AssertionError('Neural selection forbidden')),
            patch('poster_analysis.chemical_axes.fit_axes', side_effect=AssertionError('Clustering forbidden')),
        ):
            full = fit_global_score(self.x, self.metadata)
            folds = chemical_validation_folds(self.x, self.metadata, self.context)
            a = refit_saved_scores(self.x, self.a, self.context, folds['folds'], folds['chemical_parameters'])
            u = self.a.div(np.linalg.norm(self.a, axis=1), axis=0)
            unit = refit_saved_scores(self.x, u, self.context, folds['folds'], folds['chemical_parameters'])
        np.testing.assert_allclose(a['predictions'].chemical_score, unit['predictions'].chemical_score, atol=0)
        self.assertEqual(len(verify_folds(a, self.x, self.a, self.context)), 16)
        self.assertTrue(folds['folds'].n_annotations.eq(6).all())
        changed_a = self.a*100
        changed_result = refit_saved_scores(self.x, changed_a, self.context, folds['folds'], folds['chemical_parameters'])
        np.testing.assert_allclose(changed_result['predictions'].chemical_score, a['predictions'].chemical_score, atol=0)
        pd.testing.assert_frame_equal(full['parameters'], fit_global_score(self.x, self.metadata)['parameters'])

    def test_undefined_scales_or_missing_features_raise_without_dropping_members(self):
        changed = self.x.copy()
        changed.c0 = 1.
        with self.assertRaisesRegex(ValueError, 'constant training annotations'):
            fit_global_score(changed, self.metadata)
        fitted = fit_global_score(self.x, self.metadata)
        with self.assertRaisesRegex(ValueError, 'Every QC annotation'):
            transform_global_score(self.x.drop(columns='c0'), fitted['parameters'])


if __name__ == '__main__':
    unittest.main()
