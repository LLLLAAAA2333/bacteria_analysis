"""Focused leakage and metric checks for source-isolated unit-response PLS."""
import json
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from poster_analysis.pls_cross_validation import (
    run_pls_cv, run_source_cv, source_components, split_metrics,
)


class SourceCrossValidationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2751)
        ids = pd.Index([f'A{i:03d}' for i in range(1, 25)], name='strain')
        self.log = pd.DataFrame(rng.normal(size=(24, 6)), index=ids,
                                columns=[f'm{i}' for i in range(6)])
        self.meta = pd.DataFrame({'family': ['f1', 'f1', 'f2', 'f3', 'f4', 'f5']},
                                 index=self.log.columns)
        self.a = pd.DataFrame(rng.normal(size=(24, 3)), index=ids, columns=['n1', 'n2', 'n3'])
        self.cohort = pd.DataFrame({'genus': ['g1', 'g2', 'g3']*8}, index=ids)
        self.members = pd.DataFrame([dict(sample_id=s, date=f'd{i//6+1}',
            worm_key='w1', animal_id=f'd{i//6+1}::w1') for i, s in enumerate(ids)])

    def run_cv(self, log=None, amplitude=None):
        return run_source_cv(self.log if log is None else log,
                             self.a if amplitude is None else amplitude,
                             self.meta, self.cohort, self.members)

    def test_cross_date_bridge_is_one_component_independent_of_row_order(self):
        bridge = self.members.iloc[[0]].copy()
        bridge[['date', 'animal_id']] = ['d2', 'd2::w1']
        members = pd.concat([self.members, bridge], ignore_index=True)
        a = source_components(self.log.index, members)
        self.assertEqual(a.source_group.nunique(), 3)
        self.assertTrue(a.iloc[:12].source_group.eq('S1').all())
        self.assertEqual(a.loc['A001', 'dates'], 'd1;d2')
        b = source_components(self.log.index[::-1], members.sample(frac=1, random_state=7))
        pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())

    def test_every_strain_is_held_once_without_shared_dates_or_animals(self):
        out = self.run_cv()
        held = out['scores'].loc[out['scores'].scope.eq('held_out')]
        self.assertEqual(set(held.strain), set(self.log.index))
        self.assertTrue(held.strain.is_unique)
        for row in out['design'].itertuples():
            self.assertEqual(row.n_train, 18)
            self.assertEqual(row.n_test, 6)
            self.assertEqual(row.n_shared_animals+row.n_shared_dates+row.n_shared_strains, 0)
            train, test = json.loads(row.train_ids_json), json.loads(row.test_ids_json)
            self.assertFalse(set(train) & set(test))
            m_train = self.members[self.members.sample_id.isin(train)]
            m_test = self.members[self.members.sample_id.isin(test)]
            self.assertFalse(set(m_train.animal_id) & set(m_test.animal_id))
            self.assertFalse(set(m_train.date) & set(m_test.date))

    def test_changed_heldout_inputs_cannot_change_that_folds_fitted_state(self):
        before = self.run_cv()
        log, amplitude = self.log.copy(), self.a.copy()
        held_ids = before['assignments'].index[before['assignments'].source_group.eq('S1')]
        log.loc[held_ids] += 100.
        amplitude.loc[held_ids] = -amplitude.loc[held_ids] + 11.
        after = self.run_cv(log, amplitude)
        a, b = before['states']['S1'], after['states']['S1']
        pd.testing.assert_frame_equal(a['chemical_parameters'], b['chemical_parameters'])
        for key in ['family_mean', 'neural_mean', 'family_weight', 'neural_weight']:
            pd.testing.assert_series_equal(a[key], b[key])
        self.assertEqual(a['gamma'], b['gamma'])
        train_ids = before['assignments'].index.difference(held_ids)
        np.testing.assert_allclose(a['chemical_parameters']['mean'], self.log.loc[train_ids].mean())
        self.assertFalse(np.allclose(before['scores'].query("fold=='S1' and scope=='held_out'").x,
                                     after['scores'].query("fold=='S1' and scope=='held_out'").x))

    def test_positive_correlation_does_not_make_bad_predictions_good(self):
        scores = pd.DataFrame({'x': [1., 2., 3., 4.], 'y': [11., 12., 13., 14.],
                               'predicted_y': [1., 2., 3., 4.]})
        m = split_metrics(scores)
        self.assertAlmostEqual(m['pearson_r'], 1.)
        self.assertLess(m['r2_testmean'], 0.)
        self.assertGreater(m['trainmean_gain'], 0.)
        self.assertAlmostEqual(m['r2_testmean'], r2_score(scores.y, scores.predicted_y))
        self.assertAlmostEqual(m['baseline_trainmean_rmse'], np.sqrt(np.mean(scores.y**2)))
        tiny = split_metrics(scores.iloc[:1])
        self.assertTrue(np.isnan(tiny['pearson_r']))
        self.assertTrue(np.isnan(tiny['r2_testmean']))
        scores['y'] = 0.
        constant = split_metrics(scores)
        self.assertTrue(np.isnan(constant['pearson_r']))
        self.assertTrue(np.isnan(constant['spearman_rho']))
        self.assertTrue(np.isnan(constant['trainmean_gain']))

    def test_incomplete_or_ambiguous_sources_fail_before_fitting(self):
        with self.assertRaisesRegex(ValueError, 'Every modeled strain'):
            source_components(self.log.index, self.members.iloc[1:])
        bad = self.members.copy()
        bad.loc[0, 'animal_id'] = 'd2::w1'
        with self.assertRaisesRegex(ValueError, 'one-to-one'):
            source_components(self.log.index, bad)

    def test_source_shared_custom_folds_require_explicit_diagnostic_mode(self):
        ids = self.log.index
        splits = [(f'R{k}', ids[np.arange(24) % 4 != k].tolist(),
                   ids[np.arange(24) % 4 == k].tolist()) for k in range(4)]
        with self.assertRaisesRegex(AssertionError, 'Source leakage'):
            run_pls_cv(self.log, self.a, self.meta, self.cohort, self.members, splits=splits)
        result = run_pls_cv(self.log, self.a, self.meta, self.cohort, self.members,
                            splits=splits, require_source_disjoint=False)
        self.assertTrue(result['design'].n_shared_animals.gt(0).all())
        self.assertTrue(result['design'].n_shared_dates.gt(0).all())
        self.assertFalse(result['design'].require_source_disjoint.any())

    def test_injected_fold_representation_uses_that_folds_amplitudes(self):
        baseline = self.run_cv()
        frames = {fold: self.a.copy() for fold in baseline['states']}
        frames['S1'] *= -1.
        result = run_source_cv(self.log, self.a, self.meta, self.cohort, self.members,
                               fold_amplitudes=frames)
        np.testing.assert_allclose(result['states']['S1']['neural_mean'],
                                   -baseline['states']['S1']['neural_mean'])
        for fold in ['S2', 'S3', 'S4']:
            pd.testing.assert_series_equal(result['states'][fold]['neural_mean'],
                                           baseline['states'][fold]['neural_mean'])
        self.assertTrue(result['design'].fold_specific_amplitudes.all())


if __name__ == '__main__':
    unittest.main()
