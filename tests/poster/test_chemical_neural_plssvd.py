"""Focused scientific checks for one raw-amplitude PLS-SVD component."""
import unittest

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from poster_analysis.chemical_neural_plssvd import (
    annotation_direction, fit_axes, project_axes, projection_metrics, validation_blocks)


class SharedAxisTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(418)
        ids = [f's{i}' for i in range(30)]
        self.log = pd.DataFrame(rng.normal(size=(30, 7)), index=ids,
                                columns=[f'm{i}' for i in range(7)])
        self.meta = pd.DataFrame({'family': ['a', 'a', 'b', 'c', 'd', 'e', 'f']},
                                 index=self.log.columns)
        response = rng.normal(size=(30, 3)) + self.log.to_numpy()[:, :3]*[8., .2, 1.]
        self.a = pd.DataFrame(response, index=ids, columns=['n1', 'n2', 'n3'])

    def test_exact_svd_raw_units_and_annotation_reconstruction(self):
        fit = fit_axes(self.log, self.a, self.meta)
        scores = project_axes(self.log, self.a, fit)
        z = (self.log-self.log.mean())/self.log.std(ddof=1)
        family = z.T.groupby(self.meta.family, sort=True).mean().T
        cross = (family-family.mean()).to_numpy().T @ (self.a-self.a.mean()).to_numpy()
        u, singular, vt = np.linalg.svd(cross, full_matrices=False)
        np.testing.assert_allclose(abs(u[:, 0] @ fit['family_weight']), 1., atol=1e-12)
        np.testing.assert_allclose(abs(vt[0] @ fit['neural_weight']), 1., atol=1e-12)
        self.assertGreater(fit['family_weight'].iloc[np.argmax(abs(fit['family_weight']))], 0)
        self.assertAlmostEqual(scores.x @ scores.y, singular[0], places=10)
        theta = annotation_direction(fit)
        reconstructed = ((self.log-self.log.mean()) @ theta
                         -fit['family_mean'] @ fit['family_weight'])
        np.testing.assert_allclose(reconstructed, scores.x, atol=1e-12)
        scaled = fit_axes(self.log, self.a*11., self.meta)
        scaled_scores = project_axes(self.log, self.a*11., scaled)
        np.testing.assert_allclose(scaled['neural_weight'], fit['neural_weight'], atol=1e-12)
        np.testing.assert_allclose(scaled_scores.x, scores.x, atol=1e-12)
        np.testing.assert_allclose(scaled_scores.y, scores.y*11., atol=1e-12)

    def test_test_targets_and_moments_never_refit_state(self):
        fit = fit_axes(self.log.iloc[:20], self.a.iloc[:20], self.meta)
        before = {k: v.copy() if hasattr(v, 'copy') else v for k, v in fit.items()}
        test = project_axes(self.log.iloc[20:]+100., self.a.iloc[20:]+9., fit)
        changed = project_axes(self.log.iloc[20:]+100., self.a.iloc[20:]*-3., fit)
        np.testing.assert_array_equal(test.x, changed.x)
        np.testing.assert_allclose(fit['chemical_parameters']['mean'], self.log.iloc[:20].mean())
        np.testing.assert_allclose(fit['chemical_parameters'].sd, self.log.iloc[:20].std(ddof=1))
        np.testing.assert_allclose(test.y, (self.a.iloc[20:]+9.-self.a.iloc[:20].mean())
                                   @ fit['neural_weight'])
        for key in ['family_weight', 'neural_weight', 'family_mean', 'neural_mean']:
            pd.testing.assert_series_equal(fit[key], before[key])
        z = (self.log.iloc[20:]+100.-self.log.iloc[:20].mean())/self.log.iloc[:20].std(ddof=1)
        family = z.T.groupby(self.meta.family, sort=True).mean().T
        np.testing.assert_allclose(test.x, (family-fit['family_mean']) @ fit['family_weight'])
        self.assertNotAlmostEqual(float(test.x.mean()), 0., places=6)

    def test_tied_rank_and_raw_error_metrics(self):
        scores = pd.DataFrame({'x': [0., 0., 2., 3., 4.], 'y': [0., 1., 1., -2., 5.]})
        scores['predicted_y'] = .7*scores.x
        metric = projection_metrics(scores)
        self.assertAlmostEqual(metric['spearman_rho'], spearmanr(scores.x, scores.y).statistic)
        self.assertAlmostEqual(metric['projection_gain'],
                               1.-np.sum((scores.y-scores.predicted_y)**2)/np.sum(scores.y**2))
        scores['y'] = 0.
        self.assertTrue(np.isnan(projection_metrics(scores)['spearman_rho']))

    def test_intact_genera_minimum_and_exact_source_purging(self):
        genus = pd.Series(['large']*29+[f'g{k}' for k in range(11)],
                          index=[f's{k:02d}' for k in range(40)])
        animals = [{f'animal{k%5}'} for k in range(40)]
        dates = [{f'date{k%5}'} for k in range(40)]
        assignment, folds = validation_blocks(genus, animals, dates, min_test=1, min_train=1)
        self.assertTrue(assignment.groupby('genus').block.nunique().eq(1).all())
        self.assertTrue(assignment.groupby('block').genus.nunique().ge(2).all())
        for row in folds.itertuples(index=False):
            import json
            test, train = json.loads(row.test_ids_json), json.loads(row.train_ids_json)
            self.assertFalse(set(genus.loc[test]) & set(genus.loc[train]))
            if row.scheme == 'animal_purged':
                held = set().union(*(animals[genus.index.get_loc(i)] for i in test))
                original = [i for i in genus.index if i not in test]
                expected = [i for i in original if not animals[genus.index.get_loc(i)] & held]
                self.assertEqual(train, expected)
                self.assertEqual(row.n_shared_animals, 0)
        perm = np.arange(40)[::-1]
        again, _ = validation_blocks(genus.iloc[perm], [animals[i] for i in perm],
                                     [dates[i] for i in perm], min_test=1, min_train=1)
        pd.testing.assert_frame_equal(assignment.sort_index(), again.sort_index())

    def test_constant_chemical_annotation_is_not_dropped(self):
        self.log['m0'] = 1.
        with self.assertRaisesRegex(ValueError, 'constant'):
            fit_axes(self.log, self.a, self.meta)


if __name__ == '__main__':
    unittest.main()
