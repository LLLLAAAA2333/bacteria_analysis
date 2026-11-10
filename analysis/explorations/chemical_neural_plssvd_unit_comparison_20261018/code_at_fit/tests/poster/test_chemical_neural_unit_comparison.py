"""Unit-target invariants and a projection-only comparison with raw PLS axes."""
import unittest

import numpy as np
import pandas as pd

from poster_analysis.chemical_neural_plssvd import fit_axes, project_axes
from poster_analysis.chemical_neural_unit_comparison import (
    frozen_raw_axes_with_unit_target, unit_response)


class UnitResponseTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(831)
        ids = [f's{i}' for i in range(24)]
        self.log = pd.DataFrame(rng.normal(size=(24, 6)), index=ids,
                                columns=[f'm{i}' for i in range(6)])
        self.meta = pd.DataFrame({'family': ['f1', 'f1', 'f2', 'f3', 'f4', 'f5']},
                                 index=self.log.columns)
        a = rng.normal(size=(24, 4))*[5., 1., .2, 2.]
        a[:5, 2] = 0.
        self.a = pd.DataFrame(a, index=ids, columns=['n1', 'n2', 'n3', 'n4'])

    def test_sample_local_normalization_preserves_zeros_signs_and_scaling(self):
        unit, magnitude = unit_response(self.a)
        np.testing.assert_allclose(np.linalg.norm(unit, axis=1), 1., atol=1e-14)
        np.testing.assert_allclose(unit, self.a.to_numpy()/magnitude.to_numpy()[:, None])
        np.testing.assert_array_equal(unit.eq(0), self.a.eq(0))
        np.testing.assert_array_equal(np.sign(unit), np.sign(self.a))
        factors = pd.Series(np.geomspace(.01, 100., len(self.a)), index=self.a.index)
        again, _ = unit_response(self.a.mul(factors, axis=0))
        np.testing.assert_allclose(again, unit, atol=1e-14)
        individual, _ = unit_response(self.a.iloc[[-1]])
        pd.testing.assert_frame_equal(individual, unit.iloc[[-1]])

    def test_undefined_vector_raises_instead_of_dropping_or_adding_epsilon(self):
        for row in [np.zeros(4), np.full(4, 1e-12), np.array([np.nan, 1., 0., 0.])]:
            bad = self.a.copy()
            bad.iloc[0] = row
            with self.assertRaises(ValueError):
                unit_response(bad)

    def test_unit_fit_is_svd_of_training_centered_units(self):
        unit, _ = unit_response(self.a)
        fit = fit_axes(self.log.iloc[:16], unit.iloc[:16], self.meta)
        z = (self.log.iloc[:16]-self.log.iloc[:16].mean())/self.log.iloc[:16].std(ddof=1)
        family = z.T.groupby(self.meta.family, sort=True).mean().T
        cross = (family-family.mean()).to_numpy().T @ (unit.iloc[:16]-unit.iloc[:16].mean()).to_numpy()
        u, _, vt = np.linalg.svd(cross, full_matrices=False)
        np.testing.assert_allclose(abs(u[:, 0] @ fit['family_weight']), 1., atol=1e-12)
        np.testing.assert_allclose(abs(vt[0] @ fit['neural_weight']), 1., atol=1e-12)
        np.testing.assert_allclose(fit['neural_mean'], unit.iloc[:16].mean(), atol=1e-14)
        test = project_axes(self.log.iloc[16:], unit.iloc[16:], fit)
        np.testing.assert_allclose(test.y, (unit.iloc[16:]-unit.iloc[:16].mean()) @ fit['neural_weight'])

    def test_control_keeps_raw_x_and_both_directions(self):
        train = self.log.index[:16]
        raw = fit_axes(self.log.loc[train], self.a.loc[train], self.meta)
        original_mean = raw['neural_mean'].copy()
        unit, _ = unit_response(self.a)
        control = frozen_raw_axes_with_unit_target(self.log.loc[train], unit.loc[train], raw)
        before = project_axes(self.log, self.a, raw)
        after = project_axes(self.log, unit, control)
        np.testing.assert_array_equal(before.x, after.x)
        pd.testing.assert_series_equal(raw['neural_weight'], control['neural_weight'])
        pd.testing.assert_series_equal(raw['family_weight'], control['family_weight'])
        pd.testing.assert_series_equal(raw['neural_mean'], original_mean)
        np.testing.assert_allclose(after.y, (unit-unit.loc[train].mean()) @ raw['neural_weight'])
        expected = (before.loc[train].x @ after.loc[train].y)/(before.loc[train].x @ before.loc[train].x)
        self.assertAlmostEqual(control['gamma'], expected)


if __name__ == '__main__':
    unittest.main()
