"""Fixed chemical PCs, complete features, train-only transformation and signs."""
import unittest

import numpy as np
import pandas as pd

from poster_analysis.chemical_pca_comparison import (
    AXES, fit_family_pca, quantile_axis_bins, transform_family_pca, validate_pca_axes,
)
from poster_analysis.independent_global_score import chemical_validation_folds


class ChemicalPcaComparison(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        self.family = pd.DataFrame(rng.normal(size=(12, 5))*[8, 3, 1, 2, 5],
            index=[f'T{i:02d}' for i in range(12)], columns=['F5', 'F2', 'F4', 'F1', 'F3'])

    def test_centered_covariance_pca_keeps_all_features_without_sd_scaling(self):
        pca = fit_family_pca(self.family)
        parameters = pca['parameters']
        self.assertEqual(set(parameters.index), set(self.family.columns))
        np.testing.assert_allclose(parameters.family_mean,
                                   self.family.loc[:, parameters.index].mean(), atol=1e-14)
        expected = np.linalg.eigvalsh(self.family.cov().to_numpy())[::-1]
        np.testing.assert_allclose(pca['spectrum'].explained_variance.iloc[:2], expected[:2])
        np.testing.assert_allclose(pca['scores'].var(ddof=1), expected[:2])
        np.testing.assert_allclose(pca['scores'].mean(), 0, atol=1e-14)
        np.testing.assert_allclose(parameters[['PC1', 'PC2']].to_numpy().T @ parameters[['PC1', 'PC2']].to_numpy(), np.eye(2), atol=1e-14)

    def test_pc_ordinal_and_sign_do_not_depend_on_column_order_or_neural_data(self):
        pca = fit_family_pca(self.family)
        reordered = fit_family_pca(self.family.iloc[:, ::-1])
        pd.testing.assert_frame_equal(pca['scores'], reordered['scores'])
        pd.testing.assert_frame_equal(pca['parameters'], reordered['parameters'])
        for pc, anchor in zip(['PC1', 'PC2'], pca['sign_anchor_families']):
            self.assertGreater(pca['parameters'].loc[anchor, pc], 0)
        self.assertGreaterEqual(pca['spectrum'].explained_variance.iloc[0],
                                pca['spectrum'].explained_variance.iloc[1])

    def test_test_chemistry_does_not_change_training_pca(self):
        train, test = self.family.iloc[:8], self.family.iloc[8:]
        pca = fit_family_pca(train)
        changed_test = test+1000
        after = fit_family_pca(train)
        pd.testing.assert_frame_equal(pca['parameters'], after['parameters'])
        transformed = transform_family_pca(changed_test, pca['parameters'])
        expected = ((changed_test.loc[:, pca['parameters'].index]-train.mean())
                    @ pca['parameters'][['PC1', 'PC2']])
        np.testing.assert_allclose(transformed, expected)

    def test_quantile_bins_use_every_strain_and_actual_coordinate_medians(self):
        scores = pd.Series(np.arange(106.), index=[f'S{i:03d}' for i in range(106)])
        membership, bins = quantile_axis_bins(scores)
        self.assertEqual(len(membership), 106)
        self.assertEqual(len(bins), 10)
        self.assertTrue(bins.n_strains.between(10, 11).all())
        np.testing.assert_allclose(bins.score_median,
            membership.groupby('score_bin').chemical_score.median())

    def test_all_fold_pca_parameters_are_independent_of_neural_targets(self):
        rng = np.random.default_rng(2)
        x = self.family.copy()
        metadata = pd.DataFrame({'family': ['A', 'A', 'B', 'C', 'D']}, index=x.columns)
        context = pd.DataFrame({'genus': ['G1']*4+['G2']*4+['G3']*4}, index=x.index)
        a = pd.DataFrame(rng.normal(size=(12, 3)), index=x.index, columns=['N1', 'N2', 'N3'])
        chemical = chemical_validation_folds(x, metadata, context)
        original = validate_pca_axes(x, metadata, a, context, chemical['folds'], chemical['chemical_parameters'])
        changed = a.copy()
        changed.loc['T11'] += 100
        repeated = validate_pca_axes(x, metadata, changed, context, chemical['folds'], chemical['chemical_parameters'])
        pd.testing.assert_frame_equal(original['pca_parameters'], repeated['pca_parameters'])
        pd.testing.assert_frame_equal(original['explained_variance'], repeated['explained_variance'])
        heldout = original['predictions'].scheme.eq('leave_one_strain_out') & original['predictions'].strain.eq('T11')
        np.testing.assert_allclose(original['predictions'].loc[heldout, 'predicted'],
                                   repeated['predictions'].loc[heldout, 'predicted'], atol=1e-13)
        self.assertEqual(set(original['predictions'].axis), set(AXES))

    def test_missing_families_or_insufficient_rank_raise(self):
        pca = fit_family_pca(self.family)
        with self.assertRaisesRegex(ValueError, 'Every fitted family'):
            transform_family_pca(self.family.iloc[:, :3], pca['parameters'])
        with self.assertRaisesRegex(ValueError, 'two nonzero'):
            fit_family_pca(self.family*0)
