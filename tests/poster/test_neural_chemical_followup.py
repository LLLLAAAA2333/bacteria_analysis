"""Scientific-contract checks for the 29 October follow-up."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'poster/src'))
from poster_analysis.neural_chemical_followup import (
    chemical_indices, covariance_partition, common_chemical_direction,
    ridge_path, neural_feature_sets, decode_source_groups, prediction_summary)


def example_arrays():
    rng = np.random.default_rng(83)
    n, cells = 12, ['A', 'B', 'C']
    t = np.arange(40)
    templates = np.array([np.exp(-t/9), np.sin(t/12), np.exp(-((t-14)/8)**2)])
    means = rng.uniform(.2, 2, (n, 3, 1))*templates[None]+rng.normal(0, .04, (n, 3, 40))
    ids = [f'A{i:03d}' for i in range(n)]
    dates = [f'd{i//4}' for i in range(n)]
    return dict(means=means, counts=np.full((n, 3), 3), snr=np.ones((n, 3)),
        conditions=np.array(list(zip(ids, dates))), cells=np.array(cells)), ids


class FollowupTests(unittest.TestCase):
    def test_family_weighting_and_common_shift(self):
        meta = pd.DataFrame({'family': ['a', 'a', 'b', 'c', 'd'],
            'SubClass': ['Amino acids, peptides, and analogues']*3+['other']*2},
            index=list('abcde'))
        log = pd.DataFrame(np.arange(20).reshape(4, 5), columns=meta.index)
        result = chemical_indices(log, meta, minimum_families=2)
        np.testing.assert_allclose(result['weights'].overall, [.125, .125, .25, .25, .25])
        np.testing.assert_allclose(result['weights'].amino_level, [.25, .25, .5, 0, 0])
        shifted = chemical_indices(log.add([1, -2, 3, 4], axis=0), meta, minimum_families=2)
        np.testing.assert_allclose(shifted['values'].amino_relative, result['values'].amino_relative)
        np.testing.assert_allclose(shifted['values'].overall-result['values'].overall, [1, -2, 3, 4])

    def test_covariance_partition_and_singleton(self):
        frame = pd.DataFrame(dict(x=[0, 1, 2, 3, 5, 8, 15],
            y=[1, 0, 2, 6, 3, 8, 5], genus=['a']*3+['b']*3+['c']))
        summary, within = covariance_partition(frame)
        for term in ['xx', 'xy', 'yy']:
            self.assertAlmostEqual(summary['total_'+term], summary['within_'+term]+summary['between_'+term])
        np.testing.assert_allclose(within.groupby('genus')[['x', 'y']].mean(), 0, atol=1e-14)
        self.assertEqual(summary['n_within_rows'], 6)
        np.testing.assert_allclose(within.iloc[-1][['x', 'y']].to_numpy(float), 0)

    def test_common_chemical_basis(self):
        p = pd.DataFrame(dict(family=['f1', 'f1', 'f2'], family_size=[2, 2, 1],
                              sd=[2., 4., 3.]), index=['a', 'b', 'c'])
        state = dict(chemical_parameters=p, family_weight=pd.Series([.6, .8], index=['f1', 'f2']))
        ref_sd = pd.Series([3., 2., 5.], index=p.index)
        common = common_chemical_direction(state, ref_sd)
        raw_difference = np.array([2., -1., 4.])
        direct = .6*(raw_difference[0]/2+raw_difference[1]/4)/2+.8*raw_difference[2]/3
        self.assertAlmostEqual((raw_difference/ref_sd)@common, direct)

    def test_ridge_against_independent_normal_equation(self):
        rng = np.random.default_rng(4)
        x, y, test = rng.normal(size=(21, 5)), rng.normal(size=(21, 2)), rng.normal(size=(7, 5))
        x[:, -1] = 2
        lam = .3
        fitted = ridge_path(x, y, test, [lam, np.inf])
        xm, xs = x.mean(0), x.std(0)
        xs[xs <= 1e-8] = 1.
        z = (x-xm)/xs
        b = np.linalg.solve(z.T@z+len(x)*lam*np.eye(x.shape[1]), z.T@(y-y.mean(0)))
        expected = (test-xm)/xs@b+y.mean(0)
        np.testing.assert_allclose(fitted['prediction'][0], expected, atol=1e-12)
        np.testing.assert_allclose(fitted['prediction'][1], np.tile(y.mean(0), (len(test), 1)), atol=1e-12)

    def test_unpenalized_genus_intercepts(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(15, 3))
        genus = np.repeat(['a', 'b', 'c'], 5)
        y = x@np.array([[1., .4], [-1., .8], [2., -.2]])+np.repeat([[0., 5.], [10., -2.], [-5., 3.]], 5, axis=0)
        test = rng.normal(size=(3, 3))
        labels = np.array(['c', 'b', 'a'])
        lam = .4
        fitted = ridge_path(x, y, test, [lam, np.inf], train_genus=genus, test_genus=labels)
        xs = x.std(0)
        dummies = pd.get_dummies(genus, dtype=float).to_numpy()
        design = np.c_[dummies, x/xs]
        penalty = np.diag([0.]*3+[len(x)*lam]*3)
        b = np.linalg.solve(design.T@design+penalty, design.T@y)
        test_design = np.c_[pd.get_dummies(labels, dtype=float).to_numpy(), test/xs]
        np.testing.assert_allclose(fitted['prediction'][0], test_design@b, atol=1e-11)
        expected = np.stack([y[genus == g].mean(0) for g in labels])
        np.testing.assert_allclose(fitted['prediction'][1], expected, atol=1e-12)

    def test_templates_ignore_heldout_curves_and_epochs_are_exact(self):
        arrays, ids = example_arrays()
        first = neural_feature_sets(arrays, ids[:8], ids)
        changed = {k: v.copy() for k, v in arrays.items()}
        changed['means'][8:] *= -100
        second = neural_feature_sets(changed, ids[:8], ids)
        np.testing.assert_allclose(first['templates'], second['templates'], atol=1e-13)
        for model in first['features']:
            np.testing.assert_allclose(first['features'][model].iloc[:8], second['features'][model].iloc[:8], atol=1e-13)
        np.testing.assert_allclose(first['features']['epoch_means'].iloc[:, 0], arrays['means'][:, 0, :10].mean(1))

    def test_nested_test_targets_never_affect_their_predictions(self):
        arrays, ids = example_arrays()
        idx = pd.Index(ids, name='strain')
        source = np.repeat(['S1', 'S2', 'S3'], 4)
        genus = np.tile(['a', 'b', 'c', 'd'], 3)
        targets = pd.DataFrame({'t1': np.arange(12)/3, 't2': np.sin(np.arange(12))}, index=idx)
        cohort = pd.DataFrame({'genus': genus}, index=idx)
        assignment = pd.DataFrame({'source_group': source}, index=idx)
        membership = pd.DataFrame({'sample_id': ids, 'date': arrays['conditions'][:, 1],
                                    'animal_id': [f'{g}::w1' for g in source]})
        first = decode_source_groups(arrays, targets, cohort, assignment, membership, lambdas=[.1, 10., np.inf])
        changed = targets.copy()
        changed.loc[source == 'S1'] += 10000
        second = decode_source_groups(arrays, changed, cohort, assignment, membership, lambdas=[.1, 10., np.inf])
        a = first['predictions'].query('source_group == "S1"')
        b = second['predictions'].query('source_group == "S1"')
        np.testing.assert_allclose(a[['predicted', 'baseline']], b[['predicted', 'baseline']], atol=1e-12)
        np.testing.assert_array_equal(a.lambda_, b.lambda_)
        sizes = first['predictions'].groupby(['task', 'representation', 'target']).strain.nunique()
        self.assertTrue(sizes.eq(12).all())
        summary, _ = prediction_summary(first['predictions'])
        self.assertTrue(np.isfinite(summary.gain).all())


if __name__ == '__main__':
    unittest.main()
