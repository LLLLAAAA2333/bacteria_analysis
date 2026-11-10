"""Small exact checks for direction, amplitude scale, and covariance identity."""
import numpy as np
import pandas as pd
import unittest

from poster_analysis.family_amplitude_diagnostics import (
    GLOBAL, cancellation_decomposition, fit_separate_scores, validate_all_families,
)
from poster_analysis.independent_global_score import chemical_validation_folds, fit_global_score


def test_separate_models_keep_opposite_directions_and_amplitude_scale():
    x = np.arange(7.) - 3
    s = pd.DataFrame({'up': x, 'down': -2*x})
    a = pd.DataFrame({'n1': 4+3*x, 'n2': -1-.5*x})
    fitted = fit_separate_scores(s, a)
    np.testing.assert_allclose(fitted['slopes'], [[3, -.5], [-1.5, .25]])
    np.testing.assert_allclose(fitted['intercepts'], [[4, -1], [4, -1]])
    np.testing.assert_allclose(fitted['summary'].training_r2_all13, 1)
    scaled = fit_separate_scores(s, 10*a)
    np.testing.assert_allclose(scaled['slopes'], 10*fitted['slopes'])
    np.testing.assert_allclose(scaled['summary'].training_r2_all13,
                               fitted['summary'].training_r2_all13)


def test_exact_opposites_cancel_without_discarding_either_family():
    x = np.arange(7.) - 3
    a = pd.DataFrame({'n1': 3*x, 'n2': -.5*x})
    s = pd.DataFrame({'f1': x, 'f2': -x})
    result = cancellation_decomposition(s, a)
    np.testing.assert_allclose(result['neurons'].net_covariance, 0, atol=1e-14)
    np.testing.assert_allclose(result['neurons'].absolute_net_fraction, 0)
    np.testing.assert_allclose(result['summary']['vector_net_fraction'], 0, atol=1e-14)
    assert result['summary']['negative_direction_pair_fraction'] == 1
    assert result['summary']['cross_family_score_variance'] < 0


def test_aligned_families_retain_covariance_and_global_identity():
    x = np.arange(7.) - 3
    a = pd.DataFrame({'n1': 2*x, 'n2': -.5*x})
    s = pd.DataFrame({'f1': x, 'f2': 2*x, 'f3': 3*x})
    result = cancellation_decomposition(s, a)
    np.testing.assert_allclose(result['neurons'].absolute_net_fraction, 1)
    np.testing.assert_allclose(result['summary']['vector_net_fraction'], 1)
    assert result['summary']['identity_max_error'] < 1e-12


def test_individual_r2_values_are_not_additive_for_correlated_families():
    x = np.arange(7.) - 3
    s = pd.DataFrame({'duplicate1': x, 'duplicate2': x})
    a = pd.DataFrame({'n1': 2*x, 'n2': -.5*x})
    fitted = fit_separate_scores(s, a)
    np.testing.assert_allclose(fitted['summary'].training_r2_all13.sum(), 2)
    result = cancellation_decomposition(s, a)
    np.testing.assert_allclose(result['summary']['vector_net_fraction'], 1)


def test_misaligned_indices_and_constant_scores_raise():
    s = pd.DataFrame({'s': [1., 2., 3.]}, index=['a', 'b', 'c'])
    a = pd.DataFrame({'n': [1., 2., 3.]}, index=['a', 'c', 'b'])
    with unittest.TestCase().assertRaisesRegex(ValueError, 'align'):
        fit_separate_scores(s, a)
    with unittest.TestCase().assertRaisesRegex(ValueError, 'zero training variance'):
        fit_separate_scores(s*0, a.reindex(s.index))


def test_heldout_neural_values_do_not_change_their_training_models_or_scores():
    rng = np.random.default_rng(17)
    x = pd.DataFrame(rng.normal(size=(9, 5)), index=[f'T{i}' for i in range(9)])
    x.columns = [f'C{i}' for i in range(5)]
    metadata = pd.DataFrame({'family': ['F1', 'F1', 'F2', 'F3', 'F4']}, index=x.columns)
    context = pd.DataFrame({'genus': ['G1']*3+['G2']*3+['G3']*3}, index=x.index)
    a = pd.DataFrame(rng.normal(size=(9, 3)), index=x.index, columns=['N1', 'N2', 'N3'])
    chemical = chemical_validation_folds(x, metadata, context)
    scores = fit_global_score(x, metadata)['family_scores']
    names = scores.columns.tolist()+[GLOBAL]
    original = validate_all_families(x, a, context, chemical['folds'],
                                    chemical['chemical_parameters'], names)
    changed = a.copy()
    changed.loc['T8'] += 100
    repeated = validate_all_families(x, changed, context, chemical['folds'],
                                    chemical['chemical_parameters'], names)
    heldout_fold = chemical['folds'].index[
        chemical['folds'].scheme.eq('leave_one_strain_out') & chemical['folds'].fold_id.eq('T8')][0]
    np.testing.assert_allclose(original['slopes'][heldout_fold], repeated['slopes'][heldout_fold], atol=1e-13)
    np.testing.assert_allclose(original['intercepts'][heldout_fold], repeated['intercepts'][heldout_fold], atol=1e-13)
    si = original['schemes'].tolist().index('leave_one_strain_out')
    np.testing.assert_allclose(original['predictions'][si, 8], repeated['predictions'][si, 8], atol=1e-13)


def load_tests(loader, tests, pattern):
    """Keep these small function checks compatible with repository unittest."""
    return unittest.TestSuite(unittest.FunctionTestCase(function)
        for name, function in sorted(globals().items()) if name.startswith('test_') and callable(function))
