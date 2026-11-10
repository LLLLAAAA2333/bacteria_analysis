"""Small-array training-template checks; no historical data or PLS fits."""
import unittest

import numpy as np

from poster_analysis.pls_fold_response import fold_amplitudes
from poster_analysis.preparation import fit_representation


def saved_arrays(curves, conditions, *, snr=None, counts=None):
    means = np.asarray(curves, float)
    if means.ndim == 2:
        means = means[:, None, :]
    return dict(means=means, conditions=np.asarray(conditions, str),
                cells=np.array([f'N{i}' for i in range(means.shape[1])]),
                counts=np.full(means.shape[:2], 2) if counts is None else np.asarray(counts),
                snr=np.ones(means.shape[:2]) if snr is None else np.asarray(snr))


class FoldResponseContracts(unittest.TestCase):
    def test_heldout_waveforms_do_not_change_training_templates(self):
        curves = np.zeros((3, 40))
        curves[0, :4] = [-2., -1., 0., 0.]
        curves[1, :4] = [-1., -2., 0., 0.]
        curves[2, :4] = [3., 1., 8., 0.]
        arrays = saved_arrays(curves, [('A', '1'), ('B', '1'), ('C', '2')])
        result = fold_amplitudes(arrays, ['A', 'B'], ['A', 'B', 'C'])
        altered = {**arrays, 'means': arrays['means'].copy()}
        altered['means'][2] *= -100.
        other = fold_amplitudes(altered, ['A', 'B'], ['A', 'B', 'C'])
        np.testing.assert_array_equal(result['templates'], other['templates'])
        np.testing.assert_array_equal(result['amplitude'].loc[['A', 'B']],
                                      other['amplitude'].loc[['A', 'B']])
        self.assertNotEqual(result['amplitude'].loc['C', 'N0'],
                            other['amplitude'].loc['C', 'N0'])
        template = result['templates'].loc['N0'].to_numpy()
        self.assertAlmostEqual(float(np.mean(template**2)), 1.)
        self.assertGreater(template[np.argmax(np.abs(template))], 0.)
        expected_c = curves[2] @ template / (template @ template)
        self.assertAlmostEqual(result['amplitude'].loc['C', 'N0'], expected_c)

    def test_date_weights_gates_and_averaging_match_existing_representation(self):
        # D has one insufficient and one usable date; its missing date is not
        # changed into a zero contribution. E's eligible gate failure is zero.
        curves = np.zeros((6, 40))
        curves[:, 0] = [2., 4., 1., 100., 5., 50.]
        curves[2, 1] = 3.
        conditions = [('A', '1'), ('A', '2'), ('B', '1'),
                      ('D', '1'), ('D', '2'), ('E', '1')]
        arrays = saved_arrays(curves, conditions,
                              counts=[[2], [2], [2], [1], [2], [2]],
                              snr=[[1.], [1.], [1.], [1.], [1.], [.1]])
        got = fold_amplitudes(arrays, ['A', 'B'], ['A', 'B', 'D', 'E'])
        # Fit the original implementation to training raw curves; repeated
        # identical animal values pass its local gate and reproduce means.
        raw = np.repeat(curves[None, :3, None, :], 2, axis=0)
        reference = fit_representation(raw, None, ['A', 'A', 'B'],
                                       threshold=.5, bin_seconds=1)
        np.testing.assert_allclose(got['templates'].to_numpy(), reference['templates'],
                                   atol=1e-13, rtol=1e-13)
        template = got['templates'].iloc[0].to_numpy()
        projected = curves @ template / (template @ template)
        self.assertAlmostEqual(got['amplitude'].loc['A', 'N0'], projected[:2].mean())
        self.assertAlmostEqual(got['amplitude'].loc['D', 'N0'], projected[4])
        self.assertEqual(got['amplitude'].loc['E', 'N0'], 0.)
        self.assertTrue(np.isnan(got['condition_coefficients'].loc[('D', '1'), 'N0']))

    def test_no_training_support_raises_instead_of_dropping_neuron(self):
        curves = np.ones((2, 1, 40))
        arrays = saved_arrays(curves, [('A', '1'), ('B', '2')], snr=[[.1], [1.]])
        with self.assertRaisesRegex(ValueError, 'No retained training conditions'):
            fold_amplitudes(arrays, ['A'], ['A', 'B'])
        arrays['snr'][0] = 1.
        arrays['means'][0] = 0.
        with self.assertRaisesRegex(ValueError, 'Unidentified training template'):
            fold_amplitudes(arrays, ['A'], ['A', 'B'])


if __name__ == '__main__':
    unittest.main()
