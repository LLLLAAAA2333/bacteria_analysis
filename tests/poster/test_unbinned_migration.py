"""Scientific contracts for current 40-point inputs and train-only validation."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from poster_analysis.preparation import fit_representation, build_display_tables, _template_table
from poster_analysis.provenance import TIME_PARAMETERS, require_bundle
from poster_analysis.repeatability import heldout_fold, split_cosine, _partition_animals
from poster_analysis.local_states import fit_one_fold


class UnbinnedMigrationContracts(unittest.TestCase):
    def test_display_crops_full_fit_and_preserves_missing(self):
        raw = np.ones((3, 2, 4, 40))
        raw[:, 0, :, 30:] = 8.
        raw[:, 1, 2] = np.nan
        fit = fit_representation(raw, None, ['A', 'B'], threshold=None, bin_seconds=1)
        before = fit['templates'].copy()
        display = build_display_tables(fit, [('A', 'd'), ('B', 'd')], ['a','b','c','d'])
        rows = display['figure_row_order'].strain.tolist()
        expected = fit['reconstruction'][[['A','B'].index(s) for s in rows], :, :25]
        np.testing.assert_allclose(display['display_profile'], expected.reshape(2, -1), equal_nan=True)
        np.testing.assert_array_equal(fit['templates'], before)
        self.assertFalse(np.allclose(before[0], np.ones(40)))  # late responses participate
        self.assertTrue(np.isnan(expected[rows.index('B'), 2]).all())
        table = _template_table(fit, ['a','b','c','d'])
        np.testing.assert_array_equal(table.query('cell == "a"').time_s, np.arange(40))

    def test_current_reader_refuses_old_resolution_and_wrong_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for override in [dict(representation='binned_5s_template'),
                             dict(fit_times_s=list(range(8))), dict(display_times_s=list(range(5)))]:
                manifest = {**TIME_PARAMETERS, **override, 'output_sha256': {}}
                (path/'manifest.json').write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'Incompatible representation'):
                    require_bundle(path)

    def test_split_compares_shapes_not_just_coefficients_and_zero_is_undefined(self):
        left, right = np.zeros((2, 4, 40)), np.zeros((2, 4, 40))
        left[..., 0], right[..., 39] = 1., 1.
        similarity, support = split_cosine(left, right)
        np.testing.assert_allclose(similarity, 0)
        np.testing.assert_array_equal(support, 4)
        right[:] = 0.
        self.assertTrue(np.isnan(split_cosine(left, right)[0]).all())

    def test_loao_target_changes_cannot_change_training_fit_or_prediction(self):
        raw = np.ones((4, 2, 4, 40)) * np.arange(1,5)[:,None,None,None]
        first = heldout_fold(raw, None, ['A','B'], 0)
        changed = raw.copy(); changed[0] = np.arange(40) * 70.
        second = heldout_fold(changed, None, ['A','B'], 0)
        np.testing.assert_array_equal(first['actual'], raw[0])
        self.assertEqual(first['actual'].shape[-1], 40)
        for method in ['filtered_fit','unfiltered_fit']:
            for key in ['snr','templates','coefficients','reconstruction']:
                np.testing.assert_allclose(first[method][key], second[method][key], equal_nan=True)

    def test_animal_partition_balances_each_batch(self):
        animals = ['d1|a','d1|b','d1|c','d1|d','d2|a','d2|b','d2|c']
        left = _partition_animals(animals, np.random.default_rng(20261001))
        self.assertEqual(left[:4].sum(), 2)
        self.assertIn(left[4:].sum(), [1,2])
        self.assertFalse(set(np.array(animals)[left]) & set(np.array(animals)[~left]))

    def test_local_selection_and_prediction_do_not_read_test_targets(self):
        ids = ['a','b','c','d','held']
        x = pd.DataFrame({f'm{i}': np.arange(5.)*(i+1) for i in range(3)}, index=ids)
        meta = pd.DataFrame({'family':['f1','f2','f3']}, index=x.columns)
        y = pd.DataFrame({'ADF':np.arange(5.)/5, 'ASH':np.arange(5.)/10}, index=ids)
        first = fit_one_fold(x, meta, y, ids[:4], ids[4:], objective='adf_minus_ash')
        changed = y.copy(); changed.loc['held'] = [1e6,-1e6]
        second = fit_one_fold(x, meta, changed, ids[:4], ids[4:], objective='adf_minus_ash')
        pd.testing.assert_frame_equal(first['predictions'], second['predictions'])
        pd.testing.assert_frame_equal(first['fitted']['candidates'], second['fitted']['candidates'])
        # Fewer than three families preserves the no-candidate training-mean rule.
        meta['family'] = 'one'
        fallback = fit_one_fold(x, meta, y, ids[:4], ids[4:], objective='adf_minus_ash')
        self.assertTrue(fallback['fitted']['mean_fallback'])
        pd.testing.assert_frame_equal(fallback['predictions'], fallback['baseline'])
