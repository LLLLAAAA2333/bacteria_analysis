"""Contracts for unified-score generalization and genus controls."""
import unittest
import numpy as np
import pandas as pd

from poster_analysis.constants import NEURONS
from poster_analysis.global_score import (
    eligible_inputs, genus_controls, validation_splits, fit_fold,
    summarize_predictions, full_data_description,
)


class GlobalScoreContracts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261012)
        ids = [f'T{i}' for i in range(12)]
        latent = rng.normal(size=(12, 1))
        self.x = pd.DataFrame(latent + .12*rng.normal(size=(12, 6)), index=ids,
                              columns=[f'c{i}' for i in range(6)])
        self.metadata = pd.DataFrame({'family':['a','a','b','c','d','e']}, index=self.x.columns)
        self.y = pd.DataFrame(rng.normal(size=(12,13)), index=ids, columns=NEURONS)
        self.y = self.y.div(np.linalg.norm(self.y,axis=1),axis=0)
        self.genus = pd.Series(['A']*4+['B']*4+['C']*3+['singleton'],index=ids,name='genus')

    def test_genus_model_matches_independent_dummy_variable_ols(self):
        score = self.x.iloc[:,0]
        result = genus_controls(score,self.y,self.genus,score,self.genus)
        dummy = pd.get_dummies(self.genus,dtype=float).to_numpy()
        design = np.column_stack([dummy,score.to_numpy()])
        beta = np.linalg.lstsq(design,self.y.to_numpy(),rcond=None)[0]
        np.testing.assert_allclose(result['genus_score'],design@beta,atol=1e-12)
        np.testing.assert_allclose(result['slope'],beta[-1],atol=1e-12)
        # Genus-specific neural offsets do not change the within-genus slope.
        shifted = self.y.add(self.genus.map({'A':2.,'B':-4.,'C':3.,'singleton':100.}),axis=0)
        changed = genus_controls(score,shifted,self.genus,score,self.genus)
        np.testing.assert_allclose(result['slope'],changed['slope'],atol=1e-12)

    def test_unseen_genus_is_missing_not_imputed_and_singleton_cannot_set_slope(self):
        score = self.x.iloc[:,0]
        test_score = pd.Series([0.,1.],index=['new','known'])
        test_genus = pd.Series(['unseen','A'],index=test_score.index)
        result = genus_controls(score,self.y,self.genus,test_score,test_genus)
        self.assertFalse(result['known_genus'][0])
        self.assertTrue(np.isnan(result['genus_mean'][0]).all())
        self.assertTrue(np.isnan(result['genus_score'][0]).all())
        altered = self.y.copy()
        altered.iloc[-1] += 1e6
        changed = genus_controls(score,altered,self.genus,test_score,test_genus)
        np.testing.assert_allclose(result['slope'],changed['slope'],atol=1e-12)
        np.testing.assert_allclose(result['genus_score'][1],changed['genus_score'][1],atol=1e-12)

    def test_complete_genus_leaveout_and_each_strain_once(self):
        seen = []
        for label,train,test in validation_splits(self.x.index.tolist(),self.genus,'leave_one_genus_out'):
            self.assertEqual(set(self.genus.loc[test]),{label})
            self.assertNotIn(label,set(self.genus.loc[train]))
            self.assertEqual(set(train)|set(test),set(self.x.index))
            self.assertFalse(set(train)&set(test))
            seen.extend(test)
        self.assertCountEqual(seen,self.x.index)

    def test_heldout_neural_values_do_not_affect_any_fit(self):
        train,test = self.x.index[:8].tolist(),self.x.index[8:11].tolist()
        a = fit_fold(self.x,self.metadata,self.y,self.genus,train,test)
        altered = self.y.copy()
        altered.loc[test] += 1000.
        b = fit_fold(self.x,self.metadata,altered,self.genus,train,test)
        self.assertEqual(a['selected']['state_id'],b['selected']['state_id'])
        self.assertEqual(a['selected']['axes']['module_members'],b['selected']['axes']['module_members'])
        for name in a['predictions']:
            np.testing.assert_allclose(a['predictions'][name],b['predictions'][name],atol=1e-12,equal_nan=True)
        altered_x = self.x.copy()
        altered_x.loc[test] += 1000.
        c = fit_fold(altered_x,self.metadata,self.y,self.genus,train,test)
        pd.testing.assert_frame_equal(a['selected']['model'],c['selected']['model'],atol=1e-12)
        pd.testing.assert_frame_equal(a['selected']['axes']['train_scores'],c['selected']['axes']['train_scores'])

    def test_eligibility_records_missing_nonfinite_zero_and_genus(self):
        x,y,context = self.x.copy(),self.y.copy(),self.genus.to_frame()
        x.iloc[0,0] = np.nan
        y.iloc[1] = 0.
        context.iloc[2,0] = None
        x = x.drop(index='T3')
        keep,unit,ct,audit = eligible_inputs(x,y,context)
        self.assertEqual(len(keep),8)
        self.assertEqual(set(audit.loc[~audit.included,'strain']),{'T0','T1','T2','T3'})
        self.assertIn('zero_neural_norm',audit.set_index('strain').loc['T1','exclusion_reason'])
        np.testing.assert_allclose(np.linalg.norm(unit,axis=1),1.)
        self.assertTrue(unit.index.equals(ct.index))

    def test_pooled_and_genus_equal_errors_are_distinct_and_paired(self):
        p=pd.DataFrame(dict(scheme=['leave_one_strain_out']*3, strain=['a','b','c'],genus=['A','A','B'],
            neuron=['n']*3,observed=[0.,0.,0.],known_genus=[True,True,False],
            training_mean=[1.,1.,1.],score_linear=[1.,1.,3.],
            genus_mean=[2.,2.,np.nan],genus_score=[1.,1.,np.nan]))
        perf,_=summarize_predictions(p)
        rows=perf.query('scope == "all_strains" and model == "score_linear" and neuron == "all13"').set_index('weighting')
        self.assertAlmostEqual(rows.loc['strain_equal','mse'],11/3)
        self.assertAlmostEqual(rows.loc['genus_equal','mse'],5.)
        row=perf.query('scope == "known_genus" and weighting == "strain_equal" and model == "genus_score" and neuron == "all13"').iloc[0]
        self.assertEqual(row.n_strains,2)
        self.assertAlmostEqual(row.improvement_over_genus,.75)
        with self.assertRaises(ValueError):
            summarize_predictions(pd.concat([p,p.iloc[[0]]]))

    def test_full_data_cross_products_decompose_exactly(self):
        selected,scores,decomp,description=full_data_description(self.x,self.metadata,self.y,self.genus.to_frame())
        np.testing.assert_allclose(decomp.cross_product_total,decomp.cross_product_within+decomp.cross_product_between,atol=1e-12)
        r=description.iloc[0]
        self.assertAlmostEqual(r.score_total_ss,r.score_within_genus_ss+r.score_between_genus_ss)
        self.assertEqual(len(scores),len(self.x))
        self.assertIsNotNone(selected['state_id'])


if __name__ == '__main__':
    unittest.main()
