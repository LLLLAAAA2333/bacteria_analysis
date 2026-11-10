"""Scientific checks for frozen-score interpretation primitives."""
import unittest
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from poster_analysis.score_interpretation import correlation, weighted_ranks, broad_reference


class InterpretationTests(unittest.TestCase):
    def test_equal_weight_ranks_match_spearman_with_ties(self):
        x, y = [1,1,4,2,5,3], [5,3,1,4,2,2]
        self.assertAlmostEqual(correlation(x,y)[0],spearmanr(x,y).statistic)

    def test_genus_weighted_duplicate_does_not_change_estimate(self):
        x,y=np.array([1,3,2,4.]),np.array([2,1,3,4.])
        original=correlation(x,y)[0]
        self.assertAlmostEqual(correlation(np.r_[x,x[0]],np.r_[y,y[0]], [0.5,1,1,1,0.5])[0],original)

    def test_rank_residuals_match_independent_least_squares(self):
        x,y,z=np.array([1,4,2,5,3.]),np.array([2,4,1,3,5.]),np.array([2,1,3,5,4.])
        w=np.array([1,2,3,2,1.])
        rx,ry,rz=[weighted_ranks(v,w) for v in [x,y,z]]
        design=np.column_stack([np.ones(5),rz]);sw=np.sqrt(w)
        ex=rx-design@np.linalg.lstsq(design*sw[:,None],rx*sw,rcond=None)[0]
        ey=ry-design@np.linalg.lstsq(design*sw[:,None],ry*sw,rcond=None)[0]
        expected=np.sum(w*ex*ey)/np.sqrt(np.sum(w*ex*ex)*np.sum(w*ey*ey))
        self.assertAlmostEqual(correlation(x,y,w,z)[0],expected)

    def test_member_family_and_target_family_are_excluded(self):
        x=pd.DataFrame({'member':[0,1,2], 'alias':[4,5,6], 'a':[2,4,8],
                        'a_alias':[4,6,10], 'b':[1,2,3]})
        meta=pd.DataFrame({'family':['M','M','A','A','B']},index=x.columns)
        keep,family,centers,b,leave=broad_reference(x,meta,['member'])
        self.assertEqual(keep,['a','a_alias','b'])
        np.testing.assert_allclose(family.A,[3,5,9])
        np.testing.assert_allclose(leave.A,[-1,0,1])
        np.testing.assert_allclose(leave.B,[-2,0,4])
        np.testing.assert_allclose(b,[-1.5,0,2.5])

    def test_collinear_control_and_constant_are_not_reported_as_zero(self):
        self.assertTrue(np.isnan(correlation([1,2,3],[2,3,1],control=[1,2,3])[0]))
        self.assertTrue(np.isnan(correlation([1,2,3],[0,0,0])[0]))


if __name__=='__main__':
    unittest.main()
