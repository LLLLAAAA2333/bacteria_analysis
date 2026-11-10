import json
import unittest
import numpy as np
import pandas as pd
from poster_analysis.score_interpretation import correlation
from poster_analysis.score_subsampling import rank_associations, random_subset_check


class RandomSubsetChecks(unittest.TestCase):
    def test_vectorized_statistics_match_residual_regression_with_ties(self):
        s=np.array([1,1,2,3,4,5,6.])
        y=np.array([[3,2],[2,3],[2,4],[1,6],[6,5],[4,4],[5,1.]])
        b=np.array([[5,1],[1,2],[6,2],[4,4],[3,6],[2,5],[2,3.]])
        raw,adjusted=rank_associations(s,y,b)
        for j in range(2):
            self.assertAlmostEqual(raw[j],correlation(s,y[:,j])[0])
            self.assertAlmostEqual(adjusted[j],correlation(s,y[:,j],control=b[:,j])[0])

    def test_draws_are_replayable_without_replacement_and_full_size_is_identity(self):
        ids=pd.Index([f'S{i}' for i in range(8)])
        s=pd.Series([1,3,4,2,7,5,8,6.],index=ids)
        y=pd.DataFrame({'positive':[2,5,3,1,8,4,7,6.], 'negative':[6,8,4,7,1,3,2,5.]},index=ids)
        b=pd.DataFrame({'positive':[3,2,1,6,4,5,8,7.], 'negative':[4,7,3,2,5,1,6,8.]},index=ids)
        args=(s,y,b,{'positive':1,'negative':-1})
        result=random_subset_check(*args,sizes=(4,8),n_draws=8,seed=4)
        again=random_subset_check(*args,sizes=(4,8),n_draws=8,seed=4)
        pd.testing.assert_frame_equal(result['draw_correlations'],again['draw_correlations'])
        for row in result['draw_samples'].itertuples():
            chosen=json.loads(row.strain_ids_json)
            self.assertEqual(len(chosen),row.sample_size)
            self.assertEqual(len(set(chosen)),row.sample_size)
            actual=rank_associations(s.loc[chosen],y.loc[chosen],b.loc[chosen])
            saved=result['draw_correlations'].query('sample_size == @row.sample_size and draw == @row.draw').iloc[0]
            for k,kind in enumerate(['raw','adjusted']):
                np.testing.assert_allclose(saved[[f'{kind}__{c}' for c in y]].to_numpy(float),actual[k],atol=1e-12,equal_nan=True)
        full=result['draw_correlations'].query('sample_size == 8')
        for kind in ['raw','adjusted']:
            expected=result['baseline'][f'{kind}_rho'].to_numpy()
            np.testing.assert_allclose(full[[f'{kind}__{c}' for c in y]],np.tile(expected,(8,1)),atol=1e-12)

    def test_constant_target_is_undefined_not_zero(self):
        raw,adjusted=rank_associations(np.arange(5.),np.ones((5,1)),np.array([[2],[1],[4],[3],[5.]]))
        self.assertTrue(np.isnan(raw[0]) and np.isnan(adjusted[0]))


if __name__ == '__main__':
    unittest.main()
