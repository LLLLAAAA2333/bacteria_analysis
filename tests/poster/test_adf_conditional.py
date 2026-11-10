from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'poster/src'))
from poster_analysis.adf_conditional import partial_association, conditional_ridge_path
from poster_analysis.neural_chemical_followup import ridge_path


class ConditionalTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(91)
        self.g=np.repeat(['a','b','c'],12)
        self.tg=np.array(['a','b','c','a','b','c'])
        self.x=rng.normal(size=(36,2)); self.z=rng.normal(size=(36,2))
        self.tx=rng.normal(size=(6,2)); self.tz=rng.normal(size=(6,2))
        self.y=self.x@np.array([[1.,-2.],[.3,.8]])+self.z@np.array([[3.,1.],[-1.,.4]])
        self.y+=np.repeat([1.,5.,-3.],12)[:,None]+rng.normal(size=(36,2))*.1

    def fit(self,lambdas):
        return conditional_ridge_path(self.x,self.y,self.z,self.tx,self.tz,self.g,self.tg,lambdas)

    def test_matches_augmented_normal_equations(self):
        out=self.fit([.001,.2,30.,np.inf])
        scales=self.x.std(axis=0)
        d=(self.g[:,None]==np.unique(self.g)).astype(float)
        td=(self.tg[:,None]==np.unique(self.g)).astype(float)
        design=np.c_[d,self.z,self.x/scales]
        test=np.c_[td,self.tz,self.tx/scales]
        for j,lam in enumerate([.001,.2,30.]):
            penalty=np.diag([0.]*5+[len(self.x)*lam]*2)
            solution=np.linalg.solve(design.T@design+penalty,design.T@self.y)
            np.testing.assert_allclose(out['prediction'][j],test@solution,atol=1e-11)
        np.testing.assert_allclose(out['prediction'][-1],out['baseline'],atol=1e-12)

    def test_no_nuisance_matches_existing_ridge(self):
        empty=np.empty((36,0)); te=np.empty((6,0)); lam=[.001,.1,100,np.inf]
        new=conditional_ridge_path(self.x,self.y,empty,self.tx,te,self.g,self.tg,lam)
        old=ridge_path(self.x,self.y,self.tx,lam,train_genus=self.g,test_genus=self.tg)
        np.testing.assert_allclose(new['prediction'],old['prediction'],atol=1e-11)

    def test_nuisance_shifts_do_not_change_adf_coefficient(self):
        first=self.fit([.01,.3])
        self.y+=self.z@np.array([[8.,2.],[-5.,3.]])+np.repeat([9.,-8.,7.],12)[:,None]
        second=self.fit([.01,.3])
        np.testing.assert_allclose(first['coefficient'],second['coefficient'],atol=1e-11)

    def test_partial_slope_matches_full_ols(self):
        rng=np.random.default_rng(5)
        z=rng.normal(size=(40,2)); x=z[:,0]+rng.normal(size=40)
        y=2*x-z[:,0]+.6*z[:,1]+rng.normal(size=40)*.1
        part=partial_association(x,y,z)
        beta=np.linalg.lstsq(np.c_[np.ones(40),z,x],y,rcond=None)[0][-1]
        self.assertAlmostEqual(part['slope'],beta,places=11)
        self.assertEqual(part['correlation_df'],36)

    def test_shared_covariate_removes_spurious_association(self):
        # Construct exactly orthogonal residual components; both raw variables
        # share a large common component but have zero residual correlation.
        rng=np.random.default_rng(17)
        q,_=np.linalg.qr(np.c_[np.ones(20),rng.normal(size=(20,3))])
        z=q[:,1]; x=10*z+q[:,2]; y=-10*z+q[:,3]
        self.assertLess(partial_association(x,y)['r'],-.9)
        self.assertAlmostEqual(partial_association(x,y,z)['r'],0.,places=11)

    def test_undefined_and_insufficient_partial_support(self):
        x=np.array([1.,2.,3.]); y=np.array([2.,1.,5.])
        self.assertFalse(partial_association(x,y,[1.,3.,2.])['valid'])
        self.assertTrue(np.isnan(partial_association(x,y,x)['r']))


if __name__=='__main__':
    unittest.main()
