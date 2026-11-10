from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'poster/src'))
from poster_analysis.amino_decoding import (
    AMINO_CLASS, amino_targets, fit_known_genus, error_allocation, chemical_alignment)


def synthetic_fold():
    rng = np.random.default_rng(62)
    ids = pd.Index([f's{i}' for i in range(24)])
    genus = pd.Series(np.tile(['a','a','b','b','c','c'], 4), index=ids)
    x = pd.DataFrame(rng.normal(size=(24, 3)), index=ids, columns=['N1','N2','N3'])
    y = pd.DataFrame({'target': 2*x.N1-.7*x.N3+genus.map({'a':10,'b':-3,'c':2})}, index=ids)
    train, test = ids[:18].tolist(), ids[18:].tolist()
    splits, cache = [], {}
    for k in range(3):
        val = ids[k*6:(k+1)*6].tolist()
        itr = [s for s in train if s not in val]
        splits.append({'fold':str(k), 'train':itr, 'test':val})
        cache[tuple(sorted(itr))] = x.copy()
    return x, y, genus, train, test, splits, cache


class AminoTests(unittest.TestCase):
    def test_chemical_complement_identity_and_alias_weighting(self):
        meta = pd.DataFrame(dict(family=['a','a','b','c'],
            SubClass=[AMINO_CLASS]*3+['other']), index=['a1','a2','b1','c1'])
        log = pd.DataFrame([[2,4,9,5],[4,8,1,3],[2,0,3,8]], columns=meta.index)
        out = amino_targets(log, meta)
        expected_a = pd.Series([6.,3.5,2.])
        np.testing.assert_allclose(out['values'].amino_level, expected_a)
        np.testing.assert_allclose(out['values'].amino_relative,
                                   (expected_a-log.c1)/3)
        relatives = out['values'].filter(like='relative::')
        np.testing.assert_allclose(relatives.mean(axis=1), out['values'].amino_relative)

    def test_mixed_family_is_rejected(self):
        meta = pd.DataFrame(dict(family=['a','a'], SubClass=[AMINO_CLASS,'other']), index=['a1','a2'])
        with self.assertRaisesRegex(ValueError, 'Mixed-class'):
            amino_targets(pd.DataFrame([[2.,3.]], columns=meta.index), meta)

    def test_neural_allocation_sums_to_error_improvement(self):
        rng = np.random.default_rng(10)
        c, d = rng.normal(size=(12, 5)), rng.normal(size=12)
        allocated = error_allocation(c, d)
        np.testing.assert_allclose(allocated.sum(1), d*d-(d-c.sum(1))**2)
        permutation = [3,1,4,2,0]
        np.testing.assert_allclose(error_allocation(c[:, permutation], d), allocated[:, permutation])

    def test_chemical_alignment_exact_and_shift_cancels(self):
        rng = np.random.default_rng(23)
        r, p, q = rng.normal(size=(8,4)), rng.normal(size=8), np.array([.3,.2,-.1,-.4])
        d = r@q
        a = chemical_alignment(r,q,p,d)
        shifted = chemical_alignment(r+np.arange(8)[:,None],q,p,d)
        np.testing.assert_allclose(a.sum(1), shifted.sum(1), atol=1e-12)

    def test_transferred_slopes_ignore_target_genus_chemistry(self):
        x,y,g,train,test,splits,cache = synthetic_fold()
        selected = [s for s in test if g[s]=='a']
        kwargs = dict(exclude_slope_genus='a', lambdas=[.001,.1,10.,np.inf])
        first = fit_known_genus(y.loc[train],g,x,selected,splits,cache,x.columns,**kwargs)
        changed = y.loc[train].copy()
        ix = changed.index[g.loc[train].eq('a')]
        changed.loc[ix,'target'] += 200*x.loc[ix,'N2']+50
        second = fit_known_genus(changed,g,x,selected,splits,cache,x.columns,**kwargs)
        np.testing.assert_allclose(first['coefficient'],second['coefficient'],atol=1e-12)
        np.testing.assert_allclose(first['increment'],second['increment'],atol=1e-12)
        np.testing.assert_array_equal(first['chosen_lambda'],second['chosen_lambda'])
        self.assertFalse(np.allclose(first['baseline'],second['baseline']))
        for item in first['inner_audit']:
            self.assertFalse(g.loc[item['slope_train_ids']].eq('a').any())
            self.assertFalse(g.loc[item['validation_ids']].eq('a').any())

    def test_known_model_against_augmented_normal_equations(self):
        x,y,g,train,test,splits,cache = synthetic_fold()
        lam = .2
        fit = fit_known_genus(y.loc[train],g,x,test,splits,cache,x.columns,lambdas=[lam])
        scale = x.loc[train].std(ddof=0).to_numpy()
        d = pd.get_dummies(g.loc[train],dtype=float)
        design = np.c_[d.to_numpy(),x.loc[train].to_numpy()/scale]
        penalty = np.diag([0.]*d.shape[1]+[len(train)*lam]*x.shape[1])
        coef = np.linalg.solve(design.T@design+penalty,design.T@y.loc[train].to_numpy())
        test_design = np.c_[pd.get_dummies(g.loc[test],dtype=float)[d.columns],x.loc[test].to_numpy()/scale]
        np.testing.assert_allclose(fit['prediction'],test_design@coef,atol=1e-11)


if __name__=='__main__':
    unittest.main()
