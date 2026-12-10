"""Budget and physics-normalization regression tests."""
import unittest

import numpy as np

from trackgraph.phase5_alloc import allocate,covariance_fit,distance,exact_marginals


class AllocationTests(unittest.TestCase):
    def test_unit_optimality_against_enumeration(self):
        random=np.random.default_rng(194713)
        for _ in range(25):
            values=np.sort(random.integers(0,10,size=(4,4)),axis=1)[:,::-1]
            budget=int(random.integers(0,17))
            priority=values.flatten()
            group=np.repeat(np.arange(4),4)
            target=np.tile(np.arange(4),4)
            keep=allocate(priority,group,target,budget)
            exact,_=exact_marginals(values,np.ones_like(values),budget)
            self.assertEqual(priority[keep].sum(),exact)
            for i in range(4):
                r=np.sort(target[keep][group[keep]==i])
                np.testing.assert_array_equal(r,np.arange(len(r)))

    def test_ties_and_empty(self):
        scores=np.ones(4)
        groups=np.array([0,0,1,1])
        targets=np.array([1,2,1,2])
        np.testing.assert_array_equal(allocate(scores,groups,targets,2),[0,2])
        self.assertEqual(len(allocate(scores[:0],groups[:0],targets[:0],10)),0)
        self.assertEqual(len(allocate(scores,groups,targets,0)),0)

    def test_invalid_cost_and_priority(self):
        for value in (0,-1,np.inf,np.nan):
            with self.assertRaises(ValueError):
                exact_marginals([[2]],[[value]],1)
        with self.assertRaises(ValueError):
            allocate(np.array([np.nan]),np.array([0]),np.array([1]),1)

    def test_variable_cost_and_shared_hits(self):
        optimum,which=exact_marginals([[5],[9]],[[2],[4]],4)
        self.assertEqual((optimum,which),(9,(0,1)))
        # Taking the locally best hit-disjoint track first gives 10 instead of 12.
        from trackgraph.phase3_opt import greedy
        paths=np.array([[0,1,-1,-1],[0,2,-1,-1],[1,3,-1,-1]])
        utility=np.array([10.,6.,6.])
        chosen,_=greedy(paths,utility,4)
        self.assertEqual(utility[chosen].sum(),10)
        self.assertEqual(utility[1:].sum(),12)

    def test_degenerate_covariance(self):
        values=np.ones((15,4))
        cells=np.zeros(15,int)
        state=covariance_fit(values,cells,.2)
        d=distance(values,np.full(15,7),state)
        self.assertTrue(np.all(d==0))
        self.assertTrue(np.isfinite(distance(values+.01,cells,state)).all())


class InferenceTests(unittest.TestCase):
    def test_truth_free_paths_and_ceiling(self):
        try:
            from trackgraph.phase5 import observed,make_paths
        except ModuleNotFoundError as exc:
            if exc.name!="torch":
                raise
            self.skipTest("PyTorch environment required")
        n=np.zeros(5,dtype=[(k,float) for k in ('x','y','z')]+[('rank',int)])
        n["x"]=np.arange(5)+1
        n["rank"]=[0,1,1,2,3]
        e=np.array([[0,1],[0,2],[1,3],[2,3],[3,4]])
        m=np.arange(5)/10
        cfg={"preliminary_k":4,"context_limit":100,"candidate_limit":100}
        obs=observed((n,None,None,e,m,None),cfg)
        paths,_,work=make_paths(obs,"priority",{},cfg,[4,1],None,None)
        self.assertEqual(work["length3"],4)
        self.assertEqual(work["length4"],1)
        self.assertEqual(len(paths),len(np.unique(paths,axis=0)))
        self.assertTrue(all(any(np.array_equal(p[:3],q[:3]) for q in paths[qmask])
                            for qmask in [paths[:,3]<0] for p in paths[paths[:,3]>=0]))
        with self.assertRaisesRegex(RuntimeError,"candidate cap"):
            make_paths(obs,"priority",{},{**cfg,"candidate_limit":2},[2,1],None,None)
        with self.assertRaisesRegex(RuntimeError,"context cap"):
            make_paths(obs,"priority",{},{**cfg,"context_limit":0},[2,1],None,None)
