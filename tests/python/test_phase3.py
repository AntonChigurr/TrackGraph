import itertools
import unittest

import numpy as np

from trackgraph.phase3_opt import flow,greedy,pack_exact,repair,validate_packing
from trackgraph.phase3_physics import candidates,physics,pure_path_counts


def exhaustive(n,links,weights,penalty):
    by_source=[[] for _ in range(n)]
    for (a,b),w in zip(links,weights,strict=True):
        by_source[a].append((b,w))
    possible=[]
    def extend(i,mask,s):
        for j,w in by_source[i]:
            visit=mask|(1<<j)
            possible.append((visit,s+w-penalty))
            extend(j,visit,s+w)
    for i in range(n):
        extend(i,1<<i,0)
    values={0:0}
    for mask,value in possible:
        for used,best in list(values.items()):
            if not used&mask:
                values[used|mask]=max(best+value,values.get(used|mask,0))
    return max(values.values())


class PhaseThree(unittest.TestCase):
    def test_reference_reroutes_from_five_to_eight(self):
        paths,total,_=flow(4,[(0,2),(0,3),(1,2)],[6,5,5],1)
        self.assertEqual(paths,[[0,3],[1,2]])
        self.assertEqual(total,8)

    def test_optional_tracks_and_overflow_guard(self):
        self.assertEqual(flow(3,[(0,1)],[4],5)[:2],([],0))
        self.assertEqual(flow(5,[(0,1),(1,2)],[4,4],5)[:2],([[0,1,2]],3))
        with self.assertRaises(ValueError):
            flow(2,[(0,1)],[10**30],1)
        with self.assertRaises(ValueError):
            flow(2,[(1,0)],[4],1)

    def test_flow_matches_independent_exhaustive_enumeration(self):
        rng=np.random.default_rng(194713)
        links=list(itertools.combinations(range(7),2))
        for _ in range(80):
            edges=[e for e in links if rng.random()<.25]
            weights=rng.integers(1,10,len(edges)).tolist()
            penalty=int(rng.integers(1,12))
            tracks,total,_=flow(7,edges,weights,penalty)
            flattened=list(itertools.chain.from_iterable(tracks))
            self.assertEqual(len(flattened),len(set(flattened)))
            self.assertTrue(all(len(t)>=2 for t in tracks))
            self.assertEqual(total,exhaustive(7,edges,weights,penalty))

    def test_conflict_repairs_and_exact_packing(self):
        paths=np.array([[0,2,-1,-1],[0,3,-1,-1],[1,2,-1,-1]])
        utilities=np.array([5.,4.,4.])
        selection,owner=greedy(paths,utilities,4)
        self.assertEqual(utilities[selection].sum(),5)
        fixed,details=repair(paths,utilities,selection,owner,2,7)
        self.assertEqual(details["one_for_two"],1)
        self.assertEqual(utilities[fixed].sum(),8)
        selection,status,u=pack_exact(paths,utilities,4,10,2.)
        self.assertEqual(status,"optimal")
        self.assertEqual(u,8)
        self.assertEqual(pack_exact(paths,utilities,4,2,2.)[1],"resource_limited")
        with self.assertRaises(ValueError):
            validate_packing(paths,np.ones(3,dtype=bool),4)
        fixed,change=repair(paths,np.array([9.,4.,4.]),np.array([False,True,True]),
                            np.array([1,2,2,1]),1,7)
        self.assertTrue(fixed[0])
        self.assertEqual(change["two_for_one"],1)
        first=greedy(paths,np.ones(3),4)[0]
        np.testing.assert_array_equal(first,greedy(paths,np.ones(3),4)[0])

    def test_physics_missing_and_degenerate(self):
        nodes=np.zeros(4,dtype=[("x","f8"),("y","f8"),("z","f8")])
        nodes["x"]=[10,20,30,40]
        nodes["y"]=[1,1,1.000000001,1]
        nodes["z"]=[1,2,3,4]
        paths=np.array([[0,1,-1,-1],[0,1,2,3],[0,0,2,-1]])
        features=physics(nodes,paths)
        self.assertTrue(np.isfinite(features).all())
        self.assertTrue((features[0]==0).all())
        self.assertLess(abs(features[1,0]),1e-8)
        self.assertAlmostEqual(features[1,2],0.)
        self.assertEqual(features[2,4],1.)

    def test_path_generation_cap_and_tie(self):
        edges=np.array([[0,1],[0,2],[1,3],[2,3]],dtype=np.int32)
        found,_=candidates(edges,np.ones(4),4,1,10)
        self.assertTrue(np.any(np.all(found==np.array([0,1,3,-1]),axis=1)))
        with self.assertRaisesRegex(RuntimeError,"cap exceeded"):
            candidates(edges,np.ones(4),4,2,2)

    def test_pure_path_count_keeps_distinct_branches(self):
        edges=np.array([[0,1],[0,2],[1,3],[2,3],[3,4]])
        self.assertEqual(pure_path_counts(5,edges),[5,4,2])
