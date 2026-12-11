"""Hybrid hit ownership and append-only score fixtures."""
import unittest

import numpy as np

from trackgraph.phase2_metrics import match

try:
    import torch
except ModuleNotFoundError:
    torch=None


@unittest.skipIf(torch is None,"isolated ML environment required")
class HybridTests(unittest.TestCase):
    def test_empty_deterministic_capacity_and_id_offset(self):
        from trackgraph.phase9 import append_tracks,residual_rows
        f=np.array([4,4,0,0,0,0])
        np.testing.assert_array_equal(residual_rows(f),[2,3,4,5])
        np.testing.assert_array_equal(append_tracks(f,np.empty((0,3),int),6),f)
        paths=np.array([[2,3,-1],[4,5,-1]])
        result=append_tracks(f,paths,6)
        np.testing.assert_array_equal(result,[4,4,5,5,6,6])
        np.testing.assert_array_equal(append_tracks(f,paths,6),result)
        np.testing.assert_array_equal(append_tracks(np.zeros(0,int),np.empty((0,3),int),0),[])
        for invalid in (np.array([[0,2]]),np.array([[2,2]]),np.array([[2,7]]),np.array([[2,-1]])):
            with self.assertRaises(ValueError):
                append_tracks(f,invalid,6)

    def test_graph_oracle_ignores_noise_and_broken_chains(self):
        from trackgraph.phase9_audit import longest_pure
        labels=np.array([1,1,1,2,0,0])
        rank=np.array([0,1,2,3,0,1])
        e=np.array([[0,1],[1,2],[2,3],[4,5]])
        np.testing.assert_array_equal(longest_pure(labels,rank,e,3),[1,3,1])
        np.testing.assert_array_equal(longest_pure(labels,rank,e[1:],3),[1,2,1])


class MatchMonotonicityTests(unittest.TestCase):
    def test_preserved_tracks_keep_their_score_and_fakes_can_increase(self):
        p=np.array([1,1,1,2,2,2,0,0])
        weights=np.array([1,1,1,1,1,1,0,0.])
        e=np.array([False,True,True])
        count=np.bincount(p)
        f=np.array([1,1,0,0,0,0,0,0])
        t=np.array([1,1,0,2,2,0,3,3])
        old,_=match(f,p,count,weights,e)
        new,_=match(t,p,count,weights,e)
        self.assertAlmostEqual(old["barrel_score"],2/6)
        self.assertAlmostEqual(new["barrel_score"],4/6)
        self.assertEqual(new["matched_particles"],2)
        self.assertGreater(new["fake_rate"],old["fake_rate"])
