import unittest
import numpy as np

from trackgraph.phase2_metrics import BarrelTruth, match


class PhaseTwo(unittest.TestCase):
    def test_weighted_double_majority_and_noise(self):
        # Reference intersections: track 1 gets 3/4 of particle 1.
        # The other true particle is split 2+2, failing the strict truth majority.
        ids=np.array([1,1,1,1,2,2,2,2,0,0])
        tracks=np.array([1,1,1,0,2,2,3,3,4,4])
        counts=np.bincount(ids)
        eligible=np.array([False,True,True])
        weights=np.array([.05,.10,.20,.05,.15,.15,.15,.15,0,0])
        metrics,detail=match(tracks,ids,counts,weights,eligible)
        self.assertEqual(metrics["matched_particles"],1)
        self.assertEqual(metrics["fake_tracks"],3)
        self.assertEqual(metrics["fragmented_particles"],1)
        self.assertEqual(metrics["duplicate_tracks"],1)
        self.assertAlmostEqual(metrics["barrel_score"],.35)
        self.assertEqual(metrics["track_purity"],1)
        self.assertEqual(metrics["track_completeness"],.75)
        self.assertFalse(detail["good_tracks"][4])

    def test_merged_tie_and_unassigned_are_not_matched(self):
        ids=np.array([1,1,2,2,3,3])
        tracks=np.array([1,1,1,1,0,0])
        metrics,_=match(tracks,ids,np.bincount(ids),np.full(6,1/6),np.array([False,True,True,True]))
        self.assertEqual(metrics["merge_tracks"],1)
        self.assertEqual(metrics["barrel_score"],0)
        self.assertEqual(metrics["unassigned_particles"],1)
        self.assertEqual(metrics["unassigned_hits"],2)

    def test_oracle_requires_strict_majority_on_adjacent_path(self):
        truth=BarrelTruth.__new__(BarrelTruth)
        truth.uid=np.array([1,1,1,1,2,2,3,3])
        truth.ranks=np.array([0,1,1,2,0,2,2,3])
        truth.selected=np.ones(8,dtype=bool)
        truth.by_rank=np.array([[0,0,0,0],[1,2,1,0],[1,0,1,0],[0,0,1,1]])
        truth.counts=truth.by_rank.sum(axis=1)
        truth.eligible=truth.counts>=2
        truth.required=np.maximum(2,truth.counts//2+1)
        self.assertEqual(truth.topology_oracle().tolist(),[False,True,False,True])
        self.assertEqual(truth.edge_oracle(np.array([[0,1],[2,3],[6,7]])).tolist(),
                         [False,False,False,True])
        self.assertEqual(truth.edge_oracle(np.array([[0,1],[1,3],[6,7]])).tolist(),
                         [False,True,False,True])
