"""Independent strict majority and synthetic prefix physics tests."""
import unittest

import numpy as np

from trackgraph.phase2_metrics import match

try:
    import torch
except ModuleNotFoundError:
    torch=None


class ScoreAudit(unittest.TestCase):
    def test_majority_duplicate_is_not_assignment_duplication(self):
        truth=np.array([1,1,1,1,1,2,2,0])
        tags=np.array([1,1,1,2,2,3,0,3])
        weights=np.array([1,1,1,1,1,2,2,0],float)
        pop=np.bincount(truth)
        metrics,detail=match(tags,truth,pop,weights,np.array([False,True,True]))
        self.assertEqual(metrics["matched_particles"],1)
        self.assertEqual(metrics["duplicate_tracks"],1)
        self.assertEqual(metrics["fragmented_particles"],1)
        self.assertAlmostEqual(metrics["barrel_score"],3/9)
        self.assertFalse(detail["matched"][2])


@unittest.skipIf(torch is None,"isolated ML environment required")
class PrefixTests(unittest.TestCase):
    def test_circle_line_and_outlier(self):
        from trackgraph.phase8_core import prefix_residual
        angle=np.arange(6)*.14
        arc=np.column_stack((50*np.cos(angle),50*np.sin(angle),10*angle))
        self.assertLess(prefix_residual(arc[None,:5],arc[5:],np.array([5]))[0],1e-8)
        displaced=arc[5:].copy()
        displaced[:,2]+=45
        self.assertGreater(prefix_residual(arc[None,:5],displaced,np.array([5]))[0],3)
        x=np.arange(6)*10.
        line=np.column_stack((x,np.zeros(len(x)),.3*x))
        self.assertLess(prefix_residual(line[None,:5],line[5:],np.array([2]))[0],1e-9)
        line[:,1]+=1e-9*np.arange(6)**2
        self.assertTrue(np.isfinite(prefix_residual(line[None,:5],line[5:],np.array([2]))).all())

    def test_fragment_compatibility_caps_and_deduplication(self):
        from trackgraph.phase8_core import stitches,unique_candidates
        n=np.zeros(7,dtype=[("x",float),("y",float),("z",float),("rank",int)])
        n["x"]=np.arange(7)*10+30
        n["rank"]=np.arange(7)
        p=np.array([[0,1,2,-1,-1,-1,-1],[3,4,5,6,-1,-1,-1]],dtype=np.int32)
        pairs=np.array([[2,3,0,0]])
        phase={"stitch_neighbors":3,"stitch_distance_mm":30,"max_stitch_pairs":10,"stitch_residual":2.2}
        paths,_,owners=stitches(n,p,np.ones(2),pairs,phase)
        np.testing.assert_array_equal(paths[0],np.arange(7))
        np.testing.assert_array_equal(owners,[[0,1]])
        self.assertEqual(len(stitches(n,p,np.ones(2),pairs[:0],phase)[0]),0)
        with self.assertRaisesRegex(RuntimeError,"stitch budget"):
            stitches(n,p,np.ones(2),pairs,{**phase,"max_stitch_pairs":0})
        path,score=unique_candidates(p[[0,1,0]],np.array([1.,2.,3.]))
        np.testing.assert_array_equal(path,p)
        np.testing.assert_array_equal(score,[3.,2.])
