"""Synthetic pixel-surface, cluster and path fixtures."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

try:
    import torch
except ModuleNotFoundError:
    torch=None

if torch is not None:
    from trackgraph.phase7_core import cell_features,construct,geometry
    from trackgraph.phase3_opt import greedy,validate_packing


@unittest.skipIf(torch is None,"requires the isolated ML environment")
class PixelTests(unittest.TestCase):
    def test_fastrack_dummy_and_id_round_trip(self):
        from experiments.phase7.competitor import decode_fastrack
        from trackgraph.phase7 import labels
        decoded=decode_fastrack(np.array([1,1,2,2,2,2,2]))
        np.testing.assert_array_equal(decoded,[1,1,0,0,0,0,0])
        with self.assertRaises(ValueError):
            decode_fastrack(np.array([1,1,2,2]))
        frame=pd.DataFrame({"hit_id":[700,3,99]})
        with TemporaryDirectory() as folder:
            path=Path(folder)/"assignments.csv"
            pd.DataFrame({"hit_id":[99,700],"track_id":[1,1]}).to_csv(path,index=False)
            np.testing.assert_array_equal(labels(frame,path),[1,0,1])

    def test_both_endcaps_and_transition_order(self):
        surfaces,lookup,pairs=geometry(pd.read_csv(Path("data/processed/detectors.csv")))
        self.assertEqual(len(surfaces),18)
        self.assertLess(lookup[7,14],lookup[7,2])
        self.assertLess(lookup[9,2],lookup[9,14])
        self.assertTrue(np.all(pairs[:,0]<pairs[:,1]))
        self.assertTrue(any(a<4 and b==4 for a,b,*_ in pairs))
        self.assertTrue(any(a<4 and b==11 for a,b,*_ in pairs))
        self.assertFalse(any(4<=a<11<=b for a,b,*_ in pairs))
        self.assertTrue(any(skip for *_,skip in pairs))

    def test_cell_duplicates_and_degenerate_orientation(self):
        f=pd.DataFrame({"volume_id":[8,8],"layer_id":[2,2],"module_id":[1,1],"hit_id":[1,2]})
        module=pd.read_csv("data/processed/detectors.csv")
        c=pd.DataFrame({"hit_id":[1,1,2],"ch0":[3,3,4],"ch1":[7,7,1],"value":[1.,2.,-1.]})
        result=cell_features(f,c,module)
        self.assertAlmostEqual(result[0,0],np.log1p(1))
        self.assertAlmostEqual(result[0,1],np.log1p(3))
        np.testing.assert_array_equal(result[:,7:10],0)
        np.testing.assert_array_equal(result[:,-1],[0,1])
        self.assertTrue(np.isfinite(result).all())

    def test_variable_length_budget_and_disjoint_assignment(self):
        nodes=np.zeros(8,dtype=[("x",float),("y",float),("z",float),("rank",int)])
        nodes["x"]=np.arange(8)*8+40
        nodes["rank"]=np.arange(8)
        edges=np.column_stack((np.arange(7),np.arange(1,8),np.zeros(7,int)))
        cfg={"continuation_shortlist":6,"seed_fanout":2,"max_length":7,"candidate_limit":500}
        scores=np.full(7,.8)
        paths,utility,_=construct(nodes,edges,scores,cfg)
        self.assertEqual(np.max((paths>=0).sum(axis=1)),7)
        again,_,_=construct(nodes,edges,scores,cfg)
        np.testing.assert_array_equal(paths,again)
        active,_=greedy(paths,utility,len(nodes))
        validate_packing(paths,active,len(nodes))
        with self.assertRaisesRegex(RuntimeError,"candidate cap"):
            construct(nodes,edges,scores,{**cfg,"candidate_limit":1})
