"""Synthetic checks for sparse models, directed ranking and inference."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None

from trackgraph.phase4_candidates import generate, order_edges
from trackgraph.phase4_diagnostics import ranking_group
from trackgraph.phase3_physics import candidates

if torch is not None:
    from trackgraph.phase4_models import Interaction, aggregate, hard_negative_index, ranking_loss


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.nodes=np.zeros(5,dtype=[(k,float) for k in ("x","y","z")])
        self.nodes["x"]=np.arange(5)+1
        self.edges=np.array([[0,1],[0,2],[1,3],[2,3],[3,4]])
        self.scores=np.ones(5)
        self.config={"candidate_limit":100,"context_limit":100,"preliminary_k":4}

    def test_baseline_and_ties(self):
        order,rank=order_edges(self.edges,self.scores)
        np.testing.assert_array_equal(order,[0,1,2,3,4])
        np.testing.assert_array_equal(rank,[0,1,0,0,0])
        paths,total,*_=generate(self.nodes,self.edges,self.scores,self.scores.copy(),1,self.config)
        ref,weights=candidates(self.edges,self.scores,5,1,100)
        np.testing.assert_array_equal(paths,ref)
        np.testing.assert_array_equal(total,weights)

    def test_budget_and_empty(self):
        with self.assertRaisesRegex(RuntimeError,"candidate cap"):
            generate(self.nodes,self.edges,self.scores,self.scores,3,{**self.config,"candidate_limit":2})
        paths,*_=generate(self.nodes,self.edges[:0],self.scores[:0],self.scores[:0],3,self.config)
        self.assertEqual(paths.shape,(0,4))

    def test_group_definitions(self):
        edges=np.array([[0,1],[0,2],[0,3],[1,3],[2,3]])
        a,b=edges.T
        rows={r["stratum"]:r for r in ranking_group(a,b,np.arange(5),
                                                    np.array([True,True,False,False,True]))}
        self.assertEqual(rows["all"]["positive_groups"],2)
        self.assertAlmostEqual(rows["all"]["no_true_fraction"],1/3)
        self.assertEqual(rows["multiple"]["recall_1"],0)
        self.assertEqual(rows["multiple"]["positive_fraction_3"],1)


@unittest.skipIf(torch is None,"requires the isolated Phase 4 PyTorch environment")
class ModelTests(unittest.TestCase):
    def test_directed_aggregate_and_isolated_hits(self):
        values=torch.tensor([[1.],[3.],[7.]])
        source,target=torch.tensor([[0,0,1],[1,2,2]])
        torch.testing.assert_close(aggregate(values,source,4),torch.tensor([[2.],[7.],[0.],[0.]]))
        torch.testing.assert_close(aggregate(values,target,4),torch.tensor([[0.],[1.],[5.],[0.]]))

    def test_backward_checkpoint_and_empty(self):
        torch.manual_seed(3)
        net=Interaction()
        n,e,index=torch.randn(5,7),torch.randn(3,22),torch.tensor([[0,0,1],[1,2,2]])
        torch.optim.Adam(net.parameters()).zero_grad()
        net(n,e,index).square().mean().backward()
        for param in net.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"model.pt"
            torch.save(net.state_dict(),path)
            restored=Interaction()
            restored.load_state_dict(torch.load(path,weights_only=True))
            torch.testing.assert_close(net(n,e,index),restored(n,e,index),rtol=0,atol=0)
        self.assertEqual(net(n,e[:0],index[:,:0]).shape,(0,))

    def test_hard_negatives_and_ranking_stability(self):
        a=np.array([0,0,0,0,1])
        labels=np.array([True,False,True,False,False])
        s=torch.tensor([-10000.,10000.,-10000.,10.,15.],requires_grad=True)
        np.testing.assert_array_equal(hard_negative_index(s.detach().numpy(),a,labels,1),[1,4])
        loss=ranking_loss(s,a,labels,2)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertEqual(s.grad[-1],0)
        self.assertEqual(ranking_loss(s,a,np.zeros(5,bool),2),0)

    def test_truth_free_context_generation(self):
        fixture=ContinuationTests()
        fixture.setUp()
        edges=fixture.edges
        paths,_,count,work=generate(fixture.nodes,edges,fixture.scores,fixture.scores,1,fixture.config,
                                    context=lambda x:x[:,-1])
        self.assertEqual(count,len(paths))
        self.assertGreater(work,0)
        self.assertTrue(np.all(paths[:,0]>=0))

    def test_partition_and_truth_free_signature(self):
        from inspect import signature
        from json import loads
        from trackgraph.phase4 import CONFIG, reconstruct
        cfg=loads(CONFIG.read_text())
        split=loads(Path("data/metadata/split.json").read_text())
        training,tuning,evaluation=(set(cfg[k]) for k in ("training","tuning","evaluation"))
        self.assertFalse(training&tuning or (training|tuning)&evaluation)
        self.assertEqual(evaluation,set(split["development"][30:40]))
        self.assertFalse((training|tuning|evaluation)&set(split["locked"]+split["validation"]))
        self.assertNotIn("truth",signature(reconstruct).parameters)

    def test_cuda_agreement(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        torch.manual_seed(10)
        net=Interaction()
        n,e,index=torch.randn(5,7),torch.randn(3,22),torch.tensor([[0,0,1],[1,2,2]])
        expected=net(n,e,index).detach()
        actual=net.cuda()(n.cuda(),e.cuda(),index.cuda()).detach().cpu()
        torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-6)
