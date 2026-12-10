"""Context memoization and reversible hit assignment regression fixtures."""
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch=None

if torch is not None:
    from trackgraph.phase6_core import Context,generate,multipass,seed


@unittest.skipIf(torch is None,"requires isolated ML environment")
class ContextTests(unittest.TestCase):
    def fixture(self,cache=10000,limit=100,scale=1.):
        nodes=np.zeros(6,dtype=[(key,float) for key in ("x","y","z")]+[("rank",int)])
        nodes["x"]=[0,1,2,2,3,4]
        nodes["y"]=[0,0,1,0,0,0]
        nodes["rank"]=[0,1,2,2,3,3]
        edges=np.array([[0,1],[1,2],[1,3],[2,4],[3,4],[3,5]])
        margin=np.arange(len(edges))/10
        table=np.array([[0,-1],[1,2],[3,-1],[4,5],[-1,-1],[-1,-1]])
        return Context(nodes,edges,margin,table,lambda x:scale*x[:,-1],cache,limit)

    def test_cache_semantics_and_invalidation(self):
        cached,uncached=self.fixture(),self.fixture(cache=0)
        preceding=np.array([0,0,1,2])
        for ctx in (cached,uncached):
            ctx.values(preceding[:1],1)
        np.testing.assert_array_equal(cached.values(preceding,2)[1],uncached.values(preceding,2)[1])
        self.assertGreater(cached.hits,0)
        self.assertLess(cached.unique,uncached.unique)
        new=self.fixture(scale=2.)
        self.assertEqual(new.hits,0)
        self.assertFalse(np.array_equal(new.values(preceding,2)[1],cached.values(preceding,2)[1]))

    def test_limits_empty_and_deterministic_seed(self):
        self.assertIsNone(self.fixture(cache=1).cache)
        with self.assertRaisesRegex(RuntimeError,"logical context cap"):
            self.fixture(limit=1).values(np.array([0]),2)
        ctx=self.fixture()
        self.assertEqual(ctx.values(np.empty(0,dtype=int),2)[0].shape,(0,2))
        config={"seed_candidates":2,"seed_lookahead":2,"candidate_limit":100}
        a,_=seed(ctx,"context",config,None)
        b,_=seed(ctx,"context",config,None)
        np.testing.assert_array_equal(a,b)
        one,_=generate(ctx,a,config)
        two,_=generate(self.fixture(cache=0),b,config)
        np.testing.assert_array_equal(one,two)
        with self.assertRaisesRegex(RuntimeError,"candidate cap"):
            generate(ctx,a,{"candidate_limit":1})

    def test_repair_can_remove_premature_track(self):
        paths=np.array([[0,1,2,-1],[0,3,-1,-1],[1,4,-1,-1]])
        values=np.array([5.,3.,3.])
        confidence=np.array([.8,.2,.2])
        frozen,first=multipass(paths,values,confidence,5,0.,0)
        reversible,_=multipass(paths,values,confidence,5,0.,4)
        np.testing.assert_array_equal(first,[True,False,False])
        np.testing.assert_array_equal(frozen,first)
        np.testing.assert_array_equal(reversible,[False,True,True])
        empty,_=multipass(paths[:0],values[:0],confidence[:0],5,0.,0)
        self.assertFalse(empty.any())
