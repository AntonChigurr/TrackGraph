import itertools as it
import unittest

import numpy as np

from trackgraph.phase1 import select_cut
from trackgraph.phase1_data import Truth
from trackgraph.phase1_model import fit_model, ranked


class PhaseOne(unittest.TestCase):
    def test_dual_euler_exhaustively(self):
        # More than one thousand labelled graphs before the triangle-free filter.
        for n in range(1, 6):
            vertices = range(n)
            pairs = list(it.combinations(vertices, 2))
            triples = list(it.combinations(vertices, 3))
            for mask in range(1 << len(pairs)):
                edges = {edge for i, edge in enumerate(pairs) if (mask >> i) & 1}

                def induced_edges(face):
                    return sum(edge in edges for edge in it.combinations(face, 2))

                if any(induced_edges(t) == 3 for t in triples):
                    continue
                # Construct the ordinary cut facets first, then use the
                # definition of the dual independently of the local counts.
                universe = set(vertices)
                facets = [universe.difference(t) for t in triples if induced_edges(t) < 2]
                degree = [sum(v in e for e in edges) for v in vertices]
                cycles = sum(induced_edges(f) == 4 for f in it.combinations(vertices, 4)
                             if all(induced_edges(t) == 2 for t in it.combinations(f, 3)))
                f_dual = []
                for size in range(1,n+1):
                    f_dual.append(sum(not any(universe.difference(f) <= facet for facet in facets)
                                      for f in it.combinations(vertices,size)))
                expected = [n,len(pairs),sum(d*(d-1)//2 for d in degree),cycles]
                self.assertEqual(f_dual,(expected+[0]*n)[:n])
                observed = sum((-1)**i*count for i,count in enumerate(f_dual))
                self.assertEqual(observed,expected[0]-expected[1]+expected[2]-expected[3])

    def test_tie_aware_average_precision(self):
        order, ap, _ = ranked(np.array([.9,.9,.2,.1]), np.array([False,True,True,False]))
        self.assertEqual(order.tolist(), [0,1,2,3])
        self.assertAlmostEqual(ap, (1/2 + 2/3)/2)

    def test_fit_separates_ordered_examples(self):
        model = fit_model(np.array([[-2],[-1],[1],[2]],dtype=float),
                          np.array([0,0,1,1]),np.ones(4),.006)
        self.assertGreater(model["weight"][0],0)

    def test_cut_selection_respects_cap(self):
        config = {"cuts":[{"name":"wide"},{"name":"expanded"},{"name":"too_big"}],
                  "max_motif_visits":100,"target_recall":.95}
        rows = [dict(cut=name,status="complete",motif_visit_bound=cost,retained=size,recall=recall)
                for name,cost,size,recall in (("wide",10,20,.8),("expanded",50,90,.96),
                                             ("too_big",110,80,.99)) for _ in range(2)]
        self.assertEqual(select_cut(config,rows,2)["name"],"expanded")

    def test_true_path_can_survive_an_isolated_hit(self):
        truth = Truth.__new__(Truth)
        truth.particle = np.array([1,1,1,1,1,2,2],dtype=np.int32)
        truth.ranks = np.array([0,1,1,2,3,0,2])
        truth.selected = np.arange(7)
        truth.eligible = np.array([0,5,0])
        truth.layers = np.array([0,4,2])
        truth.multi = np.array([False,True,True])
        truth.pt = np.array([0,1,.3])
        truth.nhits = np.array([0,5,2])
        metrics = truth.metrics(3,np.array([[0,1],[1,3],[3,4]]),4)
        self.assertEqual(metrics["four_layer_paths"],1)
        self.assertEqual(metrics["connected"],0)
        self.assertEqual(metrics["disconnected"],2)
        self.assertEqual(metrics["fragments_of_multi_hit_particles"],{1:3,4:1})
        self.assertEqual(metrics["conditional_recall"],.75)
        self.assertEqual(metrics["recall"],.6)
