import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from trackgraph.data import read_rows, save_json, sha256, split_events, stage
from trackgraph.metrics import evaluate


class PhaseZero(unittest.TestCase):
    def test_exact_particle_id(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "particles.csv"
            p.write_text("particle_id,vx,vy,vz,px,py,pz,q,nhits\n18446744073709551615,0,0,0,1,0,0,1,4\n")
            self.assertEqual(next(read_rows(p, "particles"))["particle_id"], 2**64-1)
            p.write_text(p.read_text().replace(",1,0,0,1,4", ",nan,0,0,1,4"))
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                list(read_rows(p, "particles"))

    def test_split(self):
        ids = [f"event{i:09}" for i in range(100)]
        split = split_events(ids, 3)
        self.assertEqual(split, split_events(reversed(ids), 3))
        groups = [split[name] for name in ("development", "validation", "locked")]
        self.assertEqual(list(map(len, groups)), [60, 20, 20])
        self.assertEqual(len(set(sum(groups, []))), 100)

    def test_stage_only_development(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            events = [f"event{i:09}" for i in range(5)]
            with ZipFile(base / "train_sample.zip", "w") as z:
                for event in events:
                    for kind in ("hits", "truth", "cells", "particles"):
                        z.writestr(f"train/{event}-{kind}.csv", "fixture")
            with ZipFile(base / "detectors.zip", "w") as z:
                z.writestr("detectors.csv", "fixture")
            stage(base, base / "out", base / "metadata",
                  {"inspection_events": 1, "graph_events": 1, "split_seed": 3})
            split = json.loads((base / "metadata/split.json").read_text())
            self.assertEqual({p.name for p in (base / "out").glob("*")},
                             {"detectors.csv"} | {f"{split['development'][0]}-{kind}.csv"
                                                for kind in ("hits", "truth", "cells", "particles")})
            (base / "detectors.zip").unlink()
            direct = base / "detectors-zenodo.csv"
            direct.write_text("direct geometry fixture")
            save_json(base / "metadata/detector_geometry.json", {"sha256": sha256(direct)})
            config = {"inspection_events": 1, "graph_events": 1, "split_seed": 3}
            stage(base, base / "direct", base / "metadata", config)
            self.assertEqual((base / "direct/detectors.csv").read_bytes(), direct.read_bytes())
            direct.write_text("tampered")
            with self.assertRaisesRegex(ValueError, "checksum"):
                stage(base, base / "direct", base / "metadata", config)

    def test_metrics(self):
        hits = {i: {"volume_id": 8, "layer_id": k} for i, k in enumerate([2,2,4,4,6], 1)}
        pid = 2**60 + 1
        truth = {i: {"particle_id": pid if i != 4 else 0} for i in hits}
        particles = {pid: {"px": 1, "py": 0, "pz": 0, "nhits": 4}}
        ranks = {2: 0, 4: 1, 6: 2}
        result = evaluate(hits, truth, particles, ranks, [(1,3),(1,4),(3,5)])
        self.assertEqual(result["eligible_truth_edges"], 3)
        self.assertEqual(result["nonadjacent_cross_layer_pairs"], 2)
        self.assertEqual(result["same_layer_pairs"], 1)
        self.assertEqual(result["edge_recall"], 2/3)
        self.assertEqual(result["edge_purity"], 2/3)
        self.assertEqual(result["noise_fraction"], 1/5)
        self.assertEqual(result["isolated_fraction"], 1/5)
        self.assertEqual(result["average_in_degree"], 3/5)
        self.assertEqual(result["average_out_degree"], 3/5)
        self.assertEqual(result["topologically_connectable_particles"], 1)
        self.assertEqual(result["connected_by_accepted_truth_edges"], 0)
        connected = evaluate(hits, truth, particles, ranks, [(1,3),(2,3),(3,5)])
        self.assertEqual(connected["connected_by_accepted_truth_edges"], 1)
        self.assertIsNone(evaluate({}, {}, {}, ranks, [])["edge_recall"])
        self.assertIsNone(evaluate(hits, truth, particles, ranks, [])["edge_purity"])
        with self.assertRaises(ValueError):
            evaluate(hits, truth, particles, ranks, [(1,5)])
        with self.assertRaises(ValueError):
            evaluate(hits, truth, particles, ranks, [(1,3),(1,3)])


if __name__ == "__main__":
    unittest.main()
