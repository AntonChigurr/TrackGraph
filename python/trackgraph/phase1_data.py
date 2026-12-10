"""Read only frozen development events and evaluate graph labels independently."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .data import sha256

PHASE = Path("experiments/phase1/config.json")
OUT = Path("results/phase1")
WORK = Path("build/phase1")
INPUT = WORK / "data"
NODES = np.dtype([("id", "<u8"), ("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("rank", "<i4")])
IDENTITY = {"hit_id": "uint64", "particle_id": "uint64"}


def protocol():
    config = json.loads(PHASE.read_text(encoding="utf-8"))
    split = json.loads(Path("data/metadata/split.json").read_text(encoding="utf-8"))
    events = config["fit"] + [config["tune"]] + config["evaluation"]
    if (split["seed"] != config["seed"] or len(events) != 10 or len(set(events)) != 10
            or events != split["development"][:10]
            or set(events) & (set(split["validation"]) | set(split["locked"]))):
        raise ValueError("Phase 1 event boundary does not match the frozen split")
    if config["min_dr_mm"] != .000001 or not 1 <= config["max_edges"] <= 5_000_000:
        raise ValueError("unsupported graph resource protocol")
    return config


def stage(events):
    config = protocol()
    allowed = set(config["fit"] + [config["tune"]] + config["evaluation"])
    if not set(events) <= allowed:
        raise ValueError("event outside frozen Phase 1 development partition")
    manifest = json.loads(Path("data/metadata/acquisition.json").read_text(encoding="utf-8"))
    archive = Path("data/raw/train_sample.zip")
    geometry = Path("data/processed/detectors.csv")
    expected = next(row for row in manifest["archives"] if row["filename"] == archive.name)
    trusted_geometry = json.loads(Path("data/metadata/detector_geometry.json").read_text())
    if sha256(archive) != expected["sha256"] or sha256(geometry) != trusted_geometry["sha256"]:
        raise ValueError("frozen data provenance mismatch")
    INPUT.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        members = {Path(name).name: name for name in source.namelist()}
        for event in events:
            for kind in ("hits", "truth", "particles"):
                filename = f"{event}-{kind}.csv"
                dest = INPUT / filename
                with source.open(members[filename]) as src, dest.open("wb") as dst:
                    # Stream to EOF to validate the ZIP CRC without opening other entries.
                    import shutil
                    shutil.copyfileobj(src, dst)


def read_graph(path):
    nodes = np.fromfile(path / "nodes.bin", dtype=NODES)
    edges = np.fromfile(path / "edges.bin", dtype="<u4").reshape(-1, 2)
    if edges.size and (edges.max() >= len(nodes)
                       or not np.all(nodes["rank"][edges[:, 1]] - nodes["rank"][edges[:, 0]] == 1)):
        raise ValueError("invalid graph binary")
    return nodes, edges


def edge_labels(edges, particle):
    source, target = edges.T
    return (particle[source] != 0) & (particle[source] == particle[target])


class Truth:
    def __init__(self, event, nodes):
        truth = pd.read_csv(INPUT / f"{event}-truth.csv", usecols=["hit_id", "particle_id"], dtype=IDENTITY)
        particles = pd.read_csv(INPUT / f"{event}-particles.csv",
                                usecols=["particle_id", "px", "py", "nhits"], dtype={"particle_id": "uint64"})
        ids = truth["hit_id"].to_numpy()
        order = np.argsort(ids)
        where = np.searchsorted(ids[order], nodes["id"])
        if len(ids) != len(nodes) or len(np.unique(ids)) != len(ids) or np.any(where >= len(ids)):
            raise ValueError("invalid truth join")
        if not np.array_equal(nodes["id"], ids[order[where]]):
            raise ValueError("truth keys differ from hits")
        ids = truth["particle_id"].to_numpy()[order[where]]
        pids = particles["particle_id"].to_numpy()
        index = {int(pid): i + 1 for i, pid in enumerate(pids)}
        if len(index) != len(pids) or 0 in index:
            raise ValueError("invalid particles IDs")
        self.particle = np.array([index[int(pid)] if pid else 0 for pid in ids], dtype=np.int32)
        self.ranks = nodes["rank"]
        self.selected = np.flatnonzero((self.ranks >= 0) & (self.particle != 0))
        counts = np.zeros((len(pids) + 1, 4), dtype=np.int64)
        np.add.at(counts, (self.particle[self.selected], self.ranks[self.selected]), 1)
        self.totals = counts.sum(axis=1)
        self.eligible = (counts[:, :-1] * counts[:, 1:]).sum(axis=1)
        self.layers = (counts > 0).sum(axis=1)
        self.pt = np.r_[0, np.hypot(particles.px, particles.py)]
        self.nhits = np.r_[0, particles.nhits]
        self.multi = self.totals >= 2
        self.n_particles = len(pids)

    def metrics(self, retained, true_edges, candidate_positives):
        # Only truth-positive retained edges are traversed. Isolated truth hits
        # are included as one-hit components.
        parent = {int(i): int(i) for i in self.selected}

        def find(i):
            while i != parent[i]:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        reached = self.ranks == 0
        by_layer = [true_edges[self.ranks[true_edges[:, 0]] == k] for k in range(3)]
        for layer in by_layer:
            for a, b in layer.tolist():
                left, right = find(a), find(b)
                if left != right:
                    parent[max(left, right)] = min(left, right)
                if reached[a]:
                    reached[b] = True
        fragment_sizes = Counter((int(self.particle[i]), find(i)) for i in parent)
        fragments = Counter(pid for pid, _ in fragment_sizes)
        spanning = np.unique(self.particle[reached & (self.ranks == 3)])
        spanning = spanning[spanning != 0]
        multi = int(self.multi.sum())
        connected = sum(self.multi[pid] and count == 1 for pid, count in fragments.items())
        eligible = int(self.eligible.sum())
        accepted = np.bincount(self.particle[true_edges[:, 0]], minlength=len(self.eligible))
        masks = {
            "pt_lt_0.5": self.pt < .5, "pt_0.5_to_2": (self.pt >= .5) & (self.pt < 2),
            "pt_ge_2": self.pt >= 2, "nhits_lt_8": self.nhits < 8, "nhits_ge_8": self.nhits >= 8,
        }
        strata = {k: {"eligible": int(self.eligible[m].sum()), "accepted": int(accepted[m].sum())}
                  for k, m in masks.items()}
        def ratio(a, b):
            return a / b if b else None
        return {"retained": retained, "true_edges": len(true_edges), "false_edges": retained-len(true_edges),
                "eligible": eligible, "recall": ratio(len(true_edges), eligible),
                "conditional_recall": ratio(len(true_edges), candidate_positives),
                "purity": ratio(len(true_edges), retained), "connected": int(connected),
                "multi_hit_particles": multi, "connected_fraction": ratio(int(connected), multi),
                "disconnected": multi-int(connected), "four_layer_paths": len(spanning),
                "four_layer_particles": int(np.count_nonzero(self.layers == 4)),
                "fragments_of_multi_hit_particles": dict(sorted(Counter(
                    size for (pid, _), size in fragment_sizes.items() if self.multi[pid]).items())),
                "strata": strata}
