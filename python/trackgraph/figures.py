"""Figures drawn directly from development data and timed benchmark results."""
from collections import Counter, defaultdict
import hashlib
import math
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from .experiment import edges_from


def plot(event, event_data, ranks, edges_path, metrics, timings, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": event})
    outputs = []

    def save(name, title, xlabel, ylabel, draw):
        fig, ax = plt.subplots(figsize=(6.4, 4.3), layout="constrained")
        draw(ax)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        for extension in ("png", "svg"):
            path = output / f"{name}.{extension}"
            fig.savefig(path, dpi=240, metadata={"Date": None} if extension == "svg" else None)
            outputs.append(path.name)
        plt.close(fig)

    hits, truth, _ = event_data
    coords = np.array([(h["x"], h["y"], h["z"]) for h in hits.values()])
    x, y, z = coords.T
    save("event_xy", f"TrackML {event} · all hits", "x [mm]", "y [mm]",
         lambda ax: (ax.scatter(x, y, s=.3, alpha=.25, rasterized=True), ax.set_aspect("equal")))
    save("event_rz", f"TrackML {event} · all hits", "z [mm]", "r [mm]",
         lambda ax: ax.scatter(z, np.hypot(x, y), s=.3, alpha=.25, rasterized=True))
    barrel = [h for h in hits.values() if h["volume_id"] == 8]

    def layers(ax):
        for layer in ranks:
            rows = [h for h in barrel if h["layer_id"] == layer]
            ax.scatter([h["z"] for h in rows], [math.hypot(h["x"], h["y"]) for h in rows],
                       s=1, alpha=.45, label=str(layer), rasterized=True)
        ax.legend(title="Layer")
    save("barrel_layers", f"TrackML {event} · volume 8 hits", "z [mm]", "r [mm]", layers)

    paths = defaultdict(list)
    for row in truth.values():
        if row["particle_id"]:
            paths[row["particle_id"]].append((row["tx"], row["ty"], row["tz"]))
    particles = [pid for pid in sorted(paths) if len(paths[pid]) >= 4][:12]

    def trajectories(ax, pids):
        for pid in pids:
            points = sorted(paths[pid], key=lambda p: math.hypot(*p[:2]))
            ax.plot([p[0] for p in points], [p[1] for p in points], marker=".", linewidth=.8)
        ax.set_aspect("equal")
    save("truth_particle", f"TrackML {event} · truth-only particle hits", "x [mm]", "y [mm]",
         lambda ax: trajectories(ax, particles[:1]))
    save("truth_particles", f"TrackML {event} · truth-only particle hits", "x [mm]", "y [mm]",
         lambda ax: trajectories(ax, particles))
    degree = Counter()
    sector = {h["hit_id"] for h in barrel if abs(math.atan2(h["y"], h["x"])) < .15 and abs(h["z"]) < 100}
    by_transition = defaultdict(list)
    by_label = defaultdict(list)
    for a, b in edges_from(edges_path):
        degree.update((a, b))
        if a in sector and b in sector:
            pid = truth[a]["particle_id"]
            positive = bool(pid and pid == truth[b]["particle_id"])
            transition = ranks[hits[a]["layer_id"]]
            by_transition[transition].append((a, b, positive))
            by_label[transition, positive].append((a, b, positive))

    def sample(groups, limit):
        rng = random.Random(int.from_bytes(hashlib.sha256(event.encode()).digest()[:8]))
        return [row for key in sorted(groups)
                for row in rng.sample(groups[key], min(limit, len(groups[key])))]

    candidates = sample(by_transition, 150)
    labeled_edges = sample(by_label, 60)

    def candidate(ax, labeled):
        xy = {i: (hits[i]["x"], hits[i]["y"]) for i in sector}
        if xy:
            ax.scatter(*zip(*xy.values()), s=3, color="#555555")
        if labeled:
            for positive, color, name in ((False, "#d96c39", "Other edge"),
                                          (True, "#176d8a", "Same nonzero particle")):
                segments = [(xy[a], xy[b]) for a, b, same in labeled_edges if same == positive]
                ax.add_collection(LineCollection(segments, colors=color, linewidths=.6, alpha=.6))
                ax.plot([], [], color=color, label=f"{name} ({len(segments)} shown)")
            ax.legend()
        else:
            ax.add_collection(LineCollection([(xy[a], xy[b]) for a, b, _ in candidates],
                                             colors="#176d8a", linewidths=.5, alpha=.45))
        ax.set_aspect("equal")
    save("candidate", f"TrackML {event} · barrel sector", "x [mm]", "y [mm]",
         lambda ax: candidate(ax, False))
    save("candidate_truth", f"TrackML {event} · stratified truth-labeled edge sample", "x [mm]", "y [mm]",
         lambda ax: candidate(ax, True))

    def curve(ax, metric):
        for name in sorted({m["event"] for m in metrics}):
            rows = [m for m in metrics if m["event"] == name
                    and m[metric] is not None and m["edge_recall"] is not None]
            ax.plot([m[metric] for m in rows], [m["edge_recall"] for m in rows], "o-", label=name)
            for row in rows:
                ax.annotate(row["cut"], (row[metric], row["edge_recall"]),
                            xytext=(-5, 7), textcoords="offset points", ha="right")
        ax.set_ylim(0, 1.02)
        ax.legend()
    save("recall_edges", "Volume 8 geometric cut sweep", "Candidate edges", "Eligible edge recall",
         lambda ax: curve(ax, "candidate_edges"))
    save("recall_purity", "Volume 8 geometric cut sweep", "Edge purity", "Eligible edge recall",
         lambda ax: curve(ax, "edge_purity"))

    def runtime(ax):
        labels = [f"{r['event'][-4:]} / {r['cut']}" for r in timings if r["backend"] == "brute"]
        for offset, backend in ((-.17, "brute"), (.17, "indexed")):
            rows = [r for r in timings if r["backend"] == backend]
            ax.bar(np.arange(len(labels)) + offset, [r["build_ms_median"] for r in rows],
                   width=.34, yerr=[r["build_ms_mad"] for r in rows], label=backend)
        ax.set_xticks(range(len(labels)), labels, rotation=15)
        ax.legend()
    save("runtime", "Single-thread CPU graph build · median ± MAD", "Event / cut", "Build time [ms]", runtime)
    distribution = Counter(degree[h["hit_id"]] for h in barrel)
    save("node_degree", f"TrackML {event} · reference cut", "Total degree", "Barrel hits",
         lambda ax: ax.bar(list(distribution), list(distribution.values()), width=.9))
    return outputs
