"""Truth-only evaluation of outward adjacent-layer edges."""
from collections import Counter, defaultdict
from itertools import combinations
import math


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def strata(particle):
    pt = math.hypot(particle["px"], particle["py"])
    eta = abs(math.asinh(particle["pz"] / pt)) if pt else math.inf
    return (("pt", "<0.5" if pt < .5 else "0.5–2" if pt < 2 else ">=2"),
            ("abs_eta", "<1" if eta < 1 else "1–2" if eta < 2 else ">=2"),
            ("nhits", "<8" if particle["nhits"] < 8 else ">=8"))


def evaluate(hits, truth, particles, ranks, edges):
    if truth.keys() != hits.keys():
        raise ValueError("hit and truth keys differ")
    labels = {hit: row["particle_id"] for hit, row in truth.items()}
    if set(labels.values()) - particles.keys() - {0}:
        raise ValueError("missing particle label")
    selected = {hit: ranks[row["layer_id"]] for hit, row in hits.items() if row["volume_id"] == 8}
    counts = defaultdict(Counter)
    for hit, rank in selected.items():
        if labels[hit]:
            counts[labels[hit]][rank] += 1
    eligible = {}
    distinct_pairs = 0
    same_layer_pairs = 0
    for particle, per_layer in counts.items():
        same_layer_pairs += sum(n * (n - 1) // 2 for n in per_layer.values())
        eligible[particle] = sum(n * per_layer.get(rank + 1, 0) for rank, n in per_layer.items())
        distinct_pairs += sum(a * b for a, b in combinations(per_layer.values(), 2))
    degree = Counter()
    accepted = Counter()
    observed = set()
    parent = {}

    def root(hit):
        trail = []
        while hit in parent:
            trail.append(hit)
            hit = parent[hit]
        for member in trail:
            parent[member] = hit
        return hit

    for source, target in edges:
        if source not in selected or target not in selected or selected[target] != selected[source] + 1:
            raise ValueError("invalid candidate edge topology")
        if (source, target) in observed:
            raise ValueError("duplicate candidate edge")
        observed.add((source, target))
        degree.update((source, target))
        if labels[source] and labels[source] == labels[target]:
            accepted[labels[source]] += 1
            a, b = root(source), root(target)
            if a != b:
                parent[max(a, b)] = min(a, b)
    components = defaultdict(set)
    for hit in selected:
        if labels[hit]:
            components[labels[hit]].add(root(hit))
    multi_hit = {pid for pid, layers in counts.items() if sum(layers.values()) >= 2}
    possible = {pid for pid in multi_hit if len(counts[pid]) >= 2
                and max(counts[pid]) - min(counts[pid]) + 1 == len(counts[pid])}
    totals = defaultdict(lambda: [0, 0])
    for pid, denominator in eligible.items():
        for quantity, group in strata(particles[pid]):
            record = totals[(quantity, group)]
            record[0] += accepted[pid]
            record[1] += denominator
    true_count, edge_count, eligible_count = sum(accepted.values()), len(observed), sum(eligible.values())
    return {
        "total_hits": len(hits), "selected_hits": len(selected), "truth_particles": len(particles),
        "noise_fraction": ratio(sum(label == 0 for label in labels.values()), len(labels)),
        "noise_hits": sum(label == 0 for label in labels.values()),
        "selected_noise_hits": sum(labels[hit] == 0 for hit in selected),
        "selected_noise_fraction": ratio(sum(labels[hit] == 0 for hit in selected), len(selected)),
        "candidate_edges": edge_count, "true_edges": true_count, "false_edges": edge_count-true_count,
        "eligible_truth_edges": eligible_count, "cross_layer_same_particle_pairs": distinct_pairs,
        "nonadjacent_cross_layer_pairs": distinct_pairs-eligible_count, "same_layer_pairs": same_layer_pairs,
        "topology_pair_coverage": ratio(eligible_count, distinct_pairs),
        "edge_recall": ratio(true_count, eligible_count), "edge_purity": ratio(true_count, edge_count),
        "average_degree": ratio(2 * edge_count, len(selected)),
        "average_in_degree": ratio(edge_count, len(selected)),
        "average_out_degree": ratio(edge_count, len(selected)),
        "multi_hit_barrel_particles": len(multi_hit),
        "topologically_connectable_particles": len(possible),
        "connected_by_accepted_truth_edges": sum(len(components[pid]) == 1 for pid in multi_hit),
        "isolated_fraction": ratio(len(selected)-len(degree), len(selected)),
        "maximum_degree": max(degree.values(), default=0),
        "strata": [{"variable": k[0], "bin": k[1], "true_edges": values[0],
                    "eligible_truth_edges": values[1], "edge_recall": ratio(*values)}
                   for k, values in sorted(totals.items())],
    }
