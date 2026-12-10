"""Observable features and fixed-capacity CPU classifiers for the Phase 1 ablation."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

MODELS = {"A": 7, "B": 13, "C": 18, "D": 25, "C_plus": 25}
CHUNK = 200_000


def feature_rows(graph: "ObservableGraph", nodes, edges, indices):
    """Return columns A, B, C, D, then seven nonlinear geometry controls."""
    r = np.hypot(nodes["x"], nodes["y"])
    phi = np.arctan2(nodes["y"], nodes["x"])
    z = nodes["z"]
    ranks = nodes["rank"]
    s, t = edges[indices].T
    dr = r[t] - r[s]
    delta_phi = (phi[t] - phi[s] + np.pi) % (2*np.pi) - np.pi
    slope = delta_phi / dr
    dz = (z[t] - z[s]) / dr
    z0 = z[s] - r[s] * dz
    columns = [np.abs(slope)*1e3, np.abs(z0)/250, np.abs(dz), np.abs(z[s])/250,
               np.abs(z[t])/250, dr/50, ranks[s]]
    source_in, source_out, target_in, target_out = (degree[ids] for degree, ids in (
        (graph.in_degree,s), (graph.out_degree,s), (graph.in_degree,t), (graph.out_degree,t)))
    columns += [np.log1p(x) for x in (source_in, source_out, target_in, target_out,
                                     graph.density[s], graph.density[t])]
    if graph.triplets is not None:
        tr = graph.triplets[indices]
        columns += [tr[:, 0], tr[:, 1], tr[:, 2]*1e3, np.log1p(tr[:, 3]), tr[:, 4] == 0]
    else:
        columns += [np.zeros(len(s), dtype=np.float32)] * 5
    if graph.motifs is not None:
        counts = graph.motifs[indices]
        degree_product = np.maximum(1, (source_in+source_out-1).astype(np.int64) *
                                    (target_in+target_out-1))
        cycles = counts[:, 0] + counts[:, 1]
        columns += [np.log1p(counts[:, k]) for k in range(2)]
        columns += [np.log1p(graph.vertex_cycles[s]), np.log1p(graph.vertex_cycles[t]),
                    cycles/degree_product, cycles/np.maximum(1,graph.vertex_cycles[s]),
                    cycles/np.maximum(1,graph.vertex_cycles[t])]
    else:
        columns += [np.zeros(len(s), dtype=np.float32)] * 7
    a, b, d = columns[:3]
    columns += [a*a, b*b, d*d, a*b, a*d, b*d, a*columns[6]]
    result = np.column_stack(columns).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite observable feature")
    return result


class ObservableGraph:
    def __init__(self, path, nodes, edges, *, topology=True, triplets=True):
        n = len(edges)
        self.triplets = np.memmap(path/"triplets.bin", dtype="<f4", mode="r", shape=(n,5)) if n and triplets else None
        self.motifs = np.memmap(path/"motifs.bin", dtype="<u8", mode="r", shape=(n,3)) if n and topology else None
        self.vertex_cycles = np.memmap(path/"cycles.bin", dtype="<u8", mode="r", shape=(len(nodes),)) if topology else None
        self.in_degree = np.bincount(edges[:, 1], minlength=len(nodes))
        self.out_degree = np.bincount(edges[:, 0], minlength=len(nodes))
        rank = nodes["rank"]
        phi = np.arctan2(nodes["y"], nodes["x"])
        phi_cell = np.floor((phi + np.pi) / .05).astype(np.int64)
        z_cell = np.floor(nodes["z"] / 25).astype(np.int64)
        cells = np.stack((rank, phi_cell, z_cell), axis=1)
        _, inverse, frequency = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        self.density = frequency[inverse] - 1


def features_for(model, matrix):
    if model == "C_plus":
        return np.concatenate((matrix[:, :18], matrix[:, 25:]), axis=1)
    return matrix[:, :MODELS[model]]


def fit_model(x, y, weight, l2):
    x = x.astype(np.float64)
    mean = np.average(x, axis=0, weights=weight)
    scale = np.sqrt(np.average((x - mean)**2, axis=0, weights=weight))
    scale = np.where(scale > 1e-10, scale, 1)
    x = (x - mean) / scale
    weight = weight / weight.sum()

    def objective(params):
        logits = x @ params[:-1] + params[-1]
        residual = (expit(logits) - y) * weight
        penalty = l2 * np.dot(params[:-1], params[:-1]) / 2
        loss = weight @ (np.logaddexp(0, logits) - y*logits) + penalty
        gradient = np.r_[x.T @ residual + l2*params[:-1], residual.sum()]
        return loss, gradient

    fit = minimize(objective, np.zeros(x.shape[1]+1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 200, "gtol": 1e-7})
    if not fit.success:
        raise RuntimeError(f"logistic fit failed: {fit.message}")
    return {"weight": (fit.x[:-1]/scale).tolist(),
            "intercept": float(fit.x[-1] - (fit.x[:-1]/scale) @ mean), "iterations": int(fit.nit)}


def score_models(graph, nodes, edges, models):
    from time import perf_counter

    values = {name: np.empty(len(edges), dtype=np.float64) for name in models}
    times = {name: 0. for name in models}
    feature_ms = 0.
    for start in range(0, len(edges), CHUNK):
        stop = min(start + CHUNK, len(edges))
        before = perf_counter()
        x = feature_rows(graph, nodes, edges, slice(start, stop))
        feature_ms += (perf_counter() - before)*1000
        for name, params in models.items():
            before = perf_counter()
            values[name][start:stop] = features_for(name,x) @ params["weight"] + params["intercept"]
            times[name] += (perf_counter() - before)*1000
    return values, times, feature_ms


def ranked(scores, labels):
    """Exact tie-aware AP and sampled display curve; ordering breaks budget ties."""
    order = np.argsort(-scores, kind="stable")
    if not len(order):
        return order, None, []
    y = labels[order]
    cumulative = np.cumsum(y, dtype=np.int64)
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(order)-1]
    positives = int(cumulative[-1])
    if not positives:
        return order, None, []
    true = cumulative[ends]
    precision = true/(ends+1)
    ap = float(np.dot(np.diff(np.r_[0,true]), precision)/positives)
    view = np.unique(np.linspace(0,len(ends)-1,min(200,len(ends)),dtype=int))
    curve = np.stack((true[view]/positives, precision[view]), axis=1).tolist()
    return order, ap, curve
