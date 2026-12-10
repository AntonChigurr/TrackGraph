"""Run the frozen CPU feasibility experiment, with a fit/evaluation barrier."""
import os

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import csv
import ctypes
import json
import math
import statistics
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import save_json, sha256
from .phase1_data import INPUT, OUT, PHASE, WORK, Truth, edge_labels, protocol, read_graph, stage
from .phase1_model import MODELS, ObservableGraph, feature_rows, features_for, fit_model, ranked, score_models

FREEZE = WORK / "frozen_models.json"
PROTOCOL = PHASE.with_name("protocol.md")


class ResourceFailure(RuntimeError):
    pass


def peak_python_bytes():
    if os.name != "nt":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
            (name, ctypes.c_size_t) for name in
            ("peak", "working", "peak_pool", "pool", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    query = kernel.K32GetProcessMemoryInfo
    query.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_uint32)
    counters = Counters()
    return counters.peak if query(kernel.GetCurrentProcess(), ctypes.byref(counters), ctypes.sizeof(counters)) else None


def log(text):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run_log.txt").open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(text + "\n")


def build_graph(exe, config, event, cut, directory, features=False, backend="indexed"):
    args = [str(exe), str(INPUT/f"{event}-hits.csv"), "data/processed/detectors.csv", str(directory),
            backend, str(int(features)), str(config["max_edges"]), str(config["max_motif_visits"]),
            str(config["triplet_neighbors"])]
    args += [str(x) for pair in zip(cut["slope"], cut["z0"], strict=True) for x in pair]
    log("> " + subprocess.list2cmdline(args))
    try:
        run = subprocess.run(args, capture_output=True, text=True, timeout=config["timeout_seconds"])
    except subprocess.TimeoutExpired as exc:
        log(f"Timeout: {exc.timeout} s, {event} {cut['name']} {backend}")
        raise ResourceFailure(f"timeout after {exc.timeout} s") from exc
    log(run.stdout.strip() + run.stderr.strip() + f"\nexit={run.returncode}")
    if run.returncode and "budget exceeded" in run.stderr:
        raise ResourceFailure(run.stderr.strip())
    run.check_returncode()
    info = json.loads(run.stdout)
    nodes, edges = read_graph(directory)
    if len(edges) != info["edges"]:
        raise ValueError("edge count differs from CLI report")
    return nodes, edges, {"event": event, "cut": cut["name"], "backend": backend,
                          "features": features, **info}


def candidate_row(event, cut, group, nodes, edges, truth, labels):
    positives = int(labels.sum())
    degree = np.bincount(edges.ravel(), minlength=len(nodes))
    selected_degree = degree[nodes["rank"] >= 0]
    return {"event": event, "cut": cut["name"], "group": group, "status": "complete",
            "barrel_hits": len(selected_degree), "noise": int(np.count_nonzero(
                (truth.particle == 0) & (nodes["rank"] >= 0))), "particles": truth.n_particles,
            "motif_visit_bound": int(2 * (degree*degree).sum()),
            "degree_median": float(np.median(selected_degree)),
            "degree_p95": float(np.quantile(selected_degree, .95)),
            "degree_histogram": np.bincount(selected_degree).tolist(),
            "maximum_degree": int(selected_degree.max()), "isolated": int(np.count_nonzero(selected_degree == 0)),
            **truth.metrics(len(edges), edges[labels], positives)}


def candidate_sweep(exe, config, events, cuts, group):
    candidates, benchmarks = [], []
    for event in events:
        for cut in cuts:
            with tempfile.TemporaryDirectory(dir=WORK) as temp:
                try:
                    nodes, edges, info = build_graph(exe, config, event, cut, Path(temp)/"graph")
                except ResourceFailure as error:
                    candidates.append({"event": event, "cut": cut["name"], "group": group,
                                       "status": "incomplete", "error": str(error)})
                    continue
                truth = Truth(event, nodes)
                labels = edge_labels(edges, truth.particle)
                candidates.append(candidate_row(event, cut, group, nodes, edges, truth, labels))
                benchmarks.append(info)
    return candidates, benchmarks


def select_cut(config, rows, n):
    viable = []
    for cut in config["cuts"]:
        complete = [row for row in rows if row["cut"] == cut["name"] and row["status"] == "complete"
                    and row["motif_visit_bound"] <= config["max_motif_visits"]]
        if len(complete) == n:
            recall = statistics.mean(row["recall"] for row in complete)
            size = statistics.mean(row["retained"] for row in complete)
            viable.append((cut, recall, size))
    if not viable:
        raise ResourceFailure("no candidate configuration fits all development resource budgets")
    passing = [x for x in viable if x[1] >= config["target_recall"]]
    winner = min(passing, key=lambda x: x[2]) if passing else min(viable, key=lambda x: (-x[1], x[2]))
    return winner[0]


def fit(exe, config):
    events = config["fit"] + [config["tune"]]
    stage(events)
    candidates, benches = candidate_sweep(exe, config, events, config["cuts"], "development")
    save_json(OUT/"development_sweep.json", {"candidates": candidates, "benchmarks": benches})
    cut = select_cut(config, candidates, len(events))
    print("Selected candidate configuration:", cut["name"], flush=True)
    log(f"Frozen development selection: {cut['name']}")
    rng = np.random.default_rng(config["seed"])
    xs, ys, weights = [], [], []
    verified = {}
    for event in config["fit"]:
        with tempfile.TemporaryDirectory(dir=WORK) as temp:
            directory = Path(temp)/"graph"
            nodes, edges, info = build_graph(exe, config, event, cut, directory, features=True)
            benches.append(info)
            truth = Truth(event, nodes)
            labels = edge_labels(edges, truth.particle)
            for group in (False, True):
                members = np.flatnonzero(labels == group)
                size = min(config["sample_per_class"], len(members))
                if not size:
                    raise ValueError("empty class in a fitting event")
                selection = np.sort(rng.choice(members, size=size, replace=False))
                xs.append(feature_rows(ObservableGraph(directory,nodes,edges),nodes,edges,selection))
                ys.append(labels[selection])
                weights.append(np.full(size, 1/size))
            if event == config["fit"][0]:
                _, brute, brute_info = build_graph(exe, config, event, cut, Path(temp)/"brute", backend="brute")
                if not np.array_equal(edges, brute):
                    raise ValueError("selected high-recall graph differs from full-event brute force")
                benches.append(brute_info)
                verified = {"event": event, "edges": len(edges), "sha256": sha256(directory/"edges.bin"),
                            "scope": "full-event exact canonical equality"}
    matrix, labels, weight = np.concatenate(xs), np.concatenate(ys), np.concatenate(weights)
    models = {name: fit_model(features_for(name,matrix),labels,weight,config["l2"]) for name in MODELS}
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        directory = Path(temp)/"graph"
        nodes, edges, info = build_graph(exe, config, config["tune"], cut,directory,features=True)
        benches.append(info)
        scores, _, _ = score_models(ObservableGraph(directory,nodes,edges),nodes,edges,models)
        k = max(1, math.floor(config["primary_budget"]*len(edges)))
        thresholds = {name: float(np.partition(values, len(values)-k)[len(values)-k])
                      for name, values in scores.items()}
    frozen = {"config_sha256": sha256(PHASE), "protocol_sha256": sha256(PROTOCOL),
              "exe_sha256": sha256(exe), "selected": cut, "models": models, "thresholds": thresholds,
              "sample_rows": len(matrix), "verification": verified}
    save_json(FREEZE, frozen)
    save_json(OUT/"development_sweep.json", {"candidates": candidates, "benchmarks": benches})
    log(f"Model and threshold state frozen before internal evaluation: {sha256(FREEZE)}")


def summarize_distributions(graph, edges, labels):
    bins = np.linspace(0, 17, 65)
    trip_bins = np.linspace(0, 5, 65)
    distributions = {"motif_bins": bins.tolist(), "triplet_bins": trip_bins.tolist()}
    for key, group in (("true",labels),("false",~labels)):
        motif = np.log1p(graph.motifs[group,0] + graph.motifs[group,1])
        triplet = np.log1p(graph.triplets[group,0])
        distributions[key] = {"motif": np.histogram(motif,bins)[0].tolist(),
                              "triplet": np.histogram(triplet,trip_bins)[0].tolist()}
    distributions["vertex_cycles"] = np.histogram(np.log1p(graph.vertex_cycles[
        graph.in_degree + graph.out_degree > 0]), bins)[0].tolist()
    return distributions


def competing_paths(nodes, edges):
    offsets = np.r_[0,np.cumsum(np.bincount(edges[:,0],minlength=len(nodes)))]

    def next_hits(hit):
        return edges[offsets[hit]:offsets[hit+1],1].tolist()

    for a in np.flatnonzero(nodes["rank"] == 0):
        via = {}
        for b in next_hits(a):
            for c in next_hits(b):
                if c in via:
                    paths = [[int(a),via[c],c],[int(a),b,c]]
                    return [[{"r": float(np.hypot(nodes[i]["x"],nodes[i]["y"])),
                              "z": float(nodes[i]["z"]),
                              "phi": float(np.arctan2(nodes[i]["y"],nodes[i]["x"]))} for i in path]
                            for path in paths]
                via[c] = b
    return []


def evaluate(exe, config):
    frozen = json.loads(FREEZE.read_text())
    if any(frozen[key] != sha256(path) for key,path in
           (("config_sha256",PHASE),("protocol_sha256",PROTOCOL),("exe_sha256",exe))):
        raise ValueError("config, protocol or executable changed after fitting")
    events = config["evaluation"]
    log(f"Opening only internal development evaluation: {', '.join(events)}")
    stage(events)
    development = json.loads((OUT/"development_sweep.json").read_text())
    rows, benchmarks = candidate_sweep(exe,config,events,config["cuts"][:1],"internal")
    records, curves, examples = [], {}, {}
    cut = frozen["selected"]
    for event in events:
        total_started = perf_counter()
        with tempfile.TemporaryDirectory(dir=WORK) as temp:
            directory = Path(temp)/"graph"
            try:
                nodes, edges, info = build_graph(exe,config,event,cut,directory,features=True)
            except ResourceFailure as error:
                rows.append({"event":event,"cut":cut["name"],"group":"internal",
                             "status":"incomplete","error":str(error)})
                continue
            truth = Truth(event,nodes)
            labels = edge_labels(edges,truth.particle)
            positives = int(labels.sum())
            base = candidate_row(event,cut,"internal",nodes,edges,truth,labels)
            rows.append(base)
            start = perf_counter()
            graph = ObservableGraph(directory,nodes,edges)
            setup_ms = (perf_counter()-start)*1000
            scores, inference, feature_ms = score_models(graph,nodes,edges,frozen["models"])
            if event == events[0]:
                examples = {"distribution":summarize_distributions(graph,edges,labels),
                            "competing_paths":competing_paths(nodes,edges), "event":event}
            for model, values in scores.items():
                start = perf_counter()
                order, ap, curve = ranked(values,labels)
                rank_ms = (perf_counter()-start)*1000
                curves[f"{event}/{model}"] = curve
                selections = [(str(rate),order[:math.floor(rate*len(edges))]) for rate in config["budgets"]]
                selections.append(("fixed_threshold",np.flatnonzero(values>=frozen["thresholds"][model])))
                for budget, selection in selections:
                    start = perf_counter()
                    retained_edges = edges[selection]
                    filter_ms = (perf_counter()-start)*1000
                    true_edges = retained_edges[labels[selection]]
                    measured = truth.metrics(len(selection),true_edges,positives)
                    records.append({"event":event,"model":model,"budget":budget,
                                    "average_precision":ap,"rank_ms":rank_ms,"filter_ms":filter_ms,
                                    "inference_ms":inference[model],"retained_edge_payload_bytes":len(selection)*8,
                                    "disconnected_before":base["disconnected"],
                                    "four_layer_paths_before":base["four_layer_paths"],**measured})
            info.update(feature_setup_ms=setup_ms, feature_matrix_ms=feature_ms,
                        python_peak_working_set_bytes=peak_python_bytes(),
                        shared_inference_ms=sum(inference.values()),
                        wall_evaluation_ms=(perf_counter()-total_started)*1000)
            benchmarks.append(info)
            del graph
    results = {"selected":cut,"frozen":{k:v for k,v in frozen.items() if k!="models"},
               "engineering_status":"complete" if all(any(r["event"]==e for r in records) for e in events) else "partial",
               "candidates":development["candidates"]+rows,"ablation":records,
               "examples":examples,"pr_curves":curves}
    public_example = {k:v for k,v in examples.items() if k != "competing_paths"}
    if examples:
        public_example["competing_paths_rendered"] = bool(examples["competing_paths"])
    save_json(OUT/"metrics.json",{**results,"examples":public_example})
    write_table(OUT/"event_metrics.csv",results["candidates"])
    write_table(OUT/"ablation_metrics.csv",records)
    write_table(OUT/"benchmark_metrics.csv",development["benchmarks"]+benchmarks)
    from .phase1_figures import plot_results
    figures = plot_results(results,benchmarks,OUT/"figures")
    save_json(OUT/"manifest.json",{"phase":1,"config_sha256":sha256(PHASE),"protocol_sha256":sha256(PROTOCOL),
                                  "frozen_model_sha256":sha256(FREEZE),"exe_sha256":sha256(exe),
                                  "split_sha256":sha256(Path("data/metadata/split.json")),
                                  "acquisition_sha256":sha256(Path("data/metadata/acquisition.json")),
                                  "geometry_sha256":sha256(Path("data/processed/detectors.csv")),
                                  "threads":1, "internal_events":events,
                                  "commands":["python -m trackgraph.phase1 fit --exe "+str(exe),
                                              "python -m trackgraph.phase1 evaluate --exe "+str(exe)],
                                  "figures":{p.name:sha256(p) for p in figures}})


def write_table(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k,v in row.items() if not isinstance(v,(dict,list))))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,columns,extrasaction="ignore",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=["fit","evaluate"])
    cli.add_argument("--exe",type=Path,required=True)
    args = cli.parse_args()
    config = protocol()
    WORK.mkdir(parents=True,exist_ok=True)
    log(f"Phase 1 {args.stage} protocol={sha256(PROTOCOL)} config={sha256(PHASE)}")
    try:
        (fit if args.stage == "fit" else evaluate)(args.exe.resolve(),config)
    except (ResourceFailure, OSError, ValueError, subprocess.SubprocessError) as error:
        log(f"INCOMPLETE {args.stage}: {type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
