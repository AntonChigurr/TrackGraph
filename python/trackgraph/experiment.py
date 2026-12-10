"""Reproduce the frozen Phase 0 benchmark on selected TrackML development events."""
import argparse
import csv
import json
import os
import statistics
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

from .data import load_event, save_json, sha256, split_events
from .metrics import evaluate


PHASE = Path("experiments/phase0/config.json")
METADATA = Path("data/metadata")
DATA = Path("data/processed")
OUTPUT = Path("results/phase0")
TIMINGS = ("csv_ms", "geometry_ms", "index_ms", "enumeration_ms", "storage_ms", "build_ms")


def edges_from(path):
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            yield int(row["source_hit_id"]), int(row["target_hit_id"])


def write_csv(path, rows, columns=None):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, columns or list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(PHASE.read_text())
    split = json.loads((METADATA / "split.json").read_text())
    all_events = split["development"] + split["validation"] + split["locked"]
    if split != split_events(all_events, config["split_seed"]):
        raise ValueError("split differs from frozen protocol")
    if not 1 <= config["graph_events"] <= 10 or not 1 <= config["inspection_events"] <= 5:
        raise ValueError("invalid Phase 0 event budgets")
    if config["graph_events"] > config["inspection_events"]:
        raise ValueError("plot candidates must use an inspected event")
    events = split["development"][:config["graph_events"]]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    threads = {key: "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    env = {**os.environ, **threads}
    event_metrics, benchmarks, commands = [], [], []
    plot_inputs = None
    with tempfile.TemporaryDirectory(dir="data/processed") as work:
        logs = OUTPUT / "run_log.txt"
        with logs.open("a", encoding="utf-8") as log:
            for event in events:
                event_data = load_event(DATA, event)
                for cut in config["cuts"]:
                    exports = {}
                    geometry_stats = {}
                    for backend in ("brute", "indexed"):
                        export = Path(work) / f"{backend}.csv"
                        command = [str(args.exe.resolve()), str(DATA / f"{event}-hits.csv"),
                                   str(DATA / "detectors.csv"), backend, str(cut["slope_rad_per_mm"]),
                                   str(cut["z0_mm"]), str(config["min_dr_mm"]), str(config["max_edges"])]
                        samples = []
                        total = config["warmups"] + config["repeats"]
                        for trial in range(total + 1):
                            call = command + [str(export) if trial == total else "-"]
                            commands.append(call)
                            log.write(subprocess.list2cmdline(call) + "\n")
                            log.flush()
                            run = subprocess.run(call, capture_output=True, text=True, env=env, timeout=600)
                            log.write(run.stdout + run.stderr + f"exit={run.returncode}\n")
                            log.flush()
                            run.check_returncode()
                            sample = json.loads(run.stdout)
                            sample["build_ms"] = sum(sample[k] for k in TIMINGS[1:-1])
                            if config["warmups"] <= trial < total:
                                samples.append(sample)
                            if trial == total:
                                geometry_stats[backend] = sample
                        exports[backend] = export
                        numbers = {"event": event, "cut": cut["name"], "backend": backend,
                                   "repeats": len(samples), "threads": 1}
                        for key in TIMINGS:
                            values = [sample[key] for sample in samples]
                            med = statistics.median(values)
                            numbers[key + "_median"] = med
                            numbers[key + "_mad"] = statistics.median(abs(v - med) for v in values)
                        benchmarks.append({**numbers, **{k: geometry_stats[backend][k]
                                          for k in ("edges", "edge_bytes", "retained_bytes", "comparisons")}})
                    if sha256(exports["brute"]) != sha256(exports["indexed"]):
                        raise ValueError(f"canonical edge mismatch: {event} {cut['name']}")
                    stats = geometry_stats["indexed"]
                    ranks = {layer: i for i, layer in enumerate(stats["layers"])}
                    start = perf_counter()
                    measured = evaluate(*event_data, ranks, edges_from(exports["indexed"]))
                    evaluation_ms = (perf_counter() - start) * 1000
                    event_metrics.append({"event": event, "cut": cut["name"], **measured,
                                          "evaluation_ms": evaluation_ms, "canonical_match": True})
                    if plot_inputs is None and cut["name"] == "reference":
                        plot_inputs = (event, event_data, ranks, exports["indexed"])
                        plot_path = Path(work) / "plot.csv"
                        plot_path.write_bytes(exports["indexed"].read_bytes())
                        plot_inputs = (*plot_inputs[:3], plot_path)
            from .figures import plot
            figures = plot(*plot_inputs, event_metrics, benchmarks, OUTPUT / "figures")
    hashes = {name: sha256(OUTPUT / "figures" / name) for name in figures}
    write_csv(OUTPUT / "event_metrics.csv", event_metrics,
              [k for k in event_metrics[0] if k != "strata"])
    write_csv(OUTPUT / "benchmark_metrics.csv", benchmarks)
    save_json(OUTPUT / "metrics.json", {"status": "measured", "event_metrics": event_metrics})
    save_json(OUTPUT / "manifest.json", {
        "events": events, "config_sha256": sha256(PHASE), "exe_sha256": sha256(args.exe),
        "split_sha256": sha256(METADATA / "split.json"), "thread_settings": threads,
        "commands": commands, "figures": hashes,
    })


if __name__ == "__main__":
    main()
