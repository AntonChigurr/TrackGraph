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
BUILD_TIMINGS = ("geometry_ms", "index_ms", "enumeration_ms", "storage_ms")
TIMINGS = ("csv_ms", *BUILD_TIMINGS, "build_ms", "export_ms")


def summarize(values):
    median = statistics.median(values)
    return median, statistics.median(abs(value - median) for value in values)


def edges_from(path):
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            yield int(row["source_hit_id"]), int(row["target_hit_id"])


def write_csv(path, rows, columns=None):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, columns or list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(exe: Path, output: Path) -> None:
    config = json.loads(PHASE.read_text())
    split = json.loads((METADATA / "split.json").read_text())
    all_events = split["development"] + split["validation"] + split["locked"]
    if split != split_events(all_events, config["split_seed"]):
        raise ValueError("split differs from frozen protocol")
    if not 1 <= config["graph_events"] <= 10 or not 1 <= config["inspection_events"] <= 5:
        raise ValueError("invalid Phase 0 event budgets")
    if config["graph_events"] > config["inspection_events"]:
        raise ValueError("plot candidates must use an inspected event")
    if config["warmups"] < 0 or config["repeats"] < 1:
        raise ValueError("invalid benchmark repetition counts")
    if not any(cut["name"] == "reference" for cut in config["cuts"]):
        raise ValueError("missing reference cut for figures")
    events = split["development"][:config["graph_events"]]
    output.mkdir(parents=True, exist_ok=True)
    threads = {key: "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    env = {**os.environ, **threads}
    event_metrics, benchmarks, commands = [], [], []
    plot_inputs = None
    with tempfile.TemporaryDirectory(dir="data/processed") as work:
        logs = output / "run_log.txt"
        with logs.open("a", encoding="utf-8") as log:
            for event in events:
                event_data = load_event(DATA, event)
                for cut in config["cuts"]:
                    exports = {}
                    geometry_stats = {}
                    for backend in ("brute", "indexed"):
                        export = Path(work) / f"{backend}.csv"
                        command = [str(exe.resolve()), str(DATA / f"{event}-hits.csv"),
                                   str(DATA / "detectors.csv"), backend, str(cut["slope_rad_per_mm"]),
                                   str(cut["z0_mm"]), str(config["min_dr_mm"]), str(config["max_edges"])]
                        samples = []
                        total = config["warmups"] + config["repeats"]
                        for trial in range(total):
                            call = command + [str(export)]
                            commands.append(call)
                            log.write(subprocess.list2cmdline(call) + "\n")
                            log.flush()
                            run = subprocess.run(call, capture_output=True, text=True, env=env, timeout=600)
                            log.write(run.stdout + run.stderr + f"exit={run.returncode}\n")
                            log.flush()
                            run.check_returncode()
                            sample = json.loads(run.stdout)
                            sample["build_ms"] = sum(sample[k] for k in BUILD_TIMINGS)
                            if config["warmups"] <= trial:
                                samples.append(sample)
                        geometry_stats[backend] = samples[-1]
                        exports[backend] = export
                        numbers = {"event": event, "cut": cut["name"], "backend": backend,
                                   "repeats": len(samples), "threads": 1}
                        for key in TIMINGS:
                            values = [sample[key] for sample in samples]
                            numbers[key + "_median"], numbers[key + "_mad"] = summarize(values)
                        peaks = [s["peak_working_set_bytes"] for s in samples if s["peak_working_set_bytes"] is not None]
                        numbers["max_peak_working_set_bytes"] = max(peaks, default=None)
                        benchmarks.append({**numbers, **{k: geometry_stats[backend][k]
                                          for k in ("edges", "edge_bytes", "retained_bytes", "comparisons")}})
                    if sha256(exports["brute"]) != sha256(exports["indexed"]):
                        raise ValueError(f"canonical edge mismatch: {event} {cut['name']}")
                    stats = geometry_stats["indexed"]
                    ranks = {layer: i for i, layer in enumerate(stats["layers"])}
                    samples = []
                    for trial in range(config["warmups"] + config["repeats"]):
                        start = perf_counter()
                        measured = evaluate(*event_data, ranks, edges_from(exports["indexed"]))
                        if trial >= config["warmups"]:
                            samples.append((perf_counter() - start) * 1000)
                    evaluation_median, evaluation_mad = summarize(samples)
                    event_metrics.append({"event": event, "cut": cut["name"], **measured,
                                          "evaluation_ms_median": evaluation_median,
                                          "evaluation_ms_mad": evaluation_mad,
                                          "evaluation_ms_samples": samples,
                                          "edge_bytes": stats["edge_bytes"], "retained_bytes": stats["retained_bytes"],
                                          "canonical_sha256": sha256(exports["indexed"]), "canonical_match": True})
                    if plot_inputs is None and cut["name"] == "reference":
                        plot_inputs = (event, event_data, ranks, exports["indexed"])
                        plot_path = Path(work) / "plot.csv"
                        exports["indexed"].replace(plot_path)
                        plot_inputs = (*plot_inputs[:3], plot_path)
            from .figures import plot
            if plot_inputs is None:
                raise ValueError("no development event available for benchmark figures")
            figures = plot(*plot_inputs, event_metrics, benchmarks, output / "figures")
    hashes = {name: sha256(output / "figures" / name) for name in figures}
    write_csv(output / "event_metrics.csv", event_metrics,
              [k for k in event_metrics[0] if k not in {"strata", "evaluation_ms_samples"}])
    write_csv(output / "benchmark_metrics.csv", benchmarks)
    save_json(output / "metrics.json", {"status": "measured", "event_metrics": event_metrics})
    save_json(output / "manifest.json", {
        "phase": "0.1", "status": "complete", "events": events,
        "canonical_comparison_scope": "Full volume 8 event for each frozen cut",
        "config_sha256": sha256(PHASE), "exe_sha256": sha256(exe),
        "split_sha256": sha256(METADATA / "split.json"), "thread_settings": threads,
        "acquisition_sha256": sha256(METADATA / "acquisition.json"),
        "integrity_sha256": sha256(METADATA / "integrity.json"),
        "commands": commands, "figures": hashes,
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="benchmark output directory")
    args = parser.parse_args()
    try:
        run(args.exe, args.output)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        save_json(args.output / "incomplete_attempt.json",
                  {"status": "incomplete", "error": type(exc).__name__,
                   "detail": str(exc), "log": "run_log.txt"})
        raise


if __name__ == "__main__":
    main()
