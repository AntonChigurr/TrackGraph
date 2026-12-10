"""Time the executable on a deterministic synthetic smoke fixture."""
import argparse
import csv
import json
import math
import random
import statistics
import subprocess
import tempfile
from pathlib import Path

from trackgraph.data import save_json, sha256


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--exe", type=Path, required=True)
    args = cli.parse_args()
    randomizer = random.Random(2318)
    results = {}
    output = Path("results/phase0")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        base = Path(work)
        geometry, hits = base / "geometry.csv", base / "hits.csv"
        radii = (20, 40, 60, 80)
        with geometry.open("w", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(("volume_id", "layer_id", "module_id", "cx", "cy", "cz"))
            writer.writerows((8, layer, 1, r, 0, 0) for layer, r in enumerate(radii))
        with hits.open("w", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(("hit_id", "x", "y", "z", "volume_id", "layer_id", "module_id"))
            next_id = 1
            for layer, r in enumerate(radii):
                for _ in range(1000):
                    phi = randomizer.uniform(-math.pi, math.pi)
                    z = randomizer.uniform(-500, 500)
                    writer.writerow((next_id, r*math.cos(phi), r*math.sin(phi), z, 8, layer, 1))
                    next_id += 1
        digests = {}
        with (output / "synthetic_run_log.txt").open("w", encoding="utf-8") as log:
            for backend in ("brute", "indexed"):
                samples = []
                export = base / f"{backend}.csv"
                for repetition in range(7):
                    command = [str(args.exe), str(hits), str(geometry), backend,
                               "0.0006", "150", "0.000001", "5000000", str(export) if repetition == 6 else "-"]
                    log.write(subprocess.list2cmdline(command) + "\n")
                    log.flush()
                    run = subprocess.run(command, capture_output=True, text=True)
                    log.write(run.stdout + run.stderr + f"exit={run.returncode}\n")
                    log.flush()
                    run.check_returncode()
                    if 1 <= repetition <= 5:
                        samples.append(json.loads(run.stdout))
                digests[backend] = sha256(export)
                combined = [sum(row[name] for name in ("geometry_ms", "index_ms", "enumeration_ms", "storage_ms"))
                            for row in samples]
                median = statistics.median(combined)
                results[backend] = {"build_median_ms": median,
                                    "build_mad_ms": statistics.median(abs(t - median) for t in combined),
                                    "samples": samples}
    if len(set(digests.values())) != 1:
        raise RuntimeError("canonical exports differ")
    save_json(output / "synthetic_benchmark.json",
              {"kind": "synthetic uniformly sampled hits", "seed": 2318, "threads": 1, "repeats": 5,
               "exe_sha256": sha256(args.exe), "canonical_sha256": digests["brute"], "backends": results})
    print(json.dumps({k: {key: item for key, item in v.items() if key != "samples"} for k, v in results.items()}))


if __name__ == "__main__":
    main()
