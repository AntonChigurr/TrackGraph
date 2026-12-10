"""Inventory, stage and audit the official TrackML sample."""
import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

COMPETITION = "https://www.kaggle.com/competitions/trackml-particle-identification"
ARCHIVES = {"train_sample.zip", "detectors.zip", "blacklist_training.zip"}
PATTERN = re.compile(r"(event[0-9]{9})-(hits|truth|cells|particles)\.csv")
COLUMNS = {
    "hits": "hit_id x y z volume_id layer_id module_id",
    "truth": "hit_id particle_id tx ty tz tpx tpy tpz weight",
    "cells": "hit_id ch0 ch1 value",
    "particles": "particle_id vx vy vz px py pz q nhits",
    "detectors": ("volume_id layer_id module_id cx cy cz rot_xu rot_xv rot_xw "
                  "rot_yu rot_yv rot_yw rot_zu rot_zv rot_zw module_t module_minhu "
                  "module_maxhu module_hv pitch_u pitch_v"),
}
INTEGERS = set("hit_id particle_id volume_id layer_id module_id ch0 ch1 q nhits".split())


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def split_events(events, seed):
    events = sorted(set(events), key=lambda e: (hashlib.sha256(f"{seed}:{e}".encode()).digest(), e))
    n = len(events)
    if n < 3:
        raise ValueError("need at least three complete events for disjoint splits")
    dev = max(1, n * 3 // 5)
    validation = max(1, n // 5)
    return {"seed": seed, "development": events[:dev],
            "validation": events[dev:dev + validation], "locked": events[dev + validation:]}


def stage(raw, processed, metadata, config):
    from datetime import datetime, timezone

    archives = sorted(p for p in raw.glob("*.zip") if p.name in ARCHIVES)
    if not any(p.name == "train_sample.zip" for p in archives):
        raise ValueError("place official train_sample.zip in data/raw")
    compressed = sum(p.stat().st_size for p in archives)
    if compressed > 3_000_000_000:
        raise ValueError("compressed input exceeds 3 GB")
    events = {}
    inventory = []
    files = {}
    for path in archives:
        with ZipFile(path) as archive:
            entries = []
            for item in archive.infolist():
                if item.is_dir():
                    continue
                name = PurePosixPath(item.filename).name
                if name in files:
                    raise ValueError(f"ambiguous archive basename: {name}")
                entries.append({"name": item.filename, "bytes": item.file_size,
                                "compressed_bytes": item.compress_size, "crc32": f"{item.CRC:08x}"})
                files[name] = (path, item.filename, item.file_size)
                match = PATTERN.fullmatch(name)
                if path.name == "train_sample.zip" and match:
                    events.setdefault(match[1], set()).add(match[2])
            inventory.append({"filename": path.name, "source_page": COMPETITION + "/data",
                              "api_url": "https://api.kaggle.com/v1/competitions/data/download/"
                                         f"trackml-particle-identification/{path.name}",
                              "bytes": path.stat().st_size, "sha256": sha256(path),
                              "upstream_checksum": None, "members": entries})
    if not events or any(kinds != {"hits", "cells", "particles", "truth"} for kinds in events.values()):
        raise ValueError("sample inventory has missing event components")
    direct_geometry = None
    if not any(p.name == "detectors.zip" for p in archives):
        direct_geometry = raw / "detectors-zenodo.csv"
        provenance = metadata / "detector_geometry.json"
        if not direct_geometry.is_file() or not provenance.is_file():
            raise ValueError("provide official detectors.zip or the verified Zenodo geometry CSV")
        expected_hash = json.loads(provenance.read_text())["sha256"]
        if sha256(direct_geometry) != expected_hash or "detectors.csv" in files:
            raise ValueError("unexpected checksum or ambiguous source for Zenodo geometry")
        files["detectors.csv"] = (direct_geometry, None, direct_geometry.stat().st_size)
    elif files.get("detectors.csv", (None,))[0] != raw / "detectors.zip":
        raise ValueError("detectors.csv missing from detectors.zip")
    split = split_events(events, config["split_seed"])
    n = max(config["inspection_events"], config["graph_events"])
    chosen = set(split["development"][:n])
    extract = ["detectors.csv"] + [name for name in sorted(files)
                                  if (m := PATTERN.fullmatch(name)) and m[1] in chosen]
    expected = sum(files[name][2] for name in extract)
    processed.mkdir(parents=True, exist_ok=True)
    if expected > min(12_000_000_000, shutil.disk_usage(processed).free):
        raise ValueError("extraction exceeds budget or disk space")
    save_json(metadata / "split.json", split)
    for name in extract:
        path, member, size = files[name]
        temporary = processed / (name + ".part")
        if member is None:
            shutil.copyfile(path, temporary)
        else:
            with ZipFile(path) as archive, archive.open(member) as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target)
        if temporary.stat().st_size != size:
            raise ValueError(f"size mismatch: {name}")
        temporary.replace(processed / name)
    save_json(metadata / "acquisition.json", {
        "inventory_at_utc": datetime.now(timezone.utc).isoformat(), "acquisition_date": config.get("acquisition_date"),
        "usage_rules": COMPETITION + "/rules", "archives": inventory, "compressed_bytes": compressed,
        "event_count": len(events), "extracted_bytes": expected, "extracted": extract,
        "direct_detector_provenance": "detector_geometry.json" if direct_geometry else None,
        "procedure": "Inventory ZIP central directories and CRC-check each selectively extracted ZIP member.",
        "zip_integrity_scope": "Central directory for all members; decompression and CRC only for selected development files and any selected geometry ZIP member.",
        "blacklist_policy": "Inventory only. Retain affected particles in the primary metrics.",
    })


def read_rows(path, kind):
    names = COLUMNS[kind].split()
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = csv.DictReader(source)
        if rows.fieldnames != names:
            raise ValueError(f"{path}: unexpected header: {rows.fieldnames}")
        for line, row in enumerate(rows, 2):
            try:
                if None in row:
                    raise ValueError("extra field")
                parsed = {name: int(row[name]) if name in INTEGERS else float(row[name]) for name in names}
                for name, value in parsed.items():
                    if name in {"hit_id", "particle_id"} and not 0 <= value < 2**64:
                        raise ValueError("identifier out of uint64 range")
                    if name not in INTEGERS and not math.isfinite(value):
                        raise ValueError("nonfinite floating point field")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
            yield parsed


def unique(rows, key):
    indexed = {}
    for row in rows:
        value = key(row)
        if value in indexed:
            raise ValueError(f"duplicate key: {value}")
        indexed[value] = row
    return indexed


def detector_key(row):
    return row["volume_id"], row["layer_id"], row["module_id"]


def detector_layers(detectors):
    radii = {}
    for volume, layer, module in detectors:
        row = detectors[volume, layer, module]
        if volume == 8:
            radii.setdefault(layer, []).append(math.hypot(row["cx"], row["cy"]))
    order = sorted(radii, key=lambda k: sum(radii[k]) / len(radii[k]))
    return [{"layer": layer, "modules": len(radii[layer]),
             "mean_radius_mm": sum(radii[layer]) / len(radii[layer])} for layer in order]


def load_event(directory, event):
    return [unique(read_rows(directory / f"{event}-{kind}.csv", kind), lambda row: row[key])
            for kind, key in (("hits", "hit_id"), ("truth", "hit_id"), ("particles", "particle_id"))]


def audit(directory, event, detectors):
    hits, truth, particles = load_event(directory, event)
    if 0 in hits or 0 in particles:
        raise ValueError("hit and particle tables require nonzero primary keys")
    if hits.keys() != truth.keys():
        raise ValueError("hit/truth join mismatch")
    counts = Counter(row["particle_id"] for row in truth.values())
    missing_particles = counts.keys() - particles.keys() - {0}
    if missing_particles:
        raise ValueError(f"{len(missing_particles)} hit labels lack particle records")
    if any(detector_key(row) not in detectors for row in hits.values()):
        raise ValueError("hit references unknown detector module")
    if any(row["weight"] < 0 for row in truth.values()):
        raise ValueError("negative truth weight")
    weights = [row["weight"] for row in truth.values()]
    cell_keys = set()
    cell_hits = set()
    repeated_cells = 0
    for row in read_rows(directory / f"{event}-cells.csv", "cells"):
        row_key = tuple(row.values())
        repeated_cells += row_key in cell_keys
        cell_keys.add(row_key)
        cell_hits.add(row["hit_id"])
    if cell_hits - hits.keys():
        raise ValueError("cell references unknown hit")
    return {"event": event, "hits": len(hits), "truth": len(truth), "particles": len(particles),
            "noise_hits": counts[0], "hits_without_cells": len(hits.keys() - cell_hits),
            "duplicate_cell_rows": repeated_cells, "cells": len(cell_keys) + repeated_cells,
            "truth_weight_sum": math.fsum(weights), "zero_truth_weights": weights.count(0),
            "nonzero_noise_weights": sum(row["particle_id"] == 0 and row["weight"] != 0 for row in truth.values()),
            "particles_without_truth_hits": len(particles.keys() - counts.keys()),
            "particle_nhits_disagreements": sum(row["nhits"] != counts[pid] for pid, row in particles.items())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["stage", "audit"])
    args = parser.parse_args()
    config = json.loads(Path("experiments/phase0/config.json").read_text())
    raw, processed, metadata = (Path("data") / name for name in ("raw", "processed", "metadata"))
    if args.action == "stage":
        stage(raw, processed, metadata, config)
    else:
        split = json.loads((metadata / "split.json").read_text())
        detectors = unique(read_rows(processed / "detectors.csv", "detectors"), detector_key)
        reports = [audit(processed, event, detectors)
                   for event in split["development"][:config["inspection_events"]]]
        save_json(metadata / "integrity.json", {"detector_modules": len(detectors),
                  "volume_8_layers": detector_layers(detectors), "events": reports})


if __name__ == "__main__":
    main()
