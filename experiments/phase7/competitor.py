"""Paired truth-free FASTrack launch and identical regional evaluation."""
import argparse
import json
import shlex
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from trackgraph import phase7 as p7
from trackgraph.data import sha256


def wsl_path(path):
    path=path.resolve()
    return f"/mnt/{path.drive[0].lower()}/"+path.as_posix()[3:]


def decode_fastrack(tracks):
    # ModelClass::generateHitAssignment labels unowned hits as vTracks.size()+1.
    # Require the observed dummy component to be identifiable in these scopes.
    ids,counts=np.unique(tracks,return_counts=True)
    if len(ids)<2 or counts[-1]<=2*counts[:-1].max():
        raise ValueError("could not identify FASTrack's dummy assignment in this event")
    return np.where(tracks==ids[-1],0,tracks)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--score-only",action="store_true")
    args=cli.parse_args()
    p7.p4.WORK,p7.p4.OUT=p7.WORK,p7.OUT
    cfg=json.loads(p7.CONFIG.read_text())
    frozen=json.loads(p7.STATE.read_text())
    if frozen["hashes"][str(p7.CONFIG)]!=sha256(p7.CONFIG):
        raise ValueError("benchmark is outside the frozen protocol")
    exe=Path("build/external/fastrack/submission").resolve()
    expected=json.loads(Path("results/phase6/competitor.json").read_text())["execution"]
    rev=subprocess.check_output(["git","-C",str(exe.parent),"rev-parse","HEAD"],text=True).strip()
    if rev!=expected["revision"] or any(sha256(exe/name)!=digest for name,digest in expected["hashes"].items()):
        raise ValueError("FASTRack differs from the Phase 6 installation")
    _,lookup,_=p7.geometry(pd.read_csv(p7.p4.phase3.GEOMETRY))
    rows,timing,failures=[],[],[]
    if args.score_only:
        previous=json.loads((p7.OUT/"competitor.json").read_text())
        timing,failures=previous["benchmarks"],previous["failures"]
    for event in cfg["evaluation"]:
        folder=p7.p4.stage(event,("hits","cells"),cfg["evaluation"])
        frame=p7.hit_table(pd.read_csv(folder/f"{event}-hits.csv"),lookup)
        cells=pd.read_csv(folder/f"{event}-cells.csv")
        pending=[]
        for region in ("barrel","pixel"):
            start=perf_counter()
            work=(p7.WORK/"fastrack"/event/region).resolve()
            work.mkdir(parents=True,exist_ok=True)
            f=frame[frame.volume_id==8].copy() if region=="barrel" else frame.copy()
            original=f.hit_id.to_numpy(copy=True)
            dense=pd.Series(np.arange(1,len(f)+1),index=original)
            piece=cells[cells.hit_id.isin(dense.index)].copy()
            f.hit_id=f.hit_id.map(dense)
            piece.hit_id=piece.hit_id.map(dense)
            if not args.score_only:
                f.drop(columns="rank").to_csv(work/"input-hits.csv",index=False)
                piece.to_csv(work/"input-cells.csv",index=False)
            prepare=(perf_counter()-start)*1000
            targ=work/"assignment.csv"
            reference=None
            status=True
            if args.score_only:
                known=next((row["sha256"] for row in timing if row["event"]==event and row["region"]==region
                            and row["run"]=="repeat"),None)
                status=known is not None
                if status and sha256(targ)!=known:
                    raise ValueError("cached FASTrack output differs from benchmark")
            for order in (() if args.score_only else ("first","repeat")):
                command=["env","OMP_NUM_THREADS=1","/usr/bin/time","-f","PEAK_KIB=%M","timeout",
                         str(cfg["time_limit_seconds"]),"python3",
                         wsl_path(Path("experiments/phase6/fastrack_smoke.py")),wsl_path(exe),"input","assignment.csv"]
                start=perf_counter()
                child=subprocess.run(["wsl","--cd",wsl_path(work),"--","bash","-lc",shlex.join(command)],
                                     text=True,capture_output=True,timeout=cfg["time_limit_seconds"]+15)
                wall=(perf_counter()-start)*1000
                p7.p4.log(f"{event} FASTrack {region} {order}: {child.returncode}")
                if child.returncode:
                    failures.append({"event":event,"region":region,"run":order,"reason":child.stderr.strip()})
                    status=False
                    break
                stats=json.loads(next(l for l in reversed(child.stdout.splitlines()) if l.startswith("{")))
                peak=next(int(l.split("=")[1]) for l in child.stderr.splitlines() if l.startswith("PEAK_KIB="))
                digest=sha256(targ)
                if reference and digest!=reference:
                    raise ValueError("FASTRack repeat assignments differ")
                reference=digest
                timing.append({"event":event,"region":region,"run":order,"prep_ms":prepare,
                               "wall_ms":wall,"adapter_ms":1000*stats["wall_s"],"native_ms":1000*stats["inference_s"],
                               "peak_bytes":peak*1024,"sha256":digest})
            if status:
                table=pd.read_csv(targ)
                if len(table)!=len(original) or not np.array_equal(np.sort(table.hit_id),np.arange(1,len(f)+1)):
                    raise ValueError("invalid FASTrack dense identifier mapping")
                f.hit_id=original
                tracks=decode_fastrack(table.set_index("hit_id").track_id.loc[np.arange(1,len(f)+1)].to_numpy())
                pending.append((region,f,tracks))
        for region,f,tracks in pending:
            truth=p7.Truth(f,event,cfg["evaluation"])
            rows.append({"event":event,"arm":"FASTRack","region":region,**truth.evaluate(tracks)})
    p7.p4.table(p7.OUT/"competitor_metrics.csv",rows)
    p7.p4.table(p7.OUT/"competitor_benchmark.csv",timing)
    p7.save_json(p7.OUT/"competitor.json",{"rows":rows,"benchmarks":timing,"failures":failures,"revision":rev,
                 "scope":"two fresh processes per region; repeat benefits from warmed input/filesystem caches"})


if __name__=="__main__":
    main()
