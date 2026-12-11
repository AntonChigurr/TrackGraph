"""Paired pixel tracking, fragment and native-selector experiments."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from . import phase7 as p7
from .data import save_json,sha256
from .phase8_core import following,stitches,unique_candidates

import numpy as np
import pandas as pd

p4=p7.p4
WORK=Path("build/phase8")
OUT=Path("results/phase8")
CONFIG=Path("experiments/phase8/config.json")
STATE=WORK/"frozen.json"
ARMS=("P0","P1","P2","beam3","P3","completion","P4")


def configure(args):
    base,_,_=p4.settings(args)
    cfg=json.loads(CONFIG.read_text())
    split=json.loads(p4.phase3.SPLIT.read_text())
    if (not set(cfg["tune"]+cfg["exploratory"]+cfg["replay"])<=set(split["development"][:56])
        or cfg["evaluation"]!=split["development"][56:58] or cfg["reserve"]!=split["development"][58:60]):
        raise ValueError("Phase 8 partition mismatch")
    det=pd.read_csv(p4.phase3.GEOMETRY)
    _,lookup,pairs=p7.geometry(det)
    previous=json.loads(Path("build/phase7/frozen.json").read_text())
    archive=json.loads(Path("results/phase7/manifest.json").read_text())
    if sha256(Path("build/phase7/frozen.json"))!=archive["phase7_state_sha256"]:
        raise ValueError("Phase 7 frozen weights mismatch")
    p4.WORK,p4.OUT=WORK,OUT
    hashes={str(x):sha256(x) for x in (CONFIG,CONFIG.with_name("protocol.md"),args.pixel_exe,args.selector,
              p4.phase3.SPLIT,p4.phase3.GEOMETRY,Path("build/phase7/frozen.json"),Path(__file__),
              Path(__file__).with_name("phase8_core.py"))}
    return base,cfg,det,lookup,pairs,previous["model"],hashes,archive


def native_select(paths,utility,n,args,folder):
    begin=perf_counter()
    with TemporaryDirectory(dir=folder) as directory:
        root=Path(directory)
        paths.astype("<i4",copy=False).tofile(root/"paths")
        utility.astype("<f8",copy=False).tofile(root/"scores")
        subprocess.run([str(args.selector),str(root/"paths"),str(root/"scores"),str(root/"mask"),str(n),
                        str(paths.shape[1])],check=True,capture_output=True,timeout=60)
        picked=np.fromfile(root/"mask",dtype=np.uint8).astype(bool)
    p7.validate_packing(paths,picked,n)
    return picked,p4.phase3.ms(begin)


def reconstruct(event,allowed,name,args,cfg,phase,det,lookup,pairs,state,root,verify=False):
    total=perf_counter()
    if name=="P0":
        f,e,p,b,d=p7.infer(event,allowed,"P0",cfg,det,lookup,pairs,args,root,state)
        return f,e,p,b,d
    frame,_,load=p7.reads(event,allowed,lookup,False,det)
    e,native=p7.pixel_graph(frame,pairs[pairs[:,3]==0],args,cfg,root)
    n=p7.coordinates(frame)
    stage=perf_counter()
    probs=p7.scores(n,e,None,state["geometry"])
    score_ms=p4.phase3.ms(stage)
    stage=perf_counter()
    paths,utility,work=following(n,e,probs,cfg,phase,1 if name=="P1" else (3 if name=="beam3" else 2))
    following_ms=p4.phase3.ms(stage)
    stage=perf_counter()
    deduplicated,made=0,0
    if name=="P4":
        before=len(paths)
        paths,utility=unique_candidates(paths,utility)
        deduplicated=before-len(paths)
        lengths=(paths>=0).sum(1)
        utility=utility+.16*np.maximum(lengths-3,0)-np.where(lengths==2,.20,0.)
    picked,select_ms=native_select(paths,utility,len(n),args,root)
    if verify:
        control,_=p7.greedy(paths,utility,len(n))
        np.testing.assert_array_equal(picked,control)
    if name in ("P3","P4","completion"):
        repair_paths=paths[picked]
        repair_score=utility[picked]
        merged,value,owners=stitches(n,repair_paths,repair_score,pairs,phase)
        made=len(merged)
        if len(paths)+made>phase["max_candidates"]:
            raise RuntimeError("completion candidate budget exceeded")
        if name=="completion" and made:
            paths=np.concatenate((paths,merged))
            utility=np.concatenate((utility,value))
            picked,elapsed=native_select(paths,utility,len(n),args,root)
            select_ms+=elapsed
        elif made:
            accepted=np.zeros(len(repair_paths),bool)
            keep=[]
            order=np.argsort(-value,kind="stable")
            for idx in order:
                i,j=owners[idx]
                if not (accepted[i] or accepted[j]):
                    accepted[[i,j]]=True
                    keep.append(idx)
            total_mask=np.zeros(len(paths)+len(keep),bool)
            total_mask[np.flatnonzero(picked)[~accepted]]=True
            total_mask[len(paths):]=True
            paths=np.concatenate((paths,merged[keep]))
            picked=total_mask
    stitch_ms=p4.phase3.ms(stage)-select_ms
    p7.validate_packing(paths,picked,len(n))
    dest=root/"tracks.csv"
    stage=perf_counter()
    p7.serialize(frame,paths,picked,dest)
    return frame,e,paths,{**load,**native,**work,"edge_score_ms":score_ms,"following_ms":following_ms,
               "selection_ms":select_ms,"stitch_and_dedup_ms":max(0.,stitch_ms),"stitch_proposals":made,
               "deduplicated":deduplicated,"candidates":len(paths),"serialize_ms":p4.phase3.ms(stage),
               "wall_ms":p4.phase3.ms(total),"python_peak_bytes":p4.phase3.peak_python_bytes()},dest


def evaluate_one(frame,e,paths,file,event,allowed,pairs):
    truth=p7.Truth(frame,event,allowed)
    result=truth.evaluate(p7.labels(frame,file))
    result["pixel_score"]=result.pop("barrel_score")
    result.update(truth.oracle(e,pairs[pairs[:,3]==0],paths))
    return result


def replay(args,cfg,phase,det,lookup,pairs,state,archive):
    want={(v["event"],v["arm"]):v["sha256"] for v in archive["assignments"]}
    competitor=json.loads(Path("results/phase7/competitor.json").read_text())
    rows=[]
    for event in phase["replay"]:
        _,_,_,_,path=reconstruct(event,phase["replay"],"P0",args,cfg,phase,det,lookup,pairs,state,WORK/"replay"/event)
        if sha256(path)!=want[event,"P0"]:
            raise ValueError("P0 assignment differs from archive")
        run=next(r for r in competitor["benchmarks"] if r["event"]==event and r["region"]=="pixel" and r["run"]=="repeat")
        external=Path("build/phase7/fastrack")/event/"pixel/assignment.csv"
        if sha256(external)!=run["sha256"]:
            raise ValueError("archived FASTrack assignment differs")
        rows.append({"event":event,"P0":sha256(path),"FASTRack":sha256(external)})
    save_json(OUT/"replay.json",rows)


def partition(args,cfg,phase,det,lookup,pairs,state,events,names,key):
    rows,bench,files,failures=[],[],[],[]
    for event in events:
        pending=[]
        for name in names:
            folder=WORK/key/event/name
            try:
                f,e,p,t,d=reconstruct(event,events,name,args,cfg,phase,det,lookup,pairs,state,folder,
                                      verify=(key=="tune" and name=="P1"))
            except (RuntimeError,subprocess.TimeoutExpired) as error:
                if "budget exceeded" not in str(error) and not isinstance(error,subprocess.TimeoutExpired):
                    raise
                failures.append({"event":event,"arm":name,"reason":str(error)})
                p4.log(f"{event} {name}: {error}")
                continue
            pending.append((name,f,e,p,d))
            bench.append({"event":event,"arm":name,**t})
            files.append({"event":event,"arm":name,"sha256":sha256(d)})
        for name,f,e,p,d in pending:
            rows.append({"event":event,"arm":name,**evaluate_one(f,e,p,d,event,events,pairs)})
        p4.log(f"{key} {event}: {len(pending)} complete")
    return rows,bench,files,failures


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("tune","evaluate","standalone"))
    cli.add_argument("--event")
    cli.add_argument("--arm",choices=ARMS,default="P2")
    cli.add_argument("--models",type=Path,default=Path("build/phase1/frozen_models.json"))
    cli.add_argument("--graph-exe",type=Path,default=Path("build/phase2-native/Release/trackgraph_phase1.exe"))
    cli.add_argument("--pixel-exe",type=Path,default=Path("build/phase2-tests/Release/trackgraph_pixel.exe"))
    cli.add_argument("--selector",type=Path,default=Path("build/phase2-tests/Release/trackgraph_pixel_select.exe"))
    args=cli.parse_args()
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    p4.torch.set_num_threads(1)
    _,phase,det,lookup,pairs,state,hashes,archive=configure(args)
    cfg=json.loads(p7.CONFIG.read_text())
    p4.log(subprocess.list2cmdline([sys.executable,"-m","trackgraph.phase8",*sys.argv[1:]]))
    if args.mode=="tune":
        replay(args,cfg,phase,det,lookup,pairs,state,archive)
        rows,bench,_,failed=partition(args,cfg,phase,det,lookup,pairs,state,phase["tune"],ARMS,"tune")
        ranked=[name for name in ARMS if sum(r["arm"]==name for r in rows)==len(phase["tune"])]
        winner=max(ranked,key=lambda a:statistics.mean(r["pixel_score"] for r in rows if r["arm"]==a))
        save_json(STATE,{"hashes":hashes,"chosen":winner})
        save_json(OUT/"tuning.json",{"chosen":winner,"rows":rows,"benchmark":bench,"failures":failed})
        p4.log(f"Frozen before confirmation: {winner}")
        return
    selected=json.loads(STATE.read_text())
    if selected["hashes"]!=hashes:
        raise ValueError("Phase 8 frozen settings changed")
    if args.mode=="standalone":
        *_,stats,path=reconstruct(args.event,phase["tune"]+phase["exploratory"]+phase["evaluation"],args.arm,
            args,cfg,phase,det,lookup,pairs,state,WORK/"standalone"/str(args.event)/args.arm)
        p4.log(json.dumps({**stats,"sha256":sha256(path)}))
        return
    diag,_,_,diag_failed=partition(args,cfg,phase,det,lookup,pairs,state,phase["exploratory"],("P0","P2","P4"),"exploratory")
    rows,bench,files,failures=partition(args,cfg,phase,det,lookup,pairs,state,phase["evaluation"],ARMS,"evaluation")
    p4.table(OUT/"event_metrics.csv",rows)
    p4.table(OUT/"benchmark_metrics.csv",bench)
    save_json(OUT/"metrics.json",{"chosen":selected["chosen"],"rows":rows,"exploratory":diag,
                                "resource_failures":failures+diag_failed})
    save_json(OUT/"manifest.json",{"events":phase["evaluation"],"hashes":hashes,
                                  "state_sha256":sha256(STATE),"assignments":files})


if __name__=="__main__":
    main()
