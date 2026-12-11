"""Append-only FASTrack plus residual TrackGraph inference and tuning gate."""
import argparse
import json
import shlex
import statistics
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.phase7.competitor import decode_fastrack,wsl_path
from . import phase9_audit as audit
from .data import save_json,sha256
from .phase4_models import context_features
from .phase7_core import context_geometry
from .phase8_core import prefix_residual

p8,p7,p4=audit.p8,audit.p7,audit.p4
WORK,OUT,CONFIG=audit.WORK,audit.OUT,audit.CONFIG
STATE=WORK/"decision.json"


def residual_rows(labels):
    labels=np.asarray(labels)
    if labels.ndim!=1 or np.any(labels<0) or labels.dtype.kind not in "iu":
        raise ValueError("invalid FASTrack assignments")
    return np.flatnonzero(labels==0)


def append_tracks(existing,paths,n):
    if n!=len(existing):
        raise ValueError("hit population differs")
    residual_rows(existing)
    paths=np.asarray(paths)
    if (paths.ndim!=2 or paths.dtype.kind not in "iu" or np.any(paths < -1)
        or np.any(paths>=n) or np.any((paths>=0).sum(1)<2)):
        raise ValueError("invalid residual path")
    row,col=np.nonzero(paths>=0)
    hit=paths[row,col]
    if len(hit)!=len(np.unique(hit)) or np.any(existing[hit]!=0):
        raise ValueError("overlapping residual assignment")
    result=existing.astype(np.int64,copy=True)
    first=int(existing.max(initial=0))
    if first>np.iinfo(np.int64).max-len(paths):
        raise ValueError("track ID overflow")
    result[hit]=first+row+1
    return result


def serialize(frame,tags,dest):
    pd.DataFrame({"hit_id":frame.hit_id.to_numpy(),"track_id":tags}).to_csv(dest,index=False,lineterminator="\n")


def fast_inference(event,allowed,cfg,lookup,root):
    started=perf_counter()
    folder=p4.stage(event,("hits","cells"),allowed)
    frame=p7.hit_table(pd.read_csv(folder/f"{event}-hits.csv"),lookup)
    cells=pd.read_csv(folder/f"{event}-cells.csv")
    work=root.resolve()
    work.mkdir(parents=True,exist_ok=True)
    ids=frame.hit_id.to_numpy()
    dense=pd.Series(np.arange(1,len(frame)+1),index=ids)
    hit=frame.drop(columns="rank").copy()
    hit.hit_id=hit.hit_id.map(dense)
    cells=cells[cells.hit_id.isin(dense.index)].copy()
    cells.hit_id=cells.hit_id.map(dense)
    hit.to_csv(work/"input-hits.csv",index=False)
    cells.to_csv(work/"input-cells.csv",index=False)
    prep=p4.phase3.ms(started)
    data=Path("build/external/fastrack/submission")
    command=["env","OMP_NUM_THREADS=1","/usr/bin/time","-f","PEAK_KIB=%M","timeout",str(cfg["timeout_seconds"]),
             "python3",wsl_path(Path("experiments/phase6/fastrack_smoke.py")),wsl_path(data),"input","native.csv"]
    before=perf_counter()
    child=subprocess.run(["wsl","--cd",wsl_path(work),"--","bash","-lc",shlex.join(command)],
                          check=True,capture_output=True,text=True,timeout=cfg["timeout_seconds"]+15)
    boundary=p4.phase3.ms(before)
    begin=perf_counter()
    ext=json.loads(next(x for x in reversed(child.stdout.splitlines()) if x.startswith("{")))
    raw=work/"native.csv"
    table=pd.read_csv(raw).sort_values("hit_id")
    if not np.array_equal(table.hit_id.to_numpy(),np.arange(1,len(frame)+1)):
        raise ValueError("FASTRack output cannot be remapped bijectively")
    labels=decode_fastrack(table.track_id.to_numpy())
    serialize(frame,labels,work/"H0.csv")
    return frame,labels,{"fast_prepare_ms":prep,"fast_wsl_wall_ms":boundary,
         "fast_native_ms":1000*ext["inference_s"],"fast_adapter_ms":1000*ext["wall_s"],
         "fast_peak_bytes":1024*next(int(x.split("=")[1]) for x in child.stderr.splitlines() if x.startswith("PEAK_KIB=")),
         "fast_output_ms":p4.phase3.ms(begin),"fast_wall_ms":p4.phase3.ms(started),"fast_sha256":sha256(raw)}


def quality(nodes,paths):
    """Measured trajectory compatibility, separate from the P2 ranking utility."""
    size=(paths>=0).sum(1)
    result=np.full(len(paths),np.inf)
    xyz=np.column_stack((nodes["x"],nodes["y"],nodes["z"]))
    for k in np.unique(size[size>=3]):
        ids=np.flatnonzero(size==k)
        chunk=paths[ids,:k]
        if k==3:
            features=context_features(nodes,chunk,np.zeros(len(ids)),np.zeros(len(ids)))
            result[ids]=-context_geometry(features)
        else:
            result[ids]=prefix_residual(xyz[chunk[:,:-1]],xyz[chunk[:,-1]],nodes["rank"][chunk[:,-1]])
    return result


def recovery_pool(frame,fast,base,phase,pairs,model,args,folder,need_context,need_local):
    clock=perf_counter()
    remap=residual_rows(fast)
    residual=frame.iloc[remap].reset_index(drop=True)
    prep=p4.phase3.ms(clock)
    edges,graph=p7.pixel_graph(residual,pairs[pairs[:,3]==0],args,base,folder)
    nodes=p7.coordinates(residual)
    start=perf_counter()
    scores=p7.scores(nodes,edges,None,model["geometry"])
    score_ms=p4.phase3.ms(start)
    start=perf_counter()
    if need_context:
        paths,utility,info=p8.following(nodes,edges,scores,base,phase,2)
    else:
        paths,utility,info=None,None,{}
    p2_ms=p4.phase3.ms(start) if need_context else 0.
    start=perf_counter()
    if need_local:
        p0,p0_scores,_=p7.construct(nodes,edges,scores,base)
    else:
        p0,p0_scores=None,None
    p0_ms=p4.phase3.ms(start) if need_local else 0.
    shared=prep+graph["graph_ms"]+score_ms
    return nodes,remap,(paths,utility),(p0,p0_scores),{
        "residual_hits":len(residual),"residual_extract_ms":prep,"graph_ms":graph["graph_ms"],
        "edge_ms":score_ms,"p2_construct_ms":p2_ms,"p0_construct_ms":p0_ms,"common_ms":shared,
        "python_peak_bytes":p4.phase3.peak_python_bytes(),**info}


def arms(cfg):
    return {"H1":("all",0),"H4":("local",0),
            **{f"H2-L{k}":("length",k) for k in cfg["minimum_geometry_length"]},
            **{f"H3-Q{k:g}":("quality",k) for k in cfg["quality_grid"]}}


def one(event,allowed,args,cfg,base,phase,lookup,pairs,model,root,names,run,prior_hash=None):
    pipeline_start=perf_counter()
    frame,fast,fb=fast_inference(event,allowed,cfg,lookup,root)
    if prior_hash is not None and fb["fast_sha256"]!=prior_hash:
        raise ValueError("FASTRack replay hash differs")
    designs=arms(cfg)
    use_local=any(designs[name][0]=="local" for name in names)
    use_context=any(designs[name][0]!="local" for name in names)
    nodes,ids,p2,p0,common=recovery_pool(frame,fast,base,phase,pairs,model,args,root,use_context,use_local)
    outputs={"H0":fast}
    bench=[{"event":event,"arm":"H0","run":run,**fb,"wall_ms":fb["fast_wall_ms"]}]
    for name in names:
        kind,limit=designs[name]
        paths,utility=p0 if kind=="local" else p2
        start=perf_counter()
        changed=utility
        if kind=="length":
            changed=np.where((paths>=0).sum(1)>=limit,utility,0.)
        elif kind=="quality":
            changed=np.where(quality(nodes,paths)<=limit,utility,0.)
        acceptance=p4.phase3.ms(start)
        if len(paths):
            selected,pick_ms=p8.native_select(paths,changed,len(nodes),args,root)
        else:
            selected,pick_ms=np.zeros(0,bool),0.
        started=perf_counter()
        chosen=paths[selected]
        actual=np.where(chosen>=0,ids[np.maximum(chosen,0)],-1) if len(chosen) else chosen
        tags=append_tracks(fast,actual,len(frame))
        merge=p4.phase3.ms(started)
        started=perf_counter()
        dest=root/f"{name}.csv"
        serialize(frame,tags,dest)
        serialization=p4.phase3.ms(started)
        construct=common["p0_construct_ms"] if kind=="local" else common["p2_construct_ms"]
        incremental=common["common_ms"]+construct+acceptance+pick_ms+merge+serialization
        bench.append({"event":event,"arm":name,"run":run,**fb,**common,"candidate_ms":construct,
                       "acceptance_ms":acceptance,"selector_ms":pick_ms,"merge_ms":merge,
                       "serialization_ms":serialization,"wall_ms":fb["fast_wall_ms"]+incremental,
                       "incremental_ms":incremental,"overhead":incremental/fb["fast_wall_ms"],
                       "appended_tracks":int(selected.sum()),"candidates":len(paths),"sha256":sha256(dest)})
        outputs[name]=tags
    if len(names)==1:
        bench[-1]["direct_wall_ms"]=p4.phase3.ms(pipeline_start)
    return frame,outputs,bench


def threshold_outcomes(rows,bench,cfg,names):
    by={(r["event"],r["arm"]):r for r in rows}
    conditions={}
    for name in names:
        event_deltas=[by[e,name]["delta_pixel_score"] for e in cfg["tune"]]
        fake=statistics.mean(by[e,name]["delta_fake_rate"] for e in cfg["tune"])
        eff=statistics.mean(by[e,name]["delta_efficiency"] for e in cfg["tune"])
        wall=statistics.median(r["overhead"] for r in bench if r["arm"]==name and r["run"]=="repeat")
        mean=statistics.mean(event_deltas)
        conditions[name]={"score_gain":mean,"positive_events":int(sum(x>0 for x in event_deltas)),
                "fake_rate_delta":fake,"efficiency_delta":eff,"median_overhead":wall,
                "pass":bool(mean>=cfg["minimum_score_gain"] and min(event_deltas)>0 and
                            fake<=cfg["maximum_fake_rate_increase"] and eff>=-cfg["maximum_efficiency_loss"] and
                            wall<=cfg["maximum_wall_overhead"])}
    return conditions


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("tune","confirm","standalone"))
    cli.add_argument("--event")
    cli.add_argument("--arm",default="H1")
    args_cli=cli.parse_args()
    args=audit.paths_args()
    cfg,base,det,lookup,pairs,model=audit.settings(args)
    phase=json.loads(p8.CONFIG.read_text())
    p4.torch.set_num_threads(1)
    gate=json.loads((OUT/"structural_gate.json").read_text())
    if not gate["passed"]:
        raise ValueError("structural gate failed")
    comp=json.loads(Path("results/phase6/competitor.json").read_text())["execution"]
    external=Path("build/external/fastrack")
    actual=subprocess.check_output(["git","-C",str(external),"rev-parse","HEAD"],text=True).strip()
    if actual!=comp["revision"] or any(sha256(external/"submission"/f)!=h for f,h in comp["hashes"].items()):
        raise ValueError("external FASTrack installation differs")
    provenance={str(f):sha256(f) for f in (CONFIG,CONFIG.with_name("protocol.md"),Path(__file__),
        Path(__file__).with_name("phase9_audit.py"),args.pixel_exe,args.selector,
        Path("build/phase7/frozen.json"),p4.phase3.SPLIT,p4.phase3.GEOMETRY)}
    names=list(arms(cfg))
    mode=args_cli.mode
    if mode=="standalone":
        if args_cli.event not in cfg["tune"]+cfg["exploratory"] or args_cli.arm not in names:
            raise ValueError("standalone accepts only exposed events and named hybrid arms")
        _,_,stats=one(args_cli.event,cfg["tune"]+cfg["exploratory"],args,cfg,base,phase,lookup,pairs,model,
                      WORK/"standalone"/args_cli.event,[args_cli.arm],"standalone")
        p4.log(json.dumps(stats))
        return
    if mode=="confirm":
        state=json.loads(STATE.read_text())
        if not state["passed"] or state["hashes"]!=provenance:
            raise ValueError("fresh events remain sealed by the tuning gate")
        events=cfg["evaluation"]
        names=[state["chosen"]]
    else:
        events=cfg["tune"]
    rows,bench,failures=[],[],[]
    replays={r["event"]:r["FASTRack"] for r in gate["replays"]}
    for event in events:
        cached=None
        for run in ("first","repeat"):
            try:
                frame,out,record=one(event,events,args,cfg,base,phase,lookup,pairs,model,
                     WORK/mode/event/run,names,run,replays.get(event))
            except (subprocess.TimeoutExpired,RuntimeError) as exc:
                if isinstance(exc,RuntimeError) and "budget exceeded" not in str(exc) and "cap exceeded" not in str(exc):
                    raise
                failures.append({"event":event,"run":run,"message":str(exc)})
                continue
            if cached is not None:
                for k,v in out.items():
                    np.testing.assert_array_equal(v,cached[k])
            cached=out
            bench.extend(record)
        if cached is None:
            continue
        truth=p7.Truth(frame,event,events)
        baseline,_=audit.matched(truth,cached["H0"])[:2]
        for name,assign in cached.items():
            result=truth.evaluate(assign)
            result["pixel_score"]=result.pop("barrel_score")
            if result["pixel_score"]+1e-12<baseline["pixel_score"]:
                raise ValueError("append-only score monotonicity violated")
            rows.append({"event":event,"arm":name,"partition":mode,
              "additional_matched":result["matched_particles"]-baseline["matched_particles"],
              "additional_fake":result["fake_tracks"]-baseline["fake_tracks"],
              "delta_pixel_score":result["pixel_score"]-baseline["pixel_score"],
              "delta_fake_rate":result["fake_rate"]-baseline["fake_rate"],
              "delta_efficiency":result["efficiency"]-baseline["efficiency"],**result})
        p4.log(f"{mode} {event}: {len(cached)} assignment sets")
    if mode=="tune":
        complete=len(rows)==len(events)*(len(names)+1) and not failures
        conditions=threshold_outcomes(rows,bench,cfg,names) if complete else {}
        passed=[name for name in names if conditions.get(name,{}).get("pass")]
        quality=[name for name in names if name in conditions and
                 conditions[name]["fake_rate_delta"]<=cfg["maximum_fake_rate_increase"]]
        choices=passed or quality or list(conditions)
        best=max(choices,key=lambda name:conditions[name]["score_gain"]) if choices else None
        save_json(STATE,{"passed":bool(passed),"chosen":best,"hashes":provenance,"operating_points":conditions})
        p4.log(f"Executable gate passed={bool(passed)}, diagnostic choice={best}")
    else:
        old=json.loads((OUT/"metrics.json").read_text())
        rows=old["rows"]+rows
        bench=pd.read_csv(OUT/"benchmark_metrics.csv").fillna("").to_dict(orient="records")+bench
        failures=old["failures"]+failures
    state=json.loads(STATE.read_text())
    p4.table(OUT/"event_metrics.csv",rows)
    p4.table(OUT/"benchmark_metrics.csv",bench)
    save_json(OUT/"metrics.json",{"rows":rows,"failures":failures,"decision":state,
                                  "fresh_events_opened":cfg["evaluation"] if mode=="confirm" else []})
    save_json(OUT/"manifest.json",{"decision_sha256":sha256(STATE),"config":cfg,"input_hashes":provenance,
              "prior_artifact":comp,"fresh_events_opened":cfg["evaluation"] if mode=="confirm" else [],
              "assignment_hashes":[{"event":r["event"],"arm":r["arm"],"run":r["run"],
                                    "sha256":r.get("sha256") or r["fast_sha256"]} for r in bench]})


if __name__=="__main__":
    main()
