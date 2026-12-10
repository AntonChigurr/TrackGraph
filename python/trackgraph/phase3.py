"""Controlled Phase 3 comparison with independent truth evaluation."""
import os

for _name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[_name]="1"

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .data import save_json,sha256
from .phase1 import peak_python_bytes,write_table
from .phase1_data import read_graph
from .phase1_model import ObservableGraph,score_models
from .phase2 import SCORED,coefficient_hash,COEFFICIENTS_SHA256
from .phase3_opt import flow,greedy,repair,pack_exact,validate_packing
from .phase3_physics import candidates,physics,physical_utility,pure_path_counts

WORK=Path("build/phase3")
OUT=Path("results/phase3")
CONFIG=Path("experiments/phase3/config.json")
PROTOCOL=CONFIG.with_name("protocol.md")
SPLIT=Path("data/metadata/split.json")
ARCHIVE=Path("data/raw/train_sample.zip")
ACQUISITION=Path("data/metadata/acquisition.json")
GEOMETRY=Path("data/processed/detectors.csv")
STATE=WORK/"selected.json"


def ms(start):
    return (perf_counter()-start)*1000


def log(text):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"run_log.txt").open("a",encoding="utf-8",newline="\n") as stream:
        stream.write(text+"\n")


def run(args,timeout):
    args=list(map(str,args))
    log("> "+subprocess.list2cmdline(args))
    child=subprocess.run(args,text=True,capture_output=True,timeout=timeout)
    log(child.stdout.strip()+child.stderr.strip()+f"\nexit={child.returncode}")
    child.check_returncode()
    return json.loads(child.stdout)


def stage(event,kinds,allowed):
    if event not in allowed:
        raise ValueError("event is outside the active partition")
    dst=WORK/"data"
    dst.mkdir(parents=True,exist_ok=True)
    with ZipFile(ARCHIVE) as archive:
        names={Path(name).name:name for name in archive.namelist()}
        for kind in kinds:
            name=f"{event}-{kind}.csv"
            target=dst/name
            if not target.is_file():
                partial=target.with_suffix(".part")
                with archive.open(names[name]) as source,partial.open("wb") as output:
                    shutil.copyfileobj(source,output)
                partial.replace(target)
    return dst


def verify_inputs(args):
    cfg=json.loads(CONFIG.read_text())
    split=json.loads(SPLIT.read_text())
    phase2=json.loads(Path("experiments/phase2/config.json").read_text())
    exposed=phase2["previous_exposure"]+phase2["evaluation"]
    if (cfg["seed"]!=split["seed"] or exposed!=split["development"][:20]
        or cfg["evaluation"]!=split["development"][20:30] or len(cfg["evaluation"])!=10
        or not set(cfg["tune"])<=set(exposed)
        or set(exposed+cfg["evaluation"])&set(split["locked"]+split["validation"])):
        raise ValueError("frozen event boundary mismatch")
    model=json.loads(args.models.read_text())
    recorded=json.loads(Path("results/phase1/manifest.json").read_text())
    if coefficient_hash(model)!=COEFFICIENTS_SHA256 or sha256(GEOMETRY)!=recorded["geometry_sha256"]:
        raise ValueError("wrong frozen model or geometry")
    manifest=json.loads(ACQUISITION.read_text())
    if sha256(ARCHIVE)!=next(r["sha256"] for r in manifest["archives"] if r["filename"]==ARCHIVE.name):
        raise ValueError("archive checksum differs")
    return cfg,model,{"config_sha256":sha256(CONFIG),"protocol_sha256":sha256(PROTOCOL),
                      "split_sha256":sha256(SPLIT),"model_sha256":sha256(args.models),
                      "graph_exe_sha256":sha256(args.graph_exe),"assembly_exe_sha256":sha256(args.assembly_exe),
                      "geometry_sha256":sha256(GEOMETRY),"acquisition_sha256":sha256(ACQUISITION)}


def graph_input(hits,root,args,cfg,model,runner=run):
    path=root/"graph"
    cut=model["selected"]
    call=[args.graph_exe,hits,GEOMETRY,path,"indexed",0,cfg["max_edges"],0,8]
    call += [x for pair in zip(cut["slope"],cut["z0"],strict=True) for x in pair]
    native=runner(call,cfg["timeout_seconds"])
    t=perf_counter()
    nodes,edges=read_graph(path)
    obs=ObservableGraph(path,nodes,edges,topology=False,triplets=False)
    setup=ms(t)
    scores,scoring,features=score_models(obs,nodes,edges,{"A":model["models"]["A"]})
    values=scores["A"]
    t=perf_counter()
    order=np.argsort(-values,kind="stable")
    count=int(cfg["edge_budget"]*len(edges))
    selected=np.sort(order[:count])
    cutoff=values[order[count-1]] if count else 0.
    filtered=edges[selected]
    margin=values[selected]-cutoff
    return path,nodes,edges,values,filtered,margin,{"load_ms":native["csv_ms"],"graph_ms":native["graph_ms"],
        "graph_export_ms":native["export_ms"],"feature_ms":setup+features,"edge_scoring_ms":scoring["A"],
        "edge_filter_ms":ms(t),"graph_memory_bytes":native["graph_bytes"],"native_peak_bytes":native["peak_working_set_bytes"],
        "candidate_edges":len(edges),"pairs":native["pairs"]}


def native_dp(graph,filtered,weights,penalty,label,out,args,cfg):
    block=np.empty(len(filtered),dtype=SCORED)
    block["source"],block["target"]=filtered.T
    block["weight"]=weights
    binary=out/f"{label}.bin"
    block.tofile(binary)
    path=out/f"{label}.csv"
    stats=run([args.assembly_exe,graph/"nodes.bin",binary,"dp",path,penalty],cfg["timeout_seconds"])
    binary.unlink()
    return path,stats


def serialize(nodes,paths,weights,path):
    counts=(paths>=0).sum(axis=1)
    row,position=np.nonzero(paths>=0)
    hit=paths[row,position]
    pd.DataFrame({"track_id":row+1,"hit_id":nodes["id"][hit],"layer":2+2*nodes["rank"][hit],
                  "position":position,"track_hits":counts[row],"score":weights[row]}).to_csv(
                      path,index=False,lineterminator="\n")
    return path


def objective(path):
    t=pd.read_csv(path,usecols=["track_id","score"])
    return float(t.drop_duplicates("track_id").score.sum())


def infer(event,hits,out,args,cfg,model,choices,tuning=False,solo=None):
    start=perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=WORK) as work:
        root=Path(work)
        graph,nodes,edges,scores,filtered,margin,common=graph_input(hits,root,args,cfg,model)
        records={}
        if not tuning and solo!="B0":
            penalties=[choices["penalty"]]
        else:
            penalties=cfg["penalties"]
        if not tuning and (solo is None or solo=="B0"):
            path,timing=native_dp(graph,filtered,margin+.15,.06,"B0",out,args,cfg)
            records["B0"]=(path,objective(path),timing)
        if solo!="B0":
            weights=margin+.05
            if solo is None:
                for penalty in penalties:
                    label=f"B1-{penalty}" if tuning else "B1"
                    path,timing=native_dp(graph,filtered,weights,penalty,label,out,args,cfg)
                    records[label]=(path,objective(path),timing)
            t=perf_counter()
            paths,totals=candidates(filtered,margin,len(nodes),cfg["continuations"],cfg["candidate_limit"])
            common["generation_ms"]=ms(t)
            t=perf_counter()
            fit=physics(nodes,paths)
            common["physical_fit_ms"]=ms(t)
            common["path_candidates"]=len(paths)
            hit=paths[paths>=0]
            degrees=np.bincount(hit,minlength=len(nodes))
            common["conflict_incidence_pairs"]=int((degrees*(degrees-1)//2).sum())
            common["conflict_multiplicity_p95"]=float(np.quantile(degrees[nodes["rank"]>=0],.95))
            common["conflict_multiplicity_histogram"]=np.bincount(degrees[nodes["rank"]>=0]).tolist()
            strengths=cfg["physics_strength"] if tuning else [choices["strength"]]
            for strength in strengths:
                t=perf_counter()
                utility=physical_utility(paths,totals,fit,strength)
                score_time=ms(t)
                t=perf_counter()
                picked,owner=greedy(paths,utility,len(nodes))
                greedy_ms=ms(t)
                if not tuning and solo is None:
                    validate_packing(paths,picked,len(nodes))
                    t=perf_counter()
                    path=serialize(nodes,paths[picked],utility[picked],out/"B3.csv")
                    records["B3"]=(path,float(utility[picked].sum()),
                                   {"conflict_ms":greedy_ms,"track_scoring_ms":score_time,"serialize_ms":ms(t)})
                t=perf_counter()
                updated,changes=repair(paths,utility,picked,owner,cfg["repair_passes"],cfg["repair_options"])
                repair_ms=ms(t)
                validate_packing(paths,updated,len(nodes))
                label=f"B4-{strength}" if tuning else "B4"
                t=perf_counter()
                path=serialize(nodes,paths[updated],utility[updated],out/f"{label}.csv")
                records[label]=(path,float(utility[updated].sum()),{"conflict_ms":greedy_ms+repair_ms,
                                 "repair_ms":repair_ms,"track_scoring_ms":score_time,"serialize_ms":ms(t),**changes})
            if solo is None and not tuning:
                references,region=bounded(nodes,filtered,weights,paths,utility,graph,out,choices,cfg,args)
            else:
                references,region={},None
        else:
            paths,utility,references,region=None,None,{},None
    common["wall_inference_ms"]=ms(start)
    common["python_peak_bytes"]=peak_python_bytes()
    return nodes,edges,scores,filtered,paths,utility,records,common,references,region


def bounded(nodes,edges,weights,paths,utility,graph,out,choices,cfg,args):
    ranks=nodes["rank"]
    phi=np.arctan2(nodes["y"],nodes["x"])
    z=nodes["z"]
    degree=np.bincount(edges[:,0],minlength=len(nodes))
    anchors=np.flatnonzero((ranks==0)&(np.abs(z)<100))
    if not len(anchors):
        anchors=np.flatnonzero(ranks==0)
    if not len(anchors):
        raise ValueError("no rank-zero region anchor")
    a=anchors[np.argmax(degree[anchors])]
    radius=np.hypot(nodes["x"],nodes["y"])
    longitudinal=z[a]/radius[a]
    distance=np.abs((phi-phi[a]+np.pi)%(2*np.pi)-np.pi)/.04+np.abs(z-radius*longitudinal)/35.
    # Rank then global row index yields a topologically ordered local numbering.
    ids=np.concatenate([np.sort(group[np.argsort(distance[group],kind="stable")[:cfg["region_per_layer"]]])
                        for k in range(4) if len(group:=np.flatnonzero(ranks==k))])
    selected=np.zeros(len(nodes),dtype=bool)
    selected[ids]=True
    subset=selected[edges[:,0]]&selected[edges[:,1]]
    region_edges=edges[subset]
    scale=cfg["flow_scale"]
    units=np.rint(weights[subset]*scale).astype(np.int64)
    penalty=int(round(choices["penalty"]*scale))
    remap=np.full(len(nodes),-1,dtype=np.int32)
    remap[ids]=np.arange(len(ids))
    path,timing=native_dp(graph,region_edges,units/scale,penalty/scale,"B1_region",out,args,cfg)
    reference={"B1_region":(path,objective(path),timing)}
    t=perf_counter()
    solution,score,iterations=flow(len(ids),remap[region_edges].tolist(),units.tolist(),penalty)
    flow_ms=ms(t)
    flow_paths=np.full((len(solution),4),-1,dtype=np.int32)
    edge_cost={tuple(pair):int(u) for pair,u in zip(remap[region_edges],units,strict=True)}
    utilities=[]
    for i,p in enumerate(solution):
        flow_paths[i,:len(p)]=ids[p]
        utilities.append((sum(edge_cost[a,b] for a,b in zip(p,p[1:]))-penalty)/scale)
    t=perf_counter()
    target=serialize(nodes,flow_paths,np.asarray(utilities),out/"B2.csv")
    reference["B2"]=(target,score/scale,{"status":"optimal","flow_ms":flow_ms,"serialize_ms":ms(t),
                                          "augmentations":iterations,"scope_edges":len(region_edges),"scope_hits":len(ids)})
    region_paths=np.all(np.r_[selected,True][np.where(paths<0,len(nodes),paths)],axis=1)&(utility>0)
    ids_pool=np.flatnonzero(region_paths)
    ids_pool=ids_pool[np.argsort(-utility[ids_pool],kind="stable")[:cfg["exact_pool_limit"]]]
    pool=paths[ids_pool]
    values=utility[ids_pool]
    t=perf_counter()
    picked,owner=greedy(pool,values,len(nodes))
    greedy_ms=ms(t)
    t=perf_counter()
    repaired,change=repair(pool,values,picked,owner,cfg["repair_passes"],cfg["repair_options"])
    repair_ms=ms(t)
    t=perf_counter()
    exact,status,value=pack_exact(pool,values,len(nodes),cfg["exact_pool_limit"],cfg["exact_time_seconds"])
    exact_ms=ms(t)
    for label,which,timing in (("B3_region",picked,{"conflict_ms":greedy_ms}),
                               ("B4_region",repaired,{"conflict_ms":greedy_ms+repair_ms,**change}),
                               ("B5",exact,{"packing_ms":exact_ms,"status":status})):
        if which is None:
            reference[label]=(None,None,{**timing,"pool":len(pool)})
            continue
        t=perf_counter()
        f=serialize(nodes,pool[which],values[which],out/f"{label}.csv")
        reference[label]=(f,float(values[which].sum()),{**timing,"pool":len(pool),"serialize_ms":ms(t)})
    return reference,selected


def diagnostics(truth,filtered,scores,paths,utility,assignment):
    from scipy.special import expit

    n=len(truth.uid)
    a,b=filtered.T
    labels=truth.edge_labels(filtered)
    true_best=np.full(n,-np.inf)
    false_best=np.full(n,-np.inf)
    # Scores passed below are aligned with the retained edges.
    np.maximum.at(true_best,a[labels],scores[labels])
    np.maximum.at(false_best,a[~labels],scores[~labels])
    compete=np.isfinite(true_best)&np.isfinite(false_best)
    degrees=np.bincount(a,minlength=n)
    chosen=np.flatnonzero(assignment)
    order=chosen[np.lexsort((truth.ranks[chosen],assignment[chosen]))]
    first=np.r_[True,assignment[order][1:]!=assignment[order][:-1]] if len(order) else np.empty(0,dtype=bool)
    starts=order[first]
    next_pos=np.flatnonzero(first)+1
    actual_next=order[next_pos]
    false_start=~((truth.uid[starts]!=0)&(truth.uid[starts]==truth.uid[actual_next]))
    first_quarter=false_start[:max(1,len(false_start)//4)]
    lengths=(paths>=0).sum(axis=1)
    uid=truth.uid[paths[:,0]]
    pure=(uid!=0)&np.all((paths<0)|(truth.uid[np.maximum(0,paths)]==uid[:,None]),axis=1)
    feasible=pure&(lengths>=truth.required[uid])
    pool=np.zeros(len(truth.counts),dtype=bool)
    pool[uid[feasible]]=True
    positive=np.zeros_like(pool)
    positive[uid[feasible&(utility>0)]]=True
    highest_true=np.full(n,-np.inf)
    highest_false=np.full(n,-np.inf)
    np.maximum.at(highest_true,paths[pure,0],utility[pure])
    np.maximum.at(highest_false,paths[~pure,0],utility[~pure])
    clash=np.isfinite(highest_true)&np.isfinite(highest_false)
    predicted=expit(scores)
    bins=np.clip(np.floor(predicted*10).astype(int),0,9)
    reliability=[{"bin":i,"edges":int(np.count_nonzero(bins==i)),
                  "positives":int(np.count_nonzero((bins==i)&labels)),
                  "mean_sigmoid":float(predicted[bins==i].mean()) if np.any(bins==i) else None}
                 for i in range(10)]
    return {"retained_edges":len(filtered),"false_edges":int((~labels).sum()),
            "false_continuation_fraction":float((~labels).mean()),
            "branch_hits":int(np.count_nonzero(degrees>1)),"mixed_branch_hits":int(compete.sum()),
            "false_best_edge_fraction":float((false_best[compete]>true_best[compete]).mean()) if compete.any() else None,
            "median_true_minus_false_edge":float(np.median(true_best[compete]-false_best[compete])) if compete.any() else None,
            "candidate_path_conflict_starts":int(clash.sum()),
            "median_pure_minus_mixed_candidate":float(np.median(highest_true[clash]-highest_false[clash])) if clash.any() else None,
            "B0_false_first_link_fraction":float(false_start.mean()) if len(starts) else None,
            "B0_first_quarter_false_first_link_fraction":float(first_quarter.mean()) if len(first_quarter) else None,
            "noise_endpoint_edges":int(np.count_nonzero((truth.uid[a]==0)|(truth.uid[b]==0))),
            "naive_sigmoid_brier_on_retained":float(np.mean((predicted-labels)**2)),
            "reliability":reliability,
            "by_layer":[{"rank":k,"true_median":float(np.median(scores[labels&(truth.ranks[a]==k)])),
                         "false_median":float(np.median(scores[~labels&(truth.ranks[a]==k)]))}
                        for k in range(3) if np.any(labels&(truth.ranks[a]==k)) and np.any(~labels&(truth.ranks[a]==k))],
            "path_pool_feasible":int(pool.sum()),"positive_pool_feasible":int(positive.sum()),
            "retained_pure_paths_by_length":pure_path_counts(n,filtered[labels]),
            "pure_candidates_by_length":[int(np.count_nonzero(pure&(lengths==k))) for k in (2,3,4)]}


def partition(events,args,cfg,model,choices,tuning=False):
    from .phase2_metrics import BarrelTruth,match

    root=Path(tempfile.mkdtemp(prefix="tune-" if tuning else "internal-",dir=WORK))
    rows,reference_rows,benchmarks,details,hashes=[],[],[],[],[]
    for event in events:
        directory=stage(event,("hits",),events)
        nodes,edges,scores,filtered,paths,utility,records,common,refs,region=infer(
            event,directory/f"{event}-hits.csv",root/event,args,cfg,model,choices,tuning)
        stage(event,("particles","truth"),events)
        t=perf_counter()
        truth=BarrelTruth(nodes,directory,event)
        full_labels=truth.edge_labels(edges)
        filtered_labels=truth.edge_labels(filtered)
        input_oracle=truth.edge_oracle(edges[full_labels])
        retained_oracle=truth.edge_oracle(filtered[filtered_labels])
        eligible_edges=int((truth.by_rank[1:,:-1]*truth.by_rank[1:,1:]).sum())
        truth_ms=ms(t)
        if not tuning:
            lookup=np.rec.fromarrays(edges.T,names="a,b")
            indices=np.searchsorted(lookup,np.rec.fromarrays(filtered.T,names="a,b"))
            detail=diagnostics(truth,filtered,scores[indices],paths,utility,truth.assignments(records["B0"][0]))
            details.append({"event":event,"input_oracle":int(input_oracle.sum()),
                            "retained_oracle":int(retained_oracle.sum()),**detail})
        for name,(file,score,timing) in records.items():
            t=perf_counter()
            assigned=truth.assignments(file)
            metrics,match_info=truth.evaluate(assigned)
            rows.append({"event":event,"configuration":name,"objective":score,
                         "candidate_edge_recall":float(full_labels.sum()/eligible_edges),
                         "retained_edge_recall":float(filtered_labels.sum()/eligible_edges),
                         "eligible_edges":eligible_edges,"input_oracle":int(input_oracle.sum()),
                         "retained_oracle":int(retained_oracle.sum()),
                         "missed_retained_oracle":int((retained_oracle&~match_info["matched"]).sum()),**metrics})
            benchmarks.append({"event":event,"configuration":name,**common,**timing,
                               "truth_shared_ms":truth_ms,"truth_ms":ms(t)})
            hashes.append({"event":event,"configuration":name,"sha256":sha256(file)})
        for name,(file,obj,timing) in refs.items():
            record={"event":event,"configuration":name,"objective":obj,**timing}
            if file is not None:
                assigned=truth.assignments(file)
                ids=truth.uid[region]
                counts=np.bincount(ids,minlength=len(truth.counts))
                eligible=counts>=2
                eligible[0]=False
                measured,_=match(assigned[region],ids,counts,truth.weight[region],eligible)
                record.update(barrel_score=measured["barrel_score"],efficiency=measured["efficiency"],
                              eligible_particles=measured["eligible_particles"],tracks=measured["tracks"])
                hashes.append({"event":event,"configuration":name,"sha256":sha256(file)})
            reference_rows.append(record)
        if not tuning and event==events[0]:
            from .phase3_figures import examples
            examples(nodes,truth,paths,utility,{k:truth.assignments(v[0]) for k,v in (records|refs).items()
                                               if v[0] is not None},region,event,OUT/"figures")
        print(event,"completed",flush=True)
    return rows,reference_rows,benchmarks,details,hashes


def exposed_diagnostics(args,cfg,model,choices):
    from .phase2_metrics import BarrelTruth

    rows=[]
    for event in cfg["tune"]:
        directory=stage(event,("hits",),cfg["tune"])
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            out=Path(tmp)
            graph,nodes,_,_,edges,margin,_=graph_input(directory/f"{event}-hits.csv",out,args,cfg,model)
            paths,totals=candidates(edges,margin,len(nodes),cfg["continuations"],cfg["candidate_limit"])
            features=physics(nodes,paths)
            predictions={}
            for bonus in (.05,.15):
                label=f"additive_bonus_{bonus}"
                predictions[label]=native_dp(graph,edges,margin+bonus,.06,label,out,args,cfg)[0]
            for strength in (0,choices["strength"]):
                label=f"same_pool_physics_{strength}"
                utility=physical_utility(paths,totals,features,strength)
                selected,_=greedy(paths,utility,len(nodes))
                predictions[label]=serialize(nodes,paths[selected],utility[selected],out/f"{label}.csv")
            stage(event,("particles","truth"),cfg["tune"])
            truth=BarrelTruth(nodes,directory,event)
            for label,path in predictions.items():
                metrics,_=truth.evaluate(truth.assignments(path))
                rows.append({"event":event,"configuration":label,**metrics})
    save_json(OUT/"exposed_diagnostics.json",
              {"scope":"previously exposed development only; post-evaluation diagnostic, no retuning","rows":rows})


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=["tune","evaluate","standalone","diagnose"])
    cli.add_argument("--graph-exe",type=Path,required=True)
    cli.add_argument("--assembly-exe",type=Path,required=True)
    cli.add_argument("--models",type=Path,default=Path("build/phase1/frozen_models.json"))
    args=cli.parse_args()
    cfg,model,hashes=verify_inputs(args)
    WORK.mkdir(parents=True,exist_ok=True)
    log(f"Phase 3 {args.mode} frozen file hashes {hashes}")
    if args.mode=="tune":
        rows,_,timing,_,_=partition(cfg["tune"],args,cfg,model,{},True)
        choice={}
        for symbol,key,values in (("B1","penalty",cfg["penalties"]),("B4","strength",cfg["physics_strength"])):
            def grade(value):
                chosen=[r for r in rows if r["configuration"]==f"{symbol}-{value}"]
                return statistics.mean(r["barrel_score"] for r in chosen),statistics.mean(r["efficiency"] for r in chosen)
            choice[key]=max(values,key=grade)
        save_json(STATE,{"hashes":hashes,"choices":choice})
        save_json(OUT/"tuning.json",{"selected":choice,"metrics":rows,"timing":timing})
        log(f"Tuning choices fixed before fresh events: {choice}")
        return
    state=json.loads(STATE.read_text())
    if state["hashes"]!=hashes:
        raise ValueError("frozen inputs changed")
    if args.mode=="diagnose":
        exposed_diagnostics(args,cfg,model,state["choices"])
        return
    if args.mode=="standalone":
        published=json.loads((OUT/"manifest.json").read_text())
        expected={(r["event"],r["configuration"]):r["sha256"] for r in published["assignments"]}
        root=Path(tempfile.mkdtemp(prefix="standalone-",dir=WORK))
        measurements=[]
        for event in cfg["evaluation"]:
            for kind in ("B0","B4"):
                directory=stage(event,("hits",),cfg["evaluation"])
                *_,records,timing,refs,region=infer(event,directory/f"{event}-hits.csv",root/event/kind,args,cfg,
                                                    model,state["choices"],solo=kind)
                path,_,native=records[kind]
                if sha256(path)!=expected[event,kind]:
                    raise ValueError("standalone and experiment assignments differ")
                measurements.append({"event":event,"configuration":kind,**timing,**native})
        write_table(OUT/"standalone_benchmark.csv",measurements)
        log("All 20 truth-free standalone assignments matched archived evaluation checksums.")
        return
    rows,refs,benchmarks,details,assignment_hashes=partition(cfg["evaluation"],args,cfg,model,state["choices"])
    save_json(OUT/"metrics.json",{"status":"complete","chosen":state["choices"],"rows":rows,
                                 "bounded_references":refs,"failure_analysis":details})
    write_table(OUT/"event_metrics.csv",rows)
    write_table(OUT/"benchmark_metrics.csv",benchmarks)
    write_table(OUT/"optimization_diagnostics.csv",refs+details)
    from .phase3_figures import aggregate
    aggregate(rows,refs,benchmarks,OUT/"figures")
    save_json(OUT/"manifest.json",{"phase":3,"events":cfg["evaluation"],"train_tune":cfg["tune"],
                                   "hashes":hashes,"state_sha256":sha256(STATE),"threads":1,
                                   "assignments":assignment_hashes,
                                   "figures":{p.name:sha256(p) for p in sorted((OUT/"figures").glob("*"))
                                              if p.suffix in (".png",".svg")}})


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
        log(f"INCOMPLETE: {type(error).__name__}: {error}")
        raise
