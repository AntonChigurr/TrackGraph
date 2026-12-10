"""Frozen Phase 6 seed and selection experiments."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from . import phase4 as p4
from . import phase5 as p5

import numpy as np

from .data import save_json,sha256
from .phase3_opt import greedy,validate_packing
from .phase3_physics import physics,physical_utility
from .phase4_diagnostics import input_coverage,ranking_group
from .phase5_alloc import fit_logistic,predict
from .phase6_core import Context,generate,multipass,seed,seed_features,track_features

WORK=Path("build/phase6")
OUT=Path("results/phase6")
CONFIG=Path("experiments/phase6/config.json")
STATE=WORK/"frozen.json"
ARMS=("B0","B1","B2","B3","B3_uncached","geometry_short","learned","B4","B4R","B5")


def settings(args):
    base,frozen,_=p4.settings(args)
    cfg=json.loads(CONFIG.read_text())
    split=json.loads(p4.phase3.SPLIT.read_text())
    exposed=split["development"][:48]
    if (not set(cfg["fit"]+cfg["tune"]+cfg["replay"])<=set(exposed)
        or set(cfg["fit"])&set(cfg["tune"]) or cfg["evaluation"]!=split["development"][48:52]
        or set(exposed+cfg["evaluation"])&set(split["validation"]+split["locked"])):
        raise ValueError("invalid frozen split")
    m=json.loads(Path("results/phase4/manifest.json").read_text())
    weights=Path("build/phase4/M2-194713.pt")
    if sha256(weights)!=m["frozen"]["checkpoint_hashes"][weights.name]:
        raise ValueError("Phase 4 model mismatch")
    files=[CONFIG,CONFIG.with_name("protocol.md"),args.graph_exe,args.models,weights,
           p4.phase3.GEOMETRY,p4.phase3.SPLIT,Path(__file__),Path(__file__).with_name("phase6_core.py")]
    p4.WORK,p4.OUT=WORK,OUT
    return base,frozen,cfg,{str(p):sha256(p) for p in files}


def context(raw,base,cfg,scorer,cached):
    n,e,m,t,_=p5.observed(raw,base)
    return Context(n,e,m,t,scorer,cfg["cache_limit_bytes"] if cached else 0,cfg["context_limit"])


def legacy(raw,base,cfg,name,neural,root):
    if name=="B0":
        loaded=root
        _,scorer,_,_=p4.score(raw,"M2",loaded,p4.torch.device("cpu"))
        paths,totals,count,requests=p4.generate(raw[0],raw[3],raw[4],raw[4],3,base,scorer)
        metrics={"context_requests":int(requests),"context_executed":int(requests),"cache_hits":0,"cache_bytes":0}
        return paths,totals,raw[4],metrics
    obs=p5.observed(raw,base)
    _,_,reference=p5.make_paths(obs,"geometry",{},base,None,None,None)
    quota=[reference["length3"],reference["length4"]]
    paths,totals,counters=p5.make_paths(obs,"seed_lookahead",{},base,quota,None,neural)
    _,e,m,t,_=obs
    initial=t[:,:4]
    ids=initial[initial>=0]
    group,_,_,x,*_=p5.alternatives(obs,ids,base["context_limit"])
    best=np.full(len(ids),-np.inf)
    np.maximum.at(best,group,p5.geometric(x))
    ranks=m.copy()
    ranks[ids]+=.25*np.clip(best,-1,2)
    work=int(reference["context_evaluations"]+counters["context_evaluations"]+len(group))
    return paths,totals,ranks,{"context_requests":work,"context_executed":work,
                             "cache_hits":0,"cache_bytes":0,"quota_reference":quota,
                             "diagnostic_extra_requests":len(group)}


def candidate_pool(raw,base,cfg,name,neural,fitted,loaded):
    start=perf_counter()
    if name in ("B0","B1"):
        paths,totals,ranks,work=legacy(raw,base,cfg,name,neural,loaded)
        seed_ms=None
    else:
        ctx=context(raw,base,cfg,neural,name!="B3_uncached")
        geom=None
        start_seed=perf_counter()
        if name in ("geometry_short","B2"):
            geom=context(raw,base,cfg,p5.geometric,False)
            if name=="B2":
                ids,x=seed_features(geom,geom.table[:,:4],base["preliminary_k"])
                ranks=geom.margin.copy()
                ranks[ids]+=.25*np.clip(x[:,1],-1,2)
                starts=p4.outgoing(geom.edges,ranks,len(geom.nodes),3)
            else:
                starts,ranks=seed(geom,"geometry",cfg,None)
        else:
            starts,ranks=seed(ctx,"learned" if name=="learned" else "context",cfg,fitted.get("seed"))
        seed_ms=p4.phase3.ms(start_seed)
        limit=ctx.limit
        if geom is not None:
            ctx.limit-=geom.logical
        paths,totals=generate(ctx,starts,cfg)
        ctx.limit=limit
        work=ctx.counters()
        if geom is not None:
            for key,value in geom.counters().items():
                work[key]+=value
    return paths,totals,ranks,{"seed_ms":seed_ms,"candidate_ms":p4.phase3.ms(start),**work}


def features(raw,paths,totals,base):
    n=raw[0]
    shape=physics(n,paths)
    utility=physical_utility(paths,totals,shape,base["physics_strength"])
    return utility,track_features(paths,totals,shape,utility,len(n))


def assignment(raw,paths,utility,x,name,cfg,fitted,threshold):
    if name not in ("B4","B4R","B5"):
        mask,_=greedy(paths,utility,len(raw[0]))
        return mask,np.zeros(len(paths),bool)
    confidence=predict(x,fitted["track"])
    repair_options=cfg["repair_options"] if name in ("B4R","B5") else 0
    return multipass(paths,utility,confidence,len(raw[0]),threshold if name=="B5" else 0.,
                     repair_options,cfg["early_probability"])


def inference(raw,base,cfg,name,neural,fitted,loaded,target,threshold=0.):
    start=perf_counter()
    paths,total,ranks,work=candidate_pool(raw,base,cfg,name,neural,fitted,loaded)
    begin=perf_counter()
    utility,x=features(raw,paths,total,base)
    score_ms=p4.phase3.ms(begin)
    begin=perf_counter()
    mask,early=assignment(raw,paths,utility,x,name,cfg,fitted,threshold)
    validate_packing(paths,mask,len(raw[0]))
    select_ms=p4.phase3.ms(begin)
    begin=perf_counter()
    p4.phase3.serialize(raw[0],paths[mask],utility[mask],target)
    return paths,utility,ranks,mask,early,{**raw[-1],**work,"track_scoring_ms":score_ms,
        "selection_ms":select_ms,"serialize_ms":p4.phase3.ms(begin),"candidates":len(paths),
        "python_peak_bytes":p4.phase3.peak_python_bytes(),
        "wall_ms":raw[-1]["base_ms"]+p4.phase3.ms(start)}


def track_labels(truth,paths):
    length=(paths>=0).sum(1)
    ids=truth.uid[np.maximum(paths,0)]
    overlap=np.sum((paths[:,None,:]>=0)&(ids[:,None,:]==ids[:,:,None]),axis=2)
    valid=(paths>=0)&(ids!=0)&(2*overlap>length[:,None])&(2*overlap>truth.counts[ids])
    return valid.any(1)


def fit(args,base,frozen,cfg,hashes,neural,loaded):
    data=[]
    rng=np.random.default_rng(cfg["seed"])
    for event in cfg["fit"]:
        root=WORK/"fit"/event
        raw=p4.graph(event,root,args,base,frozen,cfg["fit"])
        ctx=context(raw,base,cfg,neural,True)
        ids,x=seed_features(ctx,ctx.table[:,:4],cfg["seed_lookahead"])
        paths,totals,*_=candidate_pool(raw,base,cfg,"B3",neural,{},loaded)
        _,tx=features(raw,paths,totals,base)
        truth=p4.truth_for(event,raw,cfg["fit"])
        take=np.sort(rng.choice(len(paths),min(len(paths),80000),replace=False))
        data.append((x,truth.edge_labels(raw[3][ids]),tx[take],track_labels(truth,paths[take])))
    sx,sy,tx,ty=(np.concatenate(c) for c in zip(*data,strict=True))
    fitted={"seed":fit_logistic(sx,sy,.01),"track":fit_logistic(tx,ty,.01)}
    archive=json.loads(Path("results/phase5/manifest.json").read_text())
    expected={(a["event"],a["arm"]):a["sha256"] for a in archive["assignments"]}
    replay=[]
    for event in cfg["replay"]:
        for arm,ref in (("B0","M2"),("B1","seed_lookahead")):
            root=WORK/"replay"/event/arm
            raw=p4.graph(event,root,args,base,frozen,cfg["replay"])
            path=root/"tracks.csv"
            p5.reconstruct(raw,ref,{},base,
                           replay_quota(raw,base) if ref=="seed_lookahead" else None,None,neural,path)
            digest=sha256(path)
            if digest!=expected[event,ref]:
                raise ValueError(f"Phase 5 replay mismatch {event} {ref}")
            replay.append({"event":event,"arm":ref,"sha256":digest})
    tuning=[]
    for event in cfg["tune"]:
        root=WORK/"tune"/event
        raw=p4.graph(event,root,args,base,frozen,cfg["tune"])
        for cutoff in cfg["thresholds"]:
            path=root/f"{cutoff}.csv"
            paths,utility,*_=inference(raw,base,cfg,"B5",neural,fitted,loaded,path,cutoff)
            truth=p4.truth_for(event,raw,cfg["tune"])
            tuning.append({"event":event,"threshold":cutoff,**p4.evaluate_one(truth,path,paths,utility)})
    selected=max(cfg["thresholds"],key=lambda t:statistics.mean(r["barrel_score"] for r in tuning if r["threshold"]==t))
    save_json(OUT/"replay.json",replay)
    save_json(OUT/"tuning.json",tuning)
    save_json(STATE,{"hashes":hashes,"models":fitted,"threshold":selected})
    p4.log(f"Frozen before Phase 6 confirmation: threshold={selected}, seed fit={len(sy)}, track fit={len(ty)}")


def replay_quota(raw,base):
    _,_,stats=p5.make_paths(p5.observed(raw,base),"geometry",{},base,None,None,None)
    return [stats["length3"],stats["length4"]]


def evaluate(args,base,frozen,cfg,state,neural,loaded):
    rows,bench,graphs,failures,hashes,rank=[],[],[],[],[],[]
    for event in cfg["evaluation"]:
        root=WORK/"evaluation"/event
        pending=[]
        for name in ARMS:
            folder=root/name
            raw=p4.graph(event,folder,args,base,frozen,cfg["evaluation"])
            path=folder/"tracks.csv"
            try:
                paths,utility,ranks,mask,early,stats=inference(raw,base,cfg,name,neural,state["models"],
                                                             loaded,path,state["threshold"])
            except RuntimeError as error:
                if "cap exceeded" not in str(error):
                    raise
                failures.append({"event":event,"arm":name,"reason":str(error)})
                continue
            np.savez(folder/"pool.npz",paths=paths,utility=utility,ranks=ranks,mask=mask,early=early)
            pending.append((name,path))
            hashes.append({"event":event,"arm":name,"sha256":sha256(path)})
            bench.append({"event":event,"arm":name,**stats})
        truth=p4.truth_for(event,raw,cfg["evaluation"])
        e=raw[3]
        total_true=int((truth.by_rank[1:,:-1]*truth.by_rank[1:,1:]).sum())
        graphs.append({"event":event,"input":input_coverage(truth,raw[1]),"filtered":input_coverage(truth,e),
                       "eligible_true_edges":total_true})
        for name,path in pending:
            with np.load(path.with_name("pool.npz")) as pool:
                paths,utility,ranks,mask,early=(pool[k] for k in ("paths","utility","ranks","mask","early"))
            details=p5.diagnose(truth,paths,utility,mask)
            for record in ranking_group(e[:,0],e[:,1],ranks,truth.edge_labels(e)):
                rank.append({"event":event,"arm":name,**record})
            early_good=track_labels(truth,paths[early])
            rows.append({"event":event,"arm":name,**p4.evaluate_one(truth,path,paths,utility),**details,
                         "initial_segment_recall":details["seed_true_edges"]/total_true,
                         "early_tracks":int(early.sum()),"false_early_tracks":int((~early_good).sum()),
                         "early_tracks_reversed":int((early&~mask).sum())})
        p4.log(f"{event} complete: {len(pending)} arms")
    p4.table(OUT/"event_metrics.csv",rows)
    p4.table(OUT/"benchmark_metrics.csv",bench)
    p4.table(OUT/"seed_ranks.csv",rank)
    save_json(OUT/"metrics.json",{"rows":rows,"graphs":graphs,"resource_failures":failures,
                                 "acceptance_threshold":state["threshold"]})
    save_json(OUT/"manifest.json",{"events":cfg["evaluation"],"hashes":state["hashes"],
              "frozen_state_sha256":sha256(STATE),"assignments":hashes,"torch":p4.torch.__version__})


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("fit","evaluate","standalone"))
    cli.add_argument("--event")
    cli.add_argument("--arm",choices=ARMS,default="B3")
    cli.add_argument("--models",type=Path,default=Path("build/phase1/frozen_models.json"))
    cli.add_argument("--graph-exe",type=Path,default=Path("build/phase2-native/Release/trackgraph_phase1.exe"))
    args=cli.parse_args()
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    p4.torch.set_num_threads(1)
    p4.torch.use_deterministic_algorithms(True)
    loaded=p4.checkpoint("M2",194713,p4.torch.device("cpu"))
    network,stats=loaded
    def neural(x):
        with p4.torch.inference_mode():
            return network(None,p4.inputs(x,stats["triplet"],"cpu"),None).numpy()
    base,frozen,cfg,hashes=settings(args)
    p4.log(subprocess.list2cmdline([sys.executable,"-m","trackgraph.phase6",*sys.argv[1:]]))
    if args.mode=="fit":
        fit(args,base,frozen,cfg,hashes,neural,loaded)
        return
    state=json.loads(STATE.read_text())
    if hashes!=state["hashes"]:
        raise ValueError("frozen Phase 6 state changed")
    if args.mode=="evaluate":
        evaluate(args,base,frozen,cfg,state,neural,loaded)
    else:
        root=WORK/"standalone"/str(args.event)/args.arm
        raw=p4.graph(args.event,root,args,base,frozen,cfg["fit"]+cfg["tune"]+cfg["evaluation"])
        *_,work=inference(raw,base,cfg,args.arm,neural,state["models"],loaded,root/"tracks.csv",state["threshold"])
        p4.log(json.dumps(work))


if __name__=="__main__":
    main()
