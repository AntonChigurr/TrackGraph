"""Phase 5 fit, frozen matched-budget comparison, and standalone inference."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from . import phase4 as p4

import numpy as np

from .data import save_json,sha256
from .phase3_opt import greedy,validate_packing
from .phase3_physics import physics,physical_utility
from .phase4_candidates import contexts,outgoing,order_edges
from .phase4_diagnostics import coverage,input_coverage,ranking_group
from .phase5_alloc import allocate,covariance_fit,distance,fit_logistic,predict,predictors,residuals

WORK=Path("build/phase5")
OUT=Path("results/phase5")
CONFIG=Path("experiments/phase5/config.json")
STATE=WORK/"frozen.json"
ARMS=("B3","geometry","M2","fixed1","fixed5","gap","density","priority","normalized",
      "classification","BCPAL","BCPAL_half","BCPAL_75","geometry_half","seed_lookahead")


def configure(args):
    cfg,model,_=p4.settings(args)
    phase=json.loads(CONFIG.read_text())
    split=json.loads(p4.phase3.SPLIT.read_text())
    old=json.loads(Path("results/phase4/manifest.json").read_text())
    train,tune,evaluation=(phase[k] for k in ("training","tuning","evaluation"))
    exposed=set(split["development"][:40])
    if (not set(train+tune+phase["replay"])<=exposed or set(train)&set(tune)
        or evaluation!=split["development"][40:48]
        or (exposed|set(evaluation))&set(split["locked"]+split["validation"])):
        raise ValueError("frozen split mismatch")
    for name,digest in old["frozen"]["checkpoint_hashes"].items():
        if sha256(Path("build/phase4")/name)!=digest:
            raise ValueError(f"Phase 4 checkpoint mismatch: {name}")
    files=[CONFIG,CONFIG.with_name("protocol.md"),args.graph_exe,args.models,p4.phase3.GEOMETRY,
           p4.phase3.SPLIT,*sorted(Path(__file__).parent.glob("phase5*.py"))]
    provenance={Path(path).name:sha256(path) for path in files if path.name!="phase5_figures.py"}
    p4.WORK,p4.OUT=WORK,OUT
    return cfg,model,phase,old,provenance


def observed(raw,cfg):
    n,_,_,e,m,_=raw
    table=outgoing(e,m,len(n),cfg["preliminary_k"])
    degree=np.count_nonzero(table>=0,axis=1)
    return n,e,m,table,degree


def alternatives(obs,previous,limit):
    nodes,edges,margins,table,degree=obs
    proposed=np.count_nonzero(table[edges[previous,1]]>=0)
    if proposed>limit:
        raise RuntimeError("context cap exceeded")
    rows=[]
    for group,right,triples,x in contexts(nodes,edges,margins,table,previous):
        layer=nodes["rank"][triples[:,2]]
        count=degree[triples[:,1]]
        cell=2*layer+(count>=10)
        rows.append((group,right,triples,x,count,layer,cell))
    if not rows:
        return (np.empty(0,int),np.empty(0,int),np.empty((0,3),int),np.empty((0,10)),
                np.empty(0,int),np.empty(0,int),np.empty(0,int))
    return tuple(np.concatenate(col) for col in zip(*rows,strict=True))


def geometric(x):
    return x[:,-1]-(.10*np.abs(x[:,0])+.20*x[:,1]+.85*x[:,2]+.04*x[:,3]+3*x[:,4])


def make_paths(obs,arm,phase,cfg,baseline,fitted,neural):
    nodes,edges,margins,table,degree=obs
    k={"fixed1":1,"fixed5":5}.get(arm,3)
    starts=table[:,:k]
    initial=starts[starts>=0]
    counts=[]
    evaluated,calls,expanded,unspent=0,0,0,0
    if arm=="seed_lookahead":
        proposed=table[:,:4]
        valid=proposed[proposed>=0]
        group,_,_,x,*_=alternatives(obs,valid,cfg["context_limit"])
        evaluated+=len(x)
        bonus=np.full(len(edges),-1.)
        score=np.full(len(valid),-np.inf)
        np.maximum.at(score,group,geometric(x))
        bonus[valid]=np.clip(score,-1,2)
        values=margins+.25*bonus
        chosen=outgoing(edges,values,len(nodes),3)
        initial=chosen[chosen>=0]
    paths=np.full((len(initial),4),-1,np.int32)
    paths[:,:2]=edges[initial]
    previous=initial
    totals=margins[initial]
    blocks,weights=[paths],[totals]
    fraction={"BCPAL_half":.5,"geometry_half":.5,"BCPAL_75":.75}.get(arm,1)
    for depth in (2,3):
        group,right,triples,x,count,layer,cell=alternatives(obs,previous,cfg["context_limit"])
        evaluated+=len(right)
        expanded+=len(np.unique(group))
        score=geometric(x)
        target=edges[right,1]
        if arm=="M2":
            score=np.concatenate([neural(block) for block in np.array_split(x,max(1,(len(x)+4095)//4096))])
            calls+=max(1,(len(x)+4095)//4096)
        if arm in ("gap","density","priority","normalized","classification","BCPAL","BCPAL_half","BCPAL_75",
                   "geometry_half","seed_lookahead"):
            capacity=int(baseline[depth-2]*fraction)
            order,rank=order_edges(np.column_stack((group,target)),score)
            if arm=="gap":
                lead=np.full(len(paths),-np.inf)
                runner=np.full(len(paths),-np.inf)
                lead[group[order[rank==0]]]=score[order[rank==0]]
                runner[group[order[rank==1]]]=score[order[rank==1]]
                gap=lead[group]-runner[group]
                priority=-np.minimum(gap,2.)
                priority[order]-=.6*rank
            elif arm=="density":
                priority=np.log1p(count).astype(float)
                priority[order]-=rank
            elif arm in ("priority","geometry_half","seed_lookahead"):
                priority=score+.25*totals[group]
            else:
                d=distance(residuals(x),cell,fitted["covariance"])
                if arm=="normalized":
                    priority=x[:,-1]-.5*np.log1p(d)-2*x[:,4]
                else:
                    key="classification" if arm=="classification" else "utility"
                    f=predictors(x,d,count,layer)
                    priority=predict(f,fitted[key])
                    if arm!="classification":
                        priority[order]/=1+.25*rank
            keep=allocate(priority,group,target,capacity)
            unspent+=capacity-len(keep)
        else:
            order,rank=order_edges(np.column_stack((group,target)),score)
            keep=order[rank<k]
        # Stable Phase 4 order for baseline arms and deterministic canonical prefixes elsewhere.
        previous=right[keep]
        paths=paths[group[keep]].copy()
        paths[:,depth]=edges[previous,1]
        totals=totals[group[keep]]+margins[previous]
        counts.append(len(paths))
        if len(initial)+sum(counts)>cfg["candidate_limit"]:
            raise RuntimeError("candidate cap exceeded")
        blocks.append(paths)
        weights.append(totals)
    return np.concatenate(blocks),np.concatenate(weights),{
        "starts":len(initial),"length3":counts[0],"length4":counts[1],
        "expanded_states":expanded,"context_evaluations":evaluated,"model_batches":calls,
        "unspent":unspent,"candidates":len(initial)+sum(counts)}


def reconstruct(raw,arm,phase,cfg,reference,fitted,neural,target):
    start=perf_counter()
    if arm=="B3":
        f=p4.generate(raw[0],raw[3],raw[4],raw[4],3,cfg)
        paths,totals=f[:2]
        lengths=(paths>=0).sum(1)
        work={key:int(np.count_nonzero(lengths==k)) for key,k in (("starts",2),("length3",3),("length4",4))}
        work.update(candidates=len(paths),context_evaluations=0,model_batches=0,unspent=0,
                    expanded_states=None)
    else:
        paths,totals,work=make_paths(observed(raw,cfg),arm,phase,cfg,reference,fitted,neural)
    gen=p4.phase3.ms(start)
    begin=perf_counter()
    utility=physical_utility(paths,totals,physics(raw[0],paths),cfg["physics_strength"])
    fit=p4.phase3.ms(begin)
    begin=perf_counter()
    picked,_=greedy(paths,utility,len(raw[0]))
    validate_packing(paths,picked,len(raw[0]))
    select=p4.phase3.ms(begin)
    p4.phase3.serialize(raw[0],paths[picked],utility[picked],target)
    return paths,utility,picked,{**raw[-1],**work,"generation_ms":gen,"physics_ms":fit,
            "selection_ms":select,"physics_evaluations":len(paths),
            "post_graph_ms":p4.phase3.ms(start),
            "wall_inference_ms":raw[-1]["base_ms"]+p4.phase3.ms(start),
            "python_peak_bytes":p4.phase3.peak_python_bytes()}


def fit(args,cfg,model,phase,old,provenance,neural):
    rng=np.random.default_rng(phase["seed"])
    arrays=[]
    for event in phase["training"]:
        raw=p4.graph(event,WORK/"training"/event,args,cfg,model,phase["training"])
        obs=observed(raw,cfg)
        _,edges,_,table,_=obs
        start=table[:,:4]
        prior=start[start>=0]
        group,_,triples,x,count,layer,cell=alternatives(obs,prior,cfg["context_limit"])
        truth=p4.truth_for(event,raw,phase["training"])
        ids=truth.uid[triples]
        positive=(ids[:,0]!=0)&np.all(ids==ids[:,:1],axis=1)
        multiplicity=np.bincount(ids[positive,0],minlength=len(truth.counts))
        utility=np.zeros(len(ids))
        # Discount overrepresented particles and prefixes that still need more hits.
        utility[positive]=np.minimum(1,4/multiplicity[ids[positive,0]])/np.maximum(1,truth.required[ids[positive,0]]-2)
        take=np.sort(rng.choice(len(x),min(len(x),phase["fit_rows_per_event"]),replace=False))
        arrays.append((x[take],count[take],layer[take],cell[take],positive[take],utility[take]))
    x,count,layer,cell,y,u=(np.concatenate(c) for c in zip(*arrays,strict=True))
    cov=covariance_fit(residuals(x[y]),cell[y],phase["covariance_shrinkage"])
    design=predictors(x,distance(residuals(x),cell,cov),count,layer)
    fitted={"covariance":cov,"classification":fit_logistic(design,y,phase["ridge"]),
            "utility":fit_logistic(design,u,phase["ridge"]),"fit_rows":len(y),"fit_positive":int(y.sum())}
    known={(r["event"],r["arm"]):r["sha256"] for r in old["assignments"]}
    replay=[]
    for event in phase["replay"]:
        for name,source in (("geometry","physics-0-k3-t0.0"),("M2","M2-194713-k3-t0.0")):
            directory=WORK/"replay"/event/name
            raw=p4.graph(event,directory,args,cfg,model,phase["replay"])
            target=directory/"tracks.csv"
            # Use the accepted implementation verbatim for the checkpoint replay.
            _,_,_,_,stats=p4.reconstruct(raw,"physics" if name=="geometry" else "M2",
                         args.loaded,args.device,3,cfg,0.,target)
            digest=sha256(target)
            if digest!=known[event,source]:
                raise ValueError(f"Phase 4 assignment mismatch: {event} {name}")
            replay.append({"event":event,"model":name,"sha256":digest,
                           **{key:value.item() if isinstance(value,np.generic) else value for key,value in stats.items()}})
    tune=[]
    for event in phase["tuning"]:
        directory=WORK/"tuning"/event
        for name in ("geometry","M2"):
            raw=p4.graph(event,directory/name,args,cfg,model,phase["tuning"])
            target=directory/name/"tracks.csv"
            paths,utility,_,stats=reconstruct(raw,name,phase,cfg,None,fitted,neural,target)
            truth=p4.truth_for(event,raw,phase["tuning"])
            tune.append({"event":event,"model":name,**stats,**p4.evaluate_one(truth,target,paths,utility)})
    best=max(("geometry","M2"),key=lambda arm:statistics.mean(r["barrel_score"] for r in tune if r["model"]==arm))
    save_json(OUT/"replay.json",replay)
    save_json(OUT/"tuning.json",tune)
    save_json(STATE,{"provenance":provenance,"fitted":fitted,"control":best})
    p4.log(f"Frozen before fresh inputs: {best}, fit sample {len(y)} ({int(y.sum())} positives)")


def diagnose(truth,paths,utility,picked):
    ids=truth.uid[paths[:,0]]
    lengths=(paths>=0).sum(1)
    pure=(ids!=0)&np.all((paths<0)|(truth.uid[np.maximum(paths,0)]==ids[:,None]),axis=1)
    sufficient=pure&(lengths>=truth.required[ids])
    seeds=paths[lengths==2,:2]
    seed_labels=truth.edge_labels(seeds)
    accepted=paths[picked]
    first=truth.edge_labels(accepted[:,:2])
    uses=np.zeros(len(truth.uid),bool)
    uses[accepted[accepted>=0]]=True
    has_conflict=np.any((paths>=0)&uses[np.maximum(paths,0)],axis=1)
    return {"seed_true_edges":int(seed_labels.sum()),"seed_particles":len(np.unique(truth.uid[seeds[seed_labels,0]])),
            "false_accepted_starts":float((~first).mean()) if len(first) else None,
            "redundant_pure_candidates":int(sufficient.sum()-len(np.unique(ids[sufficient]))),
            "identical_candidates":len(paths)-len(np.unique(paths,axis=0)),
            "scoring_loss_particles":len(set(ids[sufficient])-set(ids[sufficient&(utility>0)])),
            "conflicted_positive_pure_candidates":int(np.count_nonzero(sufficient&(utility>0)&~picked&has_conflict)),
            "selected_pure_particles":len(np.unique(ids[picked&sufficient]))}


def conditions(truth,obs,cfg,geom,neural):
    n,e,m,table,_=obs
    prior=table[:,:3]
    prior=prior[prior>=0]
    group,right,triples,x,*_=alternatives(obs,prior,cfg["context_limit"])
    ids=truth.uid[triples]
    previous=(ids[:,0]!=0)&(ids[:,0]==ids[:,1])
    next_true=(ids[:,1]!=0)&(ids[:,1]==ids[:,2])
    result=[]
    for name,s in (("Model A",m[right]),("geometry",geom(x)),
                   ("M2",np.concatenate([neural(x[i:i+4096]) for i in range(0,len(x),4096)]))):
        for value in (True,False):
            use=previous==value
            summary=ranking_group(group[use],triples[use,2],s[use],next_true[use])[0]
            result.append({"model":name,"true_previous":value,**summary})
    return result


def evaluate(args,cfg,model,phase,old,provenance,neural):
    state=json.loads(STATE.read_text())
    if state["provenance"]!=provenance:
        raise ValueError("frozen Phase 5 provenance changed")
    rows,bench,budget,graphs,failures,assignments=[],[],[],[],[],[]
    for event in phase["evaluation"]:
        root=WORK/"evaluation"/event
        raw=p4.graph(event,root/"geometry",args,cfg,model,phase["evaluation"])
        pending=[]
        reference=None
        for name in ("geometry",*(a for a in ARMS if a!="geometry")):
            directory=root/name
            directory.mkdir(exist_ok=True)
            target=directory/"tracks.csv"
            arm_raw=p4.graph(event,directory,args,cfg,model,phase["evaluation"]) if name in ("M2","BCPAL","BCPAL_75","BCPAL_half") else raw
            try:
                paths,utility,picked,stats=reconstruct(arm_raw,name,phase,cfg,reference,state["fitted"],neural,target)
            except RuntimeError as exc:
                if "cap exceeded" not in str(exc):
                    raise
                failures.append({"event":event,"arm":name,"reason":str(exc)})
                p4.log(f"{event} {name}: {exc}")
                continue
            if name=="geometry":
                reference=[stats["length3"],stats["length4"]]
            np.savez(directory/"pool.npz",paths=paths,utility=utility,picked=picked)
            pending.append((name,target))
            shared=name not in ("geometry","M2","BCPAL","BCPAL_75","BCPAL_half")
            bench.append({"event":event,"arm":name,"shared_graph_cost":shared,**stats})
            budget.append({"event":event,"arm":name,"reference_length3":reference[0],
                "reference_length4":reference[1],**{k:stats[k] for k in ("starts","length3","length4",
                "candidates","expanded_states","context_evaluations","model_batches","physics_evaluations","unspent")}})
            assignments.append({"event":event,"arm":name,"sha256":sha256(target)})
        truth=p4.truth_for(event,raw,phase["evaluation"])
        obs=observed(raw,cfg)
        preliminary=obs[3]
        pre=raw[3][preliminary[preliminary>=0]]
        starts=preliminary[:,:3]
        seeds=raw[3][starts[starts>=0]]
        graphs.append({"event":event,"full":input_coverage(truth,raw[1]),"filtered":input_coverage(truth,raw[3]),
                       "preliminary":input_coverage(truth,pre),"seed_edges":int(truth.edge_labels(seeds).sum()),
                       "ranking":conditions(truth,obs,cfg,geometric,neural)})
        for name,target in pending:
            with np.load(target.with_name("pool.npz")) as z:
                paths,utility,picked=(z[k] for k in ("paths","utility","picked"))
            rows.append({"event":event,"arm":name,**p4.evaluate_one(truth,target,paths,utility),
                         **diagnose(truth,paths,utility,picked)})
        p4.table(OUT/"event_metrics.csv",rows)
        p4.table(OUT/"budget_metrics.csv",budget)
        p4.table(OUT/"benchmark_metrics.csv",bench)
        save_json(OUT/"metrics.json",{"rows":rows,"graphs":graphs,"failures":failures,"control":state["control"]})
        p4.log(f"{event} complete: {len(pending)} arms")
    save_json(OUT/"manifest.json",{"frozen_sha256":sha256(STATE),"provenance":provenance,
        "assignments":assignments,"phases":phase,"torch":p4.torch.__version__})


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("fit","evaluate","standalone"))
    cli.add_argument("--event")
    cli.add_argument("--arm",choices=ARMS,default="BCPAL")
    cli.add_argument("--models",type=Path,default=Path("build/phase1/frozen_models.json"))
    cli.add_argument("--graph-exe",type=Path,default=Path("build/phase2-native/Release/trackgraph_phase1.exe"))
    args=cli.parse_args()
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    p4.torch.set_num_threads(1)
    p4.torch.use_deterministic_algorithms(True)
    args.device=p4.torch.device("cpu")
    args.loaded=p4.checkpoint("M2",194713,args.device)
    cfg,model,phase,old,provenance=configure(args)
    network,stats=args.loaded
    def neural(x):
        with p4.torch.inference_mode():
            return network(None,p4.inputs(x,stats["triplet"],args.device),None).numpy()
    p4.log(subprocess.list2cmdline([sys.executable,"-m","trackgraph.phase5",*sys.argv[1:]]))
    if args.mode=="fit":
        fit(args,cfg,model,phase,old,provenance,neural)
    elif args.mode=="evaluate":
        evaluate(args,cfg,model,phase,old,provenance,neural)
    else:
        state=json.loads(STATE.read_text())
        root=WORK/"standalone"/str(args.event)
        allowed=phase["training"]+phase["tuning"]+phase["evaluation"]
        raw=p4.graph(args.event,root,args,cfg,model,allowed)
        paths,_,_,stats=reconstruct(raw,"geometry",phase,cfg,None,state["fitted"],neural,root/"geometry.csv")
        _,_,_,work=reconstruct(raw,args.arm,phase,cfg,[stats["length3"],stats["length4"]],
                               state["fitted"],neural,root/"tracks.csv")
        p4.log(json.dumps(work))


if __name__=="__main__":
    main()
