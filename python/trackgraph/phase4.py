"""Frozen Phase 4 training, standalone inference and independent evaluation."""
import argparse
import csv
import json
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter

from . import phase3

import numpy as np
import torch
from torch.nn import functional as F

from .data import save_json, sha256
from .phase2 import coefficient_hash, COEFFICIENTS_SHA256
from .phase2_metrics import BarrelTruth
from .phase3_opt import greedy, validate_packing
from .phase3_physics import physics, physical_utility
from .phase4_candidates import contexts, generate, outgoing
from .phase4_diagnostics import coverage, input_coverage, ranking_group
from .phase4_models import features, model, normalize, ranking_loss

WORK = Path("build/phase4")
OUT = Path("results/phase4")
CONFIG = Path("experiments/phase4/config.json")
STATE = WORK/"frozen.json"
NAMES = ("M1","capacity","M2","M3","M4")


def log(message):
    print(message,flush=True)
    with (OUT/"run_log.txt").open("a",encoding="utf-8") as stream:
        print(message,file=stream)


def native(args,timeout):
    arguments = list(map(str,args))
    child = subprocess.run(arguments,text=True,capture_output=True,timeout=timeout)
    log(subprocess.list2cmdline(arguments)+f" -> {child.returncode}")
    if child.returncode:
        log(child.stderr.strip())
    child.check_returncode()
    return json.loads(child.stdout)


def settings(args):
    cfg = json.loads(CONFIG.read_text())
    split = json.loads(phase3.SPLIT.read_text())
    seen = split["development"][:30]
    train,tune,evaluation = (cfg[k] for k in ("training","tuning","evaluation"))
    if (len(set(train+tune))!=len(train+tune) or not set(train+tune)<=set(seen)
        or evaluation!=split["development"][30:40]
        or set(seen+evaluation)&set(split["locked"]+split["validation"])):
        raise ValueError("partition mismatch")
    frozen = json.loads(args.models.read_text())
    geometry = json.loads(Path("results/phase1/manifest.json").read_text())["geometry_sha256"]
    if coefficient_hash(frozen)!=COEFFICIENTS_SHA256 or sha256(phase3.GEOMETRY)!=geometry:
        raise ValueError("Phase 3 baseline provenance mismatch")
    hashes = {str(p):sha256(p) for p in [CONFIG,CONFIG.with_name("protocol.md"),phase3.SPLIT,
              args.models,args.graph_exe,phase3.GEOMETRY,*sorted(Path(__file__).parent.glob("phase4*.py"))]
              if p.name!="phase4_figures.py"}
    return cfg,frozen,hashes


def stage(event,kinds,allowed):
    # Keep Phase 4 extraction separate from earlier results and work directories.
    if event not in allowed:
        raise ValueError("event is outside the active partition")
    from zipfile import ZipFile
    from shutil import copyfileobj

    dst = WORK/"data"
    dst.mkdir(exist_ok=True)
    with ZipFile(phase3.ARCHIVE) as archive:
        names = {Path(name).name:name for name in archive.namelist()}
        for kind in kinds:
            name = f"{event}-{kind}.csv"
            target = dst/name
            if not target.exists():
                temporary = target.with_suffix(".part")
                with archive.open(names[name]) as source,temporary.open("wb") as out:
                    copyfileobj(source,out)
                temporary.replace(target)
    return dst


def graph(event,root,args,cfg,frozen,allowed):
    root.mkdir(parents=True,exist_ok=True)
    directory = stage(event,("hits",),allowed)
    start = perf_counter()
    with TemporaryDirectory(dir=root) as scratch:
        _,nodes,edges,values,retained,margin,timing = phase3.graph_input(
            directory/f"{event}-hits.csv",Path(scratch),args,cfg,frozen,runner=native)
    if len(retained)>cfg["max_retained_edges"]:
        raise RuntimeError("retained edge cap exceeded")
    return nodes,edges,values,retained,margin,{**timing,"base_ms":phase3.ms(start)}


def tensor(a,device):
    return torch.as_tensor(a,device=device)


def inputs(arr,stats,device):
    return tensor(np.clip((arr-stats[0])/stats[1],-12,12),device)


def training_data(event,raw,cfg,allowed):
    directory = stage(event,("particles","truth"),allowed)
    nodes,_,_,edges,margin,_ = raw
    truth = BarrelTruth(nodes,directory,event)
    nf,ef = features(nodes,edges,margin)
    return nodes,edges,margin,nf,ef,truth.uid


def context_batches(data,cfg):
    nodes,edges,margin,_,_,uid = data
    table = outgoing(edges,margin,len(nodes),cfg["preliminary_k"])
    work = np.count_nonzero(table[edges[:,1]]>=0)
    if work>cfg["context_limit"]:
        raise RuntimeError("training context cap exceeded")
    for _,_,triples,arr in contexts(nodes,edges,margin,table,np.arange(len(edges))):
        ids = uid[triples]
        label = (ids[:,0]!=0)&np.all(ids==ids[:,:1],axis=1)
        yield arr,label


def train_one(name,seed,training,tune,stats,cfg,device):
    torch.manual_seed(seed)
    network = model(name).to(device)
    optimizer = torch.optim.Adam(network.parameters(),lr=cfg["learning_rate"])
    def batches(data):
        if name=="M2":
            yield from context_batches(data,cfg)
        else:
            a,b = data[1].T
            uid = data[-1]
            yield data[4],(uid[a]!=0)&(uid[a]==uid[b])
    rows=[]
    for epoch in range(1,cfg["epochs"]+1):
        for label,dataset in (("training",training),("tuning",tune)):
            training_mode = label=="training"
            network.train(training_mode)
            losses=[]
            beginning=perf_counter()
            with torch.set_grad_enabled(training_mode):
                for data in dataset:
                    if training_mode:
                        optimizer.zero_grad(set_to_none=True)
                    nodes,edges,_,nf,_,_ = data
                    if name=="M2":
                        total = sum(len(y) for _,y in batches(data))
                        n_input,index = None,None
                    else:
                        total = len(edges)
                        n_input = inputs(nf,stats["node"],device)
                        index = tensor(edges.T.astype(np.int64),device)
                    value=0.
                    for arr,y in batches(data):
                        if not len(y):
                            continue
                        score=network(n_input,inputs(arr,stats["triplet" if name=="M2" else "edge"],device),index)
                        positive_weight=min(20.,(len(y)-y.sum())/max(1,y.sum()))
                        loss=F.binary_cross_entropy_with_logits(score,tensor(y.astype(np.float32),device),
                                      pos_weight=tensor(np.float32(positive_weight),device))*len(y)/total
                        if name=="M4":
                            loss=loss+.5*ranking_loss(score,edges[:,0],y,len(nodes))
                        if training_mode:
                            loss.backward()
                        value+=loss.detach().item()
                    if training_mode:
                        optimizer.step()
                    losses.append(value)
            if device.type=="cuda":
                torch.cuda.synchronize()
            rows.append({"model":name,"seed":seed,"epoch":epoch,"partition":label,
                         "loss":statistics.mean(losses),"seconds":(perf_counter()-beginning),
                         "parameters":sum(p.numel() for p in network.parameters()),
                         "cpu_peak_bytes":phase3.peak_python_bytes(),
                         "gpu_peak_bytes":torch.cuda.max_memory_allocated() if device.type=="cuda" else None})
            log(f"{name} {seed} epoch {epoch} {label}: {rows[-1]['loss']:.5f}")
    path=WORK/f"{name}-{seed}.pt"
    torch.save({"weights":network.state_dict(),"stats":{k:tensor(v,"cpu") for k,v in stats.items()}},path)
    return rows


def checkpoint(name,seed,device):
    obj=torch.load(WORK/f"{name}-{seed}.pt",map_location=device,weights_only=True)
    network=model(name).to(device)
    network.load_state_dict(obj["weights"])
    return network.eval(),{k:v.cpu().numpy() for k,v in obj["stats"].items()}


def score(raw,name,loaded,device):
    nodes,_,_,edges,margin,_=raw
    if name=="physics":
        def geometric(x):
            return x[:,-1]-(.10*np.abs(x[:,0])+.20*x[:,1]+.85*x[:,2]+.04*x[:,3]+3*x[:,4])
        return margin,geometric,0.,0.
    if name=="M0":
        return margin,None,0.,0.
    network,stats=loaded
    def get(n,x,e,key):
        with torch.inference_mode():
            return network(n,inputs(x,stats[key],device),e).cpu().numpy()
    if name=="M2":
        return margin,lambda x:get(None,x,None,"triplet"),0.,0.
    start=perf_counter()
    n,x=features(nodes,edges,margin)
    prep=phase3.ms(start)
    start=perf_counter()
    result=get(inputs(n,stats["node"],device),x,tensor(edges.T.astype(np.int64),device),"edge")
    return result,None,prep,phase3.ms(start)


def reconstruct(raw,name,loaded,device,k,cfg,threshold,target,adaptive=False):
    nodes,_,_,edges,margin,base=raw
    start=perf_counter()
    ranks,context,prep,neural=score(raw,name,loaded,device)
    begin=perf_counter()
    paths,totals,count,context_count=generate(nodes,edges,margin,ranks,k,cfg,context,adaptive)
    generation=phase3.ms(begin)
    begin=perf_counter()
    utility=physical_utility(paths,totals,physics(nodes,paths),cfg["physics_strength"])
    fit=phase3.ms(begin)
    selection_utility=utility.copy()
    selection_utility[((paths>=0).sum(1)==2)&(utility<=threshold)]=0.
    begin=perf_counter()
    picked,_=greedy(paths,selection_utility,len(nodes))
    validate_packing(paths,picked,len(nodes))
    select=phase3.ms(begin)
    phase3.serialize(nodes,paths[picked],utility[picked],target)
    return paths,utility,ranks,context,{**base,"feature_extra_ms":prep,"neural_ms":neural,
           "generation_ms":generation,"physical_scoring_ms":fit,"selection_ms":select,
           "wall_inference_ms":base["base_ms"]+phase3.ms(start),"candidates":count,
           "context_scores":context_count,"cpu_peak_bytes":phase3.peak_python_bytes(),
           "gpu_peak_bytes":torch.cuda.max_memory_allocated() if device.type=="cuda" else None}


def truth_for(event,raw,allowed):
    return BarrelTruth(raw[0],stage(event,("particles","truth"),allowed),event)


def evaluate_one(truth,target,paths,utility):
    assignment=truth.assignments(target)
    metrics,info=truth.evaluate(assignment)
    track_lengths=np.bincount(assignment)[1:]
    return {**metrics,**coverage(truth,paths,utility),
            "tracks_by_length":[int(np.count_nonzero(track_lengths==k)) for k in (2,3,4)],
            "unassigned_hits":int(np.count_nonzero((truth.ranks>=0)&(assignment==0)))}


def table(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in rows)


def setup_runs(args,cfg,frozen,hashes,device):
    training,tuning,tune_graphs=[],[],{}
    for partition,events,dest in (("training",cfg["training"],training),("tuning",cfg["tuning"],tuning)):
        for event in events:
            raw=graph(event,WORK/partition/event,args,cfg,frozen,events)
            dest.append(training_data(event,raw,cfg,events))
            if partition=="tuning":
                tune_graphs[event]=raw
    stats={"node":normalize(d[3] for d in training),"edge":normalize(d[4] for d in training),
           "triplet":normalize(x for d in training for x,_ in context_batches(d,cfg))}
    rows=[]
    for name in NAMES:
        for seed in cfg["seeds"]:
            rows.extend(train_one(name,seed,training,tuning,stats,cfg,device))
            table(OUT/"training_metrics.csv",rows)
    choices=[(name,seed,0.) for name in NAMES for seed in cfg["seeds"]]
    choices += [("M0",0,0.),("physics",0,0.)]
    tune_rows=[]
    def test(name,seed,threshold):
        loaded=checkpoint(name,seed,device) if name in NAMES else None
        scores=[]
        for event,raw in tune_graphs.items():
            target=WORK/"tuning"/event/f"{name}-{seed}-{threshold}.csv"
            paths,utility,*_,timing=reconstruct(raw,name,loaded,device,3,cfg,threshold,target)
            truth=truth_for(event,raw,cfg["tuning"])
            metrics=evaluate_one(truth,target,paths,utility)
            scores.append(metrics["barrel_score"])
            tune_rows.append({"event":event,"model":name,"seed":seed,"threshold":threshold,
                              "replay_ms":timing["wall_inference_ms"],**metrics})
        return statistics.mean(scores)
    best=max(choices[:len(NAMES)*len(cfg["seeds"])],key=lambda x:test(*x))
    for choice in choices[-2:]:
        test(*choice)
    threshold=max(cfg["thresholds"],key=lambda x:test(best[0],best[1],x))
    save_json(OUT/"tuning.json",{"winner":list(best),"threshold":threshold,"rows":tune_rows})
    hashes_ck={p.name:sha256(p) for p in sorted(WORK.glob("*.pt"))}
    save_json(STATE,{"hashes":hashes,"checkpoint_hashes":hashes_ck,"winner":list(best),"threshold":threshold})
    log(f"Frozen before internal evaluation: {best}, acceptance {threshold}")


def average_precision(values,labels):
    order=np.argsort(-values,kind="stable")
    ordered=labels[order]
    # Integrate at tie boundaries as a threshold-based AP.
    end=np.flatnonzero(np.r_[values[order][1:]!=values[order][:-1],True]) if len(order) else []
    tp=np.cumsum(ordered)[end]
    return float(np.sum(np.diff(np.r_[0,tp])*tp/(np.asarray(end)+1))/max(1,labels.sum()))


def evaluation(args,cfg,frozen,hashes,device):
    state=json.loads(STATE.read_text())
    if state["hashes"]!=hashes or any(sha256(WORK/p)!=h for p,h in state["checkpoint_hashes"].items()):
        raise ValueError("frozen state differs")
    winner,seed,_=state["winner"]
    configurations=[(name,s,3,0.,False) for name in NAMES for s in cfg["seeds"]]
    configurations.extend((name,0,3,0.,False) for name in ("M0","physics"))
    configurations.extend((name,s,k,0.,False) for name,s in (("M0",0),(winner,seed)) for k in cfg["budgets"] if k!=3)
    configurations.append(("M0",0,3,0.,True))
    configurations.extend((winner,seed,3,t,False) for t in cfg["thresholds"] if t)
    models={(name,s):checkpoint(name,s,device) for name,s in {(v[0],v[1]) for v in configurations} if name in NAMES}
    rows,ranking,bench,assignments,graph_rows,failures=[],[],[],[],[],[]
    for event in cfg["evaluation"]:
        root=WORK/"evaluation"/event
        # Every arm receives its own raw-to-assignment replay. Truth is opened after all arms finish.
        pending=[]
        for name,s,k,threshold,adaptive in configurations:
            arm=f"{name}-{s}-k{k}-t{threshold}"+("-adaptive" if adaptive else "")
            location=root/arm
            raw=graph(event,location,args,cfg,frozen,cfg["evaluation"])
            target=location/"tracks.csv"
            try:
                paths,utility,rank,context,timing=reconstruct(raw,name,models.get((name,s)),device,k,cfg,threshold,target,adaptive)
            except RuntimeError as error:
                if "cap exceeded" not in str(error):
                    raise
                failures.append({"event":event,"arm":arm,"reason":str(error)})
                log(f"{event} {arm}: {error}")
                continue
            np.savez(location/"pool.npz",paths=paths,utility=utility,rank=rank)
            pending.append((name,s,k,threshold,adaptive,arm,target,context))
            bench.append({"event":event,"arm":arm,**timing})
            assignments.append({"event":event,"arm":arm,"sha256":sha256(target)})
        truth=truth_for(event,raw,cfg["evaluation"])
        nodes,full,logits,edges,margin,_=raw
        eligible_edges=int((truth.by_rank[1:,:-1]*truth.by_rank[1:,1:]).sum())
        full_cov,retained_cov = (input_coverage(truth,e) for e in (full,edges))
        preliminary=outgoing(edges,margin,len(nodes),cfg["preliminary_k"])
        cap_cov=input_coverage(truth,edges[preliminary[preliminary>=0]])
        graph_rows.append({"event":event,"full":full_cov,"retained":retained_cov,"preliminary":cap_cov,
                           "eligible_edges":eligible_edges,"full_model_A_ap":average_precision(logits,truth.edge_labels(full))})
        label=truth.edge_labels(edges)
        degree=np.bincount(edges[:,0],minlength=len(nodes))
        strata={"layer":truth.ranks,"density":np.digitize(degree,[4,10,24]),
                "pt":np.select([truth.uid==0,truth.strata["pt_lt_0.5"][truth.uid],
                                truth.strata["pt_0.5_to_2"][truth.uid]],
                               ["noise","<0.5","0.5–2"],default=">=2"),
                "displacement":np.where(truth.uid==0,"noise",
                                         np.where(truth.strata["displaced_r_ge_2mm"][truth.uid],">=2","<2"))}
        for name,s,k,threshold,adaptive,arm,target,context in pending:
            pool=np.load(target.with_name("pool.npz"))
            paths,utility,rank=(pool[x] for x in ("paths","utility","rank"))
            pool.close()
            metrics=evaluate_one(truth,target,paths,utility)
            header={"event":event,"arm":arm,"model":name,"seed":s,"k":k,"threshold":threshold,"adaptive":adaptive}
            a,b=edges.T
            for record in ranking_group(a,b,rank,label,strata):
                ranking.append({**header,"scope":"outgoing_edge",**record})
            if k==3 and (context is not None or (name=="M0" and not adaptive)):
                local=[]
                for group,right,triples,x in contexts(nodes,edges,margin,preliminary,np.arange(len(edges))):
                    # Condition on the prior segment being true, allowing zero or multiple true next hits.
                    ids=truth.uid[triples]
                    use=(ids[:,0]!=0)&(ids[:,0]==ids[:,1])
                    prediction=context(x[use]) if context is not None else margin[right[use]]
                    local.append((group[use],triples[use,2],prediction,ids[use,1]==ids[use,2]))
                values=[np.concatenate(column) for column in zip(*local)]
                for record in ranking_group(*values):
                    ranking.append({**header,"scope":"context_given_true_previous",**record})
            mixed=np.unique(a[label])
            with_negative=np.intersect1d(mixed,np.unique(a[~label]))
            good,bad=np.full(len(nodes),-np.inf),np.full(len(nodes),-np.inf)
            np.maximum.at(good,a[label],rank[label])
            np.maximum.at(bad,a[~label],rank[~label])
            rows.append({**header,**metrics,"edge_ap":average_precision(rank,label),
                         "graph_edge_recall":full_cov["true_edges"]/eligible_edges,
                         "retained_edge_recall":retained_cov["true_edges"]/eligible_edges,
                         "false_retained_edges":float((~label).mean()),
                         "false_best_mixed":float(np.mean(bad[with_negative]>good[with_negative]))})
        log(f"{event} complete")
        save_json(OUT/"metrics.json",{"rows":rows,"graph":graph_rows,"resource_failures":failures,"selected":state})
        table(OUT/"event_metrics.csv",rows)
        table(OUT/"ranking_metrics.csv",ranking)
        table(OUT/"benchmark_metrics.csv",bench)
    save_json(OUT/"manifest.json",{"evaluation":cfg["evaluation"],"training":cfg["training"],"tuning":cfg["tuning"],
              "archive_sha256":sha256(phase3.ARCHIVE),"frozen":state,"assignments":assignments,
              "torch":torch.__version__,"cuda":torch.version.cuda,"python":sys.version,"device":str(device)})


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=["train","evaluate","replay","standalone"])
    cli.add_argument("--graph-exe",type=Path,default=Path("build/phase2-native/Release/trackgraph_phase1.exe"))
    cli.add_argument("--models",type=Path,default=Path("build/phase1/frozen_models.json"))
    cli.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    cli.add_argument("--event")
    cli.add_argument("--arm",choices=("M0","physics",*NAMES),default="M0")
    cli.add_argument("--seed",type=int,default=194713)
    args=cli.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    cfg,frozen,hashes=settings(args)
    log(subprocess.list2cmdline([sys.executable,"-m","trackgraph.phase4",*sys.argv[1:]]))
    if args.mode=="train":
        setup_runs(args,cfg,frozen,hashes,device)
    elif args.mode=="evaluate":
        evaluation(args,cfg,frozen,hashes,device)
    elif args.mode=="replay":
        rows=[]
        prior=json.loads(Path("results/phase3/manifest.json").read_text())
        expected={(r["event"],r["configuration"]):r["sha256"] for r in prior["assignments"]}
        events=prior["events"][:2]
        for event in events:
            root=WORK/"replay"/event
            raw=graph(event,root,args,cfg,frozen,events)
            target=root/"M0.csv"
            paths,utility,*_,timing=reconstruct(raw,"M0",None,device,3,cfg,0.,target)
            checksum=sha256(target)
            if checksum!=expected[event,"B3"]:
                raise ValueError("B3 replay differs")
            rows.append({"event":event,"sha256":checksum,**timing,
                         **evaluate_one(truth_for(event,raw,events),target,paths,utility)})
        save_json(OUT/"baseline_replay.json",rows)
    else:
        if args.event not in cfg["training"]+cfg["tuning"]+cfg["evaluation"]:
            raise ValueError("event is outside active Phase 4 partitions")
        work=WORK/"standalone"/args.event
        raw=graph(args.event,work,args,cfg,frozen,[args.event])
        ready=checkpoint(args.arm,args.seed,device) if args.arm in NAMES else None
        *_,timing=reconstruct(raw,args.arm,ready,device,3,cfg,0.,work/"tracks.csv")
        print(json.dumps(timing))


if __name__=="__main__":
    main()
