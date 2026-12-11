"""Frozen full-pixel experiment and independent regional evaluation."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from . import phase4 as p4
from . import phase6 as p6

import numpy as np
import pandas as pd

from .data import save_json,sha256
from .phase2_metrics import match
from .phase3_opt import greedy,validate_packing
from .phase5_alloc import fit_logistic
from .phase7_core import (cell_features,construct,coordinates,edge_features,geometry,hit_table,
                           scores,shortlist,triplets)

WORK=Path("build/phase7")
OUT=Path("results/phase7")
CONFIG=Path("experiments/phase7/config.json")
STATE=WORK/"frozen.json"
ARMS=("P0","P1","P2","P3")


def settings(args):
    base,model,_=p4.settings(args)
    cfg=json.loads(CONFIG.read_text())
    split=json.loads(p4.phase3.SPLIT.read_text())
    exposed=split["development"][:52]
    if (not set(cfg["train"]+cfg["tune"]+cfg["replay"])<=set(exposed)
        or set(cfg["train"])&set(cfg["tune"])
        or cfg["evaluation"]!=split["development"][52:56]
        or cfg["reserve"]!=split["development"][56:60]
        or set(exposed+cfg["evaluation"])&set(split["validation"]+split["locked"])):
        raise ValueError("invalid Phase 7 split")
    det=pd.read_csv(p4.phase3.GEOMETRY)
    surfaces,lookup,pairs=geometry(det)
    files=[CONFIG,CONFIG.with_name("protocol.md"),p4.phase3.SPLIT,p4.phase3.GEOMETRY,args.models,
           args.graph_exe,args.pixel_exe,Path(__file__),Path(__file__).with_name("phase7_core.py")]
    p4.WORK,p4.OUT=WORK,OUT
    return base,model,cfg,det,surfaces,lookup,pairs,{str(f):sha256(f) for f in files}


def pixel_graph(frame,pairs,args,cfg,folder,mode="indexed"):
    folder.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    with TemporaryDirectory(dir=folder) as name:
        root=Path(name)
        r=np.hypot(frame.x,frame.y)
        measured=np.column_stack((frame["rank"],r,frame.z,np.arctan2(frame.y,frame.x),np.arcsinh(frame.z/r)))
        np.savetxt(root/"hits.txt",measured,fmt=("%d","%.15g","%.15g","%.15g","%.15g"))
        np.savetxt(root/"pairs.txt",pairs,fmt="%d")
        child=subprocess.run([str(args.pixel_exe),str(root/"hits.txt"),str(root/"pairs.txt"),
                              str(root/"edges.bin"),str(cfg["edge_limit"]),mode],
                              text=True,capture_output=True,timeout=cfg["time_limit_seconds"])
        if child.returncode:
            raise RuntimeError(child.stderr.strip())
        info=json.loads(child.stdout)
        edges=np.fromfile(root/"edges.bin",dtype="<u4").reshape(-1,3)
    if len(edges)!=info["edges"] or np.any(frame["rank"].to_numpy()[edges[:,0]]>=frame["rank"].to_numpy()[edges[:,1]]):
        raise ValueError("invalid native graph")
    return edges,{**info,"graph_ms":p4.phase3.ms(start)}


def reads(event,allowed,lookup,use_cells,det):
    stage=p4.stage(event,("hits","cells") if use_cells else ("hits",),allowed)
    start=perf_counter()
    f=hit_table(pd.read_csv(stage/f"{event}-hits.csv"),lookup)
    load=p4.phase3.ms(start)
    start=perf_counter()
    cells=cell_features(f,pd.read_csv(stage/f"{event}-cells.csv"),det) if use_cells else None
    return f,cells,{"load_ms":load,"cells_ms":p4.phase3.ms(start) if use_cells else 0.}


class Truth:
    def __init__(self,frame,event,allowed):
        folder=p4.stage(event,("truth","particles"),allowed)
        t=pd.read_csv(folder/f"{event}-truth.csv",dtype={"particle_id":"uint64"}).set_index("hit_id").loc[frame.hit_id]
        raw=t.particle_id.to_numpy()
        self.pid,index=np.unique(np.concatenate((np.zeros(1,dtype="u8"),raw)),return_inverse=True)
        self.uid=index[1:]
        self.w=t.weight.to_numpy()
        particles=pd.read_csv(folder/f"{event}-particles.csv",dtype={"particle_id":"uint64"}).set_index("particle_id")
        chosen=particles.loc[self.pid[1:]]
        self.pt=np.r_[0,np.hypot(chosen.px,chosen.py)]
        self.eta=np.r_[0,np.abs(np.arcsinh(chosen.pz/np.maximum(self.pt[1:],1e-8)))]
        self.displaced=np.r_[False,np.hypot(chosen.vx,chosen.vy)>=2]
        self.count=np.bincount(self.uid,minlength=len(self.pid))
        self.eligible=self.count>=2
        self.eligible[0]=False
        self.frame=frame

    def labels(self,edges):
        u,v=self.uid[edges[:,:2]].T
        return (u>0)&(u==v)

    def evaluate(self,tracks):
        _,index=np.unique(np.r_[0,tracks],return_inverse=True)
        scores,detail=match(index[1:],self.uid,self.count,self.w,self.eligible)
        matched=detail["matched"]
        barrel=np.bincount(self.uid[self.frame.volume_id.to_numpy()==8],minlength=len(self.pid))
        strata={"barrel_only":barrel==self.count,"endcap_only":barrel==0,
                "crossing":(barrel>0)&(barrel<self.count),"pt_lt_0.5":self.pt<.5,
                "pt_0.5_to_1":(self.pt>=.5)&(self.pt<1),"pt_ge_1":self.pt>=1,
                "eta_lt_1":self.eta<1,"eta_1_to_2":(self.eta>=1)&(self.eta<2),
                "eta_ge_2":self.eta>=2,"displaced":self.displaced,
                "two_hits":self.count==2,"three_to_four_hits":(self.count>=3)&(self.count<=4),
                "five_plus_hits":self.count>=5,
                "reference_pt1_eta2.5_hits3":(self.pt>=1)&(self.eta<2.5)&(self.count>=3)}
        scores["strata"]={key:{"eligible":int((self.eligible&mask).sum()),"matched":int((matched&mask).sum())}
                           for key,mask in strata.items()}
        return scores

    def oracle(self,edges,pairs,paths):
        true=self.labels(edges)
        a,b=edges[true,:2].T
        rank=self.frame["rank"].to_numpy()
        by=np.zeros((len(self.pid),18),int)
        np.add.at(by,(self.uid,rank),1)
        denominator=sum(int((by[1:,u]*by[1:,v]).sum()) for u,v,*_ in pairs)
        longest=np.ones(len(rank),np.int8)
        for k in range(18):
            take=rank[a]==k
            np.maximum.at(longest,b[take],longest[a[take]]+1)
        best=np.zeros(len(self.pid),np.int8)
        np.maximum.at(best,self.uid,longest)
        required=np.maximum(2,self.count//2+1)
        length=(paths>=0).sum(1)
        ids=self.uid[paths[:,0]]
        pure=(ids!=0)&np.all((paths<0)|(self.uid[np.maximum(paths,0)]==ids[:,None]),axis=1)
        qualified=pure&(length>=required[ids])
        seeds=paths[length==2,:2]
        return {"eligible_edges":denominator,"true_edges":int(true.sum()),
                "edge_recall":float(true.sum()/denominator) if denominator else None,
                "graph_recoverable":int((self.eligible&(best>=required)).sum()),
                "graph_recoverable_with_length_cap":int((self.eligible&(np.minimum(best,10)>=required)).sum()),
                "pure_pool_particles":len(np.unique(ids[qualified])),
                "pure_candidates":int(pure.sum()),"sufficient_pure_candidates":int(qualified.sum()),
                "true_seeds":int(self.labels(seeds).sum())}


def serialize(frame,paths,picked,target):
    row,col=np.nonzero(paths[picked]>=0)
    locations=paths[picked][row,col]
    pd.DataFrame({"hit_id":frame.hit_id.to_numpy()[locations],"track_id":row+1}).to_csv(
        target,index=False,lineterminator="\n")


def infer(event,allowed,arm,cfg,det,lookup,pairs,args,folder,state):
    start=perf_counter()
    use=arm in ("P2","P3")
    frame,cells,work=reads(event,allowed,lookup,use,det)
    each=pairs[pairs[:,3]==0] if arm=="P0" else pairs
    e,native=pixel_graph(frame,each,args,cfg,folder)
    nodes=coordinates(frame)
    step=perf_counter()
    probs=scores(nodes,e,cells,state["cells" if use else "geometry"])
    edge_ms=p4.phase3.ms(step)
    step=perf_counter()
    paths,utility,budget=construct(nodes,e,probs,cfg,state.get("network") if arm=="P3" else None)
    extension=p4.phase3.ms(step)
    step=perf_counter()
    picked,_=greedy(paths,utility,len(nodes))
    validate_packing(paths,picked,len(nodes))
    select=p4.phase3.ms(step)
    step=perf_counter()
    dest=folder/"tracks.csv"
    serialize(frame,paths,picked,dest)
    return frame,e,paths,{**work,**native,**budget,"edge_score_ms":edge_ms,"seed_extension_fit_ms":extension,
              "selection_ms":select,"serialize_ms":p4.phase3.ms(step),"wall_ms":p4.phase3.ms(start),
              "python_peak_bytes":p4.phase3.peak_python_bytes()},dest


def labels(frame,path):
    table=pd.read_csv(path)
    if table.hit_id.duplicated().any() or not table.hit_id.isin(frame.hit_id).all():
        raise ValueError("invalid reconstructed hit assignment")
    labels=table.set_index("hit_id").track_id.reindex(frame.hit_id,fill_value=0).to_numpy()
    return np.maximum(labels,0)


def model_network(checkpoint):
    device=p4.torch.device("cpu")
    obj=p4.torch.load(checkpoint,weights_only=True,map_location=device)
    from .phase4_models import model
    net=model("M2")
    net.load_state_dict(obj["weights"])
    net.eval()
    norm=obj["norm"].numpy()
    def run(x):
        chunks=[]
        with p4.torch.inference_mode():
            for i in range(0,len(x),16384):
                chunks.append(net(None,p4.inputs(x[i:i+16384],norm,device),None).numpy())
        return np.concatenate(chunks) if chunks else np.empty(0)
    return run


def fit(args,base,frozen,cfg,det,lookup,pairs,hashes):
    from .phase4_models import model,normalize
    rng=np.random.default_rng(cfg["seed"])
    records=[]
    train=[]
    for event in cfg["train"]:
        frame,cells,_=reads(event,cfg["train"],lookup,True,det)
        edges,_=pixel_graph(frame,pairs,args,cfg,WORK/"fit"/event)
        truth=Truth(frame,event,cfg["train"])
        take=np.sort(rng.choice(len(edges),min(len(edges),cfg["max_fit_rows_per_event"]),replace=False))
        n=coordinates(frame)
        train.append((n,edges,cells,truth.uid))
        records.append((edge_features(n,edges[take]),edge_features(n,edges[take],cells),truth.labels(edges[take])))
    gx,cx,y=(np.concatenate(col) for col in zip(*records,strict=True))
    state={"geometry":fit_logistic(gx,y,cfg["ridge"]),"cells":fit_logistic(cx,y,cfg["ridge"])}
    trips=[]
    for n,e,c,u in train:
        probs=scores(n,e,c,state["cells"])
        table=shortlist(e,probs,len(n),cfg["continuation_shortlist"])
        prior=table[table>=0]
        prior=np.sort(rng.choice(prior,size=min(len(prior),26000),replace=False))
        _,_,ids,x=triplets(n,e,probs,prior,table)
        uid=u[ids]
        ok=(uid[:,0]>0)&np.all(uid==uid[:,:1],axis=1)
        trips.append((x,ok))
    norm=normalize(x for x,_ in trips)
    p4.torch.manual_seed(cfg["seed"])
    network=model("M2")
    optimizer=p4.torch.optim.Adam(network.parameters(),lr=.004)
    loss_curve=[]
    for epoch in range(cfg["m2_epochs"]):
        losses=[]
        for x,y in trips:
            for i in range(0,len(y),16384):
                target=p4.torch.tensor(y[i:i+16384].astype(np.float32))
                values=network(None,p4.inputs(x[i:i+16384],norm,"cpu"),None)
                loss=p4.torch.nn.functional.binary_cross_entropy_with_logits(
                    values,target,pos_weight=p4.torch.tensor(12.))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
        loss_curve.append(statistics.mean(losses))
    checkpoint=WORK/"pixel-m2.pt"
    p4.torch.save({"weights":network.state_dict(),"norm":p4.torch.as_tensor(norm)},checkpoint)
    state["network"]=model_network(checkpoint)
    tuning=[]
    for event in cfg["tune"]:
        for arm in ARMS:
            f,e,p,b,d=infer(event,cfg["tune"],arm,cfg,det,lookup,pairs,args,WORK/"tuning"/event/arm,state)
            truth=Truth(f,event,cfg["tune"])
            tuning.append({"event":event,"arm":arm,**truth.evaluate(labels(f,d)),**b})
    chosen=max(ARMS,key=lambda a:statistics.mean(r["barrel_score"] for r in tuning if r["arm"]==a))
    state.pop("network")
    save_json(STATE,{"hashes":hashes,"model":state,"checkpoint":sha256(checkpoint),"chosen":chosen})
    save_json(OUT/"tuning.json",{"chosen":chosen,"rows":tuning,"m2_loss":loss_curve})
    p4.log(f"Frozen before Phase 7 evaluation: {chosen}")


def replay(args,base,model,cfg):
    import trackgraph.phase6 as old
    path=Path("build/phase6/frozen.json")
    fitted=json.loads(path.read_text())
    expected={(r["event"],r["arm"]):r["sha256"] for r in
              json.loads(Path("results/phase6/manifest.json").read_text())["assignments"]}
    work=[]
    prior=json.loads(Path("experiments/phase6/config.json").read_text())
    device=p4.torch.device("cpu")
    loaded=p4.torch.load("build/phase4/M2-194713.pt",weights_only=True,map_location=device)
    from .phase4_models import model as initialize
    n=initialize("M2")
    n.load_state_dict(loaded["weights"])
    def neural(x):
        with p4.torch.inference_mode():
            return n(None,p4.inputs(x,loaded["stats"]["triplet"].numpy(),device),None).numpy()
    for event in cfg["replay"]:
        d=WORK/"replay"/event
        raw=p4.graph(event,d,args,base,model,cfg["replay"])
        out=d/"B2.csv"
        *_,timing=old.inference(raw,base,prior,"B2",neural,fitted["models"],None,out)
        checksum=sha256(out)
        if checksum!=expected[event,"B2"]:
            raise ValueError("Phase 6 B2 assignment replay mismatch")
        work.append({"event":event,"sha256":checksum,**timing})
    save_json(OUT/"replay.json",work)
    return neural,fitted,prior


def evaluate(args,base,model,cfg,det,lookup,pairs,hashes,surfaces):
    state=json.loads(STATE.read_text())
    ck=WORK/"pixel-m2.pt"
    if hashes!=state["hashes"] or sha256(ck)!=state["checkpoint"]:
        raise ValueError("frozen model differs")
    models=state["model"]
    models["network"]=model_network(ck)
    neural,previous,old_cfg=replay(args,base,model,cfg)
    rows,timing,files,failures=[],[],[],[]
    for event in cfg["evaluation"]:
        root=WORK/"evaluation"/event
        pending=[]
        for arm in ARMS:
            try:
                f,e,p,b,d=infer(event,cfg["evaluation"],arm,cfg,det,lookup,pairs,args,root/arm,models)
            except (RuntimeError,subprocess.TimeoutExpired) as exc:
                if "cap exceeded" not in str(exc) and not isinstance(exc,subprocess.TimeoutExpired):
                    raise
                failures.append({"event":event,"arm":arm,"reason":str(exc)})
                p4.log(f"{event} {arm}: {exc}")
                continue
            pending.append((arm,f,e,p,d))
            timing.append({"event":event,"arm":arm,**b})
            files.append({"event":event,"arm":arm,"sha256":sha256(d)})
        barrel=root/"B2"
        raw=p4.graph(event,barrel,args,base,model,cfg["evaluation"])
        out=barrel/"tracks.csv"
        *_,bench=p6.inference(raw,base,old_cfg,"B2",neural,previous["models"],None,out)
        timing.append({"event":event,"arm":"B2",**bench})
        files.append({"event":event,"arm":"B2","sha256":sha256(out)})
        for arm,f,e,p,d in pending:
            truth=Truth(f,event,cfg["evaluation"])
            every=pairs[pairs[:,3]==0] if arm=="P0" else pairs
            rows.append({"event":event,"arm":arm,"region":"pixel",
                         **truth.evaluate(labels(f,d)),**truth.oracle(e,every,p)})
        f=hit_table(pd.read_csv(WORK/"data"/f"{event}-hits.csv"),lookup)
        f=f[f.volume_id==8].reset_index(drop=True)
        rows.append({"event":event,"arm":"B2","region":"barrel",**Truth(f,event,cfg["evaluation"]).evaluate(labels(f,out))})
        p4.table(OUT/"event_metrics.csv",rows)
        p4.table(OUT/"benchmark_metrics.csv",timing)
        save_json(OUT/"metrics.json",{"rows":rows,"chosen":state["chosen"],"resource_failures":failures,
                                     "surfaces":surfaces,"transitions":pairs.tolist()})
        p4.log(f"{event} complete: {len(pending)} pixel arms")
    save_json(OUT/"manifest.json",{"events":cfg["evaluation"],"phase7_state_sha256":sha256(STATE),
             "hashes":hashes,"checkpoint_sha256":state["checkpoint"],"assignments":files})


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("replay","fit","evaluate","standalone"))
    cli.add_argument("--event")
    cli.add_argument("--arm",choices=ARMS,default="P3")
    cli.add_argument("--models",type=Path,default=Path("build/phase1/frozen_models.json"))
    cli.add_argument("--graph-exe",type=Path,default=Path("build/phase2-native/Release/trackgraph_phase1.exe"))
    cli.add_argument("--pixel-exe",type=Path,default=Path("build/phase2-tests/Release/trackgraph_pixel.exe"))
    args=cli.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(exist_ok=True)
    p4.torch.set_num_threads(1)
    p4.torch.use_deterministic_algorithms(True)
    base,model,cfg,det,surfaces,lookup,pairs,hashes=settings(args)
    p4.log(subprocess.list2cmdline([sys.executable,"-m","trackgraph.phase7",*sys.argv[1:]]))
    if args.mode=="replay":
        replay(args,base,model,cfg)
    elif args.mode=="fit":
        fit(args,base,model,cfg,det,lookup,pairs,hashes)
    elif args.mode=="evaluate":
        evaluate(args,base,model,cfg,det,lookup,pairs,hashes,surfaces)
    else:
        state=json.loads(STATE.read_text())
        if state["hashes"]!=hashes or state["checkpoint"]!=sha256(WORK/"pixel-m2.pt"):
            raise ValueError("frozen model differs")
        state["model"]["network"]=model_network(WORK/"pixel-m2.pt")
        _,_,_,work,_=infer(args.event,cfg["train"]+cfg["tune"]+cfg["evaluation"],args.arm,cfg,det,
                        lookup,pairs,args,WORK/"standalone"/str(args.event)/args.arm,state["model"])
        p4.log(json.dumps(work))


if __name__=="__main__":
    main()
