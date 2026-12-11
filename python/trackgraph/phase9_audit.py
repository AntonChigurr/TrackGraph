"""Truth-only complementarity diagnostics on already exposed pixel events."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.phase7.competitor import decode_fastrack
from . import phase8 as p8
from .data import save_json,sha256
from .phase2_metrics import match

p7=p8.p7
p4=p8.p4
WORK=Path("build/phase9")
OUT=Path("results/phase9")
CONFIG=Path("experiments/phase9/config.json")


def matched(truth,labels):
    _,dense=np.unique(np.r_[0,labels],return_inverse=True)
    dense=dense[1:]
    result,detail=match(dense,truth.uid,truth.count,truth.w,truth.eligible)
    result["pixel_score"]=result.pop("barrel_score")
    return result,detail,dense


def longest_pure(uid,rank,edges,particles):
    a,b=edges[:,:2].T
    mask=(uid[a]>0)&(uid[a]==uid[b])
    a,b=a[mask],b[mask]
    length=np.ones(len(uid),np.int16)
    for r in np.unique(rank):
        take=rank[a]==r
        np.maximum.at(length,b[take],length[a[take]]+1)
    out=np.zeros(particles,np.int16)
    np.maximum.at(out,uid,length)
    return out


def overlap(truth,fast,tg,edges,rank,max_length):
    _,f,tracked=matched(truth,fast)
    _,g,_=matched(truth,tg)
    fa,gr=f["matched"],g["matched"]
    eligible=truth.eligible
    free=tracked==0
    ids=truth.uid
    free_n=np.bincount(ids[free],minlength=len(truth.pid))
    free_weight=np.bincount(ids[free],weights=truth.w[free],minlength=len(truth.pid))
    pure=longest_pure(ids[free],rank[free],edges,len(truth.pid))
    required=np.maximum(2,truth.count//2+1)
    eligible_free=eligible&~fa&(free_n>=required)
    path_free=eligible_free&(np.minimum(pure,max_length)>=required)
    only=eligible&~fa&gr
    assigned_valid=f["good_tracks"][tracked]
    assigned_invalid=(tracked>0)&~assigned_valid
    by_barrel=np.bincount(ids[truth.frame.volume_id.to_numpy()==8],minlength=len(truth.pid))
    scopes={"inclusive":np.ones(len(fa),bool),"barrel_only":by_barrel==truth.count,
            "endcap_only":by_barrel==0,"crossing":(by_barrel>0)&(by_barrel<truth.count),
            "pt_lt_0.5":truth.pt<.5,"pt_0.5_to_1":(truth.pt>=.5)&(truth.pt<1),"pt_ge_1":truth.pt>=1,
            "eta_lt_1":truth.eta<1,"eta_1_to_2":(truth.eta>=1)&(truth.eta<2),"eta_ge_2":truth.eta>=2,
            "displaced":truth.displaced,"two_hits":truth.count==2,"three_to_four_hits":(truth.count>=3)&(truth.count<=4),
            "five_plus_hits":truth.count>=5,
            "reference_pt1_eta2.5_hits3":(truth.pt>=1)&(truth.eta<2.5)&(truth.count>=3)}
    total=truth.w.sum()
    results=[]
    for name,scope in scopes.items():
        pop=eligible&scope
        target=only&scope
        weight=lambda m:float(free_weight[m].sum()/total)
        results.append({"scope":name,"eligible":int(pop.sum()),"both":int((pop&fa&gr).sum()),
            "fast_only":int((pop&fa&~gr).sum()),"tg_only":int(target.sum()),"neither":int((pop&~fa&~gr).sum()),
            "tg_only_free_hits":int((target[ids]&free).sum()),
            "tg_only_invalid_fast_track_hits":int((target[ids]&assigned_invalid).sum()),
            "tg_only_valid_fast_track_hits":int((target[ids]&assigned_valid).sum()),
            "tg_only_free_majority":int((target&eligible_free).sum()),"tg_only_pure_path":int((target&path_free).sum()),
            "missed_free_majority":int((pop&eligible_free).sum()),"missed_pure_path":int((pop&path_free).sum()),
            "free_majority_upper_score":weight(pop&eligible_free),"pure_path_optimistic_score":weight(pop&path_free)})
    return results


def settings(args):
    cfg=json.loads(CONFIG.read_text())
    split=json.loads(p4.phase3.SPLIT.read_text())
    if (cfg["evaluation"]!=split["development"][58:60]
        or not set(cfg["tune"]+cfg["exploratory"])<=set(split["development"][:58])
        or set(cfg["tune"])&set(cfg["exploratory"])):
        raise ValueError("Phase 9 split mismatch")
    _,_,det,lookup,pairs,model,_,_=p8.configure(args)
    base=json.loads(p7.CONFIG.read_text())
    p4.WORK,p4.OUT=WORK,OUT
    return cfg,base,det,lookup,pairs,model


def paths_args():
    root=Path("build/phase2-tests/Release")
    return argparse.Namespace(models=Path("build/phase1/frozen_models.json"),
       graph_exe=Path("build/phase2-native/Release/trackgraph_phase1.exe"),
       pixel_exe=root/"trackgraph_pixel.exe",selector=root/"trackgraph_pixel_select.exe")


def original_fast(frame,event,phase):
    path=Path(f"build/{phase}/fastrack")/event/"pixel/assignment.csv"
    source=json.loads(Path(f"results/{phase}/competitor.json").read_text())
    match_hash=next(r["sha256"] for r in source["benchmarks"]
                    if r["event"]==event and r["region"]=="pixel" and r["run"]=="repeat")
    if sha256(path)!=match_hash:
        raise ValueError("FASTRack archived assignment changed")
    tags=pd.read_csv(path).set_index("hit_id")
    if len(tags)!=len(frame) or not np.array_equal(np.sort(tags.index),np.arange(1,len(frame)+1)):
        raise ValueError("invalid dense external ID map")
    return decode_fastrack(tags.loc[np.arange(1,len(frame)+1),"track_id"].to_numpy()),match_hash


def main():
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    args=paths_args()
    cfg,base,det,lookup,pairs,model=settings(args)
    phase=json.loads(p8.CONFIG.read_text())
    archive=json.loads(Path("results/phase8/manifest.json").read_text())
    exact={(r["event"],r["arm"]):r["sha256"] for r in archive["assignments"]}
    rows,replays=[],[]
    events=cfg["tune"]+cfg["exploratory"]
    for event in events:
        root=WORK/"audit"/event
        artifact_phase="phase8" if event in cfg["tune"] else "phase7"
        f,_,_,_,dest=p8.reconstruct(event,events,"P2",args,base,phase,det,lookup,pairs,model,root/"replay")
        tags=p7.labels(f,dest)
        digest=sha256(dest)
        if event in cfg["tune"] and digest!=exact[event,"P2"]:
            raise ValueError("P2 replay mismatch")
        fast,digest_fast=original_fast(f,event,artifact_phase)
        subset=f[fast==0].reset_index(drop=True)
        e,_=p7.pixel_graph(subset,pairs[pairs[:,3]==0],args,base,root/"residual")
        truth=p7.Truth(f,event,events)
        rows.extend({"event":event,"partition":"tune" if event in cfg["tune"] else "exploratory",**r}
                    for r in overlap(truth,fast,tags,e,f["rank"].to_numpy(),base["max_length"]))
        replays.append({"event":event,"P2":digest,"FASTRack":digest_fast,"exact_P2_archive":event in cfg["tune"]})
        p4.log(f"{event} complementarity audit complete")
    tune=[r for r in rows if r["scope"]=="inclusive" and r["partition"]=="tune"]
    passed=all(r["missed_pure_path"]>=cfg["minimum_oracle_particles"] and
               r["pure_path_optimistic_score"]>=cfg["minimum_score_gain"] for r in tune)
    save_json(OUT/"structural_gate.json",{"passed":passed,"rows":rows,"replays":replays})
    p4.table(OUT/"overlap_metrics.csv",rows)
    p4.log(f"Structural complementarity gate passed: {passed}")


if __name__=="__main__":
    main()
