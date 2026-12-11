"""Exposed-only fragment sensitivity and independent high-pT matched quality."""
from argparse import Namespace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.phase7.competitor import decode_fastrack
from trackgraph import phase8 as p8


def quality(truth,tracks):
    _,dense=np.unique(np.r_[0,tracks],return_inverse=True)
    pred=dense[1:]
    bins=np.bincount(pred)
    eligible=(truth.pt>=1)&(truth.eta<2.5)&(truth.count>=3)
    eligible[0]=False
    live=(pred>0)&(truth.uid>0)
    width=len(truth.pid)
    keys,hits=np.unique(pred[live]*width+truth.uid[live],return_counts=True)
    track,particle=keys//width,keys%width
    good=(2*hits>bins[track])&(2*hits>truth.count[particle])&eligible[particle]
    return {"eligible":int(eligible.sum()),"matched":int(good.sum()),
            "purity":float(np.mean(hits[good]/bins[track[good]])) if good.any() else None,
            "completeness":float(np.mean(hits[good]/truth.count[particle[good]])) if good.any() else None}


def short_tracks(truth,tracks):
    from trackgraph.phase2_metrics import match
    _,dense=np.unique(np.r_[0,tracks],return_inverse=True)
    tags=dense[1:]
    _,detail=match(tags,truth.uid,truth.count,truth.w,truth.eligible)
    two=np.bincount(tags,minlength=len(detail["good_tracks"]))==2
    two[0]=False
    return {"two_hit_tracks":int(two.sum()),"two_hit_fake_tracks":int((two&~detail["good_tracks"]).sum())}


def main():
    root=Path("build/phase2-tests/Release")
    args=Namespace(models=Path("build/phase1/frozen_models.json"),
                   graph_exe=Path("build/phase2-native/Release/trackgraph_phase1.exe"),
                   pixel_exe=root/"trackgraph_pixel.exe",selector=root/"trackgraph_pixel_select.exe")
    p8.p4.torch.set_num_threads(1)
    _,cfg,det,lookup,pairs,model,hashes,_=p8.configure(args)
    state=json.loads(p8.STATE.read_text())
    if hashes!=state["hashes"]:
        raise ValueError("frozen inputs changed")
    base=json.loads(p8.p7.CONFIG.read_text())
    rows=[]
    soft=[]
    altered={**cfg,"stitch_distance_mm":230,"stitch_neighbors":48}
    for event in cfg["tune"]:
        try:
            f,e,p,b,d=p8.reconstruct(event,cfg["tune"],"P3",args,base,altered,det,lookup,pairs,model,
                                      p8.WORK/"wide-stitch"/event)
        except RuntimeError as error:
            if "budget exceeded" not in str(error):
                raise
            rows.append({"event":event,"reason":str(error)})
            continue
        rows.append({"event":event,**p8.evaluate_one(f,e,p,d,event,cfg["tune"],pairs),**b})
        # Preserve the frozen P4 result. Test corrected soft acceptance on exposed events only.
        folder=p8.WORK/"soft-short"/event
        frame,_,_=p8.p7.reads(event,cfg["tune"],lookup,False,det)
        edges,_=p8.p7.pixel_graph(frame,pairs[pairs[:,3]==0],args,base,folder)
        nodes=p8.p7.coordinates(frame)
        values=p8.p7.scores(nodes,edges,None,model["geometry"])
        pool,utility,_=p8.following(nodes,edges,values,base,cfg,2)
        pool,utility=p8.unique_candidates(pool,utility)
        length=(pool>=0).sum(1)
        for threshold in (0.,.05,.08):
            score=utility+.16*np.maximum(length-3,0)-threshold*(length==2)
            mask,_=p8.native_select(pool,score,len(nodes),args,folder)
            target=folder/f"{threshold}.csv"
            p8.p7.serialize(frame,pool,mask,target)
            soft.append({"event":event,"two_hit_penalty":threshold,
                         "accepted_two_hit":int((mask&(length==2)).sum()),
                         **p8.evaluate_one(frame,edges,pool,target,event,cfg["tune"],pairs)})
    strata=[]
    short=[]
    for event in cfg["evaluation"]:
        f,_,_=p8.p7.reads(event,cfg["evaluation"],lookup,False,det)
        truth=p8.p7.Truth(f,event,cfg["evaluation"])
        f0=pd.read_csv(p8.WORK/"fastrack"/event/"pixel/assignment.csv").set_index("hit_id")
        tags=decode_fastrack(f0.loc[np.arange(1,len(f)+1),"track_id"].to_numpy())
        for label,assignment in (("P0",p8.p7.labels(f,p8.WORK/"evaluation"/event/"P0/tracks.csv")),
                                  (state["chosen"],p8.p7.labels(f,p8.WORK/"evaluation"/event/state["chosen"]/"tracks.csv")),
                                  ("FASTRack",tags)):
            strata.append({"event":event,"arm":label,**quality(truth,assignment)})
            short.append({"event":event,"arm":label,**short_tracks(truth,assignment)})
        p4_tags=p8.p7.labels(f,p8.WORK/"evaluation"/event/"P4/tracks.csv")
        short.append({"event":event,"arm":"P4",**short_tracks(truth,p4_tags)})
    p8.save_json(p8.OUT/"sensitivity.json",{"wide_stitch_exposed_only":rows,"high_pt":strata,
                                           "length_two":short,"soft_short_exposed_only":soft})


if __name__=="__main__":
    main()
