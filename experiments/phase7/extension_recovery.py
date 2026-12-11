"""Exposed-only diagnostic for late recovery with one skipped terminal surface."""
from argparse import Namespace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from trackgraph import phase7 as p7
from trackgraph.phase4_models import context_features
from trackgraph.phase7_core import context_geometry,picks


def main():
    p7.p4.torch.set_num_threads(1)
    args=Namespace(models=Path("build/phase1/frozen_models.json"),
        graph_exe=Path("build/phase2-native/Release/trackgraph_phase1.exe"),
        pixel_exe=Path("build/phase2-tests/Release/trackgraph_pixel.exe"))
    _,_,cfg,det,_,lookup,pairs,hashes=p7.settings(args)
    state=json.loads(p7.STATE.read_text())
    if hashes!=state["hashes"]:
        raise ValueError("frozen inputs differ")
    results=[]
    for event in cfg["tune"]:
        start=perf_counter()
        folder=p7.WORK/"late-skip"/event
        frame,_,_=p7.reads(event,cfg["tune"],lookup,False,det)
        edges,_=p7.pixel_graph(frame,pairs,args,cfg,folder)
        nodes=p7.coordinates(frame)
        score=p7.scores(nodes,edges,None,state["model"]["geometry"])
        adj=edges[:,2]==0
        paths,utility,_=p7.construct(nodes,edges[adj],score[adj],cfg)
        k=(paths>=0).sum(1)
        source=np.bincount(edges[adj,0],minlength=len(nodes))
        idx=np.flatnonzero((k<cfg["max_length"])&(source[paths[np.arange(len(paths)),k-1]]==0))
        alt=edges[~adj]
        table=p7.shortlist(alt,score[~adj],len(nodes),cfg["continuation_shortlist"])
        options=table[paths[idx,k[idx]-1]]
        row,col=np.nonzero(options>=0)
        target=options[row,col]
        parent=idx[row]
        ids=np.column_stack((paths[parent,k[parent]-2],paths[parent,k[parent]-1],alt[target,1]))
        x=context_features(nodes,ids,np.zeros(len(ids)),score[~adj][target])
        quality=context_geometry(x)
        order=picks(row,target,score[~adj][target]+.38*quality,alt,1)
        choose=order[quality[order]>-2.5]
        parent=parent[choose]
        child=paths[parent].copy()
        child[np.arange(len(child)),k[parent]]=alt[target[choose],1]
        gains=.65*np.sqrt(score[~adj][target[choose]])+.29+.45*quality[choose]-.14
        gains+=np.where(k[parent]==2,.53,0.)
        if len(paths)+len(child)>cfg["candidate_limit"]:
            raise RuntimeError("late skip candidate cap exceeded")
        paths=np.concatenate((paths,child))
        utility=np.concatenate((utility,utility[parent]+gains))
        mask,_=p7.greedy(paths,utility,len(nodes))
        p7.validate_packing(paths,mask,len(nodes))
        target_file=folder/"tracks.csv"
        p7.serialize(frame,paths,mask,target_file)
        wall=p7.p4.phase3.ms(start)
        truth=p7.Truth(frame,event,cfg["tune"])
        results.append({"event":event,"policy":"late-skip","wall_ms":wall,
                         "additional_candidates":len(child),**truth.evaluate(p7.labels(frame,target_file))})
    p7.save_json(p7.OUT/"late_skip_tuning.json",results)


if __name__=="__main__":
    main()
