"""Bounded exposed-event audit of pixel triplet ranking."""
from argparse import Namespace
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from trackgraph import phase7 as p7
from trackgraph.phase4_diagnostics import ranking_group
from trackgraph.phase7_core import context_geometry


def main():
    p7.p4.torch.set_num_threads(1)
    args=Namespace(models=Path("build/phase1/frozen_models.json"),
                   graph_exe=Path("build/phase2-native/Release/trackgraph_phase1.exe"),
                   pixel_exe=Path("build/phase2-tests/Release/trackgraph_pixel.exe"))
    _,_,cfg,det,_,lookup,pairs,hashes=p7.settings(args)
    state=json.loads(p7.STATE.read_text())
    if state["hashes"]!=hashes:
        raise ValueError("frozen configuration differs")
    model=p7.model_network(p7.WORK/"pixel-m2.pt")
    rng=np.random.default_rng(cfg["seed"])
    rows=[]
    for event in cfg["tune"]:
        f,c,_=p7.reads(event,cfg["tune"],lookup,True,det)
        edges,_=p7.pixel_graph(f,pairs,args,cfg,p7.WORK/"context-audit"/event)
        n=p7.coordinates(f)
        score=p7.scores(n,edges,c,state["model"]["cells"])
        table=p7.shortlist(edges,score,len(n),cfg["continuation_shortlist"])
        previous=table[table>=0]
        previous=np.sort(rng.choice(previous,min(30000,len(previous)),replace=False))
        g,right,h,x=p7.triplets(n,edges,score,previous,table)
        label=p7.Truth(f,event,cfg["tune"])
        ids=label.uid[h]
        same=(ids[:,0]!=0)&(ids[:,0]==ids[:,1])
        local=ids[:,1]==ids[:,2]
        base=score[right]+.38*context_geometry(x)-.08*edges[right,2]
        for name,values in (("P2",base),("P3",base+.48*expit(model(x)))):
            for row in ranking_group(g[same],h[same,2],values[same],local[same]):
                rows.append({"event":event,"arm":name,"scope":"true_predecessor_same_particle_successor",**row})
    p7.save_json(p7.OUT/"context_diagnostics.json",rows)


if __name__=="__main__":
    main()
