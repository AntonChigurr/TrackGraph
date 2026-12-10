"""Prepare barrel-only inputs and independently score local FASTrack assignments."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from trackgraph.phase2_metrics import match

EVENT="event000001071"
RAW=Path("data/processed")
WORK=Path("build/external")


def identifiers(values,noise):
    _,dense=np.unique(np.concatenate((np.zeros(1,dtype=values.dtype),
                                      np.where(noise,0,values))),return_inverse=True)
    return dense[1:]


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("prepare","score"))
    args=cli.parse_args()
    hits=pd.read_csv(RAW/f"{EVENT}-hits.csv")
    barrel=(hits.volume_id==8)&hits.layer_id.isin((2,4,6,8))
    if args.mode=="prepare":
        cells=pd.read_csv(RAW/f"{EVENT}-cells.csv")
        selected=hits[barrel].copy()
        mapping=pd.Series(np.arange(1,len(selected)+1),index=selected.hit_id)
        selected_cells=cells[cells.hit_id.isin(mapping.index)].copy()
        selected.hit_id=selected.hit_id.map(mapping)
        selected_cells.hit_id=selected_cells.hit_id.map(mapping)
        selected.to_csv(WORK/"barrel-hits.csv",index=False)
        selected_cells.to_csv(WORK/"barrel-cells.csv",index=False)
        mapping.rename("local_id").to_csv(WORK/"barrel-id-map.csv")
        return
    truth=pd.read_csv(RAW/f"{EVENT}-truth.csv",dtype={"particle_id":"uint64"}).set_index("hit_id")
    def score(file,mask,full):
        labels=pd.read_csv(WORK/file).set_index("hit_id")
        if file=="fastrack-barrel.csv":
            mapping=pd.read_csv(WORK/"barrel-id-map.csv").set_index("local_id")
            labels.index=mapping.loc[labels.index,"hit_id"]
        subset=hits.loc[mask,"hit_id"].to_numpy()
        if len(labels.index.unique())!=len(labels) or not np.all(np.isin(subset,labels.index)):
            raise ValueError("missing or duplicate hit assignment")
        tracks=labels.loc[subset,"track_id"].to_numpy()
        tracks=identifiers(tracks,tracks<=0)
        t=truth.loc[subset]
        u=t.particle_id.to_numpy()
        pid=identifiers(u,u==0)
        pop=np.bincount(pid)
        eligible=pop>=(1 if full else 2)
        eligible[0]=False
        scores,_=match(tracks,pid,pop,t.weight.to_numpy(),eligible)
        if full:
            scores["full_detector_score"]=scores.pop("barrel_score")
        return scores
    result={"event":EVENT,"full_detector_input_full_score":score(f"fastrack-{EVENT}.csv",
                 np.ones(len(hits),bool),True),
            "full_detector_input_barrel_projection":score(f"fastrack-{EVENT}.csv",barrel,False)}
    if (WORK/"fastrack-barrel.csv").exists():
        result["barrel_only_input_barrel_score"]=score("fastrack-barrel.csv",barrel,False)
    Path("results/phase6/competitor.json").write_text(
        json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")


if __name__=="__main__":
    main()
