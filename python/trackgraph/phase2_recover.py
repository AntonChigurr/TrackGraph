"""Rebuild the three numerical Phase 1 models without changing prior artifacts."""
import argparse
import json
import tempfile
from pathlib import Path

from .phase2 import COEFFICIENTS_SHA256, GEOMETRY, WORK, coefficient_hash, invoke
import numpy as np

from .data import save_json
from .phase1_data import INPUT, Truth, edge_labels, protocol, read_graph, stage
from .phase1_model import ObservableGraph, feature_rows, features_for, fit_model


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--graph-exe",required=True,type=Path)
    parser.add_argument("--output",type=Path,default=WORK/"recovered_models.json")
    args=parser.parse_args()
    config=protocol()
    cut=json.loads(Path("results/phase1/metrics.json").read_text())["selected"]
    stage(config["fit"])
    WORK.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(config["seed"])
    matrices,labels,weights=[],[],[]
    for event in config["fit"]:
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            path=Path(tmp)/"graph"
            command=[args.graph_exe,INPUT/f"{event}-hits.csv",GEOMETRY,path,"indexed",2,config["max_edges"],0,
                     config["triplet_neighbors"]]
            command += [x for pair in zip(cut["slope"],cut["z0"],strict=True) for x in pair]
            invoke(command,config["timeout_seconds"])
            nodes,edges=read_graph(path)
            truth=Truth(event,nodes)
            y=edge_labels(edges,truth.particle)
            observable=ObservableGraph(path,nodes,edges,topology=False)
            for cls in (False,True):
                members=np.flatnonzero(y==cls)
                size=min(len(members),config["sample_per_class"])
                selected=np.sort(rng.choice(members,size=size,replace=False))
                matrices.append(feature_rows(observable,nodes,edges,selected))
                labels.append(y[selected])
                weights.append(np.full(size,1/size))
            del observable
    x,y,w=map(np.concatenate,(matrices,labels,weights))
    checkpoint={"selected":cut,"models":{name:fit_model(features_for(name,x),y,w,config["l2"])
                                          for name in ("A","B","C_plus")}}
    if coefficient_hash(checkpoint)!=COEFFICIENTS_SHA256:
        raise ValueError("Recovered coefficients differ from the recorded numerical fingerprint")
    save_json(args.output,checkpoint)
    print("Recovered all three numerical models with exact coefficient fingerprint.")


if __name__=="__main__":
    main()
