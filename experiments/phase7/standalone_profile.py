"""Truth-free warmed-input replay and isolated contextual scoring timing."""
from argparse import Namespace
import json
from pathlib import Path
from time import perf_counter

from trackgraph import phase7 as p7
from trackgraph.data import sha256


def main():
    p7.p4.torch.set_num_threads(1)
    args=Namespace(models=Path("build/phase1/frozen_models.json"),
                   graph_exe=Path("build/phase2-native/Release/trackgraph_phase1.exe"),
                   pixel_exe=Path("build/phase2-tests/Release/trackgraph_pixel.exe"))
    _,_,cfg,det,_,lookup,pairs,hashes=p7.settings(args)
    state=json.loads(p7.STATE.read_text())
    checkpoint=p7.WORK/"pixel-m2.pt"
    if hashes!=state["hashes"] or sha256(checkpoint)!=state["checkpoint"]:
        raise ValueError("model changed")
    expected={(r["event"],r["arm"]):r["sha256"] for r in
              json.loads((p7.OUT/"manifest.json").read_text())["assignments"]}
    rows=[]
    timed=[(cfg["evaluation"][0],state["chosen"],"first"),
           (cfg["evaluation"][0],state["chosen"],"repeat"),
           (cfg["tune"][0],"P3","context_profile")]
    network=p7.model_network(checkpoint)
    for event,arm,run in timed:
        folder=p7.WORK/"timed"/event/arm/run
        inference=[0.]
        def timed_network(x):
            start=perf_counter()
            output=network(x)
            inference[0]+=p7.p4.phase3.ms(start)
            return output
        state["model"]["network"]=timed_network
        _,_,_,work,path=p7.infer(event,cfg["evaluation"]+cfg["tune"],arm,cfg,det,lookup,pairs,args,
                                 folder,state["model"])
        digest=sha256(path)
        if (event,arm) in expected and expected[event,arm]!=digest:
            raise ValueError("standalone assignment changed")
        rows.append({"event":event,"arm":arm,"run":run,"sha256":digest,"neural_ms":inference[0],**work})
    p7.p4.table(p7.OUT/"standalone_profile.csv",rows)


if __name__=="__main__":
    main()
