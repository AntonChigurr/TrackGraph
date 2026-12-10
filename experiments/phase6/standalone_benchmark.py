"""Supplemental truth-free wall replay without diagnostic seed-ranking export."""
from argparse import Namespace
import json
from pathlib import Path
from time import perf_counter

from trackgraph import phase6 as p6
from trackgraph import phase4 as p4
from trackgraph import phase5 as p5
from trackgraph.data import sha256


def main():
    p4.torch.set_num_threads(1)
    p4.torch.use_deterministic_algorithms(True)
    loaded=p4.checkpoint("M2",194713,p4.torch.device("cpu"))
    net,stats=loaded
    def neural(x):
        with p4.torch.inference_mode():
            return net(None,p4.inputs(x,stats["triplet"],"cpu"),None).numpy()
    args=Namespace(models=Path("build/phase1/frozen_models.json"),
                   graph_exe=Path("build/phase2-native/Release/trackgraph_phase1.exe"))
    base,frozen,cfg,hashes=p6.settings(args)
    state=json.loads(p6.STATE.read_text())
    if state["hashes"]!=hashes:
        raise ValueError("frozen run provenance changed")
    manifest=json.loads((p6.OUT/"manifest.json").read_text())
    expected={(r["event"],r["arm"]):r["sha256"] for r in manifest["assignments"]}
    rows=[]
    for i,event in enumerate(cfg["evaluation"]):
        arms=("B1","B2","B3","B3_uncached")
        for arm in arms[i:]+arms[:i]:
            root=p6.WORK/"timed"/event/arm
            path=root/"tracks.csv"
            start=perf_counter()
            raw=p4.graph(event,root,args,base,frozen,cfg["evaluation"])
            if arm=="B1":
                quota=p6.replay_quota(raw,base)
                p5.reconstruct(raw,"seed_lookahead",{},base,quota,None,neural,path)
            else:
                p6.inference(raw,base,cfg,arm,neural,state["models"],loaded,path,state["threshold"])
            wall=p4.phase3.ms(start)
            digest=sha256(path)
            if digest!=expected[event,arm]:
                raise ValueError(f"standalone assignments differ: {event}, {arm}")
            rows.append({"event":event,"arm":arm,"raw_to_assignment_ms":wall,"assignment_sha256":digest})
    p4.table(p6.OUT/"standalone_benchmark.csv",rows)


if __name__=="__main__":
    main()
