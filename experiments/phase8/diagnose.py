"""Exploratory failure decomposition and identical native selector timing."""
from argparse import Namespace
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np

from trackgraph import phase8 as p8
from trackgraph.phase7_core import shortlist,triplets,context_geometry,picks


def main():
    root=Path("build/phase2-tests/Release")
    args=Namespace(models=Path("build/phase1/frozen_models.json"),
                   graph_exe=Path("build/phase2-native/Release/trackgraph_phase1.exe"),
                   pixel_exe=root/"trackgraph_pixel.exe",selector=root/"trackgraph_pixel_select.exe")
    p8.p4.torch.set_num_threads(1)
    _,cfg,det,lookup,pairs,model,hashes,_=p8.configure(args)
    if hashes!=json.loads(p8.STATE.read_text())["hashes"]:
        raise ValueError("frozen Phase 8 inputs changed")
    base=json.loads(p8.p7.CONFIG.read_text())
    history=json.loads(Path("results/phase7/competitor.json").read_text())
    rows=[]
    for event in cfg["replay"]+cfg["exploratory"]:
        name=Path("build/phase7/fastrack")/event/"pixel"
        mirror=p8.WORK/"competitor-replay"/event
        mirror.mkdir(parents=True,exist_ok=True)
        def wsl(path):
            path=path.resolve()
            return f"/mnt/{path.drive[0].lower()}/"+path.as_posix()[3:]
        command=["wsl","--cd",wsl(mirror),"--","env","OMP_NUM_THREADS=1","timeout","150","python3",
                 wsl(Path("experiments/phase6/fastrack_smoke.py")),wsl(Path("build/external/fastrack/submission")),
                 wsl(name/"input"),"tracks.csv"]
        child=subprocess.run(command,check=True,text=True,capture_output=True,timeout=160)
        actual=p8.sha256(mirror/"tracks.csv")
        expected=next(z["sha256"] for z in history["benchmarks"] if z["event"]==event and z["region"]=="pixel" and z["run"]=="repeat")
        if actual!=expected:
            raise ValueError("exposed FASTrack replay changed")
        work=p8.WORK/"diagnose"/event
        start=perf_counter()
        f,_,_=p8.p7.reads(event,cfg["replay"]+cfg["exploratory"],lookup,False,det)
        e,graph=p8.p7.pixel_graph(f,pairs[pairs[:,3]==0],args,base,work)
        n=p8.p7.coordinates(f)
        ns=p8.p7.scores(n,e,None,model["geometry"])
        table=shortlist(e,ns,len(n),base["continuation_shortlist"])
        pool,u,_=p8.p7.construct(n,e,ns,base)
        common=p8.p4.phase3.ms(start)
        start=perf_counter()
        selected,_=p8.p7.greedy(pool,u,len(n))
        py=p8.p4.phase3.ms(start)
        fast,native=p8.native_select(pool,u,len(n),args,work)
        np.testing.assert_array_equal(fast,selected)
        start=perf_counter()
        p8.p7.serialize(f,pool,fast,work/"native.csv")
        serialize=p8.p4.phase3.ms(start)
        truth=p8.p7.Truth(f,event,cfg["replay"]+cfg["exploratory"])
        truncated=e[table[table>=0]]
        graph_stage=truth.oracle(e,pairs[pairs[:,3]==0],pool)
        shortlist_stage=truth.oracle(truncated,pairs[pairs[:,3]==0],pool)
        starts=pool[(pool>=0).sum(1)==2,:2]
        pure_start=truth.labels(starts)
        w=(e[:,0].astype(np.int64)*len(n)+e[:,1])
        order=np.argsort(w)
        ip=order[np.searchsorted(w[order],starts[pure_start,0].astype(np.int64)*len(n)+starts[pure_start,1])]
        group,right,hit,x=triplets(n,e,ns,ip,table)
        lab=truth.uid[hit[:,1]]==truth.uid[hit[:,2]]
        priority=ns[right]+.38*context_geometry(x)
        winner=picks(group,right,priority,e,1)
        any_true=np.unique(group[lab])
        recovered=np.unique(group[winner][lab[winner]])
        lengths=(pool>=0).sum(1)
        ids=truth.uid[pool[:,0]]
        pure=(ids>0)&np.all((pool<0)|(truth.uid[np.maximum(pool,0)]==ids[:,None]),axis=1)
        sufficient=pure&(lengths>=np.maximum(2,truth.count[ids]//2+1))
        chosen=np.unique(ids[selected&sufficient])
        native_stats=json.loads(next(x for x in reversed(child.stdout.splitlines()) if x.startswith("{")))
        rows.append({"event":event,"FASTRack_sha256":actual,"native_selector_ms":native,"python_selector_ms":py,
             "common_pipeline_ms":common,"serialize_ms":serialize,
             "python_wall_component_sum_ms":common+py+serialize,
             "native_wall_component_sum_ms":common+native+serialize,
             "graph_recoverable":graph_stage["graph_recoverable"],"shortlist_recoverable":shortlist_stage["graph_recoverable"],
             "pure_seed_particles":len(np.unique(truth.uid[starts[pure_start,0]])),
             "seed_groups_with_true_next":len(any_true),"greedy_seed_groups_with_true_next":len(recovered),
             "pure_pool_particles":len(np.unique(ids[sufficient])),
             "positive_pure_particles":len(np.unique(ids[sufficient&(u>0)])),
             "selected_sufficient_pure_particles":len(chosen),
             "short_selected_tracks":int((selected&(lengths==2)).sum()),"FASTRack_native_s":native_stats["inference_s"]})
    p8.save_json(p8.OUT/"failure_diagnostics.json",rows)


if __name__=="__main__":
    main()
