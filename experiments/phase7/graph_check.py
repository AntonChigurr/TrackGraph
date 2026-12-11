"""Indexed/brute equality on a seeded observed pixel subgraph."""
from argparse import Namespace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from trackgraph import phase7 as p7


def main():
    event="event000001071"
    detector=pd.read_csv(p7.p4.phase3.GEOMETRY)
    _,lookup,pairs=p7.geometry(detector)
    frame=p7.hit_table(pd.read_csv(f"data/processed/{event}-hits.csv"),lookup)
    frame=frame.groupby("rank",group_keys=False).sample(n=95,random_state=194713).reset_index(drop=True)
    cfg=json.loads(p7.CONFIG.read_text())
    args=Namespace(pixel_exe=Path("build/phase2-tests/Release/trackgraph_pixel.exe"))
    samples={}
    for mode in ("indexed","brute"):
        e,stats=p7.pixel_graph(frame,pairs,args,cfg,p7.WORK/"graph-check",mode)
        samples[mode]=(e[np.lexsort(e.T[::-1])],stats)
    np.testing.assert_array_equal(samples["indexed"][0],samples["brute"][0])
    p7.save_json(p7.OUT/"graph_check.json",{"event":event,"hits":len(frame),
                  "indexed":samples["indexed"][1],"brute":samples["brute"][1],"identical":True})


if __name__=="__main__":
    main()
