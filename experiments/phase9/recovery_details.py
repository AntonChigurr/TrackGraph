"""Independent overlap accounting for measured hybrid recovered particles."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from trackgraph import phase9_audit as a


def main():
    cfg,_,det,lookup,_,_=a.settings(a.paths_args())
    rows=[]
    for event in cfg["tune"]:
        f,_,_=a.p7.reads(event,cfg["tune"],lookup,False,det)
        t=a.p7.Truth(f,event,cfg["tune"])
        folder=a.WORK/"tune"/event/"repeat"
        p2=a.p7.labels(f,a.WORK/"audit"/event/"replay"/"tracks.csv")
        _,tg,_=a.matched(t,p2)
        _,fast,_=a.matched(t,a.p7.labels(f,folder/"H0.csv"))
        eligible=(t.pt>=1)&(t.eta<2.5)&(t.count>=3)
        for file in sorted(folder.glob("H*.csv")):
            tags=a.p7.labels(f,file)
            _,result,_=a.matched(t,tags)
            recovered=result["matched"]&~fast["matched"]
            rows.append({"event":event,"arm":file.stem,"from_tg_only":int((recovered&tg["matched"]).sum()),
                "from_neither":int((recovered&~tg["matched"]).sum()),"recovered_high_pt":int((recovered&eligible).sum())})
    a.save_json(a.OUT/"recovery_details.json",rows)


if __name__=="__main__":
    main()
