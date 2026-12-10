"""Attribute standalone contextual generation cost on the exposed tuning events."""
from argparse import Namespace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from trackgraph import phase4, phase4_models


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args=Namespace(models=Path("build/phase1/frozen_models.json"),
                   graph_exe=Path("build/phase2-native/Release/trackgraph_phase1.exe"))
    cfg,frozen,_=phase4.settings(args)
    cpu=torch.device("cpu")
    loaded=phase4.checkpoint("M2",194713,cpu)
    orig_features,orig_score=phase4_models.context_features,phase4.score
    rows=[]
    for event in cfg["tuning"]:
        for arm in ("M2","physics"):
            totals={"context_features_ms":0.,"context_model_ms":0.}
            def timed_features(*args):
                start=perf_counter()
                result=orig_features(*args)
                totals["context_features_ms"]+=phase4.phase3.ms(start)
                return result
            def timed_score(*args):
                values,context,prep,wall=orig_score(*args)
                def call(x):
                    start=perf_counter()
                    result=context(x)
                    totals["context_model_ms"]+=phase4.phase3.ms(start)
                    return result
                return values,call,prep,wall
            root=phase4.WORK/"profile"/event/arm
            raw=phase4.graph(event,root,args,cfg,frozen,cfg["tuning"])
            with patch.object(phase4_models,"context_features",timed_features), patch.object(phase4,"score",timed_score):
                *_,timing=phase4.reconstruct(raw,arm,loaded,cpu,3,cfg,0.,root/"tracks.csv")
            rows.append({"event":event,"model":arm,**totals,**timing})
    phase4.table(phase4.OUT/"context_profile.csv",rows)


if __name__=="__main__":
    main()
