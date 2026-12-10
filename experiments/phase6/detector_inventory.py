"""Observable pixel topology and exposed-event missing-layer diagnostics."""
from pathlib import Path
import json

import pandas as pd

root=Path("data/processed")
geometry=pd.read_csv(root/"detectors.csv")
hits=pd.read_csv(root/"event000001071-hits.csv")
label=pd.read_csv(root/"event000001071-truth.csv",dtype={"particle_id":"uint64"})
modules=geometry.groupby(["volume_id","layer_id"]).size()
multiplicity=hits.groupby(["volume_id","layer_id"]).size()
rows=[]
for (v,l),count in modules.items():
    group=geometry[(geometry.volume_id==v)&(geometry.layer_id==l)]
    rows.append({"volume":int(v),"layer":int(l),"modules":int(count),
                 "hits":int(multiplicity.get((v,l),0)),
                 "r_median_mm":float((group.cx**2+group.cy**2).pow(.5).median()),
                 "z_median_mm":float(group.cz.median())})
pixels=hits[hits.volume_id.isin((7,8,9))]
def pairs(volumes):
    count=0
    for volume in volumes:
        layer=multiplicity.loc[volume].sort_index().to_numpy()
        count+=int((layer[:-1]*layer[1:]).sum())
    return count
bursts=hits[hits.volume_id==8].merge(label[["hit_id","particle_id"]],on="hit_id")
by=bursts[bursts.particle_id!=0].groupby("particle_id").layer_id.agg(lambda a:sorted(set(a)))
with_gap=int(sum(any(y-x>2 for x,y in zip(l,l[1:])) for l in by))
stats={"event":"event000001071","total_hits":len(hits),"pixel_hits":len(pixels),
       "volume8_hits":int((hits.volume_id==8).sum()),"pixel_volume_pairs_cartesian":pairs((7,8,9)),
       "volume8_pairs_cartesian":pairs((8,)),"barrel_particles_with_observed_internal_layer_gap":with_gap,
       "barrel_particles":len(by),"layers":rows}
Path("results/phase6/detector_inventory.json").write_text(
    json.dumps(stats,indent=2)+"\n",encoding="utf-8",newline="\n")
