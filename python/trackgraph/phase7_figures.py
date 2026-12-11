"""Public aggregate detector and reconstruction figures."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import save_json,sha256

OUT=Path("results/phase7")
WORK=Path("build/phase7")


def name_regional_scores(rows):
    for row in rows:
        name="pixel_score" if row["region"]=="pixel" else "barrel_score"
        if "region_score" not in row:
            row["region_score"]=row.pop("barrel_score")
        row[name]=row["region_score"]


def export_rows(path,rows):
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()}
                         for row in rows)


def main():
    data=json.loads((OUT/"metrics.json").read_text())
    old=json.loads((OUT/"manifest.json").read_text())
    extra=json.loads((OUT/"competitor.json").read_text())
    for records in (data["rows"],extra["rows"]):
        name_regional_scores(records)
    save_json(OUT/"metrics.json",data)
    save_json(OUT/"competitor.json",extra)
    export_rows(OUT/"event_metrics.csv",data["rows"])
    export_rows(OUT/"competitor_metrics.csv",extra["rows"])
    rows=pd.DataFrame(data["rows"]+extra["rows"])
    time=pd.read_csv(OUT/"benchmark_metrics.csv")
    fast=pd.read_csv(OUT/"competitor_benchmark.csv")
    folder=OUT/"figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"svg.hashsalt":"trackgraph-phase7","axes.spines.top":False,"axes.spines.right":False})
    group=rows.groupby(["arm","region"])
    mean=group.mean(numeric_only=True)
    selected=data["chosen"]

    def save(fig,name):
        fig.tight_layout()
        fig.savefig(folder/f"{name}.png",dpi=145,bbox_inches="tight")
        vector=folder/f"{name}.svg"
        fig.savefig(vector,bbox_inches="tight",metadata={"Date":None})
        vector.write_text("\n".join(s.rstrip() for s in vector.read_text(encoding="utf-8").splitlines())+"\n",
                          encoding="utf-8",newline="\n")
        plt.close(fig)

    det=pd.read_csv("data/processed/detectors.csv")
    det=det[det.volume_id.isin((7,8,9))].copy()
    det["r"]=np.hypot(det.cx,det.cy)
    surfaces=det.groupby(["volume_id","layer_id"])[["cz","r"]].quantile([.05,.5,.95])
    fig,ax=plt.subplots(figsize=(9,3.6))
    for (vol,layer),profile in surfaces.groupby(level=[0,1]):
        r=profile.r.to_numpy()
        z=profile.cz.to_numpy()
        color={7:"#26608d",8:"#d97b28",9:"#2e8a68"}[vol]
        ax.plot(z,r,color=color,lw=2)
        ax.plot(z[1],r[1],"o",color=color,ms=3)
    ax.set(xlabel="z (mm)",ylabel="r (mm)",title="Pixel module-centre envelopes, volumes 7–9")
    save(fig,"pixel_geometry")

    pix=mean.xs("pixel",level="region")
    arm=[a for a in ("P0","P1","P2","P3","FASTRack") if a in pix.index]
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    axes[0].bar(arm,pix.loc[arm,"region_score"],label="Pixel")
    for i,label in enumerate(("B2","FASTRack")):
        if (label,"barrel") in mean.index:
            axes[0].scatter(len(arm)+i,mean.loc[(label,"barrel"),"region_score"],marker="D",label=label+" barrel")
    axes[0].set(xlabel="Configuration",ylabel="Region-restricted score")
    axes[0].legend(fontsize=8)
    x=np.arange(4)
    for key,label in (("graph_recoverable","Graph oracle"),("pure_pool_particles","Pure candidate pool")):
        axes[1].plot(x,pix.loc[["P0","P1","P2","P3"],key],marker="o",label=label)
    axes[1].set(xticks=x,xticklabels=("P0","P1","P2","P3"),ylabel="Mean particles per event")
    axes[1].legend()
    save(fig,"benchmark_and_coverage")

    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    for name in ("P0","P1","P2","P3","FASTRack"):
        g=rows[(rows.arm==name)&(rows.region=="pixel")]
        if g.empty:
            continue
        for ax,keys,labels in zip(axes,(("pt_lt_0.5","pt_0.5_to_1","pt_ge_1"),("eta_lt_1","eta_1_to_2","eta_ge_2")),
                    (("<0.5","0.5–1","≥1"),("<1","1–2","≥2")),strict=True):
            rates=[sum(row[k]["matched"] for row in g.strata)/sum(row[k]["eligible"] for row in g.strata) for k in keys]
            ax.plot(labels,rates,"o-",label=name)
    axes[0].set(xlabel="Truth pT (GeV)",ylabel="Pooled efficiency")
    axes[1].set(xlabel="Truth |pseudorapidity|",ylabel="Pooled efficiency")
    axes[1].legend(ncol=2,fontsize=8)
    save(fig,"physics_strata")

    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    loc=rows[rows.region=="pixel"].groupby("arm")[["efficiency","fake_rate"]].mean()
    for arm,row in loc.iterrows():
        axes[0].scatter(row.efficiency,row.fake_rate,label=arm)
    axes[0].set(xlabel="Macro efficiency",ylabel="Macro fake rate")
    axes[0].legend(fontsize=8)
    for name,g in time[time.arm!="B2"].groupby("arm"):
        axes[1].scatter(g.wall_ms/1000,g.python_peak_bytes/2**30,label=name)
    warm=fast[(fast.region=="pixel")&(fast.run=="repeat")]
    axes[1].scatter(warm.wall_ms/1000,warm.peak_bytes/2**30,label="FASTRack WSL")
    axes[1].set(xlabel="Process wall time (s)",ylabel="Peak process working set (GiB)")
    axes[1].legend(fontsize=7)
    save(fig,"resources_and_quality")

    event=old["events"][0]
    hits=pd.read_csv(WORK/"data"/f"{event}-hits.csv")
    tracks=pd.read_csv(WORK/"evaluation"/event/selected/"tracks.csv").merge(hits,on="hit_id")
    truth=pd.read_csv(WORK/"data"/f"{event}-truth.csv",dtype={"particle_id":"uint64"}).merge(hits,on="hit_id")
    truth=truth[(truth.particle_id!=0)&truth.volume_id.isin((7,8,9))]
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for name,table,key in (("Reconstructed",tracks,"track_id"),("Truth grouping",truth,"particle_id")):
        profile=[]
        for _,g in table.groupby(key,sort=False):
            if 8 not in g.volume_id.to_numpy() or g.volume_id.nunique()<2 or len(g)<4:
                continue
            a=g[["x","y","z"]].to_numpy()
            a=a[np.argsort(np.linalg.norm(a,axis=1))]
            taken=a[np.linspace(0,len(a)-1,4,dtype=int)]
            profile.append(taken)
        if len(profile)<10:
            continue
        p=np.asarray(profile)
        angle=np.arctan2(p[:,0,1],p[:,0,0])
        x=p[:,:,0]*np.cos(angle[:,None])+p[:,:,1]*np.sin(angle[:,None])
        y=p[:,:,1]*np.cos(angle[:,None])-p[:,:,0]*np.sin(angle[:,None])
        for ax,ab,ord in zip(axes,(x,np.abs(p[:,:,2])),(y,np.hypot(p[:,:,0],p[:,:,1])),strict=True):
            lo,mid,hi=np.quantile(ord,[.25,.5,.75],axis=0)
            u=np.median(ab,axis=0)
            ax.plot(u,mid,"o-",label=f"{name} (n={len(p)})")
            ax.fill_between(u,lo,hi,alpha=.15)
    axes[0].set(xlabel="Aligned x (mm)",ylabel="Aligned y (mm)")
    axes[1].set(xlabel="|z| (mm)",ylabel="r (mm)",title="Barrel/endcap track profiles")
    axes[1].legend(fontsize=8)
    save(fig,"crossing_trajectories")

    t=pd.DataFrame(json.loads((OUT/"tuning.json").read_text())["rows"])
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    axes[0].bar(("P0","P1","P2","P3"),t.groupby("arm").barrel_score.mean())
    axes[0].set(ylabel="Tuning pixel score")
    labels=["P0","P1","P2","P3"]
    axes[1].bar(labels,[pix.loc[x,"edge_recall"] for x in labels])
    axes[1].set(ylabel="Recall against each arm's topology",title="Missing-layer and cell/model ablations")
    save(fig,"ablation")

    summary={}
    for (arm,region),table in group:
        row=mean.loc[(arm,region)]
        summary[f"{arm}/{region}"]={**{k:float(v) for k,v in row.items() if np.isfinite(v)},
          "events":len(table),"pooled_efficiency":float(table.matched_particles.sum()/table.eligible_particles.sum()),
          "strata":{k:{x:sum(j[k][x] for j in table.strata) for x in ("eligible","matched")}
                    for k in table.strata.iloc[0]}}
    pair=rows.pivot(index="event",columns=["arm","region"],values="region_score")
    differences={}
    rng=np.random.default_rng(194713)
    for name,left,right in (("pixel_gap",("FASTRack","pixel"),(selected,"pixel")),
                            ("barrel_gap",("FASTRack","barrel"),("B2","barrel")),
                            ("skip_minus_adjacent",("P1","pixel"),("P0","pixel")),
                            ("cells_minus_geometry",("P2","pixel"),("P1","pixel")),
                            ("M2_minus_cells",("P3","pixel"),("P2","pixel"))):
        if left not in pair or right not in pair:
            continue
        d=(pair[left]-pair[right]).dropna()
        boot=rng.choice(d.to_numpy(),size=(10000,len(d)),replace=True).mean(axis=1)
        differences[name]={"mean":float(d.mean()),"interval":np.quantile(boot,[.025,.975]).tolist(),
                           "positive_pairs":int((d>0).sum()),"events":d.to_dict()}
    save_json(OUT/"summary.json",{"selected":selected,"arms":summary,"paired":differences})
    for f in OUT.glob("*.csv"):
        f.write_text(f.read_text(encoding="utf8"),encoding="utf8",newline="\n")
    old["figures"]={f.name:sha256(f) for f in sorted(folder.iterdir())}
    old["result_files"]={f.name:sha256(f) for f in sorted(OUT.iterdir())
                         if f.is_file() and f.name not in ("manifest.json","run_log.txt")}
    save_json(OUT/"manifest.json",old)


if __name__=="__main__":
    main()
