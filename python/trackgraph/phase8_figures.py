"""Phase 8 public aggregate comparisons and paired summary."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import save_json,sha256
from .phase7_core import geometry

OUT=Path("results/phase8")
WORK=Path("build/phase8")


def main():
    metrics=json.loads((OUT/"metrics.json").read_text())
    competitor=json.loads((OUT/"competitor.json").read_text())
    manifest=json.loads((OUT/"manifest.json").read_text())
    out=OUT/"figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"svg.hashsalt":"trackgraph-phase8","axes.spines.top":False,"axes.spines.right":False})
    rows=pd.DataFrame(metrics["rows"]+[{**r,"arm":"FASTRack","pixel_score":r["barrel_score"]}
                                        for r in competitor["rows"] if r["region"]=="pixel"])
    fast=pd.read_csv(OUT/"competitor_benchmark.csv")
    timing=pd.read_csv(OUT/"benchmark_metrics.csv")
    groups=rows.groupby("arm")
    means=groups.mean(numeric_only=True)
    names=[x for x in ("P0","P1","P2","beam3","P3","completion","P4","FASTRack") if x in means.index]
    selected=metrics["chosen"]
    colors=dict(zip(names,plt.colormaps["tab10"].colors,strict=False))

    def save(fig,name):
        fig.tight_layout()
        fig.savefig(out/f"{name}.png",dpi=145,bbox_inches="tight")
        svg=out/f"{name}.svg"
        fig.savefig(svg,bbox_inches="tight",metadata={"Date":None})
        svg.write_text("\n".join(s.rstrip() for s in svg.read_text(encoding="utf8").splitlines())+"\n",
                       encoding="utf8",newline="\n")
        plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    for ax,key,label in zip(axes,("pixel_score","efficiency","fragmentation_rate"),
                           ("Pixel score","Macro efficiency","Fragmentation rate"),strict=True):
        ax.bar(names,means.loc[names,key],color=[colors[n] for n in names])
        ax.set_ylabel(label)
        ax.tick_params(axis="x",labelrotation=45,labelsize=8)
    save(fig,"score_efficiency_fragmentation")

    fig,axes=plt.subplots(1,2,figsize=(10,3.7))
    for arm in names:
        g=rows[rows.arm==arm]
        axes[0].scatter(g.efficiency,g.fake_rate,label=arm,color=colors[arm],s=23)
        keys=("barrel_only","endcap_only","crossing","pt_lt_0.5","displaced","reference_pt1_eta2.5_hits3")
        pooled=[sum(row[k]["matched"] for row in g.strata)/sum(row[k]["eligible"] for row in g.strata) for k in keys]
        if arm in ("P0","P2",selected,"FASTRack","P4"):
            axes[1].plot(range(6),pooled,"o-",label=arm,color=colors[arm])
    axes[0].set(xlabel="Efficiency",ylabel="Fake rate")
    axes[0].legend(ncol=2,fontsize=7)
    axes[1].set(xticks=range(6),xticklabels=("Barrel","Endcap","Crossing","Low pT","Displaced","High pT"),
                ylabel="Pooled truth-stratum efficiency")
    axes[1].tick_params(axis="x",labelrotation=30)
    axes[1].legend(fontsize=7)
    save(fig,"tradeoffs_and_strata")

    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for arm,g in timing.groupby("arm"):
        axes[0].scatter(g.wall_ms/1000,g.python_peak_bytes/2**30,label=arm,color=colors[arm])
    warmed=fast[(fast.region=="pixel")&(fast.run=="repeat")]
    axes[0].scatter(warmed.wall_ms/1000,warmed.peak_bytes/2**30,label="FASTRack WSL",color=colors["FASTRack"])
    axes[0].set(xlabel="Process wall time (s)",ylabel="Process peak memory (GiB)")
    axes[0].legend(ncol=2,fontsize=7)
    d=pd.DataFrame(json.loads((OUT/"failure_diagnostics.json").read_text()))
    labels=["Graph","Shortlist","Sufficient pool","Positive utility","Selected pure"]
    cols=["graph_recoverable","shortlist_recoverable","pure_pool_particles","positive_pure_particles","selected_sufficient_pure_particles"]
    axes[1].bar(labels,d[cols].mean())
    axes[1].set(ylabel="Distinct particles per exposed event")
    axes[1].tick_params(axis="x",labelrotation=28)
    save(fig,"runtime_and_failure_stages")

    event=manifest["events"][0]
    hits=pd.read_csv(WORK/"data"/f"{event}-hits.csv")
    _,rank,_=geometry(pd.read_csv("data/processed/detectors.csv"))
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for arm in dict.fromkeys(("P0",selected,"P3","P4")):
        source=WORK/"evaluation"/event/arm/"tracks.csv"
        table=pd.read_csv(source).merge(hits,on="hit_id")
        table["rank"]=[rank[v,l] for v,l in zip(table.volume_id,table.layer_id,strict=True)]
        tracks=[]
        for _,g in table.groupby("track_id"):
            if len(g)<4 or g.volume_id.nunique()!=1 or g.volume_id.iloc[0]==8:
                continue
            tracks.append(g.sort_values("rank")[["x","y","z"]].to_numpy()[:4])
        if len(tracks)<10:
            continue
        xyz=np.asarray(tracks)
        delta=np.linalg.norm(np.diff(xyz[:,:,:2],axis=1),axis=2)
        s=np.column_stack((np.zeros(len(delta)),np.cumsum(delta,axis=1)))
        zz=np.abs(xyz[:,:,2])
        ds=s[:,:3]-s[:,:3].mean(1)[:,None]
        slope=np.sum(ds*zz[:,:3],axis=1)/np.maximum(np.sum(ds*ds,axis=1),1e-8)
        predicted=zz[:,:3].mean(1)+slope*(s[:,3]-s[:,:3].mean(1))
        error=zz[:,3]-predicted
        radius=np.hypot(xyz[:,:,0],xyz[:,:,1])
        mid=np.median(radius,axis=0)
        axes[0].plot(np.median(zz,axis=0),mid,"o-",label=arm,color=colors[arm])
        axes[1].hist(error,bins=np.linspace(-30,30,61),density=True,histtype="step",label=arm,color=colors[arm])
    axes[0].set(xlabel="Median |z| (mm)",ylabel="Median r (mm)",title="Reconstructed endcap track profiles")
    axes[1].set(xlabel="Observed minus predicted fourth-hit |z| (mm)",ylabel="Density",title="Chord-based diagnostic")
    for ax in axes:
        ax.legend(fontsize=7)
    save(fig,"endcap_profiles_and_residuals")

    pairs=rows.pivot(index="event",columns="arm",values="pixel_score")
    summary={}
    for name,g in groups:
        item={k:float(value) for k,value in means.loc[name].items() if np.isfinite(value)}
        item.update(events=len(g),pooled_efficiency=float(g.matched_particles.sum()/g.eligible_particles.sum()))
        item["strata"]={k:{v:sum(x[k][v] for x in g.strata) for v in ("eligible","matched")} for k in g.strata.iloc[0]}
        item["delta_vs_P0"]=(pairs[name]-pairs["P0"]).dropna().to_dict()
        item["gap_to_FASTrack"]=(pairs["FASTRack"]-pairs[name]).dropna().to_dict()
        item["median_wall_ms"]=float(warmed.wall_ms.median() if name=="FASTRack" else timing[timing.arm==name].wall_ms.median())
        summary[name]=item
    save_json(OUT/"summary.json",{"chosen":selected,"arms":summary})
    for file in OUT.glob("*.csv"):
        file.write_text(file.read_text(encoding="utf8"),encoding="utf8",newline="\n")
    manifest["figures"]={f.name:sha256(f) for f in sorted(out.iterdir())}
    manifest["result_files"]={p.name:sha256(p) for p in sorted(OUT.iterdir())
                              if p.is_file() and p.name not in ("manifest.json","run_log.txt")}
    save_json(OUT/"manifest.json",manifest)


if __name__=="__main__":
    main()
