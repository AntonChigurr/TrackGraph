"""Public Phase 9 aggregate figures from exposed tuning experiments."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import phase9_audit as a
from .data import save_json,sha256

OUT=a.OUT


def main():
    data=json.loads((OUT/"metrics.json").read_text())
    final=json.loads((OUT/"manifest.json").read_text())
    rows=pd.DataFrame(data["rows"])
    overlap=pd.read_csv(OUT/"overlap_metrics.csv")
    first=overlap[(overlap.scope=="inclusive")&(overlap.partition=="tune")]
    tuning=rows[rows.partition=="tune"]
    mean=tuning.groupby("arm").mean(numeric_only=True)
    performance=pd.read_csv(OUT/"benchmark_metrics.csv")
    quality=data["decision"]["chosen"]
    figure=OUT/"figures"
    figure.mkdir(exist_ok=True)
    plt.rcParams.update({"svg.hashsalt":"trackgraph-phase9","axes.spines.top":False,"axes.spines.right":False})

    def save(fig,name):
        fig.tight_layout()
        fig.savefig(figure/f"{name}.png",dpi=145,bbox_inches="tight")
        svg=figure/f"{name}.svg"
        fig.savefig(svg,bbox_inches="tight",metadata={"Date":None})
        svg.write_text("\n".join(x.rstrip() for x in svg.read_text(encoding="utf8").splitlines())+"\n",
                       encoding="utf8",newline="\n")
        plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    sets=("both","fast_only","tg_only","neither")
    axes[0].bar(("Both","FASTRack only","TrackGraph only","Neither"),[first[x].sum() for x in sets])
    axes[0].set(ylabel="Eligible particles",title="Standalone match overlap")
    values=[first[k].sum() for k in ("tg_only","tg_only_free_majority","tg_only_pure_path")]
    axes[1].bar(("TrackGraph only","Free majority","Pure residual path"),values,color="#35836a")
    axes[1].set(ylabel="Particles with opportunity",title="Residual oracle on two exposed events")
    for ax in axes:
        ax.tick_params(axis="x",labelrotation=18)
    save(fig,"overlap_and_residual")

    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    family=[k for k in ("H1","H2-L3","H2-L4","H2-L5","H3-Q0.35","H3-Q0.6","H3-Q0.9","H3-Q1.25","H4") if k in mean.index]
    for name in family:
        item=mean.loc[name]
        axes[0].scatter(item.delta_fake_rate*100,item.delta_pixel_score,label=name)
    axes[0].axvline(1,color=".55",ls="--")
    axes[0].axhline(.005,color=".55",ls="--")
    axes[0].set(xlabel="Increase in fake rate (percentage points)",ylabel="Pixel score gain",title="Exposed tuning points")
    axes[0].legend(ncol=2,fontsize=7)
    x=np.arange(4)
    arms=["H1","H3-Q0.35",quality,"H4"]
    axes[1].bar(x-.18,mean.loc[arms,"additional_matched"],.36,label="New matched particles")
    axes[1].bar(x+.18,mean.loc[arms,"additional_fake"],.36,label="Additional fake tracks")
    axes[1].set(xticks=x,xticklabels=arms,ylabel="Mean per event")
    axes[1].legend(fontsize=8)
    save(fig,"acceptance_tradeoffs")

    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    keys=["barrel_only","endcap_only","crossing","pt_lt_0.5","reference_pt1_eta2.5_hits3"]
    for name in ("H0","H1","H3-Q0.35",quality):
        g=tuning[tuning.arm==name]
        rate=[sum(s[k]["matched"] for s in g.strata)/sum(s[k]["eligible"] for s in g.strata) for k in keys]
        axes[0].plot(range(len(keys)),rate,"o-",label=name)
    axes[0].set(xticks=range(len(keys)),xticklabels=("Barrel","Endcap","Crossing","Low pT","High pT"),ylabel="Pooled efficiency")
    axes[0].tick_params(axis="x",labelrotation=20)
    axes[0].legend(fontsize=8)
    med=performance[performance.run=="repeat"].groupby("arm").wall_ms.median()/1000
    for name in ("H0","H1","H3-Q0.35",quality,"H4"):
        axes[1].scatter(med[name],mean.loc[name,"efficiency"],label=name)
    axes[1].set(xlabel="Repeated end-to-end wall time (s)",ylabel="Macro efficiency",
                title="Same exposed event pair")
    axes[1].legend(fontsize=8)
    save(fig,"physics_and_runtime")

    cfg,_,det,lookup,_,_=a.settings(a.paths_args())
    xyz_by_arm={}
    for event in cfg["tune"]:
        frame,_,_=a.p7.reads(event,cfg["tune"],lookup,False,det)
        truth=a.p7.Truth(frame,event,cfg["tune"])
        files=a.WORK/"tune"/event/"repeat"
        old=a.p7.labels(frame,files/"H0.csv")
        a0=old.max()
        for name in ("H1","H3-Q0.35",quality):
            tags=a.p7.labels(frame,files/f"{name}.csv")
            _,detail,dense=a.matched(truth,tags)
            recover=frame[(tags>a0)&detail["good_tracks"][dense]].copy()
            recover["track"]=tags[(tags>a0)&detail["good_tracks"][dense]]
            for _,g in recover.groupby("track"):
                if len(g)<3:
                    continue
                value=g.sort_values("rank")[["x","y","z"]].to_numpy()
                point=value[np.linspace(0,len(value)-1,3,dtype=int)]
                xyz_by_arm.setdefault(name,[]).append(point)
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for name,stack in xyz_by_arm.items():
        if len(stack)<10:
            continue
        p=np.asarray(stack)
        phi=np.arctan2(p[:,0,1],p[:,0,0])
        x=p[:,:,0]*np.cos(phi[:,None])+p[:,:,1]*np.sin(phi[:,None])
        y=p[:,:,1]*np.cos(phi[:,None])-p[:,:,0]*np.sin(phi[:,None])
        for ax,ab,ordinate in zip(axes,(x,np.abs(p[:,:,2])),(y,np.hypot(p[:,:,0],p[:,:,1])),strict=True):
            low,mid,high=np.quantile(ordinate,[.25,.5,.75],axis=0)
            base=np.median(ab,axis=0)
            ax.plot(base,mid,"o-",label=f"{name} (n={len(p)})")
            ax.fill_between(base,low,high,alpha=.13)
    axes[0].set(xlabel="Aligned median x (mm)",ylabel="Aligned y (mm)")
    axes[1].set(xlabel="Median |z| (mm)",ylabel="r (mm)",title="Aggregate recovered trajectories")
    axes[1].legend(fontsize=7)
    save(fig,"recovered_profiles")

    table={}
    for name,g in tuning.groupby("arm"):
        table[name]={k:float(v) for k,v in mean.loc[name].items() if np.isfinite(v)}
        table[name]["pooled_efficiency"]=float(g.matched_particles.sum()/g.eligible_particles.sum())
    save_json(OUT/"summary.json",{"diagnostic_choice":quality,"gate_passed":data["decision"]["passed"],
        "fresh_events_opened":data["fresh_events_opened"],"tuning":table})
    for file in OUT.glob("*.csv"):
        file.write_text(file.read_text(encoding="utf8"),encoding="utf8",newline="\n")
    final["figures"]={p.name:sha256(p) for p in sorted(figure.iterdir())}
    final["result_files"]={p.name:sha256(p) for p in sorted(OUT.iterdir())
                            if p.is_file() and p.name not in ("manifest.json","run_log.txt")}
    save_json(OUT/"manifest.json",final)


if __name__=="__main__":
    main()
