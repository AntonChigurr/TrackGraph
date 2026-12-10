"""Aggregate Phase 6 figures and event-paired summary."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import save_json,sha256

OUT=Path("results/phase6")
WORK=Path("build/phase6")


def main():
    metrics=json.loads((OUT/"metrics.json").read_text())
    manifest=json.loads((OUT/"manifest.json").read_text())
    events=pd.DataFrame(metrics["rows"])
    timing=pd.read_csv(OUT/"benchmark_metrics.csv")
    ranks=pd.read_csv(OUT/"seed_ranks.csv")
    frame=events.merge(timing,on=["event","arm"],validate="one_to_one")
    mean=frame.groupby("arm").mean(numeric_only=True)
    median=frame.groupby("arm").wall_ms.median()
    figure=OUT/"figures"
    figure.mkdir(exist_ok=True)
    plt.rcParams.update({"svg.hashsalt":"trackgraph-phase6","axes.spines.top":False,"axes.spines.right":False})
    arms=["B0","B1","B2","B3","B4","B4R","B5","learned","geometry_short"]
    colors=dict(zip(arms,plt.colormaps["tab10"].colors,strict=False))

    def save(fig,name):
        fig.tight_layout()
        fig.savefig(figure/f"{name}.png",dpi=145,bbox_inches="tight")
        image=figure/f"{name}.svg"
        fig.savefig(image,bbox_inches="tight",metadata={"Date":None})
        image.write_text("\n".join(s.rstrip() for s in image.read_text(encoding="utf-8").splitlines())+"\n",
                         encoding="utf-8",newline="\n")
        plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(12,3.4))
    for axis,column,label in zip(axes,("initial_segment_recall","pool_particles","selected_pure_particles"),
          ("Initial true-edge recall","Sufficient pure-pool particles","Selected sufficient pure particles"),strict=True):
        axis.bar(arms,mean.loc[arms,column],color=[colors[k] for k in arms])
        axis.set_ylabel(label)
        axis.tick_params(axis="x",labelrotation=45,labelsize=8)
    save(fig,"seed_and_path_recovery")

    fig,ax=plt.subplots(figsize=(7,3.8))
    for name in ("B0","B1","B2","B3","learned","geometry_short"):
        rows=ranks[(ranks.arm==name)&(ranks.stratum=="all")]
        hist=np.asarray([json.loads(s) for s in rows.rank_histogram]).sum(0)
        ax.plot(np.arange(1,len(hist)+1),hist/hist.sum(),label=name,color=colors[name])
    ax.set(xlabel="Best true seed rank (last bin includes the tail)",ylabel="Fraction of groups",yscale="log")
    ax.legend(ncol=2)
    save(fig,"seed_ranks")

    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    names=["B0","B1","B2","B3","B3_uncached","B4","B4R","B5"]
    s=mean.loc[names]
    axes[0].bar(names,s.context_executed/1000,label="Executed")
    axes[0].bar(names,s.cache_hits/1000,bottom=s.context_executed/1000,label="Cache hits")
    axes[0].set_ylabel("Context requests (thousands)")
    axes[0].legend()
    bottom=np.zeros(len(names))
    for col,label in (("base_ms","Input and graph"),("candidate_ms","Seed, context and generation"),
                      ("track_scoring_ms","Physical scoring"),("selection_ms","Selection"),("serialize_ms","Serialization")):
        step=s[col].to_numpy()/1000
        axes[1].bar(names,step,bottom=bottom,label=label)
        bottom+=step
    axes[1].set_ylabel("Mean CPU seconds per event")
    axes[1].legend(fontsize=7)
    for axis in axes:
        axis.tick_params(axis="x",labelrotation=45,labelsize=8)
    save(fig,"cache_and_runtime")

    fig,axes=plt.subplots(1,2,figsize=(10,3.7))
    for name in arms:
        axes[0].scatter(median[name]/1000,mean.loc[name,"barrel_score"],color=colors[name],label=name)
        axes[1].scatter(mean.loc[name,"efficiency"],mean.loc[name,"fake_rate"],color=colors[name],label=name)
    axes[0].set(xlabel="Median standalone CPU time (s)",ylabel="Barrel score")
    axes[1].set(xlabel="Macro efficiency",ylabel="Macro fake rate")
    axes[1].legend(ncol=2,fontsize=7)
    save(fig,"quality_and_cost")

    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    subsets=["pt_lt_0.5","pt_0.5_to_2","pt_ge_2"]
    for name in ("B0","B1","B3","B4","B4R","B5"):
        subset=events[events.arm==name]
        efficiency=[sum(row[k]["matched"] for row in subset.strata)/sum(row[k]["eligible"] for row in subset.strata)
                    for k in subsets]
        axes[0].plot(["<0.5","0.5–2","≥2"],efficiency,"o-",label=name,color=colors[name])
    axes[0].set(xlabel="Truth pT (GeV)",ylabel="Pooled efficiency")
    axes[0].legend(ncol=2,fontsize=7)
    sweep=pd.DataFrame(json.loads((OUT/"tuning.json").read_text())).groupby("threshold")[["efficiency","fake_rate"]].mean()
    axes[1].plot(sweep.efficiency,sweep.fake_rate,"o-")
    for threshold,row in sweep.iterrows():
        axes[1].annotate(f"{threshold:g}",(row.efficiency,row.fake_rate))
    axes[1].set(xlabel="Macro efficiency",ylabel="Macro fake rate",title="Exposed tuning acceptance sweep")
    save(fig,"physics_and_acceptance")

    event=manifest["events"][0]
    hits=pd.read_csv(WORK/"data"/f"{event}-hits.csv")
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for name in ("B0","B1","B3","B5"):
        table=pd.read_csv(WORK/"evaluation"/event/name/"tracks.csv")
        table=table[table.track_hits==4].merge(hits,on="hit_id").sort_values(["track_id","position"])
        xyz=table[["x","y","z"]].to_numpy().reshape(-1,4,3)
        phi=np.arctan2(xyz[:,0,1],xyz[:,0,0])
        x=xyz[:,:,0]*np.cos(phi[:,None])+xyz[:,:,1]*np.sin(phi[:,None])
        y=xyz[:,:,1]*np.cos(phi[:,None])-xyz[:,:,0]*np.sin(phi[:,None])
        r=np.hypot(xyz[:,:,0],xyz[:,:,1])
        z=np.abs(xyz[:,:,2]-xyz[:,:1,2])
        for ax,abscissa,ordinate in zip(axes,(x,r),(y,z),strict=True):
            low,mid,high=np.quantile(ordinate,[.25,.5,.75],axis=0)
            ab=np.median(abscissa,axis=0)
            ax.plot(ab,mid,"o-",label=name,color=colors[name])
            ax.fill_between(ab,low,high,color=colors[name],alpha=.1)
    axes[0].set(xlabel="Median aligned XY distance (mm)",ylabel="Transverse displacement (mm)")
    axes[1].set(xlabel="Median radius (mm)",ylabel="Absolute change in z (mm)")
    axes[1].legend()
    save(fig,"reconstructed_profiles")

    wide=frame.pivot(index="event",columns="arm",values="barrel_score")
    summary={}
    rng=np.random.default_rng(194713)
    for name,g in frame.groupby("arm"):
        expected=g.eligible_particles.sum()
        result={"events":len(g),"pooled_efficiency":float(g.matched_particles.sum()/expected),
                "median_wall_ms":float(median[name]),"means":{k:float(v) for k,v in mean.loc[name].items() if np.isfinite(v)}}
        for reference in ("B0","B1"):
            difference=(wide[name]-wide[reference]).dropna()
            bootstrap=rng.choice(difference.to_numpy(),size=(10000,len(difference)),replace=True).mean(axis=1)
            result[f"paired_{reference}"]={"delta":float(difference.mean()),"wins":int((difference>0).sum()),
                     "interval":np.quantile(bootstrap,[.025,.975]).tolist(),"events":difference.to_dict()}
        summary[name]=result
    assignment={(r["event"],r["arm"]):r["sha256"] for r in manifest["assignments"]}
    equivalence={event:assignment[event,"B3"]==assignment[event,"B3_uncached"] for event in manifest["events"]}
    save_json(OUT/"summary.json",{"arms":summary,"cache_assignment_equivalence":equivalence})
    for path in OUT.glob("*.csv"):
        path.write_text(path.read_text(encoding="utf-8"),encoding="utf-8",newline="\n")
    manifest["figures"]={p.name:sha256(p) for p in sorted(figure.iterdir())}
    manifest["result_files"]={p.name:sha256(p) for p in sorted(OUT.iterdir())
                              if p.is_file() and p.name not in ("manifest.json","run_log.txt")}
    save_json(OUT/"manifest.json",manifest)


if __name__=="__main__":
    main()
