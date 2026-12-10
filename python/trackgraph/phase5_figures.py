"""Aggregate plots and final paired summaries for the Phase 5 experiment."""
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from . import phase5 as p5
from .data import save_json,sha256


def main():
    result=json.loads((p5.OUT/"metrics.json").read_text())
    manifest=json.loads((p5.OUT/"manifest.json").read_text())
    phase=json.loads(p5.CONFIG.read_text())
    event_metrics=pd.DataFrame(result["rows"])
    timing=pd.read_csv(p5.OUT/"benchmark_metrics.csv")
    frame=event_metrics.merge(timing,on=["event","arm"],validate="one_to_one")
    means=frame.groupby("arm").mean(numeric_only=True)
    counts=frame.groupby("arm").event.count()
    group_time=frame.groupby("arm").wall_inference_ms.median()
    figure=p5.OUT/"figures"
    figure.mkdir(exist_ok=True)
    plt.rcParams.update({"svg.hashsalt":"trackgraph-phase5","axes.spines.top":False,"axes.spines.right":False})
    colors=dict(zip(p5.ARMS,plt.colormaps["tab20"].colors,strict=False))

    def save(fig,name):
        fig.tight_layout()
        fig.savefig(figure/f"{name}.png",dpi=145,bbox_inches="tight")
        svg=figure/f"{name}.svg"
        fig.savefig(svg,bbox_inches="tight",metadata={"Date":None})
        svg.write_text("\n".join(s.rstrip() for s in svg.read_text(encoding="utf-8").splitlines())+"\n",
                       encoding="utf-8",newline="\n")
        plt.close(fig)

    def plot(ax,x,y,table=means,arms=None):
        for name,row in table.iterrows():
            if arms is None or name in arms:
                ax.scatter(row[x],row[y],s=26,color=colors[name],label=f"{name} ({counts[name]})")

    fig,axes=plt.subplots(1,2,figsize=(11,3.6))
    plot(axes[0],"candidates","pool_particles")
    axes[0].set(xlabel="Generated candidates per event",ylabel="Distinct particles with sufficient pure paths")
    plot(axes[1],"candidates","barrel_score")
    axes[1].set(xlabel="Generated candidates per event",ylabel="Macro barrel score")
    for ax in axes:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value,_:f"{value/1000:g}k"))
    axes[1].legend(loc="center left",bbox_to_anchor=(1,.5),fontsize=7)
    save(fig,"recovery_budget")

    fig,axes=plt.subplots(1,2,figsize=(11,3.6))
    plot(axes[0],"wall_inference_ms","barrel_score",means.assign(wall_inference_ms=group_time))
    axes[0].set(xlabel="Median CPU inference charge (ms)",ylabel="Macro barrel score")
    plot(axes[1],"efficiency","fake_rate")
    axes[1].set(xlabel="Macro efficiency",ylabel="Fake rate")
    axes[1].legend(loc="center left",bbox_to_anchor=(1,.5),fontsize=7)
    save(fig,"quality_and_cost")

    arms=["B3","geometry","M2","gap","density","priority","normalized","classification","BCPAL","seed_lookahead"]
    fig,axes=plt.subplots(1,2,figsize=(11,3.8))
    axes[0].bar(arms,means.loc[arms].barrel_score,color=[colors[k] for k in arms])
    axes[0].set(ylabel="Macro barrel score",ylim=(0,max(.45,means.barrel_score.max()+.03)))
    axes[1].bar(arms,means.loc[arms].redundant_pure_candidates,color=[colors[k] for k in arms])
    axes[1].set(ylabel="Redundant sufficient pure paths per event")
    for ax in axes:
        ax.tick_params(axis="x",labelrotation=45,labelsize=8)
    save(fig,"branching_and_redundancy")

    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    arms=["B3","geometry","M2","BCPAL","BCPAL_75","BCPAL_half","seed_lookahead"]
    axes[0].bar(arms,means.loc[arms].seed_particles,color=[colors[k] for k in arms])
    axes[0].set(ylabel="Particles with a true start per event")
    axes[0].tick_params(axis="x",labelrotation=35,labelsize=8)
    plot(axes[1],"context_evaluations","python_peak_bytes",arms=arms)
    axes[1].set(xlabel="Context evaluations per event",ylabel="Mean lifetime working-set peak (bytes)")
    axes[1].legend(fontsize=7)
    save(fig,"seed_and_memory")

    # The published trajectory profile contains only quantiles across long tracks.
    event=phase["evaluation"][0]
    hits=pd.read_csv(p5.WORK/"data"/f"{event}-hits.csv")
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    for name in ("geometry","M2","BCPAL"):
        table=pd.read_csv(p5.WORK/"evaluation"/event/name/"tracks.csv")
        table=table[table.track_hits==4].merge(hits,on="hit_id").sort_values(["track_id","position"])
        xy=table[["x","y"]].to_numpy().reshape(-1,4,2)
        if len(xy)<20:
            raise ValueError("insufficient tracks for a public aggregate profile")
        phi=np.arctan2(xy[:,0,1],xy[:,0,0])
        along=xy[:,:,0]*np.cos(phi[:,None])+xy[:,:,1]*np.sin(phi[:,None])
        across=xy[:,:,1]*np.cos(phi[:,None])-xy[:,:,0]*np.sin(phi[:,None])
        z=table.z.to_numpy().reshape(-1,4)
        z=z-z[:,:1]
        r=np.linalg.norm(xy,axis=2)
        for ax,abscissa,ordinate in zip(axes,(along,r),(across,np.abs(z)),strict=True):
            low,mid,high=np.quantile(ordinate,[.25,.5,.75],axis=0)
            ab=np.median(abscissa,axis=0)
            ax.plot(ab,mid,marker="o",label=name,color=colors[name])
            ax.fill_between(ab,low,high,color=colors[name],alpha=.12)
    axes[0].set(xlabel="Median aligned longitudinal XY coordinate (mm)",ylabel="Aligned transverse XY coordinate (mm)")
    axes[1].set(xlabel="Median radius (mm)",ylabel="Absolute change in z (mm)")
    axes[1].legend()
    save(fig,"trajectory_profiles")

    p5.p4.WORK,p5.p4.OUT=p5.WORK,p5.OUT
    p5.p4.torch.set_num_threads(1)
    args=SimpleNamespace(models=Path("build/phase1/frozen_models.json"),
                         graph_exe=Path("build/phase2-native/Release/trackgraph_phase1.exe"))
    cfg,frozen,_,_,_=p5.configure(args)
    fitted=json.loads(p5.STATE.read_text())["fitted"]
    event=phase["tuning"][0]
    raw=p5.p4.graph(event,p5.WORK/"residual_profile",args,cfg,frozen,phase["tuning"])
    obs=p5.observed(raw,cfg)
    prior=obs[3][:,:3]
    _,_,triples,x,_,_,cell=p5.alternatives(obs,prior[prior>=0],cfg["context_limit"])
    truth=p5.p4.truth_for(event,raw,phase["tuning"])
    ids=truth.uid[triples]
    same=(ids[:,0]!=0)&np.all(ids==ids[:,:1],axis=1)
    distances=p5.distance(p5.residuals(x),cell,fitted["covariance"])
    reference,_,_=p5.make_paths(obs,"geometry",phase,cfg,None,fitted,None)
    triples_only=reference[(reference[:,2]>=0)&(reference[:,3]<0),:3]
    nodes,edges,*_=obs
    last=triples_only[:,1:3].astype(np.int64)
    keys=len(nodes)*edges[:,0].astype(np.int64)+edges[:,1]
    prior=np.searchsorted(keys,last[:,0]*len(nodes)+last[:,1])
    if not np.array_equal(edges[prior],last):
        raise ValueError("cached continuation IDs differ from graph")
    start=perf_counter()
    full=p5.alternatives(obs,prior,cfg["context_limit"])
    full_scores=p5.geometric(full[3])
    uncached_ms=p5.p4.phase3.ms(start)
    start=perf_counter()
    unique,inverse=np.unique(prior,return_inverse=True)
    reduced=p5.alternatives(obs,unique,cfg["context_limit"])
    unique_scores=p5.geometric(reduced[3])
    counts=np.bincount(reduced[0],minlength=len(unique))
    offsets=np.cumsum(counts)-counts
    expansion_counts=counts[inverse]
    expansion_offsets=np.cumsum(expansion_counts)-expansion_counts
    gather=np.repeat(offsets[inverse]-expansion_offsets,expansion_counts)+np.arange(expansion_counts.sum())
    cached_scores=unique_scores[gather]
    cached_ms=p5.p4.phase3.ms(start)
    np.testing.assert_array_equal(cached_scores,full_scores)
    save_json(p5.OUT/"cache_profile.json",{"event":event,"depth":4,
              "uncached_contexts":len(full_scores),"unique_contexts":len(unique_scores),
              "uncached_ms":uncached_ms,"cached_ms":cached_ms,
              "scope":"feature calculation, scoring and cache gather on already selected three-hit prefixes"})
    fig,ax=plt.subplots(figsize=(6,3.8))
    bins=np.linspace(0,5,51)
    for label,selection in (("Pure triplets",same),("Other triplets",~same)):
        histogram,_=np.histogram(np.log1p(distances[selection]),bins=bins)
        ax.stairs(histogram/selection.sum(),bins,label=label)
    ax.set(xlabel="log(1 + normalized residual distance)",ylabel="Fraction per bin",title="Previously exposed tuning event")
    ax.legend()
    save(fig,"normalized_residuals")

    control=result["control"]
    w=frame.pivot(index="event",columns="arm",values="barrel_score")
    rng=np.random.default_rng(194713)
    summary={}
    for name,g in frame.groupby("arm"):
        delta=(w[name]-w[control]).dropna()
        bootstrap=rng.choice(delta.to_numpy(),size=(10000,len(delta)),replace=True).mean(axis=1)
        match=sum(j[k]["matched"] for j in g.strata for k in ("pt_lt_0.5","pt_0.5_to_2","pt_ge_2"))
        eligible=sum(j[k]["eligible"] for j in g.strata for k in ("pt_lt_0.5","pt_0.5_to_2","pt_ge_2"))
        record={k:float(v) for k,v in means.loc[name].items() if math.isfinite(v)}
        summary[name]={"means":record,"events":len(g),"pooled_efficiency":match/eligible,
                       "median_wall_ms":float(group_time[name]),"delta_mean":float(delta.mean()),
                       "paired_95":np.quantile(bootstrap,[.025,.975]).tolist(),
                       "wins":int((delta>0).sum()),"paired_delta":delta.to_dict()}
    save_json(p5.OUT/"summary.json",{"control":control,"arms":summary})
    for path in p5.OUT.glob("*.csv"):
        path.write_text(path.read_text(encoding="utf-8"),encoding="utf-8",newline="\n")
    manifest["figures"]={p.name:sha256(p) for p in sorted(figure.iterdir())}
    manifest["result_files"]={p.name:sha256(p) for p in sorted(p5.OUT.iterdir())
                              if p.is_file() and p.name not in ("manifest.json","run_log.txt")}
    save_json(p5.OUT/"manifest.json",manifest)


if __name__=="__main__":
    main()
