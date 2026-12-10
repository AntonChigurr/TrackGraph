"""Produce reproducible figures and a compact paired summary from Phase 4 outputs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import save_json,sha256

OUT=Path("results/phase4")
WORK=Path("build/phase4")


def main():
    plt.rcParams.update({"svg.hashsalt":"trackgraph-phase4","axes.spines.top":False,
                         "axes.spines.right":False,"figure.dpi":130})
    folder=OUT/"figures"
    folder.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(folder/f"{name}.png",bbox_inches="tight",dpi=150)
        vector=folder/f"{name}.svg"
        fig.savefig(vector,bbox_inches="tight",metadata={"Date":None})
        vector.write_text("\n".join(line.rstrip() for line in vector.read_text(encoding="utf-8").splitlines())+"\n",
                          encoding="utf-8",newline="\n")
        plt.close(fig)

    source=json.loads((OUT/"metrics.json").read_text())
    frame=pd.DataFrame(source["rows"])
    timing=pd.read_csv(OUT/"benchmark_metrics.csv")
    training=pd.read_csv(OUT/"training_metrics.csv")
    ranking=pd.read_csv(OUT/"ranking_metrics.csv")
    winner,seed,_=source["selected"]["winner"]
    baseline="M0-0-k3-t0.0"
    selected=f"{winner}-{seed}-k3-t0.0"
    primary=frame[(frame.k==3)&(frame.threshold==0)&~frame.adaptive]
    axes_models=["M0","M1","M2","M3","M4","capacity","physics"]
    colors=dict(zip(axes_models,plt.get_cmap("tab10").colors))
    def points(ax,x,y,subset=primary):
        for name,group in subset.groupby("model"):
            ax.scatter(group[x],group[y],s=13,alpha=.55,label=name,color=colors[name])
        ax.legend(ncol=2,fontsize=8)

    fig,ax=plt.subplots(1,2,figsize=(9,3.3))
    for (model,partition),g in training.groupby(["model","partition"]):
        stats=g.groupby("epoch").loss.agg(["mean","min","max"])
        pane=ax[1 if partition=="tuning" else 0]
        pane.plot(stats.index,stats["mean"],label=model,color=colors[model])
        pane.fill_between(stats.index,stats["min"],stats["max"],alpha=.16,color=colors[model])
    for pane,title in zip(ax,["Training","Tuning"],strict=True):
        pane.set(title=title,xlabel="Epoch",ylabel="Objective")
        pane.legend(fontsize=8,ncol=2)
    save(fig,"training_curves")

    rank=ranking[(ranking.k==3)&(ranking.threshold==0)&(~ranking.adaptive)
                 &(ranking.stratum=="all")]
    fig,ax=plt.subplots(1,2,figsize=(10,3.4))
    for (scope,name),g in rank.groupby(["scope","model"]):
        if scope=="outgoing_edge":
            hist=np.asarray([json.loads(s) for s in g.rank_histogram]).sum(0)
            ax[0].plot(np.arange(1,22),hist/max(1,hist.sum()),label=name,color=colors[name])
        k=[1,3,5,10]
        ax[1].plot(k,[g[f"recall_{v}"].mean() for v in k],marker="o",label=name if scope=="outgoing_edge" else name+" contextual",
                   color=colors[name],linestyle="-" if scope=="outgoing_edge" else "--")
    ax[0].set(xlabel="First true continuation rank (21 = 21+)",ylabel="Fraction of positive groups",yscale="log")
    ax[1].set(xlabel="Continuation budget K",ylabel="Recall@K",xticks=[1,3,5,10])
    for pane in ax:
        pane.legend(ncol=2,fontsize=7)
    save(fig,"continuation_ranks")

    merged=frame.merge(timing[["event","arm","candidates","context_scores","wall_inference_ms","cpu_peak_bytes"]])
    fig,ax=plt.subplots(1,2,figsize=(9,3.5))
    sweep=merged[((merged.model=="M0")|((merged.model==winner)&(merged.seed==seed)))&(merged.threshold==0)]
    for (name,adaptive),g in sweep.groupby(["model","adaptive"]):
        means=g.groupby("k")[["candidates","pool_particles","context_scores"]].mean()
        label=name+(" adaptive" if adaptive else "")
        ax[0].plot(means.candidates,means.pool_particles,"o-",label=label)
        for k,row in means.iterrows():
            count=int((g.k==k).sum())
            ax[0].annotate(f"K={k}, n={count}",(row.candidates,row.pool_particles),fontsize=7)
    ax[0].set(xlabel="Generated prefixes (mean)",ylabel="Particles with a sufficient pure candidate (mean)")
    ax[0].legend(fontsize=8)
    points(ax[1],"edge_ap","barrel_score")
    ax[1].set(xlabel="Retained-edge AP",ylabel="Barrel score")
    save(fig,"coverage_and_ap")

    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for name,g in primary.groupby("model"):
        pt=["pt_lt_0.5","pt_0.5_to_2","pt_ge_2"]
        values=[sum(r[k]["matched"] for r in g.strata)/max(1,sum(r[k]["eligible"] for r in g.strata)) for k in pt]
        ax[0].plot(["<0.5","0.5–2","≥2"],values,"o-",label=name,color=colors[name])
    ax[0].set(xlabel="Truth transverse momentum (GeV)",ylabel="Pooled tracking efficiency")
    ax[0].legend(fontsize=8,ncol=2)
    threshold=frame[(frame.model==winner)&(frame.seed==seed)&(frame.k==3)].groupby("threshold")[["efficiency","fake_rate"]].mean()
    ax[1].plot(threshold.efficiency,threshold.fake_rate,"o-")
    for t,r in threshold.iterrows():
        ax[1].annotate(f"{t:g}",(r.efficiency,r.fake_rate),fontsize=8)
    ax[1].set(xlabel="Macro tracking efficiency",ylabel="Macro fake rate",title=f"{winner} two-hit utility threshold")
    save(fig,"physics_and_acceptance")

    fig,ax=plt.subplots(1,2,figsize=(9,3.5))
    wide=primary.pivot(index="event",columns="arm",values="barrel_score")
    group=primary.groupby("model").barrel_score.mean().reindex(axes_models)
    ax[0].bar(group.index,group.values,color=[colors[x] for x in group.index])
    ax[0].set(ylabel="Macro barrel score",ylim=(0,max(.5,group.max()+.05)))
    ax[0].tick_params(axis="x",rotation=35)
    chosen=merged[(merged.k==3)&(merged.threshold==0)&~merged.adaptive]
    for name,g in chosen.groupby("model"):
        ax[1].scatter(g.wall_inference_ms/1000,g.cpu_peak_bytes/2**30,s=13,label=name,color=colors[name])
    ax[1].set(xlabel="Standalone latency (s)",ylabel="Python process peak working set (GiB)")
    ax[1].legend(fontsize=8,ncol=2)
    save(fig,"ablation_and_cost")

    event=frame.event.iloc[0]
    hits=pd.read_csv(WORK/"data"/f"{event}-hits.csv")
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    for j,arm in enumerate((baseline,selected)):
        assigned=pd.read_csv(WORK/"evaluation"/event/arm/"tracks.csv")
        ids=assigned[assigned.track_hits>=3].track_id.unique()
        sample=ids[np.linspace(0,len(ids)-1,min(80,len(ids)),dtype=int)]
        trajectories=assigned[assigned.track_id.isin(sample)].merge(hits,on="hit_id").sort_values(["track_id","position"])
        for _,g in trajectories.groupby("track_id"):
            axes[0,j].plot(g.x,g.y,lw=.7,alpha=.65)
            axes[1,j].plot(g.z,np.hypot(g.x,g.y),lw=.7,alpha=.65)
        axes[0,j].set(xlabel="x (mm)",ylabel="y (mm)",title=arm.split("-")[0],aspect="equal")
        axes[1,j].set(xlabel="z (mm)",ylabel="r (mm)")
    save(fig,"reconstructed_trajectories")

    metrics=["barrel_score","efficiency","fake_rate","duplicate_rate","merge_rate","fragmentation_rate",
             "track_purity","track_completeness","edge_ap","pool_particles","positive_pool_particles",
             "tracks","unassigned_hits","wall_inference_ms","candidates","context_scores","cpu_peak_bytes"]
    summary={}
    for arm,g in merged.groupby("arm"):
        record={key:float(g[key].mean()) for key in metrics if key in g}
        record["events"]=len(g)
        record["runtime_median_ms"]=float(g.wall_inference_ms.median())
        record["pooled_efficiency"]=float(sum(s[k]["matched"] for s in g.strata for k in ("pt_lt_0.5","pt_0.5_to_2","pt_ge_2"))/
                                            sum(s[k]["eligible"] for s in g.strata for k in ("pt_lt_0.5","pt_0.5_to_2","pt_ge_2")))
        summary[arm]=record
    delta=(wide[selected]-wide[baseline]).dropna()
    rng=np.random.default_rng(194713)
    bootstrap=rng.choice(delta.to_numpy(),size=(10000,len(delta)),replace=True).mean(axis=1)
    graph_totals={stage:{"oracle_particles":sum(row[stage]["oracle_particles"] for row in source["graph"]),
                         "true_edges":sum(row[stage]["true_edges"] for row in source["graph"]),
                         "pure_paths":np.asarray([row[stage]["pure_paths"] for row in source["graph"]]).sum(0).tolist()}
                  for stage in ("full","retained","preliminary")}
    paired={}
    for arm in wide.columns:
        difference=(wide[arm]-wide[baseline]).dropna()
        paired[arm]={"mean_delta":float(difference.mean()),"positive_events":int((difference>0).sum())}
    continuation={}
    for (arm,scope),g in rank.groupby(["arm","scope"]):
        continuation.setdefault(arm,{})[scope]={
            key:float(g[key].mean()) for key in ("mrr","no_true_fraction","recall_1",
                                               "recall_3","recall_5","recall_10",
                                               "positive_fraction_3")
        }
    work={}
    if "physics-0-k3-t0.0" in wide and selected.startswith("M2-"):
        control=merged[merged.arm=="physics-0-k3-t0.0"].set_index("event")
        learned=merged[merged.arm==selected].set_index("event")
        work={"paired_barrel_delta":float((learned.barrel_score-control.barrel_score).mean()),
              "candidate_ratio":float((learned.candidates/control.candidates).mean()),
              "context_score_ratio":float((learned.context_scores/control.context_scores).mean())}
    save_json(OUT/"summary.json",{"baseline":baseline,"primary":selected,"delta_by_event":delta.to_dict(),
              "mean_delta":delta.mean(),"positive_events":int((delta>0).sum()),"arms":summary,
              "paired_bootstrap_95":np.quantile(bootstrap,[.025,.975]).tolist(),
              "paired_against_B3":paired,"graph_totals":graph_totals,"continuation":continuation,
              "contextual_work_comparison":work})
    manifest=json.loads((OUT/"manifest.json").read_text())
    manifest["figures"]={p.name:sha256(p) for p in sorted(folder.iterdir())}
    for path in OUT.glob("*.csv"):
        path.write_text(path.read_text(encoding="utf-8"),encoding="utf-8",newline="\n")
    manifest["result_files"]={p.name:sha256(p) for p in sorted(OUT.iterdir())
                              if p.is_file() and p.name not in ("manifest.json","run_log.txt")}
    save_json(OUT/"manifest.json",manifest)


if __name__=="__main__":
    main()
