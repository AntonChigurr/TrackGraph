"""Measured Phase 3 event examples and paired comparisons."""
from collections import defaultdict
from statistics import mean,median

import matplotlib
matplotlib.use("Agg")
import numpy as np

from .phase2_figures import render


def examples(nodes,truth,paths,utility,assignments,region,event,out):
    x,y,z=(nodes[k] for k in ("x","y","z"))
    r=np.hypot(x,y)
    parents,counts=np.unique(paths[:,0],return_counts=True)
    start=parents[int(np.argmax(counts))]
    candidates=np.flatnonzero(paths[:,0]==start)
    selected=candidates[np.argsort(-utility[candidates],kind="stable")[:6]]

    def compete(ax):
        for i in selected:
            hit=paths[i,paths[i]>=0]
            ax.plot(z[hit],r[hit],"o-",alpha=.8,label=f"Utility {utility[i]:.2f}")
        ax.legend()
    render(out,"competing",f"{event} · candidates sharing an initial hit","z [mm]","r [mm]",compete)

    g=assignments["B3"]
    for i in np.unique(g[g>0]):
        hits=np.flatnonzero(g==i)
        labels=truth.uid[hits]
        if len(np.unique(labels[labels>0]))>=2:
            break
    else:
        hits=np.empty(0,dtype=int)

    def wrong(ax):
        if len(hits):
            order=hits[np.argsort(nodes["rank"][hits])]
            ax.plot(z[order],r[order],"-",color=".4")
            for uid in np.unique(truth.uid[hits]):
                selected=hits[truth.uid[hits]==uid]
                ax.scatter(z[selected],r[selected],label=f"Truth group {uid}")
            ax.legend()
    render(out,"incorrect_greedy",f"{event} · truth-labeled mixed greedy path","z [mm]","r [mm]",wrong)

    def global_changes(ax):
        for label,color,marker in (("B1_region","#d47544","o"),("B2","#21768c","s")):
            assigned=assignments[label]
            groups=np.unique(assigned[region & (assigned>0)])[:10]
            for i,group in enumerate(groups):
                hits=np.flatnonzero(assigned==group)
                hits=hits[np.argsort(nodes["rank"][hits])]
                ax.plot(z[hits],r[hits],marker=marker,color=color,alpha=.65,
                        label=label if not i else None)
        ax.legend()
    render(out,"global_region",f"{event} · bounded DP and exact flow (sample)","z [mm]","r [mm]",global_changes)

    assignment=assignments["B4"]
    phi=np.arctan2(y,x)
    group=np.unique(assignment[(np.abs(phi)<.1)&(np.abs(z)<100)&(assignment>0)])[:18]
    def reconstructed(ax,a,b):
        for label in group:
            hits=np.flatnonzero(assignment==label)
            hits=hits[np.argsort(nodes["rank"][hits])]
            ax.plot(a[hits],b[hits],"o-",markersize=2.8,linewidth=.8)
    render(out,"reconstructed_xy",f"{event} · B4 tracks (sector sample)","x [mm]","y [mm]",
           lambda ax:reconstructed(ax,x,y))
    render(out,"reconstructed_rz",f"{event} · B4 tracks (same sample)","z [mm]","r [mm]",
           lambda ax:reconstructed(ax,z,r))


def aggregate(rows,refs,benchmarks,out):
    groups=defaultdict(list)
    for row in rows:
        groups[row["configuration"]].append(row)

    def trade(ax):
        for label,data in groups.items():
            ax.scatter([p["fake_rate"] for p in data],[p["efficiency"] for p in data],label=label,alpha=.75)
        ax.legend()
    render(out,"fake_efficiency","Paired internal events","Fake track rate","Tracking efficiency",trade)

    def barrel(ax):
        names=list(groups)
        for i in range(len(next(iter(groups.values())))):
            ax.plot(names,[groups[k][i]["barrel_score"] for k in names],"o-",alpha=.4)
        ax.plot(names,[mean(r["barrel_score"] for r in groups[k]) for k in names],color="black",linewidth=2,label="Macro mean")
        ax.legend()
    render(out,"barrel_score","Full-event weighted score by configuration","Configuration","Barrel score",barrel)

    def objective(ax):
        for base,better,label in (("B1_region","B2","Flow on common region"),
                                  ("B3_region","B5","Packing on common pool")):
            left={r["event"]:r for r in refs if r["configuration"]==base}
            pair=[(left[r["event"]],r) for r in refs if r["configuration"]==better
                  and r.get("barrel_score") is not None and left[r["event"]].get("barrel_score") is not None]
            ax.scatter([b["objective"]-a["objective"] for a,b in pair],
                       [b["barrel_score"]-a["barrel_score"] for a,b in pair],label=label)
        ax.axhline(0,color=".6",linewidth=.8)
        ax.legend()
    render(out,"objective_vs_score","Bounded exact solves and reconstruction quality",
           "Objective gain within each common scope","Restricted score change",objective)

    def transverse(ax):
        for label,data in groups.items():
            y=[]
            for k in ("pt_lt_0.5","pt_0.5_to_2","pt_ge_2"):
                y.append(mean(r["strata"][k]["efficiency"] for r in data
                              if r["strata"][k]["efficiency"] is not None))
            ax.plot(["<0.5","0.5–2","≥2"],y,"o-",label=label)
        ax.legend()
    render(out,"efficiency_pt","Double-majority efficiency by truth momentum","pT [GeV/c]","Macro tracking efficiency",transverse)

    common=[r for r in benchmarks if r["configuration"]=="B4"]
    def conflicts(ax):
        for row in common:
            y=np.asarray(row["conflict_multiplicity_histogram"])
            ax.step(np.arange(len(y)),y,where="mid",alpha=.5)
        ax.set_yscale("symlog",linthresh=1)
    render(out,"conflicts","Candidate multiplicity at barrel hits","Candidates sharing a hit","Barrel hits",conflicts)

    def resources(ax):
        for row in common:
            ax.scatter(row["python_peak_bytes"]/2**20,row["wall_inference_ms"]/1000)
            ax.annotate(row["event"][-4:],(row["python_peak_bytes"]/2**20,row["wall_inference_ms"]/1000),
                        xytext=(3,3),textcoords="offset points",fontsize=7)
    render(out,"resources","Full comparison sweep resource measurements","Python peak working set [MiB]","Inference sweep [s]",resources)
