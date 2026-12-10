"""TrackML reconstruction plots from unedited assignments and aggregate metrics."""
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np


def render(out,name,title,xlabel,ylabel,draw):
    out.mkdir(parents=True,exist_ok=True)
    matplotlib.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                                "svg.hashsalt":"trackgraph-phase2"})
    fig,ax=plt.subplots(figsize=(6.6,4.5),layout="constrained")
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
    draw(ax)
    for ext in ("png","svg"):
        fig.savefig(out/f"{name}.{ext}",dpi=220,metadata={"Date":None} if ext=="svg" else None)
    plt.close(fig)


def examples(nodes,edges,indices,truth,assignment,detail,event,out):
    x,y,z=(nodes[k] for k in ("x","y","z"))
    r=np.hypot(x,y)
    phi=np.arctan2(y,x)
    hits=np.flatnonzero(truth.selected)
    retained=edges[indices]
    # One observable barrel sector. Stable sampling keeps all plots readable.
    sector=truth.selected&(np.abs(phi)<.1)&(np.abs(z)<85)
    sector_ids=np.flatnonzero(sector)
    rng=np.random.default_rng(194713)
    def choose(values,n):
        return np.sort(rng.choice(values,min(n,len(values)),replace=False)) if len(values) else values

    def cloud(ax):
        ax.scatter(z[~truth.selected],r[~truth.selected],s=.18,alpha=.15,label="Other detector volumes",rasterized=True)
        ax.scatter(z[hits],r[hits],s=.35,alpha=.45,label="Volume 8",rasterized=True)
        ax.legend()
    render(out,"raw_hits",f"{event} · measured detector hits","z [mm]","r [mm]",cloud)

    def edge_panel(ax,source):
        local=source[sector[source[:,0]]&sector[source[:,1]]]
        show=local[choose(np.arange(len(local)),650)]
        xy=np.stack((z,r),axis=1)
        ax.add_collection(LineCollection(xy[show],linewidths=.45,alpha=.25,color="#2c728e"))
        ax.scatter(z[sector_ids],r[sector_ids],s=5,color="#202020")
    render(out,"candidate_graph",f"{event} · candidate edges (sector sample)","z [mm]","r [mm]",
           lambda ax:edge_panel(ax,edges))
    render(out,"filtered_graph",f"{event} · score-filtered edges (same sector)","z [mm]","r [mm]",
           lambda ax:edge_panel(ax,retained))

    near=np.unique(assignment[sector&(assignment>0)])
    track_ids=choose(near if len(near) else np.unique(assignment[assignment>0]),24)
    right=assignment[retained[:,0]]
    common=retained[(right==assignment[retained[:,1]]) & np.isin(right,track_ids)]
    def tracks(ax,a,b):
        for k in track_ids:
            mask=assignment==k
            ax.scatter(a[mask],b[mask],s=10)
        coords=np.stack((a,b),axis=1)
        ax.add_collection(LineCollection(coords[common],alpha=.4,linewidths=.6,color=".3"))
        ax.autoscale()
    render(out,"tracks_xy",f"{event} · reconstructed tracks (sample)","x [mm]","y [mm]",
           lambda ax:tracks(ax,x,y))
    render(out,"tracks_rz",f"{event} · reconstructed tracks (sample)","z [mm]","r [mm]",
           lambda ax:tracks(ax,z,r))

    good=np.flatnonzero(detail["good_tracks"])
    good=good[np.isin(good,near)] if np.isin(good,near).any() else good
    winning=detail["winning_particle"]
    belonging=(assignment>0)&(winning[assignment]==truth.uid)
    overlap=np.bincount(assignment[belonging],minlength=len(winning))
    size=np.bincount(assignment,minlength=len(winning))
    exact=good[(overlap[good]==size[good])&(overlap[good]==truth.counts[winning[good]])]
    def comparisons(ax,examples):
        for i,k in enumerate(examples):
            uid=detail["winning_particle"][k]
            measured=assignment==k
            true=truth.selected&(truth.uid==uid)
            ax.scatter(z[true],r[true],s=26,facecolors="none",edgecolors=f"C{i}",label="Truth hits" if i==0 else None)
            ax.scatter(z[measured],r[measured],s=11,marker="x",color=f"C{i}",
                       label="Assigned hits" if i==0 else None)
        ax.legend()
    render(out,"truth_vs_reco",f"{event} · truth comparison for matched tracks","z [mm]","r [mm]",
           lambda ax:comparisons(ax,choose(good,6)))
    render(out,"correct_tracks",f"{event} · complete and pure barrel matches","z [mm]","r [mm]",
           lambda ax:comparisons(ax,choose(exact,6)))

    def failures(ax):
        if len(detail["merges"]):
            mask=assignment==detail["merges"][0]
            for p in np.unique(truth.uid[mask]):
                part=mask&(truth.uid==p)
                ax.scatter(z[part],r[part],s=26,marker="s",label=f"Merged: truth {int(p)}")
        if len(detail["fragmented"]):
            pid=detail["fragmented"][0]
            mask=truth.selected&(truth.uid==pid)
            for k in np.unique(assignment[mask]):
                part=mask&(assignment==k)
                ax.scatter(z[part],r[part],s=26,marker="x",label=f"Fragment: track {int(k)}")
        ax.legend(fontsize=8)
    render(out,"merged_fragmented",f"{event} · truth-labeled failure examples","z [mm]","r [mm]",failures)


def aggregate(rows,primary,out):
    model,budget,algorithm=primary
    same=[r for r in rows if r["model"]==model and r["budget"]==budget]
    selected=[r for r in same if r["algorithm"]==algorithm]

    def efficiency(ax):
        labels=["<0.5","0.5–2","≥2"]
        for a in dict.fromkeys(r["algorithm"] for r in same):
            group=[r for r in same if r["algorithm"]==a]
            values=[mean(v for r in group if (v:=r["strata"][b]["efficiency"]) is not None)
                    for b in ("pt_lt_0.5","pt_0.5_to_2","pt_ge_2")]
            ax.plot(labels,values,"o-",label=a)
        ax.legend()
    render(out,"efficiency_pt","Matched barrel particles by transverse momentum","pT [GeV/c]","Macro efficiency",efficiency)

    def fakes(ax):
        for a in dict.fromkeys(r["algorithm"] for r in same):
            grp=[r for r in rows if r["model"]==model and r["algorithm"]==a]
            x=sorted({r["budget"] for r in grp})
            ax.plot([100*v for v in x],[mean(r["fake_rate"] for r in grp if r["budget"]==v)
                                      for v in x],"o-",label=a)
        ax.legend()
    render(out,"fake_budget","Unmatched tracks across edge budgets","Input edges kept [%]","Macro fake rate",fakes)

    def lengths(ax):
        for a in dict.fromkeys(r["algorithm"] for r in same):
            summed={}
            for row in same:
                if row["algorithm"]!=a:
                    continue
                for key,count in row["length_histogram"].items():
                    summed[int(key)]=summed.get(int(key),0)+count
            x=sorted(summed)
            ax.scatter(x,[summed[i] for i in x],s=19,label=a)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.legend()
    render(out,"track_lengths","Reconstructed track length distribution","Hits per track","Tracks, ten events",lengths)

    def algorithms(ax):
        names=list(dict.fromkeys(r["algorithm"] for r in same))
        for event in dict.fromkeys(r["event"] for r in selected):
            values={r["algorithm"]:r["barrel_score"] for r in same if r["event"]==event}
            ax.plot(names,[values[a] for a in names],"o-",alpha=.48)
    render(out,"builders","Paired assembly comparison at frozen model and budget","Track builder","Barrel-weighted score",algorithms)
