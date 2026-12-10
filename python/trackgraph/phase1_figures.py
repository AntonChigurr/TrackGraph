"""Static Phase 1 figures drawn from measured TrackML development aggregates."""
from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_results(results, benchmarks, out):
    out.mkdir(parents=True,exist_ok=True)
    matplotlib.rcParams.update({"font.size":10,"axes.spines.top":False,
                                "axes.spines.right":False,"svg.hashsalt":"trackgraph-phase1"})
    files = []

    def render(name, title, xlabel, ylabel, render_data):
        fig, ax = plt.subplots(figsize=(6.4,4.3),layout="constrained")
        ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
        render_data(ax)
        for ext in ("png","svg"):
            path = out / f"{name}.{ext}"
            fig.savefig(path,dpi=240,metadata={"Date":None} if ext=="svg" else None)
            files.append(path)
        plt.close(fig)

    def tradeoff(ax):
        groups = defaultdict(list)
        for row in results["candidates"]:
            if row["status"]=="complete" and row["group"]=="development":
                groups[row["cut"]].append(row)
        for name, rows in groups.items():
            ax.scatter([r["retained"] for r in rows],[r["recall"] for r in rows],label=name,alpha=.8)
        ax.axhline(.95,linestyle="--",color=".5",label="Development target")
        ax.set_ylim(.7,1)
        ax.legend()
    render("high_recall","TrackML development window sweep","Candidate edges","Eligible edge recall",tradeoff)
    example = results["examples"]
    if example:
        d = example["distribution"]
        def histogram(ax,key,bins):
            for label in ("true","false"):
                count = np.asarray(d[label][key])
                ax.stairs(count / max(count.sum(),1), d[bins], label=label.capitalize())
            ax.legend()
        render("motif_labels",f"{example['event']} · edge four-cycles","log(1 + four-cycles)","Fraction per bin",
               lambda ax: histogram(ax,"motif","motif_bins"))
        render("triplet_labels",f"{example['event']} · physical triplet score","log(1 + best score)","Fraction per bin",
               lambda ax: histogram(ax,"triplet","triplet_bins"))
        render("vertex_cycles",f"{example['event']} · vertex four-cycles","log(1 + four-cycles)","Nonisolated vertices",
               lambda ax: ax.stairs(d["vertex_cycles"],d["motif_bins"]))
        if example["competing_paths"]:
            def paths(ax):
                for i,path in enumerate(example["competing_paths"],1):
                    ax.plot([p["r"] for p in path],[p["z"] for p in path],"o-",label=f"Candidate path {i}")
                ax.legend()
            render("competing_paths",f"{example['event']} · shared endpoints in volume 8","r [mm]","z [mm]",paths)

    records = results["ablation"]
    if not records:
        return files
    names = list(dict.fromkeys(r["model"] for r in records))
    def pr(ax):
        for name in names:
            chunks = [np.asarray(curve) for key,curve in results["pr_curves"].items()
                      if key.endswith("/"+name) and curve]
            if not chunks:
                continue
            x = np.linspace(.001,1,200)
            curves = []
            for curve in chunks:
                # A displayed macro interpolation. Exact tie-aware AP is in the table.
                recall, positions = np.unique(curve[:,0],return_index=True)
                curves.append(np.interp(x,recall,curve[positions,1]))
            ax.plot(x,np.mean(curves,axis=0),label=name)
        ax.legend()
    render("precision_recall","Internal development precision–recall","Conditional edge recall","Precision",pr)

    def budget_curve(ax,field):
        for name in names:
            points = defaultdict(list)
            for row in records:
                if row["model"]==name and row["budget"]!="fixed_threshold":
                    points[float(row["budget"])].append(row)
            x = sorted(points)
            ax.plot([mean(r["retained"] for r in points[i]) for i in x],
                    [mean(r[field] for r in points[i]) for i in x],"o-",label=name)
        ax.legend()
    render("edge_budget","Matched retained-edge budgets","Mean retained edges per event","Macro eligible recall",
           lambda ax: budget_curve(ax,"recall"))
    render("connectivity_budget","Truth-assisted connectivity at matched budgets","Mean retained edges per event",
           "Macro connected fraction",lambda ax: budget_curve(ax,"connected_fraction"))

    def ablation(ax):
        for event in dict.fromkeys(r["event"] for r in records):
            values = {r["model"]:r["average_precision"] for r in records if r["event"]==event}
            ax.plot(names,[values[n] for n in names],"o-",label=event[-4:])
        ax.legend(title="Event suffix")
    render("ablation","Paired internal development ablation","Model","Average precision",ablation)

    def resource(ax):
        selected = [b for b in benchmarks if b["features"]]
        keys = ("graph_ms","triplet_ms","motif_ms","feature_export_ms")
        x = np.arange(len(selected))
        bottom = np.zeros(len(selected))
        for key in keys:
            values = [row[key]/1000 for row in selected]
            ax.bar(x,values,bottom=bottom,label=key.removesuffix("_ms").replace("_"," "))
            bottom += values
        ax.set_xticks(x,[b["event"][-4:] for b in selected])
        ax.legend()
    render("runtime","Single-thread feature backend","Event suffix","Seconds",resource)

    def memory(ax):
        selected = [b for b in benchmarks if b["features"]]
        x = np.arange(len(selected))
        ax.bar(x-.16,[b["graph_bytes"]/2**20 for b in selected],width=.32,label="Graph vector capacity")
        ax.bar(x+.16,[b["peak_working_set_bytes"]/2**20 for b in selected],width=.32,label="Native peak working set")
        ax.set_xticks(x,[b["event"][-4:] for b in selected])
        ax.legend()
    render("memory","Graph payload and native process memory","Event suffix","MiB",memory)
    return files
