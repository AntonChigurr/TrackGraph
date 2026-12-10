"""Observable reconstruction and separately staged barrel-truth evaluation."""
import os

for _variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[_variable]="1"

import argparse
import hashlib
import itertools
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from .data import save_json,sha256
from .phase1 import peak_python_bytes,write_table
from .phase1_data import read_graph
from .phase1_model import ObservableGraph,ranked,score_models

CONFIG=Path("experiments/phase2/config.json")
PROTOCOL=CONFIG.with_name("protocol.md")
WORK=Path("build/phase2")
OUT=Path("results/phase2")
SETTINGS=WORK/"frozen_operating_point.json"
GEOMETRY=Path("data/processed/detectors.csv")
PHASE1_MODELS=Path("build/phase1/frozen_models.json")
PHASE1_RESULTS=Path("results/phase1/manifest.json")
SPLIT=Path("data/metadata/split.json")
ACQUISITION=Path("data/metadata/acquisition.json")
ARCHIVE=Path("data/raw/train_sample.zip")
SCORED=np.dtype([("source","<u4"),("target","<u4"),("weight","<f8")])
COEFFICIENTS_SHA256="455c0f7a3bf49c035f8f77fe9929b9c48d22fb1392055dcc2d4d4b2af38c27f8"


def log(message):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"run_log.txt").open("a",encoding="utf-8",newline="\n") as target:
        target.write(message+"\n")


def coefficient_hash(checkpoint):
    payload={"selected":checkpoint["selected"],
             "models":{name:checkpoint["models"][name] for name in ("A","B","C_plus")}}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def settings(graph,assembly,model_file=PHASE1_MODELS):
    config=json.loads(CONFIG.read_text())
    split=json.loads(SPLIT.read_text())
    previous=json.loads(Path("experiments/phase1/config.json").read_text())
    exposure=previous["fit"]+[previous["tune"]]+previous["evaluation"]
    if (split["seed"]!=config["seed"] or config["previous_exposure"]!=exposure
        or exposure!=split["development"][:10] or config["tune"]!=previous["tune"]
        or len(config["evaluation"])!=10 or config["evaluation"]!=split["development"][10:20]
        or set(exposure+config["evaluation"])&set(split["validation"]+split["locked"])):
        raise ValueError("unexpected frozen split or prior event exposure")
    provenance=json.loads(PHASE1_RESULTS.read_text())
    phase1=json.loads(model_file.read_text())
    if coefficient_hash(phase1)!=COEFFICIENTS_SHA256 or sha256(GEOMETRY)!=provenance["geometry_sha256"]:
        raise ValueError("Phase 1 coefficients or geometry do not match their measured checkpoint")
    if phase1["selected"]["name"]!=config["graph"]:
        raise ValueError("expected the frozen longitudinal graph")
    hashes={"config":sha256(CONFIG),"protocol":sha256(PROTOCOL),"models":sha256(model_file),
            "graph_exe":sha256(graph),"assembly_exe":sha256(assembly),"geometry":sha256(GEOMETRY),
            "split":sha256(SPLIT),"acquisition":sha256(ACQUISITION)}
    return config,phase1,hashes


def invoke(args,timeout):
    call=[str(arg) for arg in args]
    log("> "+subprocess.list2cmdline(call))
    result=subprocess.run(call,capture_output=True,text=True,timeout=timeout)
    log(result.stdout.strip()+result.stderr.strip()+f"\nexit={result.returncode}")
    result.check_returncode()
    return json.loads(result.stdout)


def extract(event,kinds,allowed):
    if event not in allowed:
        raise ValueError("event outside the active Phase 2 partition")
    destination=WORK/"data"
    destination.mkdir(parents=True,exist_ok=True)
    with ZipFile(ARCHIVE) as source:
        names={Path(name).name:name for name in source.namelist()}
        for kind in kinds:
            filename=f"{event}-{kind}.csv"
            with source.open(names[filename]) as src,(destination/filename).open("wb") as dst:
                shutil.copyfileobj(src,dst)
    return destination


def infer(hits,output,graph_exe,assembly_exe,config,phase1,variants):
    """Use measurements and frozen scores only; no truth is loaded here."""
    output.mkdir(parents=True,exist_ok=False)
    started=perf_counter()
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        temp=Path(temp)
        graph=temp/"graph"
        timeout=config["timeout_seconds"]
        models={m:phase1["models"][m] for m in dict.fromkeys(v[0] for v in variants)}
        use_triplets="C_plus" in models
        args=[graph_exe,hits,GEOMETRY,graph,"indexed",2 if use_triplets else 0,config["max_edges"],0,8]
        args += [x for pair in zip(phase1["selected"]["slope"],phase1["selected"]["z0"],strict=True) for x in pair]
        native=invoke(args,timeout)
        setup=perf_counter()
        nodes,edges=read_graph(graph)
        observable=ObservableGraph(graph,nodes,edges,topology=False,triplets=use_triplets)
        setup_ms=(perf_counter()-setup)*1000
        scores,inference,matrix_ms=score_models(observable,nodes,edges,models)
        del observable
        products=[]
        for model in models:
            ranking_start=perf_counter()
            order=np.argsort(-scores[model],kind="stable")
            ranking_ms=(perf_counter()-ranking_start)*1000
            for budget in dict.fromkeys(v[1] for v in variants if v[0]==model):
                tick=perf_counter()
                k=math.floor(budget*len(edges))
                indices=np.sort(order[:k])
                weights=scores[model][indices]
                chosen=edges[indices]
                record=np.empty(len(chosen),dtype=SCORED)
                record["source"],record["target"]=chosen.T
                cutoff=float(scores[model][order[k-1]]) if k else None
                record["weight"]=weights-cutoff+config["link_bonus"] if k else weights
                filter_ms=(perf_counter()-tick)*1000
                edge_file=temp/"retained.bin"
                tick=perf_counter()
                record.tofile(edge_file)
                transfer_ms=(perf_counter()-tick)*1000
                for m,b,algorithm in variants:
                    if m!=model or b!=budget:
                        continue
                    assignment=output/f"{model}-{budget:g}-{algorithm}.csv"
                    tick=perf_counter()
                    built=invoke([assembly_exe,graph/"nodes.bin",edge_file,algorithm,assignment,
                                  config["start_penalty"]+config["end_penalty"]],timeout)
                    child_wall=(perf_counter()-tick)*1000
                    stages={"load_ms":native["csv_ms"]+built["input_ms"],
                            "graph_ms":native["graph_ms"],"graph_export_ms":native["export_ms"],
                            "features_ms":native["triplet_ms"]+setup_ms+matrix_ms,
                            "feature_export_ms":native["feature_export_ms"],
                            "scoring_ms":inference[model],"ranking_ms":ranking_ms,"filter_ms":filter_ms,
                            "transfer_ms":transfer_ms,"assembly_ms":built["assembly_ms"],
                            "serialize_ms":built["serialize_ms"]}
                    products.append({"model":model,"budget":budget,"algorithm":algorithm,"cutoff":cutoff,
                                     "path":assignment,"indices":indices,"sha256":sha256(assignment),
                                     "timing":{**stages,"inference_total_ms":sum(stages.values()),
                                               "assembly_child_wall_ms":child_wall,
                                               "native_graph_peak_bytes":native["peak_working_set_bytes"],
                                               "native_assembly_peak_bytes":built["peak_working_set_bytes"],
                                               "python_inference_peak_bytes":peak_python_bytes()},
                                     "diagnostics":{k:built[k] for k in ("tracks","assigned","largest",
                                                    "repeated_layers","oversized","dp_recomputations")}})
        elapsed_ms=(perf_counter()-started)*1000
    return nodes,edges,scores,products,{"inference_sweep_wall_ms":elapsed_ms,"pairs":native["pairs"],
                                       "candidate_edges":len(edges),"graph_bytes":native["graph_bytes"]}


def run_partition(events,variants,graph_exe,assembly_exe,config,phase1,run_name,example=None):
    from .phase2_metrics import BarrelTruth,ratio

    run_dir=Path(tempfile.mkdtemp(prefix=run_name+"-",dir=WORK))
    rows,performance,assignments=[],[],[]
    for event in events:
        directory=extract(event,("hits",),events)
        nodes,edges,scores,products,native=infer(directory/f"{event}-hits.csv",run_dir/event,
                                                graph_exe,assembly_exe,config,phase1,variants)
        directory=extract(event,("truth","particles"),events)
        before=perf_counter()
        truth=BarrelTruth(nodes,directory,event)
        labels=truth.edge_labels(edges)
        ap={m:ranked(score,labels)[1] for m,score in scores.items()}
        eligible_edges=int((truth.by_rank[1:,:-1]*truth.by_rank[1:,1:]).sum())
        topology=truth.topology_oracle()
        input_oracle=truth.edge_oracle(edges[labels])
        shared_truth_ms=(perf_counter()-before)*1000
        filtered={}
        for product in products:
            before=perf_counter()
            index=product["indices"]
            key=(product["model"],product["budget"])
            if key not in filtered:
                retained_true=labels[index]
                pure=edges[index[retained_true]]
                filtered[key]=int(retained_true.sum()),truth.edge_oracle(pure)
            positives,oracle=filtered[key]
            assignment=truth.assignments(product["path"])
            metrics,detail=truth.evaluate(assignment)
            diagnostic=product["diagnostics"]
            if (metrics["tracks"],metrics["assigned_hits"])!=(diagnostic["tracks"],diagnostic["assigned"]):
                raise ValueError("native diagnostics disagree with assignment file")
            tag={k:product[k] for k in ("model","budget","algorithm")}
            rows.append({"event":event,**tag,**metrics,**diagnostic,
                         "giant":diagnostic["largest"]>=math.ceil(.1*int(truth.selected.sum())),
                         "barrel_hits":int(truth.selected.sum()),"edge_ap":ap[tag["model"]],
                         "retained_edges":len(index),"edge_recall":ratio(positives,eligible_edges),
                         "edge_purity":ratio(positives,len(index)),"eligible_edges":eligible_edges,
                         "input_edge_recall":ratio(labels.sum(),eligible_edges),
                         "oracle_topology":int(topology.sum()),"oracle_input":int(input_oracle.sum()),
                         "oracle_filtered":int(oracle.sum()),
                         "oracle_topology_loss":int((truth.eligible&~topology).sum()),
                         "oracle_missing_edge_loss":int((topology&~input_oracle).sum()),
                         "oracle_filter_loss":int((input_oracle&~oracle).sum()),
                         "assembly_missed_oracle_particles":int((oracle&~detail["matched"]).sum()),
                         "matches_outside_oracle":int((detail["matched"]&~oracle).sum())})
            performance.append({"event":event,**tag,**native,**product["timing"],
                                "truth_shared_ms":shared_truth_ms,
                                "truth_variant_ms":(perf_counter()-before)*1000})
            assignments.append({"event":event,**tag,"filename":product["path"].name,
                                "sha256":product["sha256"]})
            if example and event==events[0] and tuple(tag.values())==example["primary"]:
                from .phase2_figures import examples
                examples(nodes,edges,index,truth,assignment,detail,event,OUT/"figures")
        print(run_name,event,"variants",len(products),flush=True)
        log(f"{run_name} {event} completed {len(products)} explicit assignment files")
    save_json(run_dir/"assignments_manifest.json",{"directory":str(run_dir),"assignments":assignments})
    return rows,performance,assignments


def tune(config,phase1,hashes,graph_exe,assembly_exe):
    variants=list(itertools.product(config["models"],config["budgets"],config["algorithms"]))
    rows,timings,assignments=run_partition([config["tune"]],variants,graph_exe,assembly_exe,config,phase1,"tune")
    winner=min(rows,key=lambda r:(-r["barrel_score"],-r["efficiency"],r["fake_rate"],
                                  r["budget"],r["model"],r["algorithm"]))
    primary=[winner[k] for k in ("model","budget","algorithm")]
    save_json(SETTINGS,{"hashes":hashes,"primary":primary})
    save_json(OUT/"tuning.json",{"event":config["tune"],"primary":primary,"metrics":rows,
                                "timing":timings,"assignment_hashes":assignments})
    log(f"Primary operating point frozen before internal staging: {primary}; sha256={sha256(SETTINGS)}")


def evaluate(config,phase1,hashes,graph_exe,assembly_exe):
    frozen=json.loads(SETTINGS.read_text())
    if frozen["hashes"]!=hashes:
        raise ValueError("frozen operating point provenance differs")
    events=config["evaluation"]
    variants=list(itertools.product(config["models"],config["budgets"],config["algorithms"]))
    primary=tuple(frozen["primary"])
    rows,times,assignments=run_partition(events,variants,graph_exe,assembly_exe,config,phase1,"internal",
                                         {"primary":primary})
    from .phase2_figures import aggregate
    aggregate(rows,primary,OUT/"figures")
    figures={p.name:sha256(p) for p in sorted((OUT/"figures").glob("*"))
             if p.suffix in (".png",".svg")}
    save_json(OUT/"metrics.json",{"status":"complete","primary":primary,"events":events,"rows":rows})
    write_table(OUT/"event_metrics.csv",rows)
    write_table(OUT/"benchmark_metrics.csv",times)
    save_json(OUT/"manifest.json",{"phase":2,"primary":primary,"tuning_event":config["tune"],
                                   "events":events,"hashes":hashes,"threads":1,
                                   "assignment_hashes":assignments,"figure_hashes":figures})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["tune","evaluate","infer"])
    parser.add_argument("--graph-exe",required=True,type=Path)
    parser.add_argument("--assembly-exe",required=True,type=Path)
    parser.add_argument("--models",type=Path,default=PHASE1_MODELS)
    parser.add_argument("--hits",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    config,phase1,hashes=settings(args.graph_exe,args.assembly_exe,args.models)
    log(f"Phase 2 {args.mode} config={hashes['config']} protocol={hashes['protocol']}")
    if args.mode=="infer":
        if args.hits is None or args.output is None:
            parser.error("infer requires --hits and --output")
        point=json.loads(SETTINGS.read_text())
        if point["hashes"]!=hashes:
            raise ValueError("frozen operating point provenance differs")
        _,_,_,products,timing=infer(args.hits,args.output,args.graph_exe,args.assembly_exe,
                                    config,phase1,[tuple(point["primary"])])
        save_json(args.output/"manifest.json",{"primary":point["primary"],"hashes":hashes,"timing":timing,
                                             "assignments":[{"filename":p["path"].name,"sha256":p["sha256"],
                                                             "diagnostics":p["diagnostics"]}
                                                            for p in products]})
        return
    archive_record=json.loads(ACQUISITION.read_text())
    expected=next(a["sha256"] for a in archive_record["archives"] if a["filename"]==ARCHIVE.name)
    if sha256(ARCHIVE)!=expected:
        raise ValueError("unexpected sample archive")
    try:
        (tune if args.mode=="tune" else evaluate)(config,phase1,hashes,args.graph_exe,args.assembly_exe)
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
        log(f"INCOMPLETE {args.mode}: {type(error).__name__}: {error}")
        raise


if __name__=="__main__":
    main()
