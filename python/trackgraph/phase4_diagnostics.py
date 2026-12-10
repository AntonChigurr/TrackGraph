"""Evaluation-only continuation and candidate diagnostics."""
import numpy as np
from .phase4_candidates import order_edges
from .phase3_physics import pure_path_counts


def ranking_group(group, target, score, label, attributes=None):
    order, ranks = order_edges(np.column_stack((group,target)),score)
    groups, inverse = np.unique(group[order],return_inverse=True)
    true = label[order]
    count = np.bincount(inverse[true],minlength=len(groups))
    first = np.full(len(groups),np.inf)
    np.minimum.at(first,inverse[true],ranks[true]+1)
    masks = {"all":np.ones(len(groups),bool),"single":count==1,"multiple":count>1}
    if attributes:
        for name,values in attributes.items():
            for value in np.unique(values[groups]):
                masks[f"{name}={value}"] = values[groups]==value
    rows = []
    for name,mask in masks.items():
        active = mask&(count>0)
        positives = int(active.sum())
        ranks_present = first[active].astype(int)
        row = {"stratum":name,"groups":int(mask.sum()),"positive_groups":positives,
               "no_true_fraction":float(np.mean(count[mask]==0)) if mask.any() else None,
               "mrr":float(np.mean(1/first[active])) if positives else None,
               "rank_histogram":np.bincount(np.minimum(ranks_present,21),minlength=22)[1:].tolist()}
        for k in (1,3,5,10):
            hits = np.bincount(inverse[true&(ranks<k)],minlength=len(groups))
            row[f"recall_{k}"] = float(np.mean(first[active]<=k)) if positives else None
            row[f"positive_fraction_{k}"] = float(np.mean(hits[active]/count[active])) if positives else None
        rows.append(row)
    return rows


def coverage(truth,paths,utility):
    lengths = (paths>=0).sum(1)
    uid = truth.uid[paths[:,0]]
    pure = (uid!=0)&np.all((paths<0)|(truth.uid[np.maximum(paths,0)]==uid[:,None]),axis=1)
    sufficient = pure&(lengths>=truth.required[uid])
    return {"pure_paths":[int(np.count_nonzero(pure&(lengths==k))) for k in (2,3,4)],
            "pool_particles":len(np.unique(uid[sufficient])),
            "positive_pool_particles":len(np.unique(uid[sufficient&(utility>0)]))}


def input_coverage(truth,edges):
    labels = truth.edge_labels(edges)
    good = edges[labels]
    return {"true_edges":int(labels.sum()),"oracle_particles":int(truth.edge_oracle(good).sum()),
            "pure_paths":pure_path_counts(len(truth.uid),good)}
