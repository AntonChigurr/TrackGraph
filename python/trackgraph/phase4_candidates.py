"""Deterministic bounded continuation generation and truth-independent inference."""
import numpy as np

from .phase3_physics import candidates


def order_edges(edges, scores):
    a,b = edges.T
    order = np.lexsort((b,-scores,a))
    source = a[order]
    starts = np.flatnonzero(np.r_[True,source[1:]!=source[:-1]]) if len(a) else np.empty(0,int)
    rank = np.arange(len(a))-np.repeat(starts,np.diff(np.r_[starts,len(a)]))
    return order, rank


def outgoing(edges, scores, n, k):
    order, rank = order_edges(edges,scores)
    use = rank<k
    table = np.full((n,k),-1,np.int32)
    table[edges[order[use],0],rank[use]] = order[use]
    return table


def contexts(nodes, edges, margin, table, origins, chunk=4096):
    from .phase4_models import context_features

    for start in range(0,len(origins),chunk):
        part = origins[start:start+chunk]
        following = table[edges[part,1]]
        rows,cols = np.nonzero(following>=0)
        left,right = part[rows],following[rows,cols]
        triples = np.column_stack((edges[left],edges[right,1]))
        yield start+rows,right,triples,context_features(nodes,triples,margin[left],margin[right])


def generate(nodes,edges,margin,scores,k,cfg,context=None,adaptive=False):
    if context is None and not adaptive and scores is margin:
        paths,totals = candidates(edges,margin,len(nodes),k,cfg["candidate_limit"])
        return paths,totals,len(paths),0
    table = outgoing(edges,scores,len(nodes),cfg["preliminary_k"] if context else k+1)
    initial = table[:,:k].copy()
    if adaptive:
        valid = np.flatnonzero(table[:,k]>=0)
        gap = scores[table[valid,0]]-scores[table[valid,1]]
        ordered = valid[np.argsort(gap,kind="stable")]
        count = len(ordered)//3
        if count:
            initial = np.column_stack((initial,np.full(len(nodes),-1,np.int32)))
            initial[ordered[:count],k] = table[ordered[:count],k]
            initial[ordered[-count:],k-1] = -1
        table = initial
    elif context is None:
        table = initial
    left = initial[initial>=0]
    paths = np.full((len(left),4),-1,np.int32)
    paths[:,:2] = edges[left]
    totals = margin[left]
    blocks,weights = [paths],[totals]
    size,work = len(paths),0
    if size>cfg["candidate_limit"]:
        raise RuntimeError("candidate cap exceeded")
    for length in (2,3):
        if context is None:
            next_edges = table[paths[:,length-1]]
        else:
            inspected = np.count_nonzero(table[paths[:,length-1]]>=0)
            if inspected>cfg["context_limit"]:
                raise RuntimeError("context cap exceeded")
            work += inspected
            next_edges = np.full((len(paths),k),-1,np.int32)
            for rows,right,triples,x in contexts(nodes,edges,margin,table,left):
                if not len(rows):
                    continue
                pred = context(x)
                order,rank = order_edges(np.column_stack((rows,triples[:,2])),pred)
                use = rank<k
                next_edges[rows[order[use]],rank[use]] = right[order[use]]
        rows,cols = np.nonzero(next_edges>=0)
        size += len(rows)
        if size>cfg["candidate_limit"]:
            raise RuntimeError("candidate cap exceeded")
        left = next_edges[rows,cols]
        paths = paths[rows].copy()
        paths[:,length] = edges[left,1]
        totals = totals[rows]+margin[left]
        blocks.append(paths)
        weights.append(totals)
    return np.concatenate(blocks),np.concatenate(weights),size,work
