"""Sparse optional-flow and conflict-packing references."""
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


@dataclass
class Arc:
    target: int
    reverse: int
    capacity: int
    cost: int


def flow(n, links, utilities, penalty):
    if not 0 <= n <= 80 or not isinstance(penalty,int) or not 0 < penalty < 10**9:
        raise ValueError("invalid bounded flow size or penalty")
    if len(links)!=len(utilities) or any(not 0<int(x)<10**9 or x!=int(x) for x in utilities):
        raise ValueError("invalid flow costs")
    if (len(set(map(tuple,links)))!=len(links) or
        any(not 0<=a<b<n for a,b in links)):
        raise ValueError("flow requires an ordered simple DAG")
    source,sink=2*n,2*n+1
    network=[[] for _ in range(2*n+2)]

    def add(a,b,cost):
        idx=len(network[a])
        network[a].append(Arc(b,len(network[b]),1,cost))
        network[b].append(Arc(a,idx,0,-cost))
        return network[a][-1]

    for node in range(n):
        add(source,2*node,penalty//2)
        add(2*node,2*node+1,0)
        add(2*node+1,sink,penalty-penalty//2)
    arcs=[add(2*a+1,2*b,-int(u)) for (a,b),u in zip(links,utilities,strict=True)]
    total,iterations=0,0
    for _ in range(n):
        distances=[None]*len(network)
        culprit=[None]*len(network)
        distances[source]=0
        # Bellman–Ford on the bounded residual network. Strict updates
        # keep equal-cost extraction deterministic.
        for _ in range(len(network)-1):
            changed=False
            for a,items in enumerate(network):
                if distances[a] is None:
                    continue
                for i,arc in enumerate(items):
                    if not arc.capacity:
                        continue
                    d=distances[a]+arc.cost
                    b=arc.target
                    if distances[b] is None or d<distances[b]:
                        distances[b],culprit[b]=d,(a,i)
                        changed=True
            if not changed:
                break
        if distances[sink] is None or distances[sink]>=0:
            break
        b=sink
        visited=set()
        while b!=source:
            if b in visited:
                raise RuntimeError("invalid cyclic residual predecessor")
            visited.add(b)
            a,i=culprit[b]
            arc=network[a][i]
            arc.capacity=0
            network[b][arc.reverse].capacity=1
            b=a
        total-=distances[sink]
        iterations+=1

    following={int(a):int(b) for (a,b),arc in zip(links,arcs,strict=True) if not arc.capacity}
    incoming=set(following.values())
    paths=[]
    for a in sorted(following.keys()-incoming):
        path=[a]
        while path[-1] in following:
            path.append(following[path[-1]])
        paths.append(path)
    weights={tuple(edge):int(u) for edge,u in zip(links,utilities,strict=True)}
    if total!=sum(sum(weights[a,b] for a,b in zip(p,p[1:]))-penalty for p in paths):
        raise RuntimeError("flow objective and extracted tracks differ")
    return paths,total,iterations


def incidence(paths,nodes):
    ids,positions=np.nonzero(paths>=0)
    return paths[ids,positions],ids


def greedy(paths,utility,n):
    active=np.zeros(len(paths),dtype=bool)
    owner=np.full(n,-1,dtype=np.int32)
    for i in np.argsort(-utility,kind="stable"):
        if utility[i]<=0:
            break
        hits=paths[i,paths[i]>=0]
        if np.all(owner[hits]<0):
            owner[hits]=i
            active[i]=True
    return active,owner


def repair(paths,utility,active,owner,passes,options):
    active,owner=active.copy(),owner.copy()
    one_for_two,two_for_one=0,0
    positive=np.argsort(-utility,kind="stable")
    positive=positive[utility[positive]>0]
    safe=np.where(paths>=0,paths,len(owner))
    for _ in range(passes):
        occupied=np.r_[owner,-1][safe]
        conflicts=[[] for _ in range(len(paths))]
        for i in positive:
            if active[i]:
                continue
            values=occupied[i]
            occupied_ids={int(x) for x in values if x>=0}
            if len(occupied_ids)==2:
                actual={int(owner[a]) for a in paths[i] if a>=0 and owner[a]>=0}
                if len(actual)==2 and utility[i]>sum(utility[k] for k in actual)+1e-9:
                    for j in actual:
                        active[j]=False
                        owner[paths[j,paths[j]>=0]]=-1
                    active[i]=True
                    owner[paths[i,paths[i]>=0]]=i
                    two_for_one+=1
            elif len(occupied_ids)==1:
                k=next(iter(occupied_ids))
                if len(conflicts[k])<options:
                    conflicts[k].append(i)
        for k in np.flatnonzero(active):
            if len(conflicts[k])<2:
                continue
            best=None
            best_gain=1e-9
            for position,i in enumerate(conflicts[k]):
                hi={int(h) for h in paths[i] if h>=0}
                if any(owner[h] not in (-1,k) for h in hi):
                    continue
                for j in conflicts[k][position+1:]:
                    hj={int(h) for h in paths[j] if h>=0}
                    gain=utility[i]+utility[j]-utility[k]
                    if gain>best_gain and not hi&hj and all(owner[h] in (-1,k) for h in hj):
                        best,best_gain=(i,j),gain
            if best is not None:
                active[k]=False
                owner[paths[k,paths[k]>=0]]=-1
                for i in best:
                    active[i]=True
                    owner[paths[i,paths[i]>=0]]=i
                one_for_two+=1
    return active,{"one_for_two":one_for_two,"two_for_one":two_for_one}


def validate_packing(paths,selection,n):
    if len(selection)!=len(paths):
        raise ValueError("invalid selection size")
    hits=paths[selection]
    hits=hits[hits>=0]
    if (len(hits) and (hits.max()>=n or len(np.unique(hits))!=len(hits))):
        raise ValueError("infeasible hit-sharing collection")


def pack_exact(paths,utility,n,max_candidates,time_limit):
    if len(paths)>max_candidates:
        return None,"resource_limited",None
    if not len(paths):
        return np.zeros(0,dtype=bool),"optimal",0.
    hit,candidate=incidence(paths,n)
    matrix=coo_matrix((np.ones(len(hit)),(hit,candidate)),shape=(n,len(paths))).tocsc()
    result=milp(-utility,integrality=np.ones(len(paths)),bounds=Bounds(0,1),
                constraints=LinearConstraint(matrix,0,1),options={"time_limit":time_limit,"mip_rel_gap":0.})
    status="optimal" if result.status==0 else "feasible_unproven" if result.x is not None else "resource_limited"
    if result.x is None:
        return None,status,None
    chosen=result.x>.5
    validate_packing(paths,chosen,n)
    return chosen,status,float(utility[chosen].sum())
