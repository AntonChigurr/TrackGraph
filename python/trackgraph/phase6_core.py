"""Bounded event-local context scoring, seeding and track selection."""
from time import perf_counter

import numpy as np

from .phase3_opt import greedy,repair
from .phase4_candidates import outgoing
from .phase4_models import context_features
from .phase5_alloc import predict


class Context:
    """One immutable directed graph and preprocessing/model instance."""
    def __init__(self,nodes,edges,margin,table,score,cache_bytes,limit):
        self.nodes,self.edges,self.margin,self.table=nodes,edges,margin,table
        self.score,self.limit=score,limit
        self.logical=self.unique=self.hits=0
        self.score_ms=self.feature_ms=self.cache_ms=0.
        needed=len(edges)*table.shape[1]*np.dtype(np.float64).itemsize
        self.cache=np.full((len(edges),table.shape[1]),np.nan) if 0<needed<=cache_bytes else None

    def values(self,previous,width):
        rights=self.table[self.edges[previous,1],:width]
        row,slot=np.nonzero(rights>=0)
        left=previous[row]
        self.logical+=len(row)
        if self.logical>self.limit:
            raise RuntimeError("logical context cap exceeded")
        start=perf_counter()
        if self.cache is None:
            todo=np.arange(len(row))
            inverse=None
            output=np.empty(len(row))
        else:
            output=self.cache[left,slot].copy()
            missing=np.flatnonzero(np.isnan(output))
            key=left[missing].astype(np.int64)*self.table.shape[1]+slot[missing]
            _,first,inverse=np.unique(key,return_index=True,return_inverse=True)
            todo=missing[first]
            self.hits+=len(row)-len(todo)
        self.cache_ms+=(perf_counter()-start)*1000
        self.unique+=len(todo)
        computed=np.empty(len(todo))
        for offset in range(0,len(todo),4096):
            loc=todo[offset:offset+4096]
            right=rights[row[loc],slot[loc]]
            prev=left[loc]
            start=perf_counter()
            points=np.column_stack((self.edges[prev],self.edges[right,1]))
            x=context_features(self.nodes,points,self.margin[prev],self.margin[right])
            self.feature_ms+=(perf_counter()-start)*1000
            start=perf_counter()
            computed[offset:offset+len(loc)]=self.score(x)
            self.score_ms+=(perf_counter()-start)*1000
        start=perf_counter()
        if self.cache is None:
            output[:]=computed
        else:
            self.cache[left[todo],slot[todo]]=computed
            output[missing]=computed[inverse]
        result=np.full(rights.shape,-np.inf)
        result[row,slot]=output
        self.cache_ms+=(perf_counter()-start)*1000
        return rights,result

    def counters(self):
        return {"context_requests":self.logical,"context_executed":self.unique,
                "cache_hits":self.hits,"cache_bytes":0 if self.cache is None else self.cache.nbytes,
                "context_feature_ms":self.feature_ms,"context_score_ms":self.score_ms,"cache_ms":self.cache_ms}


def seed_features(ctx,proposed,width):
    ids=proposed[proposed>=0]
    _,values=ctx.values(ids,width)
    b=values.max(axis=1)
    b=np.where(np.isfinite(b),np.clip(b,-5,5),-5.)
    u,v=ctx.edges[ids].T
    n=ctx.nodes
    r=np.hypot(n["x"],n["y"])
    phi=np.arctan2(n["y"],n["x"])
    features=np.column_stack((ctx.margin[ids],b,r[v]-r[u],n["z"][v]-n["z"][u],
                              np.sin(phi[v]-phi[u]),n["rank"][u],
                              np.count_nonzero(np.isfinite(values),axis=1)))
    return ids,features


def seed(ctx,kind,cfg,weights):
    base=ctx.margin
    if kind=="base":
        return ctx.table[:,:3],base
    proposed=ctx.table[:,:cfg["seed_candidates"]]
    ids,x=seed_features(ctx,proposed,cfg["seed_lookahead"])
    values=base.copy()
    if kind=="learned":
        values[ids]=predict(x,weights)
    elif kind=="geometry":
        values[ids]+=.25*np.clip(x[:,1],-1,2)
    else:
        values[ids]+=.35/(1.+np.exp(-x[:,1]))
    # Compare only the same top-four start shortlist and use target row as tie-break.
    ranking=np.full(proposed.shape,-np.inf)
    mask=proposed>=0
    ranking[mask]=values[proposed[mask]]
    target=np.full(proposed.shape,np.iinfo(np.int32).max,np.int64)
    target[mask]=ctx.edges[proposed[mask],1]
    keep=np.lexsort((target,-ranking),axis=1)[:,:3]
    return np.take_along_axis(proposed,keep,axis=1),values


def generate(ctx,starts,cfg):
    prev=starts[starts>=0]
    paths=np.full((len(prev),4),-1,np.int32)
    paths[:,:2]=ctx.edges[prev]
    total=ctx.margin[prev]
    blocks,weights=[paths],[total]
    count=len(prev)
    if count>cfg["candidate_limit"]:
        raise RuntimeError("candidate cap exceeded")
    for depth in (2,3):
        rights,values=ctx.values(prev,ctx.table.shape[1])
        target=np.where(rights>=0,ctx.edges[np.maximum(rights,0),1],np.iinfo(np.int32).max) if rights.size else rights
        order=np.lexsort((target,-values),axis=1)[:,:3]
        selected=np.take_along_axis(rights,order,axis=1)
        row,col=np.nonzero(selected>=0)
        count+=len(row)
        if count>cfg["candidate_limit"]:
            raise RuntimeError("candidate cap exceeded")
        prev=selected[row,col]
        paths=paths[row].copy()
        paths[:,depth]=ctx.edges[prev,1]
        total=total[row]+ctx.margin[prev]
        blocks.append(paths)
        weights.append(total)
    return np.concatenate(blocks),np.concatenate(weights)


def track_features(paths,total,physical,utility,n):
    length=(paths>=0).sum(1)
    degree=np.bincount(paths[paths>=0],minlength=n)
    competition=np.log1p(np.where(paths>=0,degree[np.maximum(paths,0)],0)).sum(1)/length
    return np.column_stack((length,total/(length-1),utility,physical,competition))


def multipass(paths,utility,confidence,n,threshold,repair_options,first_confidence=.65):
    length=(paths>=0).sum(1)
    value=utility.copy()
    value[(length==2)&(value<=threshold)]=0
    early=(length>=3)&(confidence>=first_confidence)
    initial,_=greedy(paths,np.where(early,value,0),n)
    owned=np.zeros(n+1,bool)
    owned[paths[initial][paths[initial]>=0]]=True
    available=~owned[np.where(paths<0,n,paths)].any(1)
    recovery,_=greedy(paths,np.where(available,value,0),n)
    selected=initial|recovery
    if repair_options:
        owner=np.full(n,-1,np.int32)
        rows,cols=np.nonzero((paths>=0)&selected[:,None])
        owner[paths[rows,cols]]=rows
        selected,_=repair(paths,value,selected,owner,1,repair_options)
    return selected,initial
