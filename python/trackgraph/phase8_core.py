"""Full-prefix compatibility and bounded pixel candidate handling."""
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from .phase7_core import context_geometry,picks,shortlist,triplets


def prefix_residual(xyz,target,rank):
    """Circle/line model and longitudinal residual over accumulated transverse arc."""
    local=xyz[:,:,:2]-xyz[:,:1,:2]
    tx=target[:,:2]-xyz[:,0,:2]
    x,y=local.transpose(2,0,1)
    q=x*x+y*y
    xx=(x*x).sum(1)
    yy=(y*y).sum(1)
    xy=(x*y).sum(1)
    b=(x*q).sum(1)*.5
    c=(y*q).sum(1)*.5
    det=xx*yy-xy*xy
    chord=np.diff(local,axis=1)
    travel=np.linalg.norm(chord,axis=2)
    far=local[:,-1]
    scale=np.linalg.norm(far,axis=1)
    valid=det>1e-6*np.maximum(1.,(xx+yy)**2)
    cx=np.divide(b*yy-c*xy,det,out=np.zeros(len(det)),where=valid)
    cy=np.divide(c*xx-b*xy,det,out=np.zeros(len(det)),where=valid)
    center=np.column_stack((cx,cy))
    radius=np.hypot(cx,cy)
    valid&=radius>1.
    line=np.abs(far[:,0]*tx[:,1]-far[:,1]*tx[:,0])/np.maximum(scale,1e-6)
    displacement=np.linalg.norm(tx-far,axis=1)
    radial=np.abs(np.linalg.norm(tx-center,axis=1)-radius)
    transverse=np.where(valid,radial,line)
    def arc(d):
        rr=np.maximum(radius,1.)[:,None]
        return np.where(valid[:,None],2*rr*np.arcsin(np.minimum(d/(2*rr),.999999)),d)
    chain=np.column_stack((np.zeros(len(det)),np.cumsum(arc(travel),axis=1)))
    step=arc(displacement[:,None])[:,0]
    along=chain[:,-1]+step
    z=xyz[:,:,2]
    centered=chain-chain.mean(1)[:,None]
    var=(centered**2).sum(1)
    slope=np.divide((centered*z).sum(1),var,out=np.zeros(len(det)),where=var>1e-10)
    pred=z.mean(1)+slope*(along-chain.mean(1))
    longitudinal=np.abs(target[:,2]-pred)
    endcap=rank>=4
    delta=np.linalg.norm(target-xyz[:,-1],axis=1)
    transverse_norm=transverse/(1.2+.025*delta+.45*endcap)
    longitudinal_norm=longitudinal/(2.+.050*delta+1.5*endcap)
    reverse=((tx-far)*chord[:,-1]).sum(1)<0
    return np.hypot(transverse_norm,longitudinal_norm)+reverse*.8+(scale<1e-5)*4.


def following(nodes,edges,probs,cfg,phase,beam):
    start=perf_counter()
    table=shortlist(edges,probs,len(nodes),cfg["continuation_shortlist"])
    xyz=np.column_stack((nodes["x"],nodes["y"],nodes["z"]))
    seed_ids=table[table>=0]
    best=np.full(len(seed_ids),-2.)
    work=0
    for i in range(0,len(seed_ids),12000):
        row,_,_,x=triplets(nodes,edges,probs,seed_ids[i:i+12000],table[:,:2])
        np.maximum.at(best,i+row,context_geometry(x))
        work+=len(x)
        if work>phase["max_contexts"]:
            raise RuntimeError("context budget exceeded")
    choose=picks(edges[seed_ids,0],seed_ids,probs[seed_ids]+.30*best,edges,cfg["seed_fanout"])
    previous=seed_ids[choose]
    path=np.full((len(previous),cfg["max_length"]),-1,np.int32)
    path[:,:2]=edges[previous,:2]
    total=.8*np.sqrt(probs[previous])
    roots=np.arange(len(previous))
    blocks,weights=[path],[total]
    count=len(path)
    alternatives=0
    if count>phase["max_candidates"]:
        raise RuntimeError("candidate budget exceeded")
    seed_ms=(perf_counter()-start)*1000
    fit_ms=0.
    for depth in range(2,cfg["max_length"]):
        children=[]
        for i in range(0,len(previous),9000):
            row,right,h,x=triplets(nodes,edges,probs,previous[i:i+9000],table)
            work+=len(x)
            if work>phase["max_contexts"]:
                raise RuntimeError("context budget exceeded")
            shape=context_geometry(x)
            residual=np.zeros(len(row))
            if depth>=3:
                stamp=perf_counter()
                residual=prefix_residual(xyz[path[i+row,:depth]],xyz[h[:,2]],nodes["rank"][h[:,2]])
                fit_ms+=(perf_counter()-stamp)*1000
            priority=probs[right]+.38*shape-.28*np.log1p(residual)
            k=picks(row,right,priority,edges,beam)
            k=k[(shape[k]>-2.5)&(residual[k]<7.)]
            children.append((i+row[k],right[k],shape[k],residual[k],priority[k]))
        if not children:
            break
        row,right,shape,residual,priority=(np.concatenate(k) for k in zip(*children,strict=True))
        if not len(row):
            break
        candidates=total[row]+.65*np.sqrt(probs[right])+.34+.40*shape-.17*np.log1p(residual)
        root=roots[row]
        order=np.lexsort((edges[right,1],row,-candidates,root))
        group=root[order]
        boundaries=np.r_[0,np.flatnonzero(group[:-1]!=group[1:])+1]
        position=np.arange(len(order))-np.repeat(boundaries,np.diff(np.r_[boundaries,len(order)]))
        keep=order[position<beam]
        alternatives+=len(order)-len(keep)
        # Same survivor ceiling at each depth for all widths.
        keep=keep[np.argsort(-candidates[keep],kind="stable")[:len(blocks[0])]]
        count+=len(keep)
        if count>phase["max_candidates"]:
            raise RuntimeError("candidate budget exceeded")
        path=path[row[keep]].copy()
        previous=right[keep]
        path[:,depth]=edges[previous,1]
        roots=root[keep]
        total=candidates[keep]
        blocks.append(path)
        weights.append(total)
    paths=np.concatenate(blocks)
    utility=np.concatenate(weights)-np.where(paths[:,2]<0,.65,.12)
    return paths,utility,{"contexts":work,"seed_count":len(blocks[0]),"pruned_branches":alternatives,
                          "seed_ms":seed_ms,"prefix_fit_ms":fit_ms}


def stitches(nodes,paths,score,pairs,phase):
    """Sparse endpoint proposals, strict direction and full-prefix compatibility."""
    n=len(paths)
    if not n:
        return np.empty((0,paths.shape[1]),np.int32),np.empty(0),np.empty((0,2),int)
    size=(paths>=0).sum(1)
    xyz=np.column_stack((nodes["x"],nodes["y"],nodes["z"]))
    tail=paths[np.arange(n),size-1]
    starts=paths[:,0]
    endrank=nodes["rank"][tail]
    firstrank=nodes["rank"][starts]
    tree=cKDTree(xyz[starts])
    _,near=tree.query(xyz[tail],k=min(phase["stitch_neighbors"],n),distance_upper_bound=phase["stitch_distance_mm"],workers=1)
    near=np.asarray(near).reshape(n,-1)
    a,j=np.nonzero(near<n)
    b=near[a,j]
    allowed={(int(u),int(v)) for u,v,*_ in pairs}
    valid=np.array([(int(endrank[i]),int(firstrank[k])) in allowed for i,k in zip(a,b,strict=True)],bool)
    use=valid&(size[a]+size[b]<=paths.shape[1])&(a!=b)
    a,b=a[use],b[use]
    if len(a)>phase["max_stitch_pairs"]:
        raise RuntimeError("stitch budget exceeded")
    merged,utilities,owners=[],[],[]
    for i,j in zip(a,b,strict=True):
        first=paths[i,:size[i]]
        second=paths[j,:size[j]]
        target=xyz[second[:2]]
        left=xyz[first]
        residual=prefix_residual(np.repeat(left[None],len(target),axis=0),target,nodes["rank"][second[:2]])
        if np.max(residual)>phase["stitch_residual"]:
            continue
        backward=prefix_residual(xyz[second[::-1]][None],xyz[first[-1:]],nodes["rank"][first[-1:]])
        if backward[0]>phase["stitch_residual"]:
            continue
        indices=np.concatenate((first,second))
        merged.append(np.pad(indices,(0,paths.shape[1]-len(indices)),constant_values=-1))
        utilities.append(score[i]+score[j]+.40-.10*(residual.mean()+backward[0]))
        owners.append((i,j))
    return np.asarray(merged,dtype=np.int32).reshape(-1,paths.shape[1]),np.asarray(utilities),np.asarray(owners,dtype=int).reshape(-1,2)


def unique_candidates(paths,utility):
    _,first,inverse=np.unique(paths,axis=0,return_index=True,return_inverse=True)
    best=np.full(len(first),-np.inf)
    np.maximum.at(best,inverse,utility)
    order=np.argsort(first,kind="stable")
    return paths[first[order]],best[order]
