"""Resource-bounded paths and measured-hit physical compatibility."""
import numpy as np


def candidates(edges,scores,n,fanout,limit):
    a,b=edges.T
    ranked=np.lexsort((b,-scores,a))
    ordered=a[ranked]
    starts=np.r_[0, np.flatnonzero(ordered[1:]!=ordered[:-1])+1] if len(a) else np.empty(0,dtype=np.int64)
    counts=np.diff(np.r_[starts,len(a)])
    rank=np.arange(len(a))-np.repeat(starts,counts)
    selected=ranked[rank<fanout]
    position=rank[rank<fanout]
    follow=np.full((n,fanout),-1,dtype=np.int32)
    grade=np.zeros((n,fanout),dtype=np.float64)
    follow[a[selected],position]=b[selected]
    grade[a[selected],position]=scores[selected]
    pairs=edges[selected].astype(np.int32,copy=False)
    if len(pairs)>limit:
        raise RuntimeError("candidate cap exceeded")
    paths=np.full((len(pairs),4),-1,dtype=np.int32)
    paths[:,:2]=pairs
    totals=scores[selected].copy()
    blocks=[paths]
    utilities=[totals]
    total=len(paths)
    for length in (2,3):
        last=paths[:,length-1]
        targets=follow[last]
        rows,cols=np.nonzero(targets>=0)
        total+=len(rows)
        if total>limit:
            raise RuntimeError("candidate cap exceeded")
        paths=paths[rows].copy()
        paths[:,length]=targets[rows,cols]
        totals=totals[rows]+grade[last[rows],cols]
        blocks.append(paths)
        utilities.append(totals)
    return np.concatenate(blocks),np.concatenate(utilities)


def triplet(x,y,z):
    # Local origin at the first hit reduces cancellation. Curvature stays
    # finite at collinearity; the circle centre is only defined away from it.
    first=np.stack((x[:,1]-x[:,0],y[:,1]-y[:,0]),axis=1)
    second=np.stack((x[:,2]-x[:,1],y[:,2]-y[:,1]),axis=1)
    long=first+second
    l1,l2,l3=(np.linalg.norm(p,axis=1) for p in (first,second,long))
    cross=first[:,0]*second[:,1]-first[:,1]*second[:,0]
    valid=np.minimum(np.minimum(l1,l2),l3)>1e-6
    curvature=np.divide(2*cross,l1*l2*l3,out=np.zeros_like(l1),where=valid)
    turn=np.abs(np.arctan2(cross,(first*second).sum(axis=1)))

    def arc(chord):
        arg=np.minimum(np.abs(curvature)*chord*.5,.999999)
        numerator=2*np.arcsin(arg)
        value=np.divide(numerator,np.abs(curvature),out=chord.copy(),where=np.abs(curvature)>1e-8)
        return np.maximum(value,1e-6)
    slope1=(z[:,1]-z[:,0])/arc(l1)
    slope2=(z[:,2]-z[:,1])/arc(l2)
    circle=valid&(np.abs(cross)>1e-5*l1*l2)
    denom=np.where(circle,2*cross,1)
    cx=(l1*l1*long[:,1]-l3*l3*first[:,1])/denom
    cy=(first[:,0]*l3*l3-long[:,0]*l1*l1)/denom
    impact=np.where(circle, np.abs(np.hypot(cx+x[:,0],cy+y[:,0])-np.hypot(cx,cy)),
                    np.abs(first[:,0]*y[:,0]-first[:,1]*x[:,0])/np.maximum(l1,1e-6))
    return curvature,turn,np.abs(slope2-slope1),impact,valid,circle,cx+x[:,0],cy+y[:,0]


def physics(nodes,paths):
    feature=np.zeros((len(paths),7),dtype=np.float32)
    lengths=(paths>=0).sum(axis=1)
    selected=np.flatnonzero(lengths>=3)
    if not len(selected):
        return feature
    ids=paths[selected,:3]
    x,y,z=(nodes[k][ids] for k in ("x","y","z"))
    k1,turn,dz,d0,valid,circle,cx,cy=triplet(x,y,z)
    feature[selected,0]=k1
    feature[selected,1]=turn
    feature[selected,2]=dz
    feature[selected,3]=d0
    feature[selected,4]=~valid
    four=lengths[selected]==4
    rows=selected[four]
    ids=paths[rows,1:4]
    x2,y2,z2=(nodes[k][ids] for k in ("x","y","z"))
    k2,t2,d2,d02,valid2,*_=triplet(x2,y2,z2)
    radius=np.hypot(x[four,0]-cx[four],y[four,0]-cy[four])
    residual=np.abs(np.hypot(x2[:,2]-cx[four],y2[:,2]-cy[four])-radius)
    feature[rows,1]=np.maximum(turn[four],t2)
    feature[rows,2]=np.maximum(dz[four],d2)
    feature[rows,3]=np.maximum(d0[four],d02)
    feature[rows,4]=~(valid[four]&valid2)
    feature[rows,5]=np.abs(k2-k1[four])
    feature[rows,6]=np.where(circle[four],residual,0)
    return feature


def physical_utility(paths,total,feature,strength):
    lengths=(paths>=0).sum(axis=1)
    length_prior=np.choose(lengths-2,[-.65,.25,.55])
    curvature,turn,longitudinal,impact,degenerate,change,residual=feature.T
    # Robust log penalties are proxies, not detector covariance or chi-square.
    quality=(.10*np.log1p(np.abs(curvature)/.008)+.20*np.log1p(turn/.20)
             + .85*np.log1p(longitudinal/.045)+.04*np.log1p(impact/12)
             + .65*np.log1p(change/.0006)+.50*np.log1p(residual/1.25)+3*degenerate)
    return total+length_prior-strength*quality


def pure_path_counts(n,edges):
    """Count lengths 2–4 in an already truth-only adjacent DAG."""
    source,target=edges.T
    current=np.ones(n,dtype=np.int64)
    result=[]
    for _ in range(3):
        following=np.zeros(n,dtype=np.int64)
        np.add.at(following,target,current[source])
        result.append(int(following.sum()))
        current=following
    return result
