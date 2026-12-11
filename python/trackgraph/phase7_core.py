"""Pixel surface geometry, measured cluster features and bounded path construction."""
import numpy as np
import pandas as pd
from scipy.special import expit

from .phase4_candidates import order_edges
from .phase4_models import context_features
from .phase5_alloc import predict


def geometry(detectors):
    pixel=detectors[detectors.volume_id.isin((7,8,9))].copy()
    pixel["r"]=np.hypot(pixel.cx,pixel.cy)
    surfaces=[]
    for volume in (8,7,9):
        layers=pixel[pixel.volume_id==volume].groupby("layer_id")[["r","cz"]].median()
        order=layers.r if volume==8 else layers.cz.abs()
        for layer in order.sort_values().index:
            surfaces.append((volume,int(layer),float(layers.r[layer]),float(layers.cz[layer])))
    if [sum(v==k for v,*_ in surfaces) for k in (8,7,9)]!=[4,7,7]:
        raise ValueError("unexpected pixel topology")
    lookup={(v,l):i for i,(v,l,*_) in enumerate(surfaces)}
    pairs=[]
    for start,count,kind in ((0,4,0),(4,7,1),(11,7,1)):
        for i in range(start,start+count):
            for distance in (1,2):
                if i+distance<start+count:
                    pairs.append((i,i+distance,kind,distance-1))
    for i in range(4):
        for disk in (4,11):
            pairs.extend(((i,disk,2,0),(i,disk+1,2,1)))
    return surfaces,lookup,np.array(pairs,dtype=np.int32)


def hit_table(hits,lookup):
    frame=hits[hits.volume_id.isin((7,8,9))].reset_index(drop=True).copy()
    if frame.hit_id.duplicated().any():
        raise ValueError("duplicate pixel hit ID")
    frame["rank"]=[lookup[v,l] for v,l in zip(frame.volume_id,frame.layer_id,strict=True)]
    return frame


def cell_features(frame,cells,detectors):
    columns=["volume_id","layer_id","module_id","pitch_u","pitch_v","rot_xu","rot_yu","rot_zu",
             "rot_xv","rot_yv","rot_zv","rot_xw","rot_yw","rot_zw"]
    m=frame.merge(detectors[columns],on=columns[:3],how="left",validate="many_to_one")
    if m[columns[3:]].isna().any().any():
        raise ValueError("missing pixel module geometry")
    c=cells[cells.hit_id.isin(frame.hit_id)&np.isfinite(cells.value)&(cells.value>0)].copy()
    c=c.groupby(["hit_id","ch0","ch1"],as_index=False).value.sum()
    c["u"]=c.ch0*c.value
    c["v"]=c.ch1*c.value
    c["uu"]=c.ch0*c.u
    c["vv"]=c.ch1*c.v
    c["uv"]=c.ch0*c.v
    moment=c.groupby("hit_id")[["value","u","v","uu","vv","uv"]].sum()
    moment["n"]=c.groupby("hit_id").size()
    a=moment.reindex(frame.hit_id).fillna(0).to_numpy()
    w=np.maximum(a[:,0],1e-12)
    u,v=a[:,1]/w,a[:,2]/w
    su,sv=m.pitch_u.to_numpy(),m.pitch_v.to_numpy()
    vu=np.maximum(0,a[:,3]/w-u*u)*su**2
    vv=np.maximum(0,a[:,4]/w-v*v)*sv**2
    cov=(a[:,5]/w-u*v)*su*sv
    angle=.5*np.arctan2(2*cov,vu-vv)
    orient=m[["rot_xu","rot_yu","rot_zu"]].to_numpy()*np.cos(angle[:,None])
    orient+=m[["rot_xv","rot_yv","rot_zv"]].to_numpy()*np.sin(angle[:,None])
    valid=np.hypot(vu-vv,2*cov)>1e-10
    orient[~valid]=0.
    normal=m[["rot_xw","rot_yw","rot_zw"]].to_numpy()
    return np.column_stack((np.log1p(a[:,6]),np.log1p(a[:,0]),u*su,v*sv,
                            np.sqrt(vu),np.sqrt(vv),cov,orient,normal,(a[:,6]==0))).astype(np.float32)


def coordinates(frame):
    return frame[["x","y","z","rank"]].to_records(index=False)


def edge_features(nodes,edges,cells=None):
    a,b=edges[:,:2].T
    x,y,z=(nodes[k] for k in ("x","y","z"))
    r=np.hypot(x,y)
    eta=np.arcsinh(z/r)
    phi=np.arctan2(y,x)
    dp=(phi[b]-phi[a]+np.pi)%(2*np.pi)-np.pi
    step=np.column_stack((x[b]-x[a],y[b]-y[a],z[b]-z[a]))
    length=np.linalg.norm(step,axis=1)
    dr=r[b]-r[a]
    dz=z[b]-z[a]
    f=np.column_stack((np.abs(dp),np.abs(eta[b]-eta[a]),length,dr,dz,
                       np.abs(dp)/np.maximum(length,1),nodes["rank"][a],nodes["rank"][b],edges[:,2],
                       np.abs(z[a]-r[a]*dz/np.where(np.abs(dr)>5,dr,5))))
    if cells is None:
        return f
    unit=step/np.maximum(length,1)[:,None]
    ca,cb=cells[a],cells[b]
    align=[np.abs((unit*g[:,7:10]).sum(1)) for g in (ca,cb)]
    incidence=[np.abs((unit*g[:,10:13]).sum(1)) for g in (ca,cb)]
    # Centroid indices can strongly encode sensor position. Use width and occupancy for scoring.
    ids=[0,1,4,5,6,13]
    return np.column_stack((f,ca[:,ids],cb[:,ids],*align,*incidence))


def scores(nodes,edges,cells,model):
    return np.concatenate([predict(edge_features(nodes,edges[i:i+100000],cells),model)
                           for i in range(0,len(edges),100000)]) if len(edges) else np.empty(0)


def shortlist(edges,score,n,k):
    order,rank=order_edges(edges[:,:2],score)
    take=rank<k
    a=edges[order[take],0]
    table=np.full((n,k),-1,np.int32)
    table[a,rank[take]]=order[take]
    return table


def triplets(nodes,edges,probs,prior,table):
    children=table[edges[prior,1]]
    row,col=np.nonzero(children>=0)
    left,right=prior[row],children[row,col]
    ids=np.column_stack((edges[left,:2],edges[right,1]))
    x=context_features(nodes,ids,probs[left],probs[right])
    return row,right,ids,x


def context_geometry(x):
    return -.08*np.abs(x[:,0])-.25*x[:,1]-.90*x[:,2]-.05*x[:,3]-2*x[:,4]


def picks(row,right,priority,edges,maximum):
    order,rank=order_edges(np.column_stack((row,edges[right,1])),priority)
    return order[rank<maximum]


def construct(nodes,edges,probs,cfg,network=None):
    table=shortlist(edges,probs,len(nodes),cfg["continuation_shortlist"])
    seed_ids=table[table>=0]
    if not len(seed_ids):
        return np.empty((0,cfg["max_length"]),np.int32),np.empty(0),{"contexts":0,"seed_edges":0}
    best=np.full(len(seed_ids),-2.)
    contexts=0
    for i in range(0,len(seed_ids),16000):
        row,_,_,x=triplets(nodes,edges,probs,seed_ids[i:i+16000],table[:,:2])
        np.maximum.at(best,i+row,context_geometry(x))
        contexts+=len(x)
    chosen=picks(edges[seed_ids,0],seed_ids,probs[seed_ids]+.30*best,edges,cfg["seed_fanout"])
    previous=seed_ids[chosen]
    paths=np.full((len(previous),cfg["max_length"]),-1,np.int32)
    paths[:,:2]=edges[previous,:2]
    totals=.8*np.sqrt(probs[previous])-.11*edges[previous,2]
    blocks,weights=[paths],[totals]
    count=len(paths)
    if count>cfg["candidate_limit"]:
        raise RuntimeError("pixel candidate cap exceeded")
    for depth in range(2,cfg["max_length"]):
        all_rows,all_edges,penalties=[],[],[]
        for i in range(0,len(previous),16000):
            row,right,_,x=triplets(nodes,edges,probs,previous[i:i+16000],table)
            contexts+=len(x)
            physics=context_geometry(x)
            val=probs[right]+.38*physics-.08*edges[right,2]
            if network is not None and len(x):
                val+=.48*expit(network(x))
            keep=picks(row,right,val,edges,1)
            accepted=keep[physics[keep]>-2.5]
            all_rows.append(row[accepted]+i)
            all_edges.append(right[accepted])
            penalties.append(physics[accepted])
        if not all_rows or not any(len(r) for r in all_rows):
            break
        rows,previous,penalty=(np.concatenate(x) for x in (all_rows,all_edges,penalties))
        count+=len(rows)
        if count>cfg["candidate_limit"]:
            raise RuntimeError("pixel candidate cap exceeded")
        paths=paths[rows].copy()
        paths[:,depth]=edges[previous,1]
        totals=totals[rows]+.65*np.sqrt(probs[previous])+.29+.45*penalty-.14*edges[previous,2]
        blocks.append(paths)
        weights.append(totals)
    paths=np.concatenate(blocks)
    score=np.concatenate(weights)-np.where(paths[:,2]<0,.65,.12)
    return paths,score,{"contexts":contexts,"seed_edges":len(blocks[0]),"candidates":len(paths)}
