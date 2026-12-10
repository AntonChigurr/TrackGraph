"""Observable features and sparse directed neural rankers."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .phase3_physics import triplet


def features(nodes, edges, score):
    x, y, z = (nodes[key] for key in ("x", "y", "z"))
    r, phi = np.hypot(x, y), np.arctan2(y, x)
    a, b = edges.T
    incoming = np.bincount(b, minlength=len(nodes))
    outgoing = np.bincount(a, minlength=len(nodes))
    node = np.column_stack((r, z, np.sin(phi), np.cos(phi), nodes["rank"],
                            np.log1p(incoming), np.log1p(outgoing))).astype(np.float32)
    dr, dz = r[b]-r[a], z[b]-z[a]
    dp = (phi[b]-phi[a]+np.pi)%(2*np.pi)-np.pi
    dr = np.maximum(dr, 1e-6)
    edge = np.column_stack((node[a], node[b], dr, dz, np.sin(dp), np.cos(dp),
                            dp/dr, dz/dr, z[a]-r[a]*dz/dr, score)).astype(np.float32)
    return node, edge


def context_features(nodes, triples, previous, outgoing):
    x, y, z = (nodes[key][triples] for key in ("x","y","z"))
    curvature, turn, slope, impact, valid, circle, *_ = triplet(x,y,z)
    chord = np.hypot(np.diff(x, axis=1), np.diff(y, axis=1))
    k = np.abs(curvature[:,None])
    arc = np.divide(2*np.arcsin(np.minimum(k*chord/2,.999999)), k,
                    out=chord.copy(), where=k>1e-8)
    return np.column_stack((np.arcsinh(curvature/.008), np.log1p(turn/.20),
                            np.log1p(slope/.045), np.log1p(impact/12),
                            ~valid, circle, arc, previous, outgoing)).astype(np.float32)


def normalize(arrays):
    """Streaming train-only moments in double precision."""
    size, total, square = 0, 0, 0
    for a in arrays:
        size += len(a)
        total = total + a.sum(0, dtype=np.float64)
        square = square + np.einsum("ij,ij->j",a,a,dtype=np.float64)
    if not size:
        raise ValueError("cannot normalize an empty training set")
    mean = total/size
    return np.array((mean, np.sqrt(np.maximum(square/size-mean**2,1e-8))),dtype=np.float32)


def dense(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs,width),nn.SiLU(),nn.Linear(width,outputs))


def aggregate(values, endpoint, n):
    sums = values.new_zeros((n,values.shape[1])).index_add(0,endpoint,values)
    counts = values.new_zeros(n).index_add(0,endpoint,values.new_ones(len(endpoint)))
    return sums/counts.clamp_min(1)[:,None]


class EdgeMLP(nn.Module):
    def __init__(self,width=24,inputs=22):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs,width),nn.SiLU(),
                                 nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))

    def forward(self,node,edge,index):
        return self.net(edge).flatten()


class Interaction(nn.Module):
    def __init__(self,width=12,rounds=2):
        super().__init__()
        self.node = nn.Linear(7,width)
        self.edge = nn.Linear(22,width)
        self.edge_update = nn.ModuleList(dense(3*width,width,width) for _ in range(rounds))
        self.node_update = nn.ModuleList(dense(3*width,width,width) for _ in range(rounds))
        self.score = nn.Linear(3*width,1)

    def forward(self,node,edge,index):
        source,target = index
        h,e = self.node(node),self.edge(edge)
        for update_edge,update_node in zip(self.edge_update,self.node_update,strict=True):
            e = e + update_edge(torch.cat((e,h[source],h[target]),dim=1))
            incoming = aggregate(e,target,len(h))
            outgoing = aggregate(e,source,len(h))
            h = h + update_node(torch.cat((h,incoming,outgoing),dim=1))
        return self.score(torch.cat((e,h[source],h[target]),dim=1)).flatten()


def model(name):
    if name in ("M3","M4"):
        return Interaction()
    if name == "M2":
        return EdgeMLP(inputs=10)
    return EdgeMLP(width=49 if name=="capacity" else 24)


def hard_negative_index(scores,source,label,limit=4):
    negative = np.flatnonzero(~label)
    rows = negative[np.lexsort((negative,-scores[negative],source[negative]))]
    origins = source[rows]
    starts = np.flatnonzero(np.r_[True,origins[1:]!=origins[:-1]]) if len(rows) else np.empty(0,int)
    rank = np.arange(len(rows))-np.repeat(starts,np.diff(np.r_[starts,len(rows)]))
    return rows[rank<limit]


def ranking_loss(scores,source,label,n):
    """Equal weight per mixed group, averaging all positive/hard-negative pairs."""
    negatives = hard_negative_index(scores.detach().cpu().numpy(),source,label)
    positives = np.flatnonzero(label)
    counts = np.bincount(source[negatives],minlength=n)
    offsets = np.cumsum(counts)-counts
    lengths = counts[source[positives]]
    starts = np.cumsum(lengths)-lengths
    p = np.repeat(positives,lengths)
    if not len(p):
        return scores.sum()*0
    j = np.arange(len(p))-np.repeat(starts,lengths)+offsets[source[p]]
    groups = source[p]
    weights = np.bincount(groups,minlength=n)[groups]
    value = F.softplus(.5+scores[negatives[j]]-scores[p])
    return (value/torch.as_tensor(weights,device=scores.device)).sum()/len(np.unique(groups))
