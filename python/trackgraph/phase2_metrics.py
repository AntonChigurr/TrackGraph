"""Independent barrel truth joins, matching and oracle diagnostics."""
import numpy as np
import pandas as pd

def ratio(a,b):
    return float(a/b) if b else None


def aligned(rows,key,hit_ids):
    ids=rows[key].to_numpy()
    order=np.argsort(ids)
    positions=np.searchsorted(ids[order],hit_ids)
    if len(np.unique(ids))!=len(ids) or np.any(positions>=len(ids)) or not np.array_equal(ids[order[positions]],hit_ids):
        raise ValueError("unknown or duplicate hit ID")
    return order[positions]


class BarrelTruth:
    def __init__(self,nodes,directory,event):
        self.nodes=nodes
        rows=pd.read_csv(directory/f"{event}-truth.csv",usecols=["hit_id","particle_id","weight"],
                         dtype={"hit_id":"uint64","particle_id":"uint64"})
        particles=pd.read_csv(directory/f"{event}-particles.csv",
                              usecols=["particle_id","px","py","pz","vx","vy"],dtype={"particle_id":"uint64"})
        index=aligned(rows,"hit_id",nodes["id"])
        if len(index)!=len(rows):
            raise ValueError("hit and truth populations differ")
        raw=rows.particle_id.to_numpy()[index]
        keys=particles.particle_id.to_numpy()
        mapping={int(pid):i+1 for i,pid in enumerate(keys)}
        if len(mapping)!=len(keys) or 0 in mapping:
            raise ValueError("invalid particle IDs")
        self.uid=np.array([mapping[int(v)] if v else 0 for v in raw],dtype=np.int32)
        self.weight=rows.weight.to_numpy()[index]
        self.ranks=nodes["rank"]
        self.selected=self.ranks>=0
        if not np.isfinite(self.weight).all() or np.any(self.weight<0) or np.any(self.weight[self.uid==0]!=0):
            raise ValueError("invalid TrackML weights")
        self.by_rank=np.zeros((len(mapping)+1,4),dtype=np.int64)
        np.add.at(self.by_rank,(self.uid[self.selected], self.ranks[self.selected]),1)
        self.counts=self.by_rank.sum(axis=1)
        self.eligible=self.counts>=2
        self.eligible[0]=False
        self.required=np.maximum(2,self.counts//2+1)
        pt=np.r_[0,np.hypot(particles.px,particles.py)]
        pz=np.r_[0,particles.pz]
        eta=np.full(len(pt),np.inf)
        eta[pt>0]=np.abs(np.arcsinh(pz[pt>0]/pt[pt>0]))
        displacement=np.r_[0,np.hypot(particles.vx,particles.vy)]
        self.strata={
            "two_hits":self.counts==2,"three_hits":self.counts==3,
            "four_layers":np.all(self.by_rank>0,axis=1),
            "pt_lt_0.5":pt<.5,"pt_0.5_to_2":(pt>=.5)&(pt<2),"pt_ge_2":pt>=2,
            "abs_eta_lt_1":eta<1,"abs_eta_1_to_2":(eta>=1)&(eta<2),"abs_eta_ge_2":eta>=2,
            "displaced_r_ge_2mm":displacement>=2,"displaced_r_lt_2mm":displacement<2,
        }

    def edge_labels(self,edges):
        source,target=edges.T
        return (self.uid[source]!=0)&(self.uid[source]==self.uid[target])

    def topology_oracle(self):
        longest=np.zeros(len(self.counts),dtype=np.int32)
        run=np.zeros_like(longest)
        for column in self.by_rank.T:
            run=np.where(column>0,run+1,0)
            longest=np.maximum(longest,run)
        return self.eligible&(longest>=self.required)

    def edge_oracle(self,true_edges):
        length=np.ones(len(self.uid),dtype=np.int8)
        edge_ranks=self.ranks[true_edges[:,0]]
        for rank in range(3):
            a,b=true_edges[edge_ranks==rank].T
            np.maximum.at(length,b,length[a]+1)
        longest=np.zeros(len(self.counts),dtype=np.int8)
        np.maximum.at(longest,self.uid[self.selected],length[self.selected])
        return self.eligible&(longest>=self.required)

    def assignments(self,path):
        table=pd.read_csv(path,dtype={"hit_id":"uint64","track_id":"int64"})
        out=np.zeros(len(self.uid),dtype=np.int64)
        if len(table):
            positions=aligned(pd.DataFrame({"hit_id":self.nodes["id"]}),"hit_id",table.hit_id.to_numpy())
            if (len(np.unique(positions))!=len(positions) or not np.all(self.selected[positions])
                or np.any(table.track_id<=0) or table.track_id.max()>len(positions)):
                raise ValueError("invalid assignment")
            out[positions]=table.track_id
            observed=np.bincount(table.track_id)
            if np.any(observed[1:]<2) or not np.array_equal(observed[table.track_id],table.track_hits):
                raise ValueError("invalid track lengths or missing track IDs")
            if not np.array_equal(table.layer,2+2*self.ranks[positions]):
                raise ValueError("assignment layer mismatch")
        return out

    def evaluate(self,assignment):
        ids=self.uid[self.selected]
        tracks=assignment[self.selected]
        weights=self.weight[self.selected]
        metrics,detail=match(tracks,ids,self.counts,weights,self.eligible)
        matched=detail["matched"]
        metrics["strata"]={name:{"eligible":int(np.count_nonzero(mask&self.eligible)),
                                  "matched":int(np.count_nonzero(mask&matched)),
                                  "efficiency":ratio(np.count_nonzero(mask&matched),np.count_nonzero(mask&self.eligible))}
                           for name,mask in self.strata.items()}
        return metrics,detail


def match(tracks,pids,counts,weights,eligible):
    """Sparse track/particle contingency, with explicit unassigned ID zero."""
    sizes=np.bincount(tracks)
    n=max(0,len(sizes)-1)
    length_hist=np.bincount(sizes[1:]).tolist()
    assigned=tracks>0
    real=assigned&(pids>0)
    stride=len(counts)
    observed, overlap=np.unique(tracks[real]*stride+pids[real],return_counts=True)
    track=observed//stride
    particle=observed%stride
    track_major=2*overlap>sizes[track]
    good=track_major&(2*overlap>counts[particle])&eligible[particle]
    good_tracks=np.zeros(n+1,dtype=bool)
    good_tracks[track[good]]=True
    matched=np.zeros(stride,dtype=bool)
    matched[particle[good]]=True
    winners=np.zeros(n+1,dtype=np.int64)
    winners[track[good]]=particle[good]
    good_hits=real&(winners[tracks]==pids)
    contributions=np.bincount(track,minlength=n+1)
    occurrences=np.bincount(particle,minlength=stride)
    major_counts=np.bincount(particle[track_major&eligible[particle]],minlength=stride)
    duplicates=int(np.maximum(major_counts-1,0).sum())
    merged=int(np.count_nonzero(contributions[1:]>=2))
    fragmented=int(np.count_nonzero(eligible&(occurrences>=2)))
    assigned_per_particle=np.bincount(pids[real],minlength=stride)
    return {
        "tracks":n,"matched_particles":int(matched.sum()),"eligible_particles":int(eligible.sum()),
        "efficiency":ratio(matched.sum(),eligible.sum()),"fake_tracks":n-int(matched.sum()),
        "fake_rate":ratio(n-matched.sum(),n),"duplicate_tracks":duplicates,"duplicate_rate":ratio(duplicates,n),
        "track_purity":float(np.mean(overlap[good]/sizes[track[good]])) if good.any() else None,
        "track_completeness":float(np.mean(overlap[good]/counts[particle[good]])) if good.any() else None,
        "merge_tracks":merged,"merge_rate":ratio(merged,n),"fragmented_particles":fragmented,
        "fragmentation_rate":ratio(fragmented,eligible.sum()),"assigned_hits":int(assigned.sum()),
        "unassigned_hits":int((~assigned).sum()),"unassigned_particles":int(np.count_nonzero(eligible&(assigned_per_particle==0))),
        "hit_coverage":ratio(assigned.sum(),len(tracks)),"assigned_noise":int(np.count_nonzero(assigned&(pids==0))),
        "barrel_score":ratio(weights[good_hits].sum(),weights.sum()),"barrel_weight":float(weights.sum()),
        "length_histogram":{str(i):v for i,v in enumerate(length_hist) if v},
    }, {"matched":matched,"good_tracks":good_tracks,"merges":np.flatnonzero(contributions>=2),
         "fragmented":np.flatnonzero(eligible&(occurrences>=2)), "winning_particle":winners}
