"""Observable residual models and deterministic prefix-constrained allocation."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .phase4_candidates import order_edges


def allocate(priority, groups, target, budget):
    """Choose a prefix of each ranked alternative list and enforce total unit cost."""
    if budget<0 or not np.isfinite(priority).all():
        raise ValueError("invalid expansion budget or priority")
    order,rank=order_edges(np.column_stack((groups,target)),priority)
    # Sorting by score and rank makes a selected alternative imply its earlier alternatives.
    chosen=np.lexsort((target[order],groups[order],rank,-priority[order]))[:budget]
    return order[chosen]


def exact_marginals(gains,costs,budget):
    """Exhaustive reference for small independent prefix problems."""
    from itertools import product
    if budget<0 or len(gains)!=len(costs) or any(
        len(g)!=len(c) or any(v<=0 or not np.isfinite(v) for v in c)
        for g,c in zip(gains,costs,strict=True)
    ):
        raise ValueError("invalid costs")
    best=(0.,tuple(0 for _ in gains))
    for allocation in product(*(range(len(g)+1) for g in gains)):
        cost=sum(sum(c[:k]) for c,k in zip(costs,allocation,strict=True))
        if cost<=budget:
            value=sum(sum(g[:k]) for g,k in zip(gains,allocation,strict=True))
            best=max(best,(value,allocation))
    return best


def residuals(x):
    # Transverse curvature, turning, longitudinal mismatch and impact proxy.
    return x[:,:4].astype(float,copy=False)


def covariance_fit(x,cell,shrinkage):
    fits={}
    for key in [-1,*range(8)]:
        v=x if key==-1 else x[cell==key]
        if len(v)<10:
            continue
        med=np.median(v,axis=0)
        scale=np.maximum(1.4826*np.median(np.abs(v-med),axis=0),.01)
        z=np.clip((v-med)/scale,-5,5)
        cov=np.cov(z,rowvar=False)
        shrunk=(1-shrinkage)*cov+shrinkage*np.diag(np.diag(cov))+.05*np.eye(x.shape[1])
        fits[str(key)]=[med.tolist(),scale.tolist(),np.linalg.inv(shrunk).tolist()]
    if "-1" not in fits:
        raise ValueError("insufficient training residuals")
    return fits


def distance(x,cell,fits):
    values=np.empty(len(x))
    for key in np.unique(cell):
        use=cell==key
        center,scale,precision=fits.get(str(key),fits["-1"])
        z=(x[use]-center)/scale
        values[use]=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",z,precision,z)))
    return values


def predictors(x,d,count,layer):
    return np.column_stack((x[:,:6],np.abs(x[:,6]-x[:,7])/30,x[:,-2:],
                            np.log1p(d),np.log1p(count),layer))


def fit_logistic(x,y,ridge):
    center=x.mean(0)
    scale=np.maximum(x.std(0),.001)
    norm=np.column_stack((np.ones(len(x)),np.clip((x-center)/scale,-10,10)))
    weights=np.where(y>0,8.,1.)
    def loss(beta):
        s=norm@beta
        value=np.mean(weights*(np.logaddexp(0,s)-y*s))+.5*ridge*np.dot(beta[1:],beta[1:])
        regularization=np.r_[0.,ridge*beta[1:]]
        grad=(norm.T@(weights*(expit(s)-y)))/len(y)+regularization
        return value,grad
    result=minimize(loss,np.zeros(norm.shape[1]),jac=True,method="L-BFGS-B")
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"marginal fit failed: {result.message}")
    return {"center":center.tolist(),"scale":scale.tolist(),"beta":result.x.tolist()}


def predict(x,state):
    z=np.clip((x-state["center"])/state["scale"],-10,10)
    b=np.asarray(state["beta"])
    return expit(b[0]+z@b[1:])
