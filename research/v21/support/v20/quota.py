"""A finite batch disagreement quota. No reference labels in this module."""
from functools import lru_cache
import numpy as np
from scipy.stats import hypergeom


@lru_cache(512)
def quota(n,b,m,reuse,alpha=.05):
    if not (0<=b<=n and 0<=m<=n and 0<alpha<1):
        raise ValueError("Invalid design")
    if m>=n or (reuse and n-b<=m):
        return b
    # The tail is nondecreasing in q by coupling fixed, nested item sets.
    lo,hi=-1,b+1
    while hi>lo+1:
        q=(lo+hi)//2
        if hypergeom.cdf(q,n,m+1+q*int(reuse),b)<=alpha:
            lo=q
        else:
            hi=q
    return lo


def select(order,seen,changes,m,reuse,alpha=.05):
    n=len(order)
    q=quota(n,int(seen.sum()),m,reuse,alpha)
    observed=(seen&changes)[order].cumsum()
    remaining=(~seen[order]).cumsum()
    worst=remaining if reuse else remaining+observed
    k=int(((observed<=q)|(worst<=m)).sum())
    mask=np.zeros(n,bool)
    mask[order[:k]]=True
    if reuse:
        mask[seen]=False
    return mask,dict(k=k,skipped=int((mask&~seen).sum()),quota=q)


def batch(prob,query,seed):
    n=len(prob)
    rank=np.argsort(-prob.max(1),kind="stable")
    ids=np.random.default_rng(seed).permutation(n)[:n//5]
    seen=np.zeros(n,bool)
    seen[ids]=True
    changes=np.zeros(n,bool)
    changes[ids]=query(ids)!=prob[ids].argmax(1)
    return ids,{m:select(rank,seen,changes,n*2//100,m=="reuse") for m in ("plain","reuse")}


def exact_risk(n,b,m,total,reuse=True,alpha=.05):
    """Validation only. total counts all disagreements in the frozen batch."""
    q=quota(n,b,m,reuse,alpha)
    if total<=m or q<0 or (reuse and n-b<=m):
        return 0.
    t=min(total,m+1+q) if reuse else m+1
    return float(hypergeom.cdf(t-m-1 if reuse else q,n,t,b))
