"""Sharp price-weighted zero-hit frontier for two exchangeable price groups."""
import argparse
import json
from math import comb
from pathlib import Path
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from ceiling import ceiling


def combinations(table, k):
    return np.asarray([comb(int(s),k) for s in table], dtype=float)


def frontier(sizes, weights, m, alpha=.05, max_initial=None):
    """Return a feasible optimal mixture over the unpaid counts of both groups."""
    a,b = sizes
    n = a+b
    k = m+1
    if not (a>=1 and b>=1 and 0<=m<n and 0<alpha<1 and min(weights)>0):
        raise ValueError("Invalid two-group problem")
    u,v = np.meshgrid(np.arange(a+1),np.arange(b+1),indexing="ij")
    u,v = u.ravel(),v.ravel()
    if max_initial is not None:
        allowed = u+v>=n-max_initial
        u,v = u[allowed],v[allowed]
    cases = range(max(0,k-b),min(k,a)+1)
    miss = np.vstack([combinations(u,j)/comb(a,j)*combinations(v,k-j)/comb(b,k-j)
                      for j in cases])
    saved = weights[0]*u+weights[1]*v
    result = linprog(-saved,A_ub=miss,b_ub=np.full(len(miss),alpha),
                     A_eq=np.ones((1,len(saved))),b_eq=[1.],method="highs")
    if not result.success:
        raise ValueError(result.message)
    mix = result.x
    assert abs(mix.sum()-1)<1e-8
    assert (miss@mix<=alpha+1e-8).all()
    maximum, weight = ceiling(n,m,Fraction(str(alpha)))
    uniform = float((maximum+weight)/n)
    assert saved@mix/sum(np.array(sizes)*weights)>=uniform-1e-8 or max_initial is not None
    return dict(sizes=sizes,weights=weights,m=m,alpha=alpha,
                uniform_fraction=uniform,price_fraction=float(saved@mix/sum(np.array(sizes)*weights)),
                max_miss=float((miss@mix).max()),mixture=[
                    dict(unpaid=[int(i),int(j)],probability=float(p))
                    for i,j,p in zip(u,v,mix) if p>0])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("revision/weighted-results.json"))
    args=parser.parse_args()
    args.out.write_text(json.dumps([frontier([80,20],[1,k],2,max_initial=80)
                                    for k in (1,2,5,10)],indent=2)+"\n")
