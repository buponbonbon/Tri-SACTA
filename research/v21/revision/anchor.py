"""Sharp tape-specific frontier for agreement and disagreement groups."""
import json
from math import comb
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from weighted import combinations


def frontier(n, discrepancies, m, alpha, prices=(1,1)):
    """Optimize on a fixed anchor under validity for every possible tape."""
    if not (0 <= discrepancies <= n and 0 <= m < n and 0 < alpha < 1 and min(prices)>0):
        raise ValueError("Invalid anchor")
    agree = n-discrepancies
    a,d = np.meshgrid(np.arange(agree+1),np.arange(discrepancies+1),indexing="ij")
    a,d=a.ravel(),d.ravel()
    t = m+1
    constraints = np.vstack([
        (d+j>=t) * combinations(a,j)/comb(agree,j)
        for j in range(min(t,agree)+1)
    ])
    cost = prices[0]*a + prices[1]*d
    result = linprog(-cost,A_ub=constraints,b_ub=np.full(len(constraints),alpha),
                     A_eq=np.ones((1,len(cost))),b_eq=[1.],method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    mix=result.x
    assert abs(mix.sum()-1) < 1e-8
    assert np.max(constraints@mix) <= alpha+1e-8
    return dict(n=n,anchor_disagreements=discrepancies,m=m,alpha=alpha,
                saved=float(cost@mix),
                max_breach=float(np.max(constraints@mix)),mixture=[
                    dict(unpaid_agree=int(i),unpaid_disagree=int(j),probability=float(p))
                    for i,j,p in zip(a,d,mix) if p>0])


if __name__=="__main__":
    rows=[frontier(100,d,2,.05) for d in (0,10,25,50,75,100)]
    Path("revision/anchor-results.json").write_text(json.dumps(rows,indent=2)+"\n")
