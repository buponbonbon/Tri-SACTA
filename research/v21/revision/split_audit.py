"""Pilot-selected disjoint region audits with a shared disagreement budget."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

from plan import expected_savings, rankings
from quota import exact_risk, quota
from run import evaluate

REGION_ALPHA = 1 - np.sqrt(.95)


@lru_cache(None)
def minimal_budgets(length, limit, cap):
    # Include zero audit with a deterministic counting fallback.
    yieldable = [(0, -1)]
    cap = min(cap, length - limit - 1)
    if cap > 0:
        for q in (0, 1, 2, 4, 8, 16, 32, 64):
            if limit + 1 + q > length:
                break
            marked = limit + 1 + q
            if hypergeom.cdf(q, length, marked, cap) > REGION_ALPHA:
                break
            low, high = 0, cap
            while high - low > 1:
                mid = (low + high) // 2
                if hypergeom.cdf(q, length, marked, mid) <= REGION_ALPHA:
                    high = mid
                else:
                    low = mid
            yieldable.append((high, quota(length,high,limit,True,REGION_ALPHA)))
    return tuple(dict.fromkeys(yieldable))


def resize(tape, n):
    old = np.r_[0, tape.cumsum()]
    return np.diff(np.rint(np.interp(np.linspace(0,len(tape),n+1),
                                     np.arange(len(old)),old)*n/len(tape))) > 0


def choose(pilots, n):
    cap, total = n//5, n//50
    best, value = None, -1
    for name, tape in sorted(pilots.items()):
        for share in (35,65):
            p, split = len(tape)*share//100, n*share//100
            left, right = resize(tape[:p],split), resize(tape[p:],n-split)
            for allowance in (25,50,75):
                m1 = total * allowance // 100
                m2 = total - m1
                choices = [[(b,q,expected_savings(t,b,m,q))
                            for b,q in minimal_budgets(len(t),m,cap)]
                           for t,m in [(left,m1),(right,m2)]]
                for b1,q1,v1 in choices[0]:
                    for b2,q2,v2 in choices[1]:
                        if b1+b2 <= cap and v1+v2 > value:
                            value = v1+v2
                            best = name,split,((b1,m1,q1),(b2,m2,q2))
    return best,value/n


def compare(path):
    basic = evaluate(path)
    with np.load(path) as raw:
        data = {k:raw[k] for k in raw.files if k not in ('expensive','truth')}
    n = len(data["prob"])
    pilot, target = rankings(data,[21021,*path.stem.encode()])
    (rank,cut,design), estimate = choose(pilot,n)
    with np.load(path) as raw:
        ref, truth = raw["expensive"], raw["truth"]
    proxy = data["prob"].argmax(1)
    tape = (proxy!=ref)[target[rank]]
    results = []
    for (b,m,q), region in zip(design,np.split(tape,[cut])):
        risk = exact_risk(len(region),b,m,int(region.sum()),True,REGION_ALPHA)
        results.append(dict(size=len(region),budget=b,limit=m,quota=q,risk=risk,
                            savings=expected_savings(region,b,m,q),mismatches=int(region.sum())))
    risk_bound=1-np.prod([1-item["risk"] for item in results])
    savings=100*sum(item["savings"] for item in results)/n
    controls = {name:rec["saved"] for name,rec in basic["methods"].items() if rec["reuse"]}
    best=max(controls,key=controls.get)
    assert risk_bound <= .05+1e-10
    assert sum(item["budget"] for item in results)<=n//5
    return dict(n=n,holdout_risk_bound=float(risk_bound),rank=rank,savings=savings,
                forecast=100*estimate,regions=results,best=best,best_saved=controls[best],
                delta=savings-controls[best],controls=controls,cheap=float(np.mean(proxy==truth)),
                full=float(np.mean(ref==truth)),mismatches=int(tape.sum()))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    results={}
    for name in ("bean","letter"):
        results[name]=compare(args.data/(name+".npz"))
        print(name,results[name],flush=True)
    Path("revision/fresh-results.json").write_text(json.dumps(results,indent=2)+"\n")
