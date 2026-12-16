"""Exploratory cross-fitted design with plateau pruning."""
import argparse
import json
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold

from plan import Design, dispatch, expected_savings, scores
from quota import exact_risk, quota
from run import draw_priorities


@lru_cache(None)
def compact(n):
    m = n//50
    designs = set()
    for fraction in (10,15,20,25,30,35,40,50,65,80,100):
        length = n*fraction//100
        cap = min(n//5,length-m-1)
        maximum = quota(length,cap,m,True)
        if maximum < 0:
            continue
        # A log-spaced subgrid plus each small quota. Search only the first
        # feasible sample size for that quota by monotonicity.
        grid = set(range(min(8,maximum+1)))
        grid.update(np.rint(np.geomspace(1,maximum+1,9)).astype(int)-1)
        for q in sorted(grid):
            low,high = 0,cap
            while high-low>1:
                b = (low+high)//2
                if hypergeom.cdf(q,length,m+1+q,b)<=.05:
                    high = b
                else:
                    low = b
            designs.add((length,high,quota(length,high,m,True)))
    return sorted(designs)


def risk_predictions(data):
    p = data['pilot_prob']
    target = data['prob']
    x = np.column_stack([data['pilot_x'],p,*scores(p).values()])
    test = np.column_stack([data['x'],target,*scores(target).values()])
    changes = p.argmax(1)!=data['pilot_expensive']
    dev_risk = np.zeros((len(x),2))
    test_risk = np.zeros((len(test),2))
    for train, valid in KFold(4,shuffle=True,random_state=21071).split(p):
        model = ExtraTreesRegressor(n_estimators=80,min_samples_leaf=6,
                                    random_state=21072,n_jobs=1).fit(x[train],changes[train])
        def estimate(features,prob):
            # Pool 20 equal-width score bins with class-specific counts.
            def groups(v):
                return np.minimum(19,(20*v.max(1)).astype(int))
            bins = groups(p[train])
            prior = (np.bincount(bins,changes[train],minlength=20)+1)/(
                np.bincount(bins,minlength=20)+2)
            keys = 20*p[train].argmax(1)+bins
            size = 20*p.shape[1]
            rates = (np.bincount(keys,changes[train],minlength=size)+20*np.tile(prior,p.shape[1]))/(
                np.bincount(keys,minlength=size)+20)
            return np.column_stack([model.predict(features),rates[20*prob.argmax(1)+groups(prob)]])
        dev_risk[valid] = estimate(x[valid],p[valid])
        test_risk += estimate(test,target)/4
    def rank(prob,risk):
        score = scores(prob)
        score['stack'] = risk.mean(1)+.25*score['confidence']
        score['class'] = risk[:,1]+.1*score['confidence']
        score['forest'] = risk[:,0]
        ties = np.random.default_rng(21073).random(len(prob))
        return {key:np.lexsort((ties,v)) for key,v in score.items()}
    return changes,rank(p,dev_risk),rank(target,test_risk)


def redesign(data):
    n = len(data["prob"])
    changes,dev,target = risk_predictions(data)
    best = None
    predicted = -1
    for name,order in dev.items():
        curve = np.interp(np.linspace(0,len(order),n+1),np.arange(len(order)+1),
                          np.r_[0,changes[order].cumsum()])
        proxy = np.diff(np.rint(curve*n/len(order)))>0
        for length,b,q in compact(n):
            if length-b <= predicted:
                continue
            estimate = expected_savings(proxy[:length],b,n//50,q)
            if estimate > predicted:
                best = Design(name,length,b)
                predicted = estimate
    if best is None:
        best = Design('confidence',n//50,0)
    return best,target[best.rank]


def score(path):
    with np.load(path) as file:
        data={key: file[key] for key in file.files if key not in ('expensive','truth')}
    d,order=redesign(data)
    n=len(order)
    cheap=data['prob'].argmax(1)
    with np.load(path) as file:
        ref=file['expensive']
    tape=(cheap!=ref)[order[:d.length]]
    q=quota(d.length,d.budget,n//50,True)
    exact=100*expected_savings(tape,d.budget,n//50,q)/n
    risk=exact_risk(d.length,d.budget,n//50,int(tape.sum()),True)
    seed=[21021,*path.stem.encode()]
    calls=[]
    violations=0
    for keys in draw_priorities(seed,n,512):
        class Priority:
            def choice(self,domain,size,replace=False):
                return domain[np.argpartition(keys[domain],size)[:size]]
        y,cost=dispatch(d,order,cheap,lambda ix:ref[ix],Priority())
        calls.append(cost)
        violations+=int((y!=ref).sum()>n//50)
    print(path.stem,d,round(exact,3),round(risk,4),flush=True)
    return dict(**asdict(d),saved=exact,risk=risk,violations=violations,calls=calls)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("--out",type=Path,default=Path("refined.json"))
    args=parser.parse_args()
    results={f.stem:score(f) for f in sorted(args.data.glob('*.npz'))}
    args.out.write_text(json.dumps(results,separators=(",",":"))+"\n")
