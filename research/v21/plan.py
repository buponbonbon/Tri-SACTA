"""Choose an audit design on development data, then run it on a new batch."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.stats import hypergeom
from sklearn.ensemble import ExtraTreesRegressor

from quota import quota, select


@dataclass(frozen=True)
class Design:
    rank: str
    length: int
    budget: int
    reuse: bool = True


def expected_savings(disagreement, budget, limit, q):
    """Exact mean number of unpaid outputs for a frozen residual rank rule."""
    length = len(disagreement)
    available = length - budget
    floor = min(limit, available)
    if q < 0 or available <= limit:
        return float(floor)
    positions = np.flatnonzero(disagreement)
    if len(positions) <= q or q >= budget:
        return float(available)
    # Partition the sample space by the position of the (q+1)st paid mismatch.
    # With no such mismatch every unobserved item inside the prefix exits.
    position = positions[q:]
    prior = np.arange(q, len(positions))
    mass = budget / length * hypergeom.pmf(q, length-1, prior, budget-1)
    mean = available * max(0., 1-mass.sum())
    # Given this stopping mismatch, count the unpaid positions before it.
    # The q paid mismatches before it are fixed. Remaining paid items
    # (excluding this one) are uniform outside those prior mismatch slots.
    pool = length-1-prior
    head = position-prior
    unpaid = available-(prior-q)
    valid = (mass > 0) & (pool > 0) & (unpaid >= 0) & (unpaid <= pool)
    before = prior-q
    value = np.maximum(before, floor).astype(float)
    if valid.any():
        pop, good, sample = pool[valid], head[valid], unpaid[valid]
        expected = good*sample/pop
        need = floor-before[valid]
        excess = expected-need
        adjust = (need > 0) & (pop > 1) & (sample > 0) & (good > 0)
        p, g, s, h = pop[adjust], good[adjust], sample[adjust], need[adjust]
        excess[adjust] = (expected[adjust]*hypergeom.sf(h-1,p-1,g-1,s-1)
                          - h*hypergeom.sf(h,p,g,s))
        excess[(sample==0)|(good==0)|(pop==1)] = np.maximum(
            0,expected-need)[(sample==0)|(good==0)|(pop==1)]
        value[valid] = floor+excess
    return float(mean + mass @ value)


def scores(probability):
    top = np.sort(probability,axis=1)
    return {"confidence":1-top[:,-1],
            "entropy":-(probability*np.log(np.maximum(probability,1e-30))).sum(1),
            "gap":1-top[:,-1]+top[:,-2]}


def rankings(data,seed):
    """Use half the pilot to train a disagreement regressor and half to plan."""
    rng = np.random.default_rng(seed)
    pilot, target = data['pilot_prob'],data['prob']
    y = pilot.argmax(1)!=data['pilot_expensive']
    train, valid = np.array_split(rng.permutation(len(y)),2)
    def features(p,x):
        return np.column_stack([p,x,*scores(p).values()])
    model = ExtraTreesRegressor(n_estimators=80,min_samples_leaf=5,
                                random_state=21018,n_jobs=1)
    pilot_features = features(pilot,data['pilot_x'])
    model.fit(pilot_features[train],y[train])
    def orders(p,x):
        risk = scores(p)
        risk["learned"] = model.predict(features(p,x))
        risk["blend"] = risk["learned"]+risk["confidence"]
        ties = rng.random(len(p))
        return {name:np.lexsort((ties,s)) for name,s in risk.items()}
    dev = orders(pilot[valid],data['pilot_x'][valid])
    test = orders(target,data['x'])
    test["random"] = rng.permutation(len(target))
    return {k:y[valid][v] for k,v in dev.items()},test


@lru_cache(None)
def candidates(n):
    limit = n*2//100
    options = []
    for size in (10,20,35,50,65,80,100):
        length = n*size//100
        for percent in (1,2,3,5,7,10,12,15,17,20):
            budget = n*percent//100
            if length-budget <= limit:
                continue
            q = quota(length,budget,limit,True)
            if q >= 0:
                options.append((length,budget,q))
    return options


def plan(pilots,n):
    """Quantile-align cumulative pilot discrepancies; forecast each design."""
    estimates = {}
    for key, errors in pilots.items():
        total = np.r_[0,errors.cumsum()]
        curve = np.interp(np.arange(n+1)*len(errors)/n,np.arange(len(total)),total)
        proxy = np.diff(np.rint(curve*n/len(errors))) > 0
        for length,budget,q in candidates(n):
            design = Design(key,length,budget)
            estimates[design] = expected_savings(proxy[:length],budget,n*2//100,q)
    return estimates


def dispatch(design, order, cheap, query, rng):
    """query receives only indices, returns full labels. Each index is paid once."""
    domain = order[:design.length]
    sample = rng.choice(domain, design.budget, replace=False)
    output = cheap.copy()
    output[sample] = query(sample)
    seen = np.zeros(len(cheap),bool)
    seen[sample] = True
    local = np.arange(len(domain))
    keep, _ = select(local,seen[domain],(cheap!=output)[domain],
                     len(cheap)*2//100,design.reuse)
    cheap_mask = np.zeros(len(cheap),bool)
    cheap_mask[domain] = keep
    extra = np.flatnonzero(~cheap_mask & ~seen)
    output[extra] = query(extra)
    output[cheap_mask] = cheap[cheap_mask]
    return output, len(sample)+len(extra)
