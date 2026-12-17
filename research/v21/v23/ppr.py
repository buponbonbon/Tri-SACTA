"""Exploratory prior-posterior-ratio comparator on locked block histograms."""
import json
import numpy as np
from scipy.stats import betabinom,hypergeom
from run_external import HERE, replay

t,h=np.array([(i,j) for i in range(49) for j in range(i+1)]).T
d=np.arange(51)[:,None]
H=hypergeom.pmf(h,50,d,t)
bad=np.where(d>h+1,H,0).max(0)
def compare(p,hist):
    # Thm 2.1, Waudby-Smith & Ramdas. The CS drops totals whose
    # likelihood divided by mixture likelihood is <= alpha.
    mix=betabinom.pmf(np.arange(51),50,1+50*p,1+50*(1-p))@H
    cut=bad/mix
    def evaluate(a):
        saved,risk,loss=replay(((cut<=a).astype(float),None))
        return [float(a),2*np.average(saved,weights=hist),risk.max(),loss.max()]
    # Larger cutoffs stop weakly earlier pathwise. Select by exact worst-case
    # feasibility alone, without inspecting any target histograms.
    grid=np.unique(np.r_[0,cut])
    lo,hi=0,len(grid)
    while hi-lo>1:
        mid=(lo+hi)//2
        if evaluate(grid[mid])[3]<=.05+1e-12: lo=mid
        else: hi=mid
    standard=evaluate(.05)
    # Allow a randomized threshold so discrete jumps do not handicap PPR.
    low,high=grid[lo],grid[hi]
    left,right=[replay(((cut<=x).astype(float),None)) for x in (low,high)]
    gap=right[2]-left[2]
    w=float(np.clip(np.min((.05-left[2][gap>0])/gap[gap>0]),0,1))
    calls,risk,excess=(1-w)*left+w*right
    matched=[low,2*np.average(calls,weights=hist),risk.max(),excess.max(),high,w]
    assert standard[2]<=.05000001 and max(matched[2:4])<=.05000001
    return standard,matched
if __name__=='__main__':
    rows=json.loads((HERE/'results.json').read_text())
    out=[dict(src=r['src'],seed=r['seed'],ppr=compare(r['p'],r['hist'])) for r in rows]
    (HERE/'ppr.json').write_text(json.dumps(out,indent=2))
    z=np.array([[m[:4] for m in r['ppr']] for r in out])
    print(z[:,:,1].reshape(5,3,2).mean(1),z.mean(0),z.max(0))
