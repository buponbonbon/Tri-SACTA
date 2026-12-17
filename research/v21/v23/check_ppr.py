"""Independent check using the beta-binomial posterior on remaining hits."""
from scipy.stats import betabinom, hypergeom
from pathlib import Path
import numpy as np
import json
base=Path(__file__).parent
records=json.loads((base/'results.json').read_text())
policies=json.loads((base/'ppr.json').read_text())
assert len(records)==len(policies)==15
for row,pol in zip(records,policies):
    assert (row['src'],row['seed'])==(pol['src'],pol['seed'])
    a=1+50*row['p']
    b=52-a
    d=np.arange(51)[:,None]
    # Posterior mass / prior mass for each admissible total.
    prior=betabinom.pmf(d,50,a,b)
    obs=[]
    for t in range(49):
        h=np.arange(t+1)
        posterior=betabinom.pmf(d-h,50-t,a+h,b+t-h)
        cutoff=np.max(np.where(d>h+1,posterior/prior,0),axis=0)
        obs.append((h,cutoff,hypergeom.pmf(h,50,d,t)))
    def evaluate(c):
        alive=np.ones(1)
        output=np.zeros((3,51))
        output[0]=1
        for t,(h,cut,H) in enumerate(obs):
            stop=alive*(cut<=c*(1+1e-10))
            mass=stop*H
            output[0]+=(49-t)*mass.sum(1)
            output[1]+=(mass*(d-h>1)).sum(1)
            output[2]+=(mass*np.maximum(d-h-1,0)).sum(1)
            rest=alive-stop
            alive=(np.r_[rest,0]*np.arange(t+1,-1,-1)+np.r_[0,rest]*np.arange(t+2))/(t+1)
        return output
    for params in pol['ppr']:
        out=evaluate(params[0])
        if len(params)>4: out=(1-params[5])*out+params[5]*evaluate(params[4])
        np.testing.assert_allclose([2*np.average(out[0],weights=row['hist']),out[1].max(),out[2].max()],params[1:4],atol=1e-8,rtol=0)
print('30 PPR settings verified by posterior recursion')
