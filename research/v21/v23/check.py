"""Verify the unrestricted optimum using a separate backward dual recursion."""
import json
import numpy as np
from run_external import HERE, score, hypergeom, binom, linprog
from scipy.sparse import lil_matrix

def dual(p):
    # Tail value per surviving prefix fraction. A stopped state earns its
    # joint probability-weighted reward less the severity prices.
    t,h=np.array([(i,j) for i in range(49) for j in range(i+1)]).T
    d=np.arange(51)[:,None]
    H=hypergeom.pmf(h,50,d,t)
    G=(binom.pmf(d[:,0],50,p)@H)*(49-t)
    E=H*np.maximum(d-h-1,0)
    n=len(t)
    A=lil_matrix((2*n,n+51))
    A[:n,n:]=-E.T
    for i,(a,b) in enumerate(zip(t,h)):
        A[i,i]=A[n+i,i]=-1
        if a<48:
            A[n+i,i+a+1]=(a+1-b)/(a+1)
            A[n+i,i+a+2]=(b+1)/(a+1)
    fit=linprog(np.r_[1,np.zeros(n-1),np.full(51,.05)],A.tocsr(),
                np.r_[-G,np.zeros(n)],bounds=(0,None),
                options={'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10})
    assert fit.success
    prices=np.maximum(0,fit.x[n:])
    reward=G-prices@E
    v=np.zeros(50)
    for a in range(48,-1,-1):
        b=np.arange(a+1)
        v=np.maximum(reward[a*(a+1)//2+b],
                     ((a+1-b)*v[:-1]+(b+1)*v[1:])/(a+1))
    return 1+v[0]+.05*prices.sum()

rows=json.loads((HERE/'results.json').read_text())
gaps=[]
for r in rows:
    vals=score(r['p'],r['hist'])
    np.testing.assert_allclose(vals,r['metrics'],atol=1e-8,rtol=0)
    gaps.append(dual(r['p'])-vals[-1][1])
assert min(gaps)>-1e-8 and max(gaps)<1e-5,gaps
print('Dual gaps (calls)',min(gaps),max(gaps))
a=np.array([r['metrics'] for r in rows])[:,:,0].reshape(5,3,3)
delta=a[:,:,2,None]-a[:,:,:2]
print('By dataset',a.mean(1),delta.mean(1))
print('By seed',delta.mean(0))
print('Leave one out',(delta.sum((0,1))-delta.sum(1))/12)
print('Average',a.mean((0,1)),delta.mean((0,1)))
print('Wins',(delta.mean(1)>1e-6).sum(0))
