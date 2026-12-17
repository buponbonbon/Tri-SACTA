"""Finite audit design. Run python flow.py /tmp/v21data /tmp/eswa22."""
from pathlib import Path
import json, sys
import numpy as np
from scipy.optimize import linprog
from scipy.stats import hypergeom, binom
from scipy.sparse import lil_matrix, hstack

def design(p, sequential, severity=True, n=50):
    states=[(t,h) for t in range(n-1) for h in range(t+1)]
    index={s:i for i,s in enumerate(states)}
    l=len(states)
    t,h=np.array(states).T
    d=np.arange(n+1)[:,None]
    H=hypergeom.pmf(h,n,d,t)
    excess=np.maximum(d-h-1,0)
    A=H*(excess if severity else (excess>0))
    gain=H*(n-t-1)
    # x = stopped fraction of all prefixes at a state, y = continued
    # fraction (sequential) or sample-size probability (one look).
    M=l if sequential else n-1
    eq=lil_matrix((l+int(not sequential),l+M))
    b=np.zeros(eq.shape[0])
    for i,(a,j) in enumerate(states):
        eq[i,i]=1
        if sequential:
            eq[i,l+i]=1
            if not a: b[i]=1
            if a>j: eq[i,l+index[a-1,j]]=-(a-j)/a
            if j: eq[i,l+index[a-1,j-1]]=-j/a
        else:
            eq[i,l+a]=-1
    if not sequential:
        eq[-1,l:]=1
        b[-1]=1
    r=linprog(np.r_[-binom.pmf(d[:,0],n,p)@gain,np.zeros(M)],
              hstack([A,lil_matrix((n+1,M))]),np.full(n+1,.05-1e-9),
              eq.tocsr(),b,bounds=(0,1),
              options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10}) if sequential else None
    if not sequential:
        r=one(eq,A,gain,p,n,M)
    assert r.success,r.message
    x,y=np.split(np.clip(r.x,0,1),[l])
    den=x+y if sequential else y[t]
    q=np.divide(x,den,out=np.zeros(l),where=den>0)
    return q,None if sequential else y/y.sum()

def one(eq,A,gain,p,n,M):
    from scipy.sparse import vstack
    return linprog(np.r_[-binom.pmf(np.arange(n+1),n,p)@gain,np.zeros(M)],
        vstack([hstack([A,lil_matrix((n+1,M))]),eq[:-1]]),
        np.r_[np.full(n+1,.05-1e-9),np.zeros(len(gain.T))],
        eq[-1:].tocsr(),[1],bounds=(0,1),
        options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})

def replay(policy,n=50):
    q,z=policy
    d=np.arange(n+1)
    mass=np.ones((n+1,1))
    out=np.zeros((3,n+1))
    out[0]=1
    for t in range(n-1):
        left=d[:,None]-np.arange(t+1)
        stop=mass*q[t*(t+1)//2:(t+1)*(t+2)//2]
        if z is None: mass=mass-stop
        else: stop=stop*z[t]
        out[0]+=stop.sum(1)*(n-t-1)
        out[1]+=(stop*(left>1)).sum(1)
        out[2]+=(stop*np.maximum(left-1,0)).sum(1)
        hit=mass*np.clip(left/(n-t),0,1)
        mass=np.pad(mass-hit,((0,0),(0,1)))+np.pad(hit,((0,0),(1,0)))
    return out

if __name__=='__main__':
    rows=[]
    for file in sorted(Path(sys.argv[1]).glob('*.npz'))+[Path(sys.argv[2])/f for f in ('bean.npz','letter.npz')]:
        data=np.load(file)
        def diff(key): return data[key+'prob'].argmax(1)!=data[key+'expensive']
        p=diff('pilot_').mean()
        a=diff('')
        totals=a[:len(a)//50*50].reshape(-1,50).sum(1)
        row=dict(name=file.stem,p=p,hist=np.bincount(totals,minlength=51).tolist())
        for key,seq,sev in [('single',False,True),('multi',True,True),('risk',True,False)]:
            out=replay(design(p,seq,sev))
            assert out[1].max()<=.05000001 and (not sev or out[2].max()<=.05000001)
            row[key]=[out[0,totals].mean()*2,out[1].max(),out[2].max()]
        rows.append(row)
        print(file.stem,len(totals),*[round(row[k][0],3) for k in ('single','multi','risk')],flush=True)
    Path('results.json').write_text(json.dumps(rows,indent=2))
