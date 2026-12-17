"""python v23/run_external.py /tmp/v23src from research/v21."""
import sys, json, hashlib, subprocess, urllib.request, io
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from scipy.stats import hypergeom,binom
from scipy.optimize import linprog
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v22'))
from flow import design,replay

def grouped(p):
    # x_i is the fraction of prefixes stopping at look i. Past stopping
    # fractions given current hits follow reverse hypergeometric kernels.
    t,h=np.array([(i,j) for i in range(0,49,5) for j in range(i+1)]).T
    d=np.arange(51)[:,None]
    H=hypergeom.pmf(h,50,d,t)
    cap=np.eye(len(t))
    for i,(a,b) in enumerate(zip(t,h)):
        mask=t<a
        if a: cap[i,mask]=hypergeom.pmf(h[mask],a,b,t[mask])
    r=linprog(-(binom.pmf(d[:,0],50,p)@H)*(49-t),
              np.vstack([H*np.maximum(d-h-1,0),cap]),
              np.r_[np.full(51,.05-1e-9),np.ones(len(t))],
              options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
    assert r.success
    avail=1-cap@r.x+r.x
    q=np.zeros(1225)
    q[t*(t+1)//2+h]=np.clip(np.divide(r.x,avail,out=np.zeros_like(avail),where=avail>0),0,1)
    return q,None

def score(p,hist):
    weights=binom.pmf(np.arange(51),50,p)
    metrics=[]
    for pol in [design(p,False),grouped(p),design(p,True)]:
        calls,risk,excess=replay(pol)
        assert max(risk.max(),excess.max())<=.05000001
        metrics.append([float(np.average(calls,weights=hist)*2),weights@calls,risk.max(),excess.max()])
    assert metrics[2][1] + 1e-6 >= max(metrics[0][1],metrics[1][1])
    return metrics

sources=['spambase/spambase.data','waveform/waveform.data.Z','wine-quality/winequality-white.csv','statlog/satimage/sat.trn','page-blocks/page-blocks.data.Z']
def load(src,root):
    path=root/Path(src).name
    if not path.exists():
        urllib.request.urlretrieve('https://archive.ics.uci.edu/ml/machine-learning-databases/'+src,path)
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()+'  '+path.name in (HERE/'sources.sha256').read_text().splitlines()
    if path.suffix=='.Z': raw=subprocess.check_output(['gzip','-dc',path])
    wine=src.startswith('wine')
    return np.loadtxt(io.BytesIO(raw),skiprows=int(wine),delimiter=';' if wine else ',' if src.startswith(('spam','wave')) else None)

def evaluate(root):
    root.mkdir(exist_ok=True)
    rows=[]
    for src in sources:
        data=load(src,root)
        X,y=data[:,:-1],data[:,-1]
        for seed in [23,42,101]:
            a,b=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=seed)
            train,pilot=train_test_split(a,test_size=2/7,stratify=y[a],random_state=seed)
            pred=[ExtraTreesClassifier(n_estimators=100,random_state=seed).fit(x[train],y[train]).predict(x) for x in (X[:,:4],X)]
            diff=pred[0]!=pred[1]
            p=diff[pilot].mean()
            blocks=diff[b[:len(b)//50*50]].reshape(-1,50).sum(1)
            hist=np.bincount(blocks,minlength=51).tolist()
            metrics=score(p,hist)
            print(src,seed,len(blocks),np.round(np.array(metrics)[:,0],4),flush=True)
            rows.append(dict(src=src,seed=seed,p=p,hist=hist,metrics=metrics))
    (HERE/'results.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__': evaluate(Path(sys.argv[1]))
