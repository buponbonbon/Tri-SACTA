"""Train on the declared splits. The cached full vector is a blind replay oracle."""
import argparse
from pathlib import Path
import pickle
from time import perf_counter
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data import inputs,NAMES


def linear():
    return make_pipeline(StandardScaler(), LogisticRegression(C=.3,max_iter=2000))


def full(model,a,b):
    x=np.concatenate((a,b),axis=1)
    return (.5*(model["joint"].predict_proba(x)+model["trees"].predict_proba(x))).argmax(1)


def load(cache,name):
    if name not in NAMES:
        raise ValueError(name)
    # Only caches from local training should be loaded.
    with (cache / (name + ".pkl")).open("rb") as stream:
        return pickle.load(stream)


def fit(root,name,out):
    start=perf_counter()
    (a,b,y),(ca,cb,cy),(ta,tb,ty)=inputs(root,name)
    both=np.concatenate((a,b),axis=1)
    model={"cheap":linear().fit(a,y),"joint":linear().fit(both,y),
           "trees":ExtraTreesClassifier(n_estimators=96,min_samples_leaf=2,
                                        random_state=20001,n_jobs=1).fit(both,y)}
    cp=model["cheap"].predict_proba(ca)
    target=(full(model,ca,cb)==cy).astype(float)-(cp.argmax(1)==cy)
    def meta(p):
        return np.column_stack((p,p*p,p.max(1),np.sort(p,axis=1)[:,-2]))
    reg=Ridge(alpha=1.).fit(meta(cp),target)
    prob=model["cheap"].predict_proba(ta)
    expensive=full(model,ta,tb)
    with (out/(name+".pkl")).open("wb") as f:
        pickle.dump((model,ta,tb,ty),f)
    np.savez_compressed(out/(name+".npz"),prob=prob,truth=ty,expensive=expensive,
                        signed=reg.predict(meta(prob)),sizes=[len(y),len(cy),len(ty)])
    print(name,len(ty),round(perf_counter()-start,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    args=p.parse_args()
    args.cache.mkdir(exist_ok=True,parents=True)
    for task in NAMES:
        fit(args.data,task,args.cache)
