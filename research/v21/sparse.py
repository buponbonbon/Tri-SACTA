"""Verify target access counts with physical predictions on the four original tasks."""
import argparse
import json
from pathlib import Path
import numpy as np
from plan import Design, rankings, dispatch
from models import full, load
from data import NAMES
from run import draw_priorities

def run(folder,cache):
    records={}
    for name in NAMES:
        model,x,z,y=load(cache,name)
        with np.load(folder/(name+".npz")) as frozen:
            data={k:frozen[k] for k in frozen.files if k not in ("expensive","truth")}
        data["prob"]=model["cheap"].predict_proba(x)
        record=json.loads(Path("evidence",name+".json").read_text())["methods"]["planned"]
        design=Design(record["rank"],record["length"],record["budget"])
        seed=[21021,*name.encode()]
        _,orders=rankings(data,seed)
        keys=next(draw_priorities(seed,len(x),1))
        class Priority:
            def choice(self,domain,size,replace=False):
                return domain[np.argpartition(keys[domain],size)[:size]]
        visited=set()
        def query(ids):
            assert not visited.intersection(ids)
            visited.update(ids)
            return full(model,x[ids],z[ids]) if len(ids) else np.empty(0,int)
        out,cost=dispatch(design,orders[design.rank],data["prob"].argmax(1),query,Priority())
        assert cost==len(visited)==len(y)-record["draws"][0]
        records[name]=dict(n=len(y),calls=cost,correct=int((out==y).sum()))
    return records

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("cache",type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.data,args.cache),indent=2))
