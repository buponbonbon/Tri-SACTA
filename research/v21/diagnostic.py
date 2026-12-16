"""Compute oracle design headroom, with full access only for diagnosis."""
import json
import argparse
from pathlib import Path
import numpy as np
from ceiling import ceiling
from plan import rankings, plan

def diagnose(folder):
    out={}
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as raw:
            data=dict(raw)
        n=len(data["prob"])
        a,w=ceiling(n,n//50)
        _,orders=rankings(data,[21021,*path.stem.encode()])
        changes=data["prob"].argmax(1)!=data["expensive"]
        oracle=plan({name:changes[rank] for name,rank in orders.items() if name!="random"},n)
        best=max(oracle,key=oracle.get)
        original=json.loads(Path("evidence",path.stem+".json").read_text())
        control=original["methods"][original["best"]]["saved"]
        out[path.stem]=dict(ceiling=100*float(a+w)/n,oracle=100*oracle[best]/n,
                            design=vars(best),pilot=len(data['pilot_prob']),control=control)
        print(path.stem,round(out[path.stem]["oracle"]-control,2),best,flush=True)
    return out

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    Path("diagnostic.json").write_text(json.dumps(diagnose(args.folder),indent=2)+"\n")
