"""Paired fixed-batch evaluation. Each design gets the same random priority keys."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np

from plan import rankings, Design, plan, expected_savings, dispatch
from quota import quota, exact_risk


def draw_priorities(seed, n, trials):
    """Independent common random permutations, represented by priority."""
    rng = np.random.default_rng([21094,*seed])
    for _ in range(trials):
        yield rng.permutation(n)


def evaluate(file):
    with np.load(file) as raw:
        data = {key: raw[key] for key in raw.files if key not in ('expensive','truth')}
    n = len(data['prob'])
    limit = n*2//100
    seed = [21021,*file.stem.encode()]
    pilots, orders = rankings(data,seed)
    forecast = plan(pilots,n)
    def best(condition):
        designs = [d for d in forecast if condition(d)]
        return max(designs,key=forecast.get)
    controls = {f"fixed{r}":Design("confidence",n,n*r//100) for r in (5,10,20)}
    controls.update({name:Design(name,n,n//5) for name in ("gap","entropy","random","learned")})
    controls["half"] = Design("confidence",n//2,n//5)
    controls["whole"] = Design("confidence",n,n//5,False)
    controls["count"] = Design("confidence",limit,0)
    methods = dict(controls,planned=best(lambda d:True),
                   confidence_plan=best(lambda d:d.rank=="confidence"),
                   whole_plan=best(lambda d:d.length==n))
    # Only now open the withheld tape for validation.
    with np.load(file) as raw:
        reference = raw['expensive']
        truth = raw['truth']
    cheap = data["prob"].argmax(1)
    errors = cheap!=reference
    rows = {}
    priorities = list(draw_priorities(seed,n,512))
    for name,d in methods.items():
        order = orders[d.rank]
        tape = errors[order[:d.length]]
        q = quota(d.length,d.budget,limit,d.reuse)
        risk = exact_risk(d.length,d.budget,limit,int(tape.sum()),d.reuse)
        assert risk<=.05+1e-10
        total = expected_savings(tape,d.budget,limit,q) if d.reuse else None
        sample_savings, breaches, net = [],0,[]
        class Priority:
            def choice(self,domain,size,replace=False):
                return domain[np.argpartition(keys[domain],size)[:size]]
        for keys in priorities:
            result,cost = dispatch(d,order,cheap,lambda ids: reference[ids],Priority())
            sample_savings.append(n-cost)
            breaches += int((result!=reference).sum()>limit)
            net.append(int((result==truth).sum())-int((reference==truth).sum()))
        samples = np.array(sample_savings)
        # The whole-prefix control is pointwise dominated by fixed20.
        rows[name]=dict(**asdict(d),quota=q,risk=risk,breaches=breaches,
                        saved=100*(total if total is not None else samples.mean())/n,
                        sim=100*samples.mean()/n,se=100*samples.std(ddof=1)/np.sqrt(len(samples))/n,
                        accuracy_change_pp=100*np.mean(net)/n,draws=sample_savings)
    strongest=max((k for k in controls if k!="whole"),key=lambda k:rows[k]["saved"])
    gain=rows['planned']['saved']-rows[strongest]['saved']
    print(file.stem,methods["planned"],round(rows["planned"]["saved"],3),
          strongest,round(gain,3),flush=True)
    return dict(n=n,limit=limit,cheap=float(np.mean(cheap==truth)),
                full=float(np.mean(reference==truth)),diff=int(errors.sum()),
                best=strongest,gain=gain,methods=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("--output",type=Path,default=Path("evidence"))
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    for file in sorted(args.data.glob("*.npz")):
        report=evaluate(file)
        (args.output/(file.stem+".json")).write_text(json.dumps(report,separators=(",",":"))+"\n")
