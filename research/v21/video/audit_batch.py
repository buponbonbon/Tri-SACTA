"""Time a zero-allowance, 5% audit on each frozen 20-clip batch."""
from pathlib import Path
from statistics import median
from time import perf_counter
import hashlib, json, random, sys
from engine import Clip, TASKS, duration, predict

here=Path(__file__).parent
root=Path(sys.argv[1])
checks=json.loads((here/'inputs.json').read_text())
for name,digest in checks.items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
model=Clip(root)
config=json.loads((here/'audio.json').read_text())
old=json.loads((here/'lazy.json').read_text())['tasks']
out={}
for task,names in TASKS.items():
    clips=[(p.name,y,p.read_bytes()) for y,name in enumerate(names)
           for p in sorted((root/'val'/name).glob('*.mp4'))]
    assert len(clips)==20
    def batch(audit,rng):
        start=perf_counter()
        skip=rng.randrange(20) if audit else -1
        rows=[None]*20
        hit=False
        for i,(_,_,b) in enumerate(clips):
            if i==skip:
                continue
            rows[i]=predict(model,config,task,b,0,min(10,duration(b)),full=True,audit=audit)
            if audit and rows[i]['proxy']!=rows[i]['label']:
                hit=True
        if audit:
            b=clips[skip][2]
            rows[skip]=predict(model,config,task,b,0,min(10,duration(b)),full=hit)
        elapsed=perf_counter()-start
        return dict(seconds=elapsed,hit=hit,skip=skip,frames=sum(r['calls'] for r in rows),
                    labels=[r['label'] for r in rows])
    rng=random.Random(2401)
    batch(False,rng)
    runs=[]
    for j in range(3):
        pair={}
        for mode in (['full','audit'] if j%2==0 else ['audit','full']):
            pair[mode]=batch(mode=='audit',rng)
        runs.append(pair)
    refs=old[task]['first']['full']
    routes=old[task]['first']['route']
    assert [r['file'] for r in refs]==[c[0] for c in clips]==[r['file'] for r in routes]
    for pair in runs:
        assert pair['full']['labels']==[r['label'] for r in refs]
        i=pair['audit']['skip']
        assert not pair['audit']['hit']  # specific to the archived agreement tapes
        assert pair['audit']['labels']==[r['label'] for r in refs[:i]+routes[i:i+1]+refs[i+1:]]
    times={k:median(r[k]['seconds'] for r in runs) for k in ('full','audit')}
    out[task]=dict(runs=runs,seconds=times,savings=1-times['audit']/times['full'],
                   expected_frames=95+sum(r['calls'] for r in routes)/20,
                   agreement_all_skips=all(a['label']==b['label'] for a,b in zip(refs,routes)))
    print(task,times,out[task]['savings'],flush=True)
    (here/'verified_batch.json').write_text(json.dumps(out,indent=2))
