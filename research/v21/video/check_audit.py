"""Check the zero-hit design for every count and replay the timing logs."""
from pathlib import Path
import json
from statistics import median
root=Path(__file__).parent
for d in range(21):
    # Exchangeability lets the first d positions carry all discrepancies.
    failures=0
    for skipped in range(20):
        hit=any(i<d for i in range(20) if i!=skipped)
        failures+=int(not hit and skipped<d)
    assert failures==int(d==1)
original=json.loads((root/'lazy.json').read_text())['tasks']
for task,r in json.loads((root/'verified_batch.json').read_text()).items():
    base=original[task]['first']
    assert len(r['runs'])==3 and len(base['full'])==20
    assert all(f['label']==a['label'] for f,a in zip(base['full'],base['route']))
    for k in range(20):
        assert 95+base['route'][k]['calls'] in (96,100)
    assert sum(95+x['calls'] for x in base['route'])/20==r['expected_frames']==97.2
    for pair in r['runs']:
        a=pair['audit']
        assert not a['hit'] and a['labels']==pair['full']['labels']==[x['label'] for x in base['full']]
        assert a['frames']==95+base['route'][a['skip']]['calls']
    for mode in ['full','audit']:
        assert median(x[mode]['seconds'] for x in r['runs'])==r['seconds'][mode]
    print(task,r['seconds'],r['savings'])
assert len(json.loads((root/'verified_batch.json').read_text()))==2
