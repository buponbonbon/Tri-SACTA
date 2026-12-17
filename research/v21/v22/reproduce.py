"""Re-fit from aggregate counts alone, then export decision probabilities."""
from flow import *
policies={}
for row in json.load(open('results.json')):
    policies[row['name']]={}
    for key,seq,sev in [('single',False,True),('multi',True,True),('risk',True,False)]:
        q,z=design(row['p'],seq,sev)
        out=replay((q,z))
        assert out[1].max()<=.05000001 and (not sev or out[2].max()<=.05000001)
        np.testing.assert_allclose([np.average(out[0],weights=row['hist'])*2,out[1].max(),out[2].max()],row[key],atol=1e-7)
        policies[row['name']][key]=dict(q=q.tolist(),z=None if seq else z.tolist())
Path('policies.json').write_text(json.dumps(policies))
print('39 fits reproduced')
