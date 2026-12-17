"""Independent enumeration of all ordered binary tapes through n=8."""
from itertools import product
from math import comb
from flow import *
for n in range(3,9):
 for seq in [True,False]:
  for sev in [True,False]:
   q,z=design(.12,seq,sev,n)
   exact=np.zeros((3,n+1))
   for tape in product([0,1],repeat=n):
    d=sum(tape)
    s=np.array([1.,0.,0.])
    reach=1.
    for t in range(n-1):
     h=sum(tape[:t])
     stop=q[t*(t+1)//2+h]*(reach if seq else z[t])
     s+=stop*np.array([n-t-1,d-h>1,max(0,d-h-1)])
     if seq: reach-=stop
    exact[:,d]+=s/comb(n,d)
   np.testing.assert_allclose(exact,replay((q,z),n),atol=1e-10)
   assert exact[1].max()<.05000001 and (not sev or exact[2].max()<.05000001)
rows=json.load(open('results.json'))
groups={}
for r in rows:
 groups.setdefault(r['name'].split('_')[0],[]).append([r[k][0] for k in ['single','multi','risk']])
delta=[]
for k,v in groups.items():
 a,b,c=np.mean(v,axis=0)
 print(k,'%.4f %.4f %.4f %+.8f'%(a,b,c,b-a))
 delta.append(b-a)
print('blocks',sum(sum(r['hist']) for r in rows),'macro',np.mean(delta),np.mean([np.mean(v,axis=0) for v in groups.values()],axis=0))
for k in ['single','multi','risk']:print(k,np.max([r[k][1:] for r in rows],axis=0))
