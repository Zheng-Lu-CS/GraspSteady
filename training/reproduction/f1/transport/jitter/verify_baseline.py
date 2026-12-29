from pathlib import Path
import os,json,numpy as np
p=Path(os.environ['M'])
def verify(a,b):
 a=p/a;b=p/b
 assert (a/'params/sequences.json').read_bytes()==(b/'params/sequences.json').read_bytes()
 for k in ['physical.npz','dr.npz']:
  x=np.load(a/k);y=np.load(b/k)
  for j in x:assert np.allclose(x[j],y[j],rtol=0,atol=1e-6),(b,j)
if __name__=='__main__':
 for i in '01':
  for k in ['b','old','bhold','oldhold']:
   verify('b'+i,k+i)
   print(k+i,json.load(open(p/(k+i)/'grasp.json')))
  assert not np.array_equal(np.load(p/'b0/dr.npz')['mass'],np.load(p/'b1/dr.npz')['mass'])
 verify('old0',p.parent/'1229_s2_dr_audit_smoke/com')
