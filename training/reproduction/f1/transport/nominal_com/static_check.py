import numpy as np,os,json,csv
from scipy.spatial.transform import Rotation
from pathlib import Path
p=Path(os.environ['M']);rows=[]
for i in range(8):
 d=np.load(p/f'still{i}/still.npz')
 z=d['pose'];v=d['velocity']
 assert np.isfinite(v).all() and z.shape[1:]==(81,7)
 paths=json.load(open(p/f'still{i}/params/sequences.json'))
 assert paths==json.load(open(f'still{i%4}.json'))
 dist=np.linalg.norm(z[:,:,:3]-z[:,0:1,:3],axis=2)*1000
 q=z[:,:,3:].astype(float);q/=np.linalg.norm(q,axis=2,keepdims=True)
 angle=2*np.rad2deg(np.arccos(np.abs((q*q[:,:1]).sum(2)).clip(0,1)))
 for j,f in enumerate(paths):
  rows.append(dict(id=int(Path(f).stem),seed=731+i//4*5000,mass=float(d['mass'][j].item()),d30=dist[j,30],a30=angle[j,30],dmax=dist[j].max(),amax=angle[j].max(),v_final=np.linalg.norm(v[j,-1,:3]),w_final=np.linalg.norm(v[j,-1,3:]),bad=int(dist[j].max()>20 or angle[j].max()>15)))
assert len(set((r['id'],r['seed']) for r in rows))==5908
with open(p/'static.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for k in [731,5731]:
 bad={r['id'] for r in rows if r['seed']==k and r['bad']}
 print(k,len(bad),sorted(bad)[:60])
 if k==731:first=bad
print('any',len(first|bad),'both',len(first&bad),'F30',sum(r['d30']>20 or r['a30']>15 for r in rows))
