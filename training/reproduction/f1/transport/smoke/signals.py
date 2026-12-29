"""Aggregate complete updates. GAE is returns minus the pre-normalization rollout values."""
import json,sys,numpy as np,os,csv
from pathlib import Path
p=Path(os.environ['M'])
curves=[]
episodes=[]
resets=[]
seen=set();slotset=set()
def write(name,arr):
 with (p/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(arr[0]));w.writeheader();w.writerows(arr)
for name in sys.argv[1:]:
 offset=len(curves)
 src=p/name
 streams=[src]+[src/f'rank{i}' for i in range(1,4)]
 metrics=[[json.loads(l) for l in open(s/'metrics.jsonl') if l.endswith('\n')] for s in streams]
 if name=="cont" and len(sys.argv)>3:metrics=[m[:10] for m in metrics]
 for group in zip(*metrics):
  assert group[0]['update']==len(curves)+1
  assert len({r['update'] for r in group})==1
  assert len({r['actor_learning_rate'] for r in group})==1
  row={k:float(np.mean([r[k] for r in group])) for k in group[0] if not k.startswith('sonic/latent_dim')}
  assert np.isfinite(list(row.values())).all()
  curves.append(row)
 steps=len(list(zip(*metrics)))*32
 for rank,s in enumerate(streams):
  paths=json.load(open(s/'params/sequences.json'))
  data=np.memmap(s/'phase.f32',dtype='f',mode='r',shape=(steps,1024,13))
  assert np.isfinite(data).all()
  # Only consider complete observed closures and subsequent lift windows.
  for i,x in enumerate(data.transpose(1,0,2)):
   ends=np.flatnonzero(x[:,3]) + 1
   slotset.add(paths[i])
   for u,v in zip(np.r_[0,ends],np.r_[ends,steps]):
    y=x[u:v]
    if len(y)<1:continue
    f=y[:,0]
    assert (np.diff(f)==1).all(),(name,rank,i,f[:4],f[-5:])
    if f[0]>57 or f[-1]<116:continue
    close=y[(f>=57)&(f<=80)]
    lift=y[(f>=81)&(f<=116)]
    # Online proxy uses the reward gate (0.5 N), unlike the official 0.01 N evaluation.
    lifted=((lift[:,4]>=.03)&(lift[:,7]>0)).sum()>=3
    episodes.append(dict(update=offset+int((u+80-f[0])//32)+1,start=int(f[0]-1),lift=int(lifted),
         gae=float(close[:,10].mean()),cost=float(-close[:,2].mean()),clip=float(close[:,6].mean()),peak=float(y[:,5].max())))
  for line in open(s/'resets.jsonl'):
   if not line.endswith('\n'):continue
   batch=json.loads(line)
   if batch['step']>steps:continue
   for meta in batch['rows']:
    id=tuple(meta['seed']);assert id not in seen,id
    seen.add(id)
    if batch['step']>0:
     resets.append([meta['j'],meta['strength'],meta['clearance'],meta['retries'],*meta['speed'],batch['seconds']/len(batch['rows'])])
write('episodes.csv',episodes)
for r in curves:
 for k in ['actor_clip','critic_clip','sync','mass_min','mass_max','delay_max']:r.setdefault(k,'')
write('learning.csv',curves)
print('updates',len(curves),'ids',len(slotset),'seeds',len(seen))
r=np.array(resets)
print('resets',len(r),np.bincount(r[:,0].astype(int)),r[:,1].mean(),r[:,2].min(),r[:,3].max(),'ms',r[:,-1].mean()*1e3)
for lo,hi in [(1,10),(11,50),(51,100),(101,150),(151,200)]:
 block=[v for v in curves if lo<=v['update']<=hi]
 if not block:continue
 print('train',lo,hi,np.round([np.mean([x[k] for x in block]) for k in ['positive','cost','value_function','surrogate','explained','approx_kl','entropy','ga','gc','seconds']],5))
 for start,end in [(0,28),(29,56)]:
  z=[v for v in episodes if lo<=v['update']<=hi and start<=v['start']<=end]
  if z:print('close',start,len(z),[(len(y),round(np.mean(y),5)) for y in [[v['gae'] for v in z if v['lift']==i] for i in (0,1)] if y])
