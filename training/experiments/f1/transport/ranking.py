"""Check robustness of ranking across decision criteria and repeated scenes."""
import csv,os
import numpy as np
from pathlib import Path
p=Path(os.environ['Y'])
rows=list(csv.DictReader((p/'rewards.csv').open()))
for rep in (1,2):
    r=[x for x in rows if x['mode']=='teacher' and int(x['replay'])==rep]
    held=np.array([bool(int(x['held'])) for x in r])
    deep=np.array([int(x['deep_frames']) for x in r])
    print(rep,'held at most 0/3/10/30 deep frames',[(held&(deep<=n)).sum() for n in [0,3,10,30]])
    d=np.load(p/f'replay{rep}/teacher.npz')
    v=d['values']
    mask=(d['done'].cumsum(1)==0)&(v[:,:,8]>=.03)&(d['forces'][:,1:].max(-1)==0)&(v[:,:,9]==0)
    mask[:,:80]=False
    print('no finger force or depth',mask.sum(),v[:,:,7][mask].mean(),v[:,:,7][mask].max())
    for name in ['raw','support','safe']:
        z=np.array([float(x[name+'_return']) for x in r])
        print(name,'held, no deep, <=3 deep, <=10 deep, <=30 deep',
              [round((z[ok,None]<=z[None,~ok]).mean()*100,2) for ok in [held]+[held&(deep<=n) for n in (0,3,10,30)]])
    for m in [held&(deep==0),held&(deep>0),~held&np.array([bool(int(x['lift'])) for x in r]),np.array([not int(x['lift']) and not int(x['held']) for x in r])]:
        print('group',m.sum(),[round(np.mean([float(x[n+'_mean']) for x,b in zip(r,m) if b]),3) for n in ('raw','support','safe')])
    if rep==1:
        prev=r
for key in ['held','clean']:
    pairs=[(x,y) if x[key]=='1' else (y,x) for x,y in zip(prev,r) if x[key]!=y[key]]
    print(key,'same scene across repeats',len(pairs),[sum(float(a[n+'_return'])<=float(b[n+'_return']) for a,b in pairs) for n in ['raw','support','safe']])

# Only attenuate the stability bonus. This ablation never changes the controller.
for rep in (1,2):
    d=np.load(p/f'replay{rep}/teacher.npz')
    v=d['values']
    live=d['done'].cumsum(1)==0
    gate=np.clip(v[:,:,8]/.02,0,1)*v[:,:,1]
    atten=np.exp(-np.maximum(0,v[:,:,9]-.002)/.005)
    task=gate*(v[:,:,5]+v[:,:,6]*atten)
    extra=d['terms'][:,:,[0,1,3]].sum(-1)
    z=((task+extra)*live*.99**np.arange(266)).sum(-1)/30
    r=[x for x in rows if x['mode']=='teacher' and int(x['replay'])==rep]
    held=np.array([int(x['held']) for x in r]).astype(bool)
    deep=np.array([int(x['deep_frames']) for x in r])
    m=(v[:,:,9]>.005)&live
    m[:,:80]=False
    print('bonus-only',rep,'inversions, deep mean/max',
          [(z[t,None]<=z[None,~t]).mean().round(4) for t in [held,held&(deep==0),held&(deep<=10)]],
          task[m].mean(),task[m].max())
    if rep==1:
        earlier=z
    else:
        ix=prev
        for key in ['held','clean']:
            print(key,'bonus-only inverse pairs',sum((a[key]=='1')==(u<=w) for a,b,u,w in zip(ix,r,earlier,z) if a[key]!=b[key]))
