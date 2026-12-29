"""Compare both rewards on identical states, after terminal masking, no learning."""
from pathlib import Path
import csv, os, json, gzip
import numpy as np
p=Path(os.environ['Y'])
allrows=[]; frames=[]
for rep in [1,2]:
 root=p/f'replay{rep}'
 if not (root/'pd.npz').exists():continue
 for mode in ['pd','teacher']:
    d=np.load(root/f'{mode}.npz')
    v=d['values'].astype(float)
    terms=d['terms'].astype(float)
    live=d['done'].cumsum(1)==0
    assert np.isfinite(v).all() and np.isfinite(terms).all()
    assert np.max(abs(terms[:,:,2]-v[:,:,7 if rep==1 else 11]))<1e-4
    assert np.max(d['counts'])<64 and np.min(v[:,:,9])>=0
    assert not (v[:,:80,7]>0).any()
    support=d['forces'][:,1:].max(-1)>.01
    depth=v[:,:,9]*1000;bottom=v[:,:,8]*1000
    base=v[:,:,5];bonus=v[:,:,6];raw=v[:,:,7];safe=v[:,:,11]
    extra=terms[:,:,[0,1,3]].sum(2)
    contact=v[:,:,1]>0
    ok=(bottom>=30)&live
    lift=(ok[:,80:116]&support[:,80:116]).sum(1)>=3
    held=ok[:,-30:].all(1)&(support[:,-30:].sum(1)>=27)
    clean=held&((depth[:,56:]<=5).all(1))
    disc=.99**np.arange(266)
    if rep==1:
        frames.append(np.stack([base,bonus,raw,safe,depth,v[:,:,4],contact,extra],axis=-1))
    print(rep,mode,'lift/held/clean',lift.sum(),held.sum(),clean.sum(),'peak-depth pct',np.round(np.percentile(np.where(live,depth,0).max(1),[10,50,90,100]),2))
    print('by type',[(int(held[j::5].sum()),int(clean[j::5].sum())) for j in range(5)])
    valid=live.copy();valid[:,:80]=False
    for name,mask in [('unsupported',(~contact)&(bottom>=30)),('ground',bottom<=0),('deep',depth>5),('clean frames',contact&(depth<=5)&ok)]:
        m=valid&mask
        if m.any():print(name,m.sum(),np.round([raw[m].mean(),safe[m].mean(),raw[m].max(),safe[m].max()],3))
    for k in range(155):
        end=int(live[k].sum())
        row=dict(replay=rep,k=k,mode=mode,last=end,lift=int(lift[k]),held=int(held[k]),clean=int(clean[k]),peak_mm=depth[k,56:end].max(),deep_frames=int((depth[k,56:end]>5).sum()))
        for n,r in [('raw',raw),('safe',safe),('support',v[:,:,10])]:
            net=(r[k]+extra[k])*live[k]
            row[n+'_return']=np.dot(disc,net)/30
            row[n+'_mean']=(r[k,80:]*live[k,80:]).sum()/186
            row[n+'_hold']=(r[k,-30:]*live[k,-30:]).sum()/30
            row[n+'_lift']=r[k,80:116].mean()
        allrows.append(row)
with (p/'rewards.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=allrows[0]);w.writeheader();w.writerows(allrows)
arr=np.stack(frames,axis=1)
with gzip.open(p/'reward.gz','wb') as f:
 f.write(np.rint(arr*[1000,1000,1000,1000,100,1000,1,1000]).astype('<i2').tobytes())
for key in ['held','clean']:
 for rep in [1,2]:
    subset=[r for r in allrows if r['replay']==rep]
    if not subset:continue
    print('REPLAY',rep,key)
    for mode in ['pd','teacher']:
        rows=[r for r in subset if r['mode']==mode]
        for n in ['raw','safe']:
            z=np.array([r[n+'_return'] for r in rows]);ok=np.array([bool(r[key]) for r in rows])
            if ok.any() and (~ok).any():
                print(mode,n,'return +/-',np.round([z[ok].mean(),z[~ok].mean(),(z[ok,None]<=z[None,~ok]).mean()],3),'mean task +/-',np.round([np.mean([r[n+'_mean'] for r in rows if r[key]==g]) for g in (1,0)],2))
    pairs=[(q,t) if q[key] else (t,q) for q,t in zip(subset[:155],subset[155:]) if q[key]!=t[key]]
    print('paired inversions',len(pairs),[(n,sum(a[n+'_return']<=b[n+'_return'] for a,b in pairs)) for n in ['raw','support','safe']])
