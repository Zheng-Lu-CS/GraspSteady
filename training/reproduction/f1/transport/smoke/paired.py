from pathlib import Path
import numpy as np, os, json,csv
p=Path(os.environ['M'])
summary=[];intervals=[];taskrows=[]
for key,width in [('raw',1),('high',5),('low',5),('hard',5)]:
 raw=key=='raw'
 def get(n):
    folder=p/(key+str(n))
    d=np.load(folder/('results.npz' if raw else 'teacher_summary.npz'))
    x=json.load(open(folder/'grasp.json'))
    return folder,d,x
 def block(d):
    return np.stack([d['lift'],d['held' if raw else 'clean'],d['lift']&d['held' if raw else 'clean']],1).reshape(-1,width,3).sum(1)
 def stats(x):
    return np.stack([x[...,0]/den,x[...,1]/den,x[...,2]/np.maximum(x[...,0],1)],-1)
 b,base,bx=get(0)
 den=len(base['lift'])
 rng=np.random.default_rng(20261229)
 draws=rng.integers(0,den//width,(10000,den//width))
 stages=[]
 for n in ([0,10,20,50,100,150,200] if key in ['raw','high'] else [0,100,150,200]):
    if not (p/(key+str(n))/'grasp.json').exists():continue
    f,d,x=get(n)
    assert x['update']==(n or 1200) and np.max(abs(d['initial']-base['initial']))<=1e-6
    assert (b/'params/sequences.json').read_bytes()==(f/'params/sequences.json').read_bytes()
    if not raw:assert x['mask']==1.
    z=block(d);z0=block(base)
    rate=stats(z.sum(0));delta=rate-stats(z0.sum(0))
    clean=d['held' if raw else 'clean']
    clean0=base['held' if raw else 'clean']
    clip=x['close_clip' if raw else 'clip'];lock=x['sustained_clip' if raw else 'lock']
    row=dict(group=key,update=n,N=den,lift=int(z.sum(0)[0]),held=int(d['held'].sum()),effective=int(clean.sum()),retention=rate[2],clip=clip,lock=lock,gain=int((~clean0&clean).sum()),lost=int((clean0&~clean).sum()),deep=x.get('deep',''),early=x.get('early',x.get('early_done')),positive='' if raw else float(d['positive'].mean()),cost='' if raw else float(d['load'].mean()),deep_frames='' if raw else int(d['deep'].sum()),drift_mm='' if raw else float(d['dist'][clean].mean()*1000),angle_deg='' if raw else float(np.rad2deg(d['angle'][clean].mean())))
    summary.append(row)
    print(key,n,row['lift'],row['held'],row['effective'],np.round(np.array([rate[2],clip,lock])*100,2),row['gain'],row['lost'],row['deep'])
    if n:
        ci=np.percentile(stats(z[draws].sum(1))-stats(z0[draws].sum(1)),[2.5,97.5],axis=0)
        for j,m in enumerate(['lift','effective' if not raw else 'held','retention']):
            intervals.append(dict(group=key,update=n,metric=m,baseline=rate[j]-delta[j],value=rate[j],delta=delta[j],lo=ci[0,j],hi=ci[1,j]))
        if n==200:
            print('CI pp',np.round(100*np.vstack([delta,ci]),2))
            for i in range(den):
                taskrows.append(dict(group=key,slot=i,config=i//width,motion=i%width,initial_lift=int(base['lift'][i]),final_lift=int(d['lift'][i]),initial_success=int(clean0[i]),final_success=int(clean[i])))
for file,rows in [('fixed',summary),('intervals',intervals),('paired',taskrows)]:
 if rows:
    with (p/(file+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
