import csv,json,os,numpy as np
from pathlib import Path
p=Path(os.environ['O'])
control=p.parent/"1228_f1_rsi98_smoke"
pairs=json.load(open(p/'pairs.json'))
tasks=[Path(f).stem for f in json.load(open('eval256.json'))]
assert len(set(tasks))==256
summary=[];details=[];joints=[]
names=json.load(open('teacher_settings.json'))['joint_names']
for n,r in pairs.items():
    assert r['initial_delta']<1e-5
    a,b=[p/(s+n) for s in ('rsi_','eval_')]
    h=[]
    for folder,key in zip((a,b),('rsi','reward_b')):
        x=r[key]
        with np.load(folder/'results.npz') as q,np.load(folder/'saturation.npz') as z:
            held=q['held'];h.append(held)
            mu=z['mu'];lock=(mu.min(0)>1)|(mu.max(0)<-1)
            assert mu.shape==(24,256,22) and held.sum()==x['held']
            assert abs((abs(mu)>1).mean()-x['close_clip'])<1e-6
            contact=(z['finger_load'][-30:]>.5).sum(-1)
            low=np.array(json.load(open(folder/'real_hand_limits.json'))['limits_rad'])[:,0]
            t=z['target']
            supported=((contact>=2).sum(0)>=27)&held
            assert supported.sum()==x['two_finger_held']
            for i,name in enumerate(names):
                joints.append(dict(update=n,policy=key,joint=name,mean=float(mu[:,:,i].mean()),clip=float((abs(mu[:,:,i])>1).mean()),sustained=float(lock[:,i].mean()),low=float((t[:,:,i]<low[i]+.001).mean())))
            if key=='rsi':
                orig_s=supported
                orig_min=q['height'][-30:].min(0)
            else:
                for i,task in enumerate(tasks):
                    details.append(dict(update=n,task=task,rsi=int(h[0][i]),reward_b=int(held[i]),change=int(held[i])-int(h[0][i]),rsi_two=int(orig_s[i]),reward_b_two=int(supported[i]),rsi_min_mm=round(1000*float(orig_min[i]),2),reward_b_min_mm=round(1000*float(q['height'][-30:,i].min()),2)))
        summary.append(dict(policy=key,**x,archived_rsi=r['archived']['held'],gained=r['gained'],lost=r['lost'],initial_delta=r['initial_delta']))
    assert (h[1]&~h[0]).sum()==r['gained'] and (h[0]&~h[1]).sum()==r['lost']
for file,data in [('summary',summary),('task_pairs',details),('joints',joints)]:
    with open(p/(file+'.csv'),'w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
for x in summary:print(x['update'],x['policy'],x['held'],x['lift'],x['two_finger_held'],*[round(100*x[k],1) for k in ('close_clip','sustained_clip','thumb_low','index_low')])
curves=[]
for label,folder in [('rsi',control),('reward_b',p)]:
    records=list(map(json.loads,open(folder/'history.jsonl')))
    for i in range(0,len(records)-49,50):
        window=records[i:i+50]
        assert [x['update'] for x in window]==list(range(i+1,i+51))
        curves.append(dict(policy=label,end=i+50,**{k:np.mean([x[k] for x in window]) for k in ['action_clip','approx_kl','omega50','value_function','sonic/reconstruction']},max_omega=max(x['omega'] for x in window)))
with open(p/'training.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(curves[0]));w.writeheader();w.writerows(curves)
