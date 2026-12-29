from generate import *
from multiprocessing import Pool
import traceback,sys
root=out/'pool'
root.mkdir(exist_ok=True)
paths=json.load(open(p/'teacher_train.json'))
fixed={x:i for i,x in enumerate(json.load(open(Path(os.environ['T'])/'1228_f1_reward_b1200_formal/eval256.json')))}
def build(i):
 try:
  d=json.load(open(paths[i]))
  a=dict(np.load(d['reference']));hv=hand(a)
  vs=np.vstack([np.fromstring(re.sub('[(),]',' ',l.split('[')[-1].split(']')[0]),sep=' ').reshape(-1,3) for l in Path(d['object_usd']).read_text().splitlines() if 'point3f[] points =' in l])
  vs=vs[ConvexHull(vs).vertices];np.save(root/f'{i}.hull.npy',vs)
  # Equivalent global orientation with sufficient margin to XYZ singularities.
  candidates=[]
  for deg in range(-180,180,5):
   y=Rot.from_euler('z',deg,degrees=True)
   e=(y*rot(a['root_quat_wxyz'][:81])).as_euler('XYZ')
   if abs(e).max()<3.13 and abs(np.diff(e,axis=0)).max()<.199:
    candidates.append((abs(e[:,1]).max(),abs(deg),deg))
  deg=min(candidates)[2];yaw=Rot.from_euler('z',deg,degrees=True)
  w=yaw*rot(a['root_quat_wxyz'][:81]);hpos=yaw.apply(a['root_pos_w'][:81])
  oo=yaw.apply(a['object_pose'][:81,:3]);oq=yaw*rot(a['object_pose'][:81,3:])
  hp=hpos[80];hq=w[80];o=oo[80];rng=np.random.default_rng(122900+i)
  height=.18
  omega=(hq*w[79].inv()).as_rotvec();dv=hp-hpos[79]+np.cross(omega,o-hp)
  if i in [981,2574]:omega*=.54;dv=hp-hpos[79]+np.cross(omega,o-hp)
  t=np.arange(1,LIFT+1)[:,None];u=np.minimum(t/(32 if i in [812,881,2858] else 18 if os.getenv("RETIME") else 12),1)
  l=t*(1-6*u**2+8*u**3-3*u**4);rv=l*omega
  offset=l*dv;z=height*smooth(LIFT)[:,0];offset[:,2]+=z
  base=clearance(o[None],oq[80:81],vs)[0]
  gap=clearance(o+offset,Rot.from_rotvec(rv)*oq[80],vs)
  offset[:,2]+=l[:,0]*max(0,float(((base+z[:int((u<1).sum())]-gap[:int((u<1).sum())])/l[:int((u<1).sum()),0]).max()))
  radius=max(np.linalg.norm(vs,axis=1).max(),np.linalg.norm(hq.apply(hv)+hp-o,axis=1).max())
  v=np.vstack([hq.apply(hv)+hp-o,oq[80].apply(vs)])
  pts=v[ConvexHull(v).vertices]
  np.save(root/f'{i}.support.npy',pts)
  records=[]
  for tier in (['train','low','high'] if paths[i] in fixed else ['train']):
   for j in range(5):
    rng=np.random.default_rng([98012 if tier=='train' else 99133,i,j])
    high=i==812 or tier=='high' or (tier=='train' and (i+j)%5==0)
    for attempt in range(10):
     h=rng.uniform(.225,.35) if high else rng.uniform(.115,.2)
     lift=offset.copy();lift[:,2]+=(h-height)*smooth(36)[:,0]
     wp,wr,op,r,m=sample(rng,j,h,o,hp,hq,(lift,rv),strength=float(high),high=high and attempt<6)
     gap=clearance(op[35:],r[35:],pts).min()
     if gap>=.012:break
    else:raise ValueError('gap')
    x=np.vstack([hpos,wp]);q=Rot.concatenate([w,wr]);ob=np.c_[np.vstack([oo,op]),quat(Rot.concatenate([oq,r*oq[80]]))]
    rel=q[80:].inv().apply(ob[80:,:3]-x[80:]);ang=q[80:].inv()*rot(ob[80:,3:])
    assert peak(rel-rel[0])<1e-6 and (ang.inv()*ang[0]).magnitude().max()<1e-6
    sp=speeds(x[79:],q[79:])
    assert np.isfinite(sp).all() and np.max(abs(x-[0,0,.2]))<1
    assert np.max(abs(yaw.inv().apply(x[:81])-a['root_pos_w'][:81]))<1e-6
    records.append([tier,j,high,attempt,m['trial'],gap,*sp])
    if tier=='train' and j:continue
    path=root/(str(i) if tier=='train' else f'{tier}_{fixed[paths[i]]}_{j}')
    f=dict(root_pos_w=x,root_quat_wxyz=quat(q),object_pose=ob,
     joint_pos=np.vstack([a['joint_pos'][:81],np.repeat(a['joint_pos'][80:81],186,0)]),
     joint_names=a['joint_names'],timestamps_s=np.arange(267)/30)
    np.savez(str(path)+'.npz',**f)
    path.with_suffix('.json').write_text(json.dumps(dict(d,reference=str(path)+'.npz',key=d['key']+'_'+path.name)))
    if tier!='train':
     for ext in ['hull','support']:
      target=path.with_suffix('.'+ext+'.npy')
      if not target.exists():target.symlink_to(f'{i}.{ext}.npy')
  return i,deg,records
 except Exception:
  return i,None,traceback.format_exc()[-350:]
if __name__=='__main__':
 ids=list(range(len(paths))) if len(sys.argv)==1 else list(map(int,sys.argv[1:]))
 with Pool(24) as pool, open(out/'geometry.jsonl','a') as f:
  for k,row in enumerate(pool.imap_unordered(build,ids)):
   print(json.dumps(row),file=f,flush=True)
   if row[1] is None or k%200==0:print(k,row[:2],row[2] if row[1] is None else '',flush=True)
