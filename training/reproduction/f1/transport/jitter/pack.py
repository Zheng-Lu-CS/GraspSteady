import gzip,trimesh
from verify_baseline import *
root=Path(os.environ['P']).parent
def mesh(row):
 m=trimesh.load(root/'hand_only'/row['object_visual'],force='mesh',process=False)
 p=np.asarray(m.vertices);f=np.asarray(m.faces)
 if len(f)>1800:
  for n in [32,24,20,16,14,12,9]:
   _,idx=np.unique(np.round(p/(np.ptp(p,axis=0).max()/n)),axis=0,return_inverse=True);idx=idx.ravel()
   v=np.array([np.bincount(idx,weights=x)/np.bincount(idx) for x in p.T]).T
   faces=idx[f];faces=faces[(faces[:,0]!=faces[:,1])&(faces[:,1]!=faces[:,2])&(faces[:,0]!=faces[:,2])]
   if len(faces)<1800:break
  if len(faces)>10:p,f=v,faces
 return [np.rint(p*10000).astype(int).ravel().tolist(),f.ravel().tolist()]
meta={r['key']:(i,r) for i,r in enumerate(json.load(open(root/'hand_only/manifest.json')))}
old=p.parent/'1229_s2_nominal_com_smoke'; c=p.parent/'1229_s2_jitter_c_smoke'
files=json.load(open(old/'new200_0/params/sequences.json'))
def data(folder,k):
 out={}
 for i in range(2):
  f=folder/(k+str(i));verify(old/('new200_'+str(i)),f)
  d={}
  for file in ['teacher_summary','series','hand','objects','dr']:
   d.update(dict(np.load(f/(file+'.npz'))))
  d['pose'][:,:,:3]-=d['origins'][:,None,:]
  d['initial'][:,:3]-=d['origins']
  d['y']=np.concatenate([d['palmq'],np.concatenate((d['initial'][:,None],d['pose']),1)],2)
  assert d['y'].shape==(1280,267,36) and np.isfinite(d['y']).all()
  d['sat']=(abs(np.load(f/'control.npz')['mu'])>1).sum(2)
  for attr in ('sat','y','clean','lift','held','values','force','done','delay','mass'):
   out.setdefault(attr,[]).append(d[attr])
 return {k:np.concatenate(z) for k,z in out.items()}
A=data(old,'new200_')
B=data(p,'high200_')
C=data(c,'high200_')
group=np.select([~B['clean']&C['clean'],B['clean']&~C['clean'],B['clean']&C['clean']],[0,1,2],3)
models=[A,B,C]
good=~np.stack([z['done'].any(1) for z in models]).any(0)
def hf(q):
 w=np.hanning(len(q[0]))
 f=np.fft.rfftfreq(len(w),1/30)
 s=abs(np.fft.rfft((q-q.mean(1,keepdims=True))*w[None,:,None],axis=1))**2*2/(len(w)*(w*w).sum())
 s[:,-1]*=.5
 return np.sqrt(s[:,f>=5].sum(1))
def rate(z):
 z['amp']=hf(np.rad2deg(z['y'][:,127:237,7:29]))
 return [100*z['lift'].mean(),100*z['clean'].mean(),100*(z['lift']&z['clean']).sum()/z['lift'].sum(),z['amp'][good,:5].mean(),z['amp'][good,5:].mean()]
rates=[rate(z) for z in models]
def record(d,j):
 y=d['y'][j];v=np.rint(y*np.r_[np.full(7,1e5),np.full(22,1e4),np.full(7,1e5)]).astype(int)
 return dict(amp=d['amp'][j].round(3).tolist(),x=np.diff(v,axis=0,prepend=np.zeros_like(v[:1])).tolist(),cat=0 if d['clean'][j] else 1 if d['lift'][j] else 2,clean=bool(d['clean'][j]),held=bool(d['held'][j]),h=np.rint(d['values'][j,:,8]*1000).astype(int).tolist(),f=(d['force'][j]>.5).sum(1).tolist(),s=d['sat'][j].tolist(),p=np.rint(d['values'][j,:,9]*1e4).astype(int).tolist())
rows=[];used=set()
def add(j):
 if not good[j]:return False
 i,row=meta[json.load(open(files[j%1280]))['source_group']]
 if row['object_id'] in used:return False
 used.add(row['object_id'])
 rows.append(dict(id=i,obj=row['object_id'].split('_',1)[1].rsplit('_',1)[0],grasp=row['grasp_type'],slot=int(j%1280),motion=int(j%5),group=int(group[j]),mass=round(B['mass'][j].item()*1000),delay=int(B['delay'][j]),seed=731+5000*int(j//1280),mesh=mesh(row),d=[record(a,j) for a in models]))
 return True
for j in [1635,30,1147,2056]:add(j)
rng=np.random.default_rng(731)
diff=(C['amp'][:,:5]-B['amp'][:,:5]).mean(1)
for cat,n in [(2,12),(0,7),(1,7),(3,4)]:
 ids=np.flatnonzero(good&(group==cat))
 for t in range(n):
  rng.shuffle(ids)
  for j in sorted(ids,key=lambda j:(j%5==t%5,(-diff[j] if t%3==0 else diff[j] if t%3==1 else 0)),reverse=True):
   if add(j):break
assert len(rows)>=30
with gzip.open(p/'viewer.js.gz','wt',compresslevel=8) as f:
 f.write('window.report='+json.dumps(dict(cases=rows,rate=rates,gain=int(sum(group==0)),loss=int(sum(group==1)),count=int(good.sum()),names=json.load(open('teacher_settings.json'))['joint_names']),separators=(',',':'),allow_nan=False))
print(len(rows),rates)
