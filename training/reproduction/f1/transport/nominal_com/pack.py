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
files=json.load(open(p/'b0/params/sequences.json'))
def data(k):
 out={}
 for i in range(2):
  f=p/(k+str(i));verify('b'+str(i),f)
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
a,b=map(data,['b','new200_'])
def rate(z):
 return [z['lift'].mean(),z['clean'].mean(),(z['lift']&z['clean']).sum()/z['lift'].sum()]
g=np.select([~a['clean']&b['clean'],a['clean']&~b['clean'],a['clean']&b['clean']],[0,1,2],3)
good=~(a['done'].any(1)|b['done'].any(1))
def record(d,j):
 y=d['y'][j];v=np.rint(y*np.r_[np.full(7,1e5),np.full(22,1e4),np.full(7,1e5)]).astype(int)
 return dict(x=np.diff(v,axis=0,prepend=np.zeros_like(v[:1])).tolist(),cat=0 if d['clean'][j] else 1 if d['lift'][j] else 2,clean=bool(d['clean'][j]),held=bool(d['held'][j]),h=np.rint(d['values'][j,:,8]*1000).astype(int).tolist(),f=(d['force'][j]>.5).sum(1).tolist(),s=d['sat'][j].tolist(),p=np.rint(d['values'][j,:,9]*1e4).astype(int).tolist())
rows=[];used=set();rng=np.random.default_rng(731)
for group,n in enumerate([12,9,5,4]):
 for t in range(n):
  candidates=np.flatnonzero(good&(g==group))
  rng.shuffle(candidates)
  def rank(j):
   return (j%5==[4,3,2,1,0][t%5],bool(a['lift'][j] and b['lift'][j])==(t%2==0))
  for j in sorted(candidates,key=rank,reverse=True):
   i,row=meta[json.load(open(files[j%1280]))['source_group']]
   if row['object_id'] in used:continue
   used.add(row['object_id'])
   rows.append(dict(id=i,obj=row['object_id'].split('_',1)[1].rsplit('_',1)[0],grasp=row['grasp_type'],slot=int(j%1280),motion=int(j%5),group=group,mass=round(a['mass'][j].item()*1000),delay=int(a['delay'][j]),seed=731+5000*int(j//1280),mesh=mesh(row),d=[record(a,j),record(b,j)]))
   break
assert len(rows)==30
with gzip.open(p/'data.js.gz','wt',compresslevel=8) as f:
 f.write('window.report='+json.dumps(dict(cases=rows,rate=(np.array([rate(a),rate(b)]).T*100).tolist(),gain=int(sum(g==0)),loss=int(sum(g==1))),separators=(',',':'),allow_nan=False))
print(len(rows),np.bincount(g))
