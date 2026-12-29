from verify_baseline import *
import csv,sys
def folder(kind,i):
 return p/(kind+str(i))
def load(kind):
 arrays=[]
 for i in range(2):
  verify(('lowB' if kind.startswith('low') else 'b')+str(i),kind+str(i))
  d=dict(np.load(folder(kind,i)/'teacher_summary.npz'))
  s=dict(np.load(folder(kind,i)/'series.npz'))
  o=np.load(folder(kind,i)/'objects.npz')['pose'][:,29]
  delta=np.linalg.norm(o[:,:3]-d['initial'][:,:3],axis=1)
  angle=2*np.arccos(np.clip(abs((o[:,3:]*d['initial'][:,3:]).sum(1)),0,1))
  arrays.append(dict(lift=d['lift'],clean=d['clean'],keep=d['lift']&d['clean'],deep=d['peak']>.005,miss=(s['force'][:,:80].max((1,2))<=.01)&~d['lift'],moved=(delta>.02)|(angle>np.pi/12),clip=d['clip'],lock=d['lock'],frames=d['deep']))
 return {k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
def rates(a):
 return np.stack([a[...,0]/10,a[...,1]/10,a[...,2]/np.maximum(a[...,0],1)],-1)
def block(z):
 return np.stack([z[k] for k in ('lift','clean','keep')],1).reshape(2,256,5,3).sum((0,2))
draw=np.random.default_rng(123).integers(256,size=(10000,256))
rows=[]
for chain in [('b','old','bhold','oldhold','new50_','new100_','new150_','new200_','newhold'),('lowB','lowOld','lowNew')]:
 store={}
 for key in chain:
  if not all((folder(key,i)/'grasp.json').exists() for i in range(2)):continue
  z=load(key); store[key]=z
  print(key,*(z[k].sum() for k in ('lift','clean','deep','miss','moved','frames')),np.round(100*rates(block(z).mean(0)),2),round(z['clip'].mean()*100,2),round(z['lock'].mean()*100,2))
  for ref in dict.fromkeys((chain[0],chain[1],'bhold','new200_')):
   if ref not in store or ref==key:continue
   a=store[ref];x=block(z);y=block(a)
   ci=np.percentile(100*(rates(x[draw].mean(1))-rates(y[draw].mean(1))),[2.5,97.5],axis=0)
   for j,k in enumerate(['lift','clean','retention']):
    row=dict(base=ref,model=key,metric=k,value=100*rates(x.mean(0))[j],delta=100*(rates(x.mean(0))-rates(y.mean(0)))[j],lo=ci[0,j],hi=ci[1,j])
    if j<2:row.update(gain=int(sum(z[k]&~a[k])),loss=int(sum(~z[k]&a[k])))
    rows.append(row)
if rows:
 with open(p/'compare.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
