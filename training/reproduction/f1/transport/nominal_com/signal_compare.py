import numpy as np,os,json,csv
from pathlib import Path
new=Path(os.environ['M']);old=new.parent/'1229_s2_transport_smoke'
rows=[]
def loadphase(root,k,l,h):
 summary=[]
 for rank in range(4):
  path=root/k/(f'rank{rank}' if rank else '')
  y=np.memmap(path/'phase.f32',mode='r',dtype='f').reshape(-1,1024,13)
  assert len(y)>=h*32
  x=y[l*32:h*32]
  t,j=np.where(x[:,:,0]==81)
  ok=t+185<len(x);t=t[ok];j=j[ok]
  ok=x[t+185,j,0]==266;t=t[ok];j=j[ok]
  start=np.maximum.accumulate(np.where(x[:,:,3],np.arange(len(x))[:,None]+1,0),axis=0)[t,j]
  ok=(start>0)&(x[start,j,0]<=57)
  t=t[ok];j=j[ok];start=start[ok]
  z=x[t[:,None]+np.arange(-24,186),j[:,None]]
  use=(z[:,:,4]>=.03)&(z[:,:,7]>0)
  lift=use[:,24:60].sum(1)>=3
  held=(z[:,-30:,4]>=.03).all(1)&(use[:,-30:].sum(1)>=27)
  deep=z[:,:,5].max(1)>.005
  clean=held&~deep
  summary.append(np.stack([x[start,j,0]-1,lift,clean,deep,z[:,:24,10].mean(1),z[:,60:76,10].mean(1),use[:,59],(z[:,:24,7].max(1)>0),z[:,:24,6].mean(1),j+rank*1024],1))
 return np.concatenate(summary)
for k,l,h,n in [('recover',0,50,70),('recover',80,130,150),('recoverTail',0,50,200)]:
 if not (new/k/'phase.f32').exists() or (new/k/'phase.f32').stat().st_size<h*32*1024*13*4:continue
 for root,tag in [(old,'old'),(new,'new')]:
  y=loadphase(root,k,l,h)
  for r,mask in [('early',y[:,0]<=28),('mid',y[:,0]>28),('all',y[:,0]>=0)]:
   s,a,b,d,g,g2,o,f,clip,j=y[mask].T
   lifted=a==1;stable=b==1; valid=lifted&(o==1)&(d==0)
   row=dict(run=tag,end=n,group=r,count=len(s),lift=a.mean(),clean=b.mean(),retention=b[lifted].mean(),deep=d.mean(),contact=f.mean(),clip=clip.mean(),gae_lift=g[lifted].mean(),gae_fail=g[~lifted].mean(),gae_keep=g2[valid&stable].mean(),gae_drop=g2[valid&~stable].mean())
   rows.append(row)
   if r!='mid':print(n,tag,r,len(s),np.round(list(row.values())[4:],4))
if rows:
 with open(new/'signal_compare.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
