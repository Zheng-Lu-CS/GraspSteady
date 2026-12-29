from pathlib import Path
import os,json,numpy as np
p=Path(os.environ['M'])
def series(n):
 d=np.load(p/('high'+str(n))/'series.npz')
 a=np.load(p/('high'+str(n))/'teacher_summary.npz')
 f=d['force'][:,56:80]
 return dict(lift=a['lift'],clean=a['clean'],height=d['values'][:,80:116,8].max(1)*1000,
    contact=(f>.5).sum(2).mean(1),force=f.sum(2).mean(1),cost=-d['terms'][:,56:80,1].mean(1),
    clip=a['clip'],lock=a['lock'],score=d['terms'].sum(2)@(.99**np.arange(266))/30,peak=a['peak']*1000)
a=series(0)
for id in [150,200]:
 if (p/f'high{id}/series.npz').exists():
  b=series(id)
  print(id,list(a))
  for k in [5,8,20]:
    sl=slice(k*5,k*5+5)
    print(k,*[np.round([np.mean(x[sl]) for x in d.values()],4) for d in [a,b]])
  for tag,mask in [('lost',a['lift']&~b['lift']),('gain',~a['lift']&b['lift']),('still',a['lift']&b['lift'])]:
    print(tag,mask.sum(),*[np.round([np.mean(x[mask]) for x in d.values()],4) for d in [a,b]])
