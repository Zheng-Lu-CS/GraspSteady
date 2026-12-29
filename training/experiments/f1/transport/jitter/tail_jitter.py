from verify_baseline import *
import csv
o=p.parent/'1229_s2_nominal_com_smoke'
c=p.parent/'1229_s2_jitter_c_smoke'
names=json.load(open('teacher_settings.json'))['joint_names']
rows=[]
def read(root,key):
 def one(i):
  path=root/(key+i)
  q=np.rad2deg(np.load(path/'control.npz')['q'][:,126:236])
  d=np.load(path/'teacher_summary.npz')
  return (q,~d['done'],d['clean'])
 q,good,ok=[np.concatenate(t) for t in zip(one('0'),one('1'))]
 assert np.isfinite(q).all()
 w=np.hanning(110)
 s=abs(np.fft.rfft((q-q.mean(1,keepdims=True))*w[None,:,None],axis=1))**2*2/(len(w)*(w*w).sum())
 s[:,-1]*=.5
 amp=np.sqrt(s[:,np.fft.rfftfreq(110,1/30)>=5].sum(1))
 return amp,good,ok
for level,key,ref in [('high','high200_','new200_'),('low','low','lowNew')]:
 if not (p/(key+'1')/'grasp.json').exists() or not (c/(key+'1')/'grasp.json').exists():continue
 data=[read(o,ref),read(p,key),read(c,key)]
 complete=np.stack([v[1] for v in data]).all(0)
 for sample,mask in [('all',complete),('common_clean',complete&np.stack([v[2] for v in data]).all(0))]:
  for label,(v,_,_) in zip('ABC',data):
   for index,n in enumerate(names+['worst_thumb','worst_other']):
    x=(v[:,index] if index<22 else v[:,:5].max(1) if index==22 else v[:,5:].max(1))[mask]
    row=dict(level=level,sample=sample,model=label,joint=n,n=len(x),mean=x.mean(),p90=np.percentile(x,90),p99=np.percentile(x,99),over1=int(sum(x>1)),over2=int(sum(x>2)))
    rows.append(row)
    if index==22:print(level,sample,label,len(x),np.round([row['mean'],row['p90'],row['p99']],3),row['over1'],row['over2'])
with open(p/'joint_tail.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
