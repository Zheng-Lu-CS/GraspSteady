from verify_baseline import *
import csv,sys
o=p.parent/'1229_s2_nominal_com_smoke'
c=p.parent/'1229_s2_jitter_c_smoke'
rng=np.random.default_rng(7301)
draw=rng.integers(0,256,(10000,256))
def sample(path):
 d=dict(np.load(path/'teacher_summary.npz'))
 q=np.rad2deg(np.load(path/'control.npz')['q'])
 s=np.load(path/'series.npz')
 delay=np.load(path/'dr.npz')['delay']
 out={k:d[k] for k in ['lift','clean','deep','peak','clip','lock','held','done']}
 out.update(kept=d['clean']&d['lift'],delay=delay,miss=s['force'][:,:80].max((1,2))<=.01,net=d['net']@(.99**np.arange(266))/30)
 for phase,l,r in [('approach',10,54),('close',56,80),('lifting',80,116),('move',126,236),('hold',236,266)]:
  y=q[:,l:r];w=np.hanning(r-l)
  spec=abs(np.fft.rfft((y-y.mean(1,keepdims=True))*w[None,:,None],axis=1))**2*2/(len(w)*(w*w).sum())
  spec[:,-1]*=.5
  hf=np.sqrt(spec[:,np.fft.rfftfreq(len(w),1/30)>=5].sum(1))
  dd=abs(np.diff(y,n=2,axis=1)).mean(1)
  out[phase]=np.stack([hf[:,:5].mean(1),hf[:,5:].mean(1),dd[:,:5].mean(1),dd[:,5:].mean(1)],1)
 return out
def load(root,key,ref):
 pair=[]
 for i in '01':
  path=root/(key+i)
  verify(o/(ref+i),path)
  pair.append(sample(path))
 return {k:np.concatenate([d[k] for d in pair]) for k in pair[0]}
def summary(v,j):
 if j=='retention':
  return v['kept'].sum()/v['lift'].sum()
 return v[j].mean()
def interval(a,b,j):
 def est(z):
  def avg(k):return z[k].reshape(2,256,5).mean((0,2))[draw].mean(1)
  return avg('kept')/avg('lift') if j=='retention' else avg(j)
 return np.percentile((est(b)-est(a))*100,[2.5,97.5])
def save(fn,rows):
 if rows:
  with open(p/(fn+'.csv'),'w') as f:
   wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
hfrows=[];results=[];comparisons=[];motion=[];delayrows=[]
for level,ref,phases in [('high','new200_',['high50_','high100_','high150_','high200_']),('low','lowNew',['low'])]:
 cases={'A':load(o,ref,ref)}
 if level=='high' and (p/'init1/grasp.json').exists() and (p/'init0/grasp.json').exists():cases['init']=load(p,'init',ref)
 for folder in phases:
  for root,label in [(p,'B'),(c,'C')]:
   if all((root/(folder+i)/'grasp.json').exists() for i in '01'):
    cases[label+(folder[4:-1] if level=='high' else '200')]=load(root,folder,ref)
 final=[cases[n] for n in ['A','B200','C200'] if n in cases]
 complete=~np.stack([z['done'] for z in final]).any(0)
 common=complete&np.stack([z['clean'] for z in final]).all(0)
 keep=complete
 print(level,'matched complete',keep.sum())
 for name,z in cases.items():
  keep=complete&~z['done']
  r=dict(group=level,model=name,lift=sum(z['lift']),clean=sum(z['clean']),retention=summary(z,'retention'),deep=sum(z['peak']>.005),frames=sum(z['deep']),clip=z['clip'].mean(),lock=z['lock'].mean(),miss=z['miss'].sum())
  results.append(r)
  print(name,r['lift'],r['clean'],round(r['retention']*100,2),r['deep'],r['frames'],'close,move',*[z[h][keep,:2].mean(0).round(3) for h in ['close','move']])
  for phase in ['approach','close','lifting','move','hold']:
   for mask,tag in [(keep,'all'),(common&z['clean'],'common_clean')]:
    a=z[phase][mask]
    motion.append(dict(group=level,model=name,phase=phase,sample=tag,n=len(a),thumb=a[:,0].mean(),other=a[:,1].mean(),thumb90=np.percentile(a[:,0],90),other90=np.percentile(a[:,1],90),thumb_d2=a[:,2].mean(),other_d2=a[:,3].mean()))
   for j in range(4):
    mask=keep&(z['delay']==j)
    a=z[phase][mask]
    delayrows.append(dict(group=level,model=name,phase=phase,delay=j,n=len(a),thumb=a[:,0].mean(),other=a[:,1].mean()))
  if name in ['B200','C200']:
   for tag in (['A','B200'] if name=='C200' else ['A']):
    if tag not in cases:continue
    base=cases[tag]
    for mask,sub in [(keep,'all'),(common,'common_clean')]:
     counts=mask.reshape(2,256,5).sum((0,2))[draw].sum(1)
     for phase in ['close','move','hold']:
      for idx,digit in enumerate(['thumb','other']):
       diff=z[phase][:,idx]-base[phase][:,idx]
       agg=np.where(mask,diff,0).reshape(2,256,5).sum((0,2))
       lo,hi=np.percentile(agg[draw].sum(1)/counts,[2.5,97.5])
       hfrows.append(dict(group=level,base=tag,model=name,phase=phase,sample=sub,digit=digit,n=mask.sum(),delta=diff[mask].mean(),lo=lo,hi=hi,pct=100*diff[mask].mean()/base[phase][mask,idx].mean()))
    for j in ['lift' ,'clean','retention']:
     lo,hi=interval(base,z,j)
     comparisons.append(dict(group=level,base=tag,model=name,metric=j,delta=100*(summary(z,j)-summary(base,j)),lo=lo,hi=hi,gain=int((z[j]&~base[j]).sum()) if j!='retention' else '',lost=int((base[j]&~z[j]).sum()) if j!='retention' else ''))
save('hf_compare',hfrows);save('grasp_metrics',results);save('compare',comparisons);save('jitter_metrics',motion);save('delay_metrics',delayrows)
